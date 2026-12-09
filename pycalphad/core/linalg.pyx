"Dense linear algebra on C arrays, by LAPACK."
cimport cython
import numpy as np
cimport scipy.linalg.cython_lapack as cython_lapack
from libc.stdlib cimport malloc, free
from libc.math cimport isnan, fabs, fmax, frexp, ldexp
from libc.float cimport DBL_EPSILON

@cython.boundscheck(False)
cdef int lstsq(double *A, int M, int N, double* x, double rcond, bint equilibrate=True) noexcept nogil:
    """
    Least-squares solution of A x = b. x holds b on input and the solution on output. Singular values below rcond times
    the largest singular value are dropped. Returns the rank.
    """
    # Note: This function will destroy input matrix A
    cdef int i, j, exponent
    cdef double largest
    cdef int LDB = max(M, N)
    cdef int NRHS = 1
    cdef int info = 0
    cdef int SMLSIZ = 50  # this is a guess
    cdef int NLVL = 10  # this is also a guess
    cdef int lwork = 12*N + 2*N*SMLSIZ + 8*N*NLVL + N*NRHS + (SMLSIZ+1)**2
    cdef int rank = 0
    cdef double* work = <double*>malloc(lwork * sizeof(double))
    cdef int* iwork = <int*>malloc((3*N*NLVL + 11*N + 1) * sizeof(int))
    cdef double* singular_values = <double*>malloc(N * sizeof(double))
    cdef bint isfinite = True

    for i in range(M*N):
        if isnan(A[i]):
            isfinite = False

    if not isfinite:
        for i in range(N):
            x[i] = 0
    else:
        # The rows differ by orders of magnitude, for example the mass balance of a dilute component and the response of
        # a nearly stoichiometric phase to the chemical potentials. Each row is scaled by a power of two near its
        # largest entry. The scaling is exact, and the rank cutoff then compares the rows by their directions and not by
        # their sizes.
        for i in range(M if equilibrate else 0):
            largest = 0
            for j in range(N):
                largest = fmax(largest, fabs(A[i + j*M]))
            if largest > 0:
                frexp(largest, &exponent)
                for j in range(N):
                    A[i + j*M] = ldexp(A[i + j*M], -exponent)
                x[i] = ldexp(x[i], -exponent)
        cython_lapack.dgelsd(&M, &N, &NRHS, A, &M, x, &LDB, singular_values, &rcond, &rank,
                            work, &lwork, iwork, &info)
    free(iwork)
    free(singular_values)
    free(work)
    if info != 0:
        for i in range(N):
            x[i] = -1e19
    return rank

@cython.boundscheck(False)
cdef bint solve_positive_definite(double* A, int N, double* x, double* factor, double rcond) noexcept nogil:
    """
    Solve A x = b for a symmetric positive definite A by its Cholesky factor. x holds b on input and the solution on
    output, and the factor is written to `factor`. If a squared pivot is not larger than rcond times the largest entry
    of A, the function returns False and does not change A and x. The caller then uses a solve that drops such
    directions (lstsq).
    """
    cdef int i, k
    cdef int info = 0
    cdef int NRHS = 1
    cdef double largest = 0
    for i in range(N * N):
        factor[i] = A[i]
        largest = fmax(largest, fabs(A[i]))
    cython_lapack.dpotrf(b'U', &N, factor, &N, &info)
    for k in range(N if info == 0 else 0):
        if not factor[k + k*N] * factor[k + k*N] > rcond * largest:
            info = 1
    if info != 0:
        return False
    cython_lapack.dpotrs(b'U', &N, &NRHS, factor, &N, x, &N, &info)
    return True

cpdef void lstsq_check_infeasible(double[:,::] A, double[::] b, double[::] out_x):
    # Note: This function will destroy input matrix A
    A_copy = np.copy(A)
    b_copy = np.copy(b)
    lstsq(&A[0,0], A.shape[0], A.shape[1],
        &out_x[0], 1e-16)
    residual = np.sum(np.square(np.dot(A_copy, out_x) - b_copy))
    if residual > 1e-6:
        # lstsq solution is spurious; throw it away
        out_x[:] = np.nan


@cython.boundscheck(False)
cdef void solve(double* A, int N, double* x, int* ipiv) noexcept nogil:
    cdef int i
    cdef int info = 0
    cdef int NRHS = 1
    cython_lapack.dgesv(&N, &NRHS, A, &N, ipiv, x, &N, &info)
    # Special for our case: singular matrix results get set to a special value
    if info != 0:
        for i in range(N):
            x[i] = -1e19


@cython.boundscheck(False)
cdef int num_negative_eigenvalues(double* factor, int* ipiv, int N) noexcept nogil:
    "Number of negative eigenvalues of a symmetric matrix, from the D of its Bunch-Kaufman factorization (dsytrf)."
    cdef int i = 0
    cdef int count = 0
    while i < N:
        if ipiv[i] > 0:
            count += factor[i * N + i] < 0
            i += 1
        else:
            # Each 2x2 block of D from this pivoting is indefinite, with one negative and one positive eigenvalue
            count += 1
            i += 2
    return count

@cython.boundscheck(False)
cdef void reflect_negative_curvature(double* matrix, int n, int m, double* lowest_direction, double* gradient) noexcept nogil:
    """
    In the phase matrix [[H, J^T], [J, 0]] (n + m square, C order), replace each negative eigenvalue lambda of the
    reduced Hessian Z^T H Z by |lambda|. Then a Newton step goes down along the eigenvector of lambda as far as the step
    would go up without the change. Z is an orthonormal basis of the null space of J, from the QR factorization of J^T.
    Directions of positive curvature do not change. lowest_direction (n) is the eigenvector of the lowest eigenvalue.

    Where the curvature is nearly zero, that step is long. The step along an eigenvector is at most MAX_STEP for the
    `gradient` (n) at the chemical potentials of the matrix. The curvature and the gradient along a direction scale with
    the change of the site fractions along that direction, for example with the few defects of a nearly stoichiometric
    phase. Thus the limit is on the step and not on the curvature. A negative eigenvalue within the rounding error of
    zero gives no direction to follow and no step.
    """
    # In site fractions scaled by sqrt(y), a step of MAX_STEP moves a major constituent about once across its sublattice
    cdef double MAX_STEP = 1.0
    cdef double curvature, slope
    cdef int N = n + m
    cdef int r = n - m
    cdef int lwork = 64 * N
    cdef int info = 0
    cdef int a, b, k, l
    cdef char jobz = b'V'
    cdef char uplo = b'L'
    # The arrays are in Fortran (column-major) order. Column k of Q is Q[k * n : (k + 1) * n].
    cdef double* Q = <double*>malloc((n * n + m + n * r + r * r + r + n + lwork) * sizeof(double))
    cdef double* tau = Q + n * n
    cdef double* HZ = tau + m
    cdef double* reduced = HZ + n * r
    cdef double* eigenvalues = reduced + r * r
    cdef double* z = eigenvalues + r
    cdef double* work = z + n
    for k in range(m):
        for a in range(n):
            Q[k * n + a] = matrix[(n + k) * N + a]
    cython_lapack.dgeqrf(&n, &m, Q, &n, tau, work, &lwork, &info)
    cython_lapack.dorgqr(&n, &n, &m, Q, &n, tau, work, &lwork, &info)
    # Z is columns m, ..., n - 1 of Q
    for a in range(n):
        for k in range(r):
            HZ[k * n + a] = 0
            for b in range(n):
                HZ[k * n + a] += matrix[a * N + b] * Q[(m + k) * n + b]
    for k in range(r):
        for l in range(r):
            reduced[k * r + l] = 0
            for a in range(n):
                reduced[k * r + l] += Q[(m + k) * n + a] * HZ[l * n + a]
    cython_lapack.dsyev(&jobz, &uplo, &r, reduced, &r, eigenvalues, work, &lwork, &info)
    # The eigenvalues are in ascending order. Eigenvector k is column k of `reduced`.
    k = 0
    while info == 0 and k < r and eigenvalues[k] < 0:
        slope = 0
        for a in range(n):
            z[a] = 0
            for l in range(r):
                z[a] += Q[(m + l) * n + a] * reduced[k * r + l]
            slope += z[a] * gradient[a]
        curvature = fmax(fabs(eigenvalues[0]), fabs(eigenvalues[r - 1]))
        if fabs(eigenvalues[k]) > r * DBL_EPSILON * curvature:
            curvature = fmax(fabs(eigenvalues[k]), fabs(slope) / MAX_STEP)
        for a in range(n):
            if k == 0:
                lowest_direction[a] = z[a]
            for b in range(n):
                matrix[a * N + b] += (curvature - eigenvalues[k]) * z[a] * z[b]
        k += 1
    free(Q)

