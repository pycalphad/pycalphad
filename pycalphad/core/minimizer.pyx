cimport cython
import numpy as np
cimport numpy as np
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.phase_rec cimport PhaseRecord
from pycalphad.core.constants import ABSENT_POTENTIAL, MIN_DRIVING_FORCE, MIN_SITE_FRACTION
cimport scipy.linalg.cython_lapack as cython_lapack
from libc.stdlib cimport malloc, free
from libc.math cimport isnan, sqrt, fabs, fmax, fmin, exp, log, frexp, ldexp, INFINITY
from libc.float cimport DBL_EPSILON

cdef double MIN_SITE_FRACTION_LIMIT = MIN_SITE_FRACTION
# A site fraction counts as at its lower limit while it has less left to give than the limit itself, which is the
# resolution of the constraints: the response of a held constituent to the chemical potentials moves it within that
cdef double AT_LOWER_LIMIT = 2 * MIN_SITE_FRACTION
cdef double ABSENT_POTENTIAL_VALUE = ABSENT_POTENTIAL
cdef double POTENTIAL_SCALE = 8192  # J/mol
# Site fractions have converged when no Newton step is larger than this, relative to the site fraction
cdef double SITE_FRACTION_RTOL = 1e-8
# A stable composition set is on the hyperplane of the chemical potentials within this, in J/mol-formula
cdef double ALLOWED_PHASE_RESIDUAL = 1e-6
# A free state variable is resolved within this, relative to its value (bracket_state_variables)
cdef double STATEVAR_RTOL = 1e-8
# A prescribed amount is met within this, of the terms of its condition, so that trace amounts are met as well. Half
# the digits of the arithmetic: a Newton step from there has them all (take_last_step).
cdef double MASS_RESIDUAL_RTOL = sqrt(DBL_EPSILON)

@cython.boundscheck(False)
cdef int lstsq(double *A, int M, int N, double* x, double rcond, bint equilibrate=True) noexcept nogil:
    "Least-squares solution of A x = b in place of b (x), with singular values below rcond dropped. Returns the rank."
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
        # Rows differ by orders of magnitude (the mass balance of a dilute component, the response of a nearly
        # stoichiometric phase to the potentials). Scaling each row by a power of two is exact and lets the rank
        # cutoff judge the rows by their directions.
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
    Solve A x = b in place of b (x) for a symmetric positive definite A, by its Cholesky factor (written to `factor`).
    Where a pivot is within rcond of zero it returns False and leaves A and b as they were, for a solve that drops
    such directions (lstsq).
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
cdef int num_negative_eigenvalues(double* factor, int* ipiv, int N) noexcept nogil:
    "Number of negative eigenvalues of a symmetric matrix, from the D of its Bunch-Kaufman factorization (dsytrf)."
    cdef int i = 0
    cdef int count = 0
    while i < N:
        if ipiv[i] > 0:
            count += factor[i * N + i] < 0
            i += 1
        else:
            # The pivoting makes every 2x2 block of D indefinite: one negative and one positive eigenvalue
            count += 1
            i += 2
    return count

@cython.boundscheck(False)
cdef void reflect_negative_curvature(double* matrix, int n, int m, double* lowest_direction, double* gradient) noexcept nogil:
    """
    In the phase matrix [[H, J^T], [J, 0]] (n + m square, C order), replace each negative eigenvalue lambda of the
    reduced Hessian Z^T H Z by |lambda|, so that Newton steps go down along its eigenvector as far as they would have
    gone up. Z is an orthonormal basis of the null space of J (from the QR factorization of J^T). Directions of
    positive curvature are unchanged. lowest_direction (n) is the eigenvector of the lowest eigenvalue.

    Where the curvature is nearly zero that would be far: the step along an eigenvector is at most MAX_STEP, for the
    `gradient` (n) at the chemical potentials of the matrix. Curvature and gradient have the scale of what a
    direction moves (the few defects of a nearly stoichiometric phase), so the limit is on the step, not on the
    curvature. A negative eigenvalue within rounding error of zero is no direction to follow and gets no step.
    """
    # In sqrt(y)-scaled site fractions: about a major constituent across its sublattice
    cdef double MAX_STEP = 1.0
    cdef double curvature, slope
    cdef int N = n + m
    cdef int r = n - m
    cdef int lwork = 64 * N
    cdef int info = 0
    cdef int a, b, k, l
    cdef char jobz = b'V'
    cdef char uplo = b'L'
    # Fortran (column-major) arrays: column k of Q is Q[k * n : (k + 1) * n]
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
    # Eigenvalues ascend; eigenvector k is column k of reduced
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

@cython.boundscheck(False)
cdef bint invert_phase_matrix(double[:, ::1] inverse, double[:, ::1] phase_matrix, double[::1] site_fractions,
                              int* ipiv, bint curvature_correction, double[::1] negative_curvature_step,
                              double[::1] gradient, bint fixed_configuration) noexcept nogil:
    """
    Inverse of the phase matrix K = [[H, J^T], [J, 0]] from its symmetric indefinite (Bunch-Kaufman) factorization,
    with K scaled by diag(sqrt(y), 1) so that every constituent has its O(RT) ideal-mixing curvature.

    With curvature_correction, Newton steps from the inverse descend at fixed chemical potentials: H must be positive
    definite on the null space of J, which holds iff K has as many negative eigenvalues as J has rows (Sylvester; J has
    full row rank). Where it has more, the negative curvature is reflected (reflect_negative_curvature, with the
    `gradient` of G - mu.N in the site fractions) before inverting. Returns whether it was, with the site fraction
    step of most negative curvature in negative_curvature_step.

    With fixed_configuration the constraints leave the constituents no freedom: the response to chemical potentials
    and state variables is exactly zero, where the solve leaves roundoff.
    """
    cdef int N = phase_matrix.shape[0]
    cdef int num_dof = site_fractions.shape[0]
    cdef int num_cons = N - num_dof
    cdef int lwork = 64 * N
    cdef int info = 0
    cdef int i, j
    cdef char uplo = b'L'
    cdef bint corrected = False
    cdef double* scale
    cdef double* factor
    cdef double* work
    for i in range(N):
        for j in range(N):
            if isnan(phase_matrix[i, j]):
                inverse[:, :] = 0
                return False
    scale = <double*>malloc((N + N * N + lwork) * sizeof(double))
    factor = scale + N
    work = factor + N * N
    for i in range(N):
        scale[i] = sqrt(site_fractions[i]) if i < num_dof else 1.0
    for i in range(N):
        for j in range(N):
            factor[i * N + j] = scale[i] * phase_matrix[i, j] * scale[j]
    cython_lapack.dsytrf(&uplo, &N, factor, &N, ipiv, work, &lwork, &info)
    # Constraints that fix the configuration (num_dof <= num_cons) leave no direction to correct
    if curvature_correction and num_dof > num_cons and info == 0 and \
            num_negative_eigenvalues(factor, ipiv, N) > num_cons:
        for i in range(N):
            for j in range(N):
                factor[i * N + j] = scale[i] * phase_matrix[i, j] * scale[j]
        for i in range(num_dof):
            work[i] = scale[i] * gradient[i]
        reflect_negative_curvature(factor, num_dof, num_cons, &negative_curvature_step[0], work)
        for i in range(num_dof):
            negative_curvature_step[i] *= scale[i]
        corrected = True
        cython_lapack.dsytrf(&uplo, &N, factor, &N, ipiv, work, &lwork, &info)
    # Solve with identity right-hand sides (dsytri is inaccurate for nearly singular K); the inverse is symmetric, so
    # Fortran and C order agree
    inverse[:, :] = 0
    for i in range(N):
        inverse[i, i] = 1
    if info == 0:
        cython_lapack.dsytrs(&uplo, &N, &N, factor, &N, ipiv, &inverse[0, 0], &N, &info)
    for i in range(N):
        for j in range(N):
            inverse[i, j] *= scale[i] * scale[j]
    if fixed_configuration:
        inverse[:num_dof, :num_dof] = 0
    if info != 0:
        inverse[:, :] = -1e19
    free(scale)
    return corrected

@cython.boundscheck(False)
cdef void compute_phase_matrix(double[:,::1] phase_matrix, double[:,::1] hess,
                               double[:, ::1] cons_jac_tmp, double[:, ::1] phase_local_jac_tmp,
                               double[:, :, ::1] mass_hess_tmp,
                               CompositionSet compset, int num_statevars, double[::1] chemical_potentials,
                               double[::1] phase_dof) noexcept nogil:
    "Compute the LHS of Eq. 41, Sundman 2015."
    cdef int comp_idx, i, j
    cdef int num_components = chemical_potentials.shape[0]
    compset.phase_record.internal_cons_jac(cons_jac_tmp, phase_dof)
    if compset.num_phase_local_conditions > 0:
        compset.phase_record.phase_local_cons_jac(phase_local_jac_tmp, phase_dof, compset.phase_local_cons_jac)

    for i in range(compset.phase_record.phase_dof):
        for j in range(compset.phase_record.phase_dof):
            phase_matrix[i, j] = hess[num_statevars+i, num_statevars+j]

    # Special case for ionic liquids where P/Q make the moles non-linear in the
    # site fractions. Eq. 37 of Sundman only does a Taylor expansion of G, but for this
    # model we should also linearize the $\partial M / \partial y$ term by an expansion.
    # This introduces chemical potentials into the phase matrix and we use the ones
    # from the previous iteration.
    if not compset.phase_record.linear_moles:
        compset.phase_record.formulamoles_hess(mass_hess_tmp, phase_dof)
        for comp_idx in range(num_components):
            for i in range(compset.phase_record.phase_dof):
                for j in range(compset.phase_record.phase_dof):
                    phase_matrix[i, j] -= chemical_potentials[comp_idx] * mass_hess_tmp[comp_idx, num_statevars+i, num_statevars+j]

    for i in range(compset.phase_record.num_internal_cons):
        for j in range(compset.phase_record.phase_dof):
            phase_matrix[compset.phase_record.phase_dof+i, j] = cons_jac_tmp[i, num_statevars+j]
            phase_matrix[j, compset.phase_record.phase_dof+i] = cons_jac_tmp[i, num_statevars+j]

    for i in range(compset.num_phase_local_conditions):
        for j in range(compset.phase_record.phase_dof):
            phase_matrix[compset.phase_record.phase_dof+compset.phase_record.num_internal_cons+i, j] = phase_local_jac_tmp[i, num_statevars+j]
            phase_matrix[j, compset.phase_record.phase_dof+compset.phase_record.num_internal_cons+i] = phase_local_jac_tmp[i, num_statevars+j]


cdef void write_row_stable_phase(double[:] out_row, double* out_rhs, int[::1] free_chemical_potential_indices,
                                 int[::1] free_stable_compset_indices, int[::1] free_statevar_indices,
                                 int[::1] fixed_chemical_potential_indices, double[::1] chemical_potentials,
                                 double[::1] masses, double[::1] grad, double energy):
    # 1a. This phase row: free chemical potentials
    cdef int free_variable_column_offset = 0
    cdef int chempot_idx, statevar_idx, i
    for i in range(free_chemical_potential_indices.shape[0]):
        chempot_idx = free_chemical_potential_indices[i]
        out_row[free_variable_column_offset + i] = masses[chempot_idx]
    free_variable_column_offset += free_chemical_potential_indices.shape[0]
    # 1a. This phase row: free stable composition sets = zero contribution
    free_variable_column_offset += free_stable_compset_indices.shape[0]
    # 1a. This phase row: free state variables
    for i in range(free_statevar_indices.shape[0]):
        statevar_idx = free_statevar_indices[i]
        out_row[free_variable_column_offset + i] = -grad[statevar_idx]
    out_rhs[0] = energy
    # 4. Subtract fixed chemical potentials from each phase RHS
    for i in range(fixed_chemical_potential_indices.shape[0]):
        chempot_idx = fixed_chemical_potential_indices[i]
        out_rhs[0] -= masses[chempot_idx] * chemical_potentials[chempot_idx]

cdef void write_row_fixed_mole_fraction(double[:] out_row, double* out_rhs, int component_idx,
                                        int[::1] free_chemical_potential_indices, int[::1] free_stable_compset_indices,
                                        int[::1] free_statevar_indices, int[::1] fixed_chemical_potential_indices,
                                        double[::1] chemical_potentials,
                                        double [::1] system_mole_fractions, double current_system_amount,
                                        double[:, ::1] mass_jac, double[:, ::1] c_component,
                                        double[:, ::1] c_statevars, double[::1] c_G, double[::1] masses,
                                        double moles_normalization, double[::1] moles_normalization_grad,
                                        double[::1] phase_amt, int idx, double prefactor):
    if prefactor == 0.0:
        return
    cdef int free_variable_column_offset = 0
    cdef int num_statevars = c_statevars.shape[1]
    cdef int chempot_idx, compset_idx, statevar_idx, i, j
    # Moles of the component that an amount of this composition set adds to the system beyond its mole fraction
    cdef double excess_moles = masses[component_idx] - system_mole_fractions[component_idx] * moles_normalization
    if fabs(excess_moles) < 8 * DBL_EPSILON * (masses[component_idx] + system_mole_fractions[component_idx] * moles_normalization):
        # Cancelled to rounding error (the composition of the system is that of the composition set). It would
        # stand as the largest entry of a row that says nothing.
        excess_moles = 0
    # 2a. This component row: free chemical potentials
    for i in range(free_chemical_potential_indices.shape[0]):
        chempot_idx = free_chemical_potential_indices[i]
        for j in range(c_component.shape[1]):
            out_row[free_variable_column_offset + i] += prefactor * \
                (phase_amt[idx]/current_system_amount) * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]
        for j in range(c_component.shape[1]):
            out_row[free_variable_column_offset + i] += prefactor * \
                (phase_amt[idx]/current_system_amount) * (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_component[chempot_idx, j]
    free_variable_column_offset += free_chemical_potential_indices.shape[0]
    # 2a. This component row: free stable composition sets
    for i in range(free_stable_compset_indices.shape[0]):
        compset_idx = free_stable_compset_indices[i]
        # Only fill this out if the current idx is equal to a free composition set
        if compset_idx == idx:
            out_row[free_variable_column_offset + i] += prefactor * (1./current_system_amount) * excess_moles
    free_variable_column_offset += free_stable_compset_indices.shape[0]
    # 2a. This component row: free state variables
    for i in range(free_statevar_indices.shape[0]):
        statevar_idx = free_statevar_indices[i]
        for j in range(c_statevars.shape[0]):
            out_row[free_variable_column_offset + i] += prefactor * \
                (phase_amt[idx]/current_system_amount) * mass_jac[component_idx, num_statevars+j] * c_statevars[j, statevar_idx]
        for j in range(c_statevars.shape[0]):
            out_row[free_variable_column_offset + i] += prefactor * \
                (phase_amt[idx]/current_system_amount) * (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_statevars[j, statevar_idx]
    # 3.
    for j in range(c_G.shape[0]):
        out_rhs[0] += -prefactor * (phase_amt[idx]/current_system_amount) * \
            mass_jac[component_idx, num_statevars+j] * c_G[j]
    for j in range(c_G.shape[0]):
        out_rhs[0] += -prefactor * (phase_amt[idx]/current_system_amount) * \
            (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_G[j]
    # 4. Subtract fixed chemical potentials from phase RHS
    for i in range(fixed_chemical_potential_indices.shape[0]):
        chempot_idx = fixed_chemical_potential_indices[i]
        # 5. Subtract fixed chemical potentials from fixed component RHS
        for j in range(c_component.shape[1]):
            out_rhs[0] -= prefactor * (phase_amt[idx]/current_system_amount) * chemical_potentials[
                chempot_idx] * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]
        for j in range(c_component.shape[1]):
            out_rhs[0] -= prefactor * (phase_amt[idx]/current_system_amount) * chemical_potentials[
                chempot_idx] * (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_component[chempot_idx, j]

cdef void write_row_fixed_mole_amount(double[:] out_row, double* out_rhs, int component_idx,
                                      int[::1] free_chemical_potential_indices, int[::1] free_stable_compset_indices,
                                      int[::1] free_statevar_indices, int[::1] fixed_chemical_potential_indices,
                                      double[::1] chemical_potentials,
                                      double[:, ::1] mass_jac, double[:, ::1] c_component,
                                      double[:, ::1] c_statevars, double[::1] c_G, double[::1] masses,
                                      double[::1] phase_amt, int idx, double prefactor):
    # prefactor: the coefficient of this component in the prescribed amount (1 in the moles of the system)
    if prefactor == 0.0:
        return
    cdef int free_variable_column_offset = 0
    cdef int num_statevars = c_statevars.shape[1]
    cdef int i, j, chempot_idx, compset_idx, statevar_idx
    # 2a. This component row: free chemical potentials
    for i in range(free_chemical_potential_indices.shape[0]):
        chempot_idx = free_chemical_potential_indices[i]
        for j in range(c_component.shape[1]):
            out_row[free_variable_column_offset + i] += prefactor * \
                phase_amt[idx] * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]
    free_variable_column_offset += free_chemical_potential_indices.shape[0]
    # 2a. This component row: free stable composition sets
    for i in range(free_stable_compset_indices.shape[0]):
        compset_idx = free_stable_compset_indices[i]
        # Only fill this out if the current idx is equal to a free composition set
        if compset_idx == idx:
            out_row[free_variable_column_offset + i] += prefactor * masses[component_idx]
    free_variable_column_offset += free_stable_compset_indices.shape[0]
    # 2a. This component row: free state variables
    for i in range(free_statevar_indices.shape[0]):
        statevar_idx = free_statevar_indices[i]
        for j in range(c_statevars.shape[0]):
            out_row[free_variable_column_offset + i] += prefactor * \
                phase_amt[idx] * mass_jac[component_idx, num_statevars+j] * c_statevars[j, statevar_idx]
    # 3.
    for j in range(c_G.shape[0]):
        out_rhs[0] += -prefactor * phase_amt[idx] * mass_jac[component_idx, num_statevars+j] * c_G[j]
    # 4. Subtract fixed chemical potentials from each phase RHS
    for i in range(fixed_chemical_potential_indices.shape[0]):
        chempot_idx = fixed_chemical_potential_indices[i]
        # 6. Subtract fixed chemical potentials from the amount row
        for j in range(c_component.shape[1]):
            out_rhs[0] -= prefactor * phase_amt[idx] * chemical_potentials[
                chempot_idx] * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]


cdef void fill_equilibrium_system(double[::1,:] equilibrium_matrix, double[::1] equilibrium_rhs,
                                  SystemSpecification spec, SystemState state,
                                  double[:, ::1] mole_fraction_coefficients, double[::1] mole_fraction_rhs):
    cdef int stable_idx, idx, component_row_offset, component_idx, fixed_idx, free_idx
    cdef int fixed_component_idx, comp_idx, system_amount_index, fixed_molefrac_cond_idx, amount_idx, row
    cdef CompositionSet compset
    cdef CompsetState csst
    cdef int num_components = state.chemical_potentials.shape[0]
    cdef int num_stable_phases = state.free_stable_compset_indices.shape[0]
    cdef int num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    cdef int num_fixed_mole_fraction_conditions = mole_fraction_rhs.shape[0]
    cdef double prefactor, component_residual, system_residual

    for stable_idx in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[stable_idx]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]

        write_row_stable_phase(equilibrium_matrix[stable_idx, :], &equilibrium_rhs[stable_idx], spec.free_chemical_potential_indices,
                               state.free_stable_compset_indices, spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                               state.chemical_potentials, csst.masses, csst.grad, csst.energy)

    # Handle phases which are fixed to be stable at some amount
    # Example shown in Eq. 60, Sundman et al 2015
    for fixed_idx in range(spec.fixed_stable_compset_indices.shape[0]):
        idx = spec.fixed_stable_compset_indices[fixed_idx]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        write_row_stable_phase(equilibrium_matrix[num_stable_phases + fixed_idx, :],
                               &equilibrium_rhs[num_stable_phases + fixed_idx], spec.free_chemical_potential_indices,
                               state.free_stable_compset_indices, spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                               state.chemical_potentials, csst.masses, csst.grad, csst.energy)

    for stable_idx in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[stable_idx]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        # 2. Contribute to the row of all fixed mole fraction conditions
        component_row_offset = num_stable_phases + num_fixed_phases
        for fixed_molefrac_cond_idx in range(num_fixed_mole_fraction_conditions):
            for component_idx in range(mole_fraction_coefficients.shape[1]):
                prefactor = mole_fraction_coefficients[fixed_molefrac_cond_idx, component_idx]
                write_row_fixed_mole_fraction(equilibrium_matrix[component_row_offset + fixed_molefrac_cond_idx, :],
                                            &equilibrium_rhs[component_row_offset + fixed_molefrac_cond_idx],
                                            component_idx, spec.free_chemical_potential_indices,
                                            state.free_stable_compset_indices,
                                            spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                                            state.chemical_potentials,
                                            state.mole_fractions, state.system_amount, csst.mass_jac,
                                            csst.c_component, csst.c_statevars,
                                            csst.c_G, csst.masses, csst.moles_normalization,
                                            csst.moles_normalization_grad, state.phase_amt, idx, prefactor)

        system_amount_index = component_row_offset + num_fixed_mole_fraction_conditions
        # 2X. The rows of the prescribed amounts
        for amount_idx in range(spec.prescribed_mole_amount_rhs.shape[0]):
            for component_idx in range(num_components):
                write_row_fixed_mole_amount(equilibrium_matrix[system_amount_index + amount_idx, :],
                                            &equilibrium_rhs[system_amount_index + amount_idx], component_idx,
                                            spec.free_chemical_potential_indices, state.free_stable_compset_indices,
                                            spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                                            state.chemical_potentials, csst.mass_jac, csst.c_component,
                                            csst.c_statevars, csst.c_G, csst.masses,
                                            state.phase_amt, idx, spec.prescribed_mole_amount_coefficients[amount_idx, component_idx])

    for fixed_idx in range(spec.fixed_stable_compset_indices.shape[0]):
        idx = spec.fixed_stable_compset_indices[fixed_idx]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        # 2. Contribute to the row of all fixed mole fraction conditions
        component_row_offset = num_stable_phases + num_fixed_phases
        for fixed_molefrac_cond_idx in range(num_fixed_mole_fraction_conditions):
            for component_idx in range(mole_fraction_coefficients.shape[1]):
                prefactor = mole_fraction_coefficients[fixed_molefrac_cond_idx, component_idx]
                write_row_fixed_mole_fraction(equilibrium_matrix[component_row_offset + fixed_molefrac_cond_idx, :],
                                            &equilibrium_rhs[component_row_offset + fixed_molefrac_cond_idx],
                                            component_idx, spec.free_chemical_potential_indices,
                                            state.free_stable_compset_indices,
                                            spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                                            state.chemical_potentials,
                                            state.mole_fractions, state.system_amount, csst.mass_jac,
                                            csst.c_component, csst.c_statevars,
                                            csst.c_G, csst.masses, csst.moles_normalization,
                                            csst.moles_normalization_grad, state.phase_amt, idx, prefactor)

        system_amount_index = component_row_offset + num_fixed_mole_fraction_conditions
        # 2X. The rows of the prescribed amounts
        for amount_idx in range(spec.prescribed_mole_amount_rhs.shape[0]):
            for component_idx in range(num_components):
                write_row_fixed_mole_amount(equilibrium_matrix[system_amount_index + amount_idx, :],
                                            &equilibrium_rhs[system_amount_index + amount_idx], component_idx,
                                            spec.free_chemical_potential_indices, state.free_stable_compset_indices,
                                            spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                                            state.chemical_potentials, csst.mass_jac, csst.c_component,
                                            csst.c_statevars, csst.c_G, csst.masses,
                                            state.phase_amt, idx, spec.prescribed_mole_amount_coefficients[amount_idx, component_idx])


    # Add mass residual to fixed component row RHS, plus N=1 row
    component_row_offset = num_stable_phases + num_fixed_phases
    system_amount_index = component_row_offset + num_fixed_mole_fraction_conditions
    for fixed_molefrac_cond_idx in range(num_fixed_mole_fraction_conditions):
        component_residual = 0.0
        for comp_idx in range(mole_fraction_coefficients.shape[1]):
            component_residual += mole_fraction_coefficients[fixed_molefrac_cond_idx, comp_idx] * state.mole_fractions[comp_idx]
        component_residual -= mole_fraction_rhs[fixed_molefrac_cond_idx]
        equilibrium_rhs[component_row_offset + fixed_molefrac_cond_idx] -= component_residual
    for amount_idx in range(spec.prescribed_mole_amount_rhs.shape[0]):
        system_residual = -spec.prescribed_mole_amount_rhs[amount_idx]
        for comp_idx in range(num_components):
            system_residual += spec.prescribed_mole_amount_coefficients[amount_idx, comp_idx] * state.mole_fractions[comp_idx] * state.system_amount
        equilibrium_rhs[system_amount_index + amount_idx] -= system_residual
    # A prescribed combination of chemical potentials (of a component of several elements): its row is about them
    row = system_amount_index + spec.prescribed_mole_amount_rhs.shape[0]
    for amount_idx in range(spec.fixed_chempot_rhs.shape[0]):
        equilibrium_rhs[row + amount_idx] = spec.fixed_chempot_rhs[amount_idx]
        for free_idx in range(spec.free_chemical_potential_indices.shape[0]):
            equilibrium_matrix[row + amount_idx, free_idx] = spec.fixed_chempot_coefs[amount_idx, spec.free_chemical_potential_indices[free_idx]]
        for fixed_idx in range(spec.fixed_chemical_potential_indices.shape[0]):
            comp_idx = spec.fixed_chemical_potential_indices[fixed_idx]
            equilibrium_rhs[row + amount_idx] -= spec.fixed_chempot_coefs[amount_idx, comp_idx] * state.chemical_potentials[comp_idx]


cdef class SystemSpecification:
    def __init__(self, int num_statevars, int num_components,
                   double[:, ::1] prescribed_mole_amount_coefficients, double[::1] prescribed_mole_amount_rhs,
                   double[::1] initial_chemical_potentials, double[:, ::1] prescribed_mole_fraction_coefficients,
                   double[::1] prescribed_mole_fraction_rhs, int[::1] free_chemical_potential_indices,
                   int[::1] free_statevar_indices, int[::1] fixed_chemical_potential_indices,
                   int[::1] fixed_statevar_indices, int[::1] fixed_stable_compset_indices,
                   double[:, ::1] fixed_chempot_coefs=None, double[::1] fixed_chempot_rhs=None, bint debugging_output=False):
        cdef int num_rows = prescribed_mole_fraction_rhs.shape[0]
        cdef int i, row, comp_idx
        cdef int dependent = -1
        cdef int num_dependent = 0
        cdef int largest_row = 0
        cdef double total = 0
        cdef double largest, second_largest, coefficient
        cdef bint prescribed
        cdef bint mole_fractions = True
        self.num_statevars = num_statevars
        self.num_components = num_components
        # Prescribed linear combinations of the moles of the components (of all of them: the moles of the system),
        # and of their chemical potentials
        self.prescribed_mole_amount_coefficients = prescribed_mole_amount_coefficients
        self.prescribed_mole_amount_rhs = prescribed_mole_amount_rhs
        self.fixed_chempot_coefs = np.zeros((0, num_components)) if fixed_chempot_coefs is None else fixed_chempot_coefs
        self.fixed_chempot_rhs = np.zeros(0) if fixed_chempot_rhs is None else fixed_chempot_rhs
        self.initial_chemical_potentials = initial_chemical_potentials
        self.prescribed_mole_fraction_coefficients = prescribed_mole_fraction_coefficients
        self.prescribed_mole_fraction_rhs = prescribed_mole_fraction_rhs
        self.free_chemical_potential_indices = free_chemical_potential_indices
        self.free_statevar_indices = free_statevar_indices
        self.fixed_chemical_potential_indices = fixed_chemical_potential_indices
        self.fixed_statevar_indices = fixed_statevar_indices
        self.fixed_stable_compset_indices = fixed_stable_compset_indices
        # Gibbs phase rule: every stable composition set fixes one of the free potentials
        self.max_num_free_stable_phases = len(free_chemical_potential_indices) + len(free_statevar_indices) \
            - len(fixed_stable_compset_indices) - self.fixed_chempot_rhs.shape[0]
        self.debugging_output = debugging_output
        # Mole fractions prescribed for all components but one: the Newton steps balance that one in place of the
        # largest, which then follows from the rest to the same relative precision. Its own balance would be the
        # difference of theirs, and the largest is the one that can sit at a limit of what the phases hold.
        self.balance_coefficients = np.array(prescribed_mole_fraction_coefficients)
        self.balance_rhs = np.array(prescribed_mole_fraction_rhs)
        for i in range(free_chemical_potential_indices.shape[0]):
            comp_idx = free_chemical_potential_indices[i]
            prescribed = False
            for row in range(num_rows):
                prescribed = prescribed or prescribed_mole_fraction_coefficients[row, comp_idx] != 0
            if not prescribed:
                dependent = comp_idx
                num_dependent += 1
        for row in range(num_rows):
            largest = second_largest = -INFINITY
            for comp_idx in range(num_components):
                coefficient = prescribed_mole_fraction_coefficients[row, comp_idx]
                if coefficient > largest:
                    second_largest = largest
                    largest = coefficient
                elif coefficient > second_largest:
                    second_largest = coefficient
            mole_fractions = mole_fractions and largest == 1 and second_largest == 0
            total += prescribed_mole_fraction_rhs[row]
            if prescribed_mole_fraction_rhs[row] > prescribed_mole_fraction_rhs[largest_row]:
                largest_row = row
        if 0 < num_rows == free_chemical_potential_indices.shape[0] - 1 and num_dependent == 1 and mole_fractions \
                and 1 - total < prescribed_mole_fraction_rhs[largest_row]:
            self.balance_coefficients[largest_row, :] = 0
            self.balance_coefficients[largest_row, dependent] = 1
            self.balance_rhs[largest_row] = 1 - total

    def __getstate__(self):
        return (self.num_statevars, self.num_components,
                np.array(self.prescribed_mole_amount_coefficients), np.array(self.prescribed_mole_amount_rhs),
                np.array(self.initial_chemical_potentials), np.array(self.prescribed_mole_fraction_coefficients),
                np.array(self.prescribed_mole_fraction_rhs), np.array(self.free_chemical_potential_indices),
                np.array(self.free_statevar_indices), np.array(self.fixed_chemical_potential_indices),
                np.array(self.fixed_statevar_indices), np.array(self.fixed_stable_compset_indices),
                np.array(self.fixed_chempot_coefs), np.array(self.fixed_chempot_rhs))
    def __setstate__(self, state):
        self.__init__(*state)

    cpdef bint check_convergence(self, SystemState state):
        """
        Whether the state meets the equilibrium conditions within the tolerances: the prescribed amounts, the stable
        composition sets on the hyperplane of the chemical potentials, and each in internal equilibrium with them.

        These are residuals of the state (solve_state), not sizes of the next step: where the conditions hardly
        determine a potential or an amount, the step is the rounding error of the solve and never becomes small.
        """
        cdef bint mass_residuals_converged = amounts_met(self, state)
        cdef bint components_present = True
        cdef CompsetState csst
        cdef int idx, cs_idx, i, k
        cdef double potential
        # A site fraction at its lower limit stands for none of that constituent. What it adds to the energy of its
        # composition set against the hyperplane, the limit times the potential of the constituent, must be below
        # the phase residual: otherwise the set is on the hyperplane by what it does not have (held there by a
        # potential of -1e13 J/mol times 1e-14). The potentials of the components along a combination that no
        # constituent has (the charge of a salt) cancel in it.
        for idx in range(state.stable_compset_indices.shape[0]):
            cs_idx = state.stable_compset_indices[idx]
            csst = state.cs_states[cs_idx]
            for k in range(csst.mass_jac.shape[1] - self.num_statevars):
                if state.dof[cs_idx, self.num_statevars + k] <= AT_LOWER_LIMIT:
                    potential = 0
                    for i in range(self.free_chemical_potential_indices.shape[0]):
                        potential += state.chemical_potentials[self.free_chemical_potential_indices[i]] * \
                            csst.mass_jac[self.free_chemical_potential_indices[i], self.num_statevars + k]
                    components_present = components_present and \
                        state.dof[cs_idx, self.num_statevars + k] * fabs(potential) < ALLOWED_PHASE_RESIDUAL
        if self.debugging_output:
            print(
                f"largest internal site fraction step={state.largest_internal_step} (passing={state.largest_internal_step < SITE_FRACTION_RTOL})\n" \
                f"largest phase residual             ={state.largest_phase_residual} (passing={state.largest_phase_residual < ALLOWED_PHASE_RESIDUAL})\n" \
                f"mole fractions                     ={np.asarray(state.mole_fractions)} (passing={mass_residuals_converged})\n" \
                f"constituents at the lower limit add nothing: {components_present}"
                )
        return (
            (state.largest_internal_step < SITE_FRACTION_RTOL) and
            (state.largest_phase_residual < ALLOWED_PHASE_RESIDUAL) and
            mass_residuals_converged and components_present
        )

    cpdef bint pre_solve_hook(self, SystemState state):
        return True

    cpdef bint post_solve_hook(self, SystemState state):
        return True

    cpdef bint run_loop(self, SystemState state, int max_iterations):
        """
        Newton iterations on the stable composition sets until they meet the equilibrium conditions
        (check_convergence) and no metastable composition set has a driving force. Composition sets leave when their
        amount runs out (remove_depleted_phase) and enter at convergence (add_metastable_phase).
        """
        cdef double[::1] eq_soln
        cdef bint converged = False
        cdef size_t iteration
        cdef int idx
        while state.free_stable_compset_indices.shape[0] > self.max_num_free_stable_phases:
            # More than the Gibbs phase rule allows: the composition set with the least amount starts metastable
            idx = state.free_stable_compset_indices[np.argmin(np.asarray(state.phase_amt)[state.free_stable_compset_indices])]
            state.set_free_stable_compsets(self, [i for i in state.free_stable_compset_indices if i != idx])
        for iteration in range(max_iterations if state.stable_compset_indices.shape[0] > 0 else 0):
            if self.debugging_output:
                print(f"---------------")
                print(f"iteration {iteration+1}")
            state.iteration = iteration
            if not self.pre_solve_hook(state):
                break
            eq_soln = solve_state(self, state)
            if not self.post_solve_hook(state):
                break
            if self.check_convergence(state):
                if not add_metastable_phase(self, state, True):
                    converged = True
                    take_last_step(self, state, eq_soln)
                    release_unneeded_amounts(self, state)
                    scale_to_system_amount(self, state)
                    break
            elif not (replace_unreachable_phase(self, state) or remove_depleted_phase(self, state, eq_soln)):
                compute_step(self, state, eq_soln)
                advance_state(self, state, eq_soln)
                if np.sum(state.phase_amt) <= 0 or not merge_composition_sets(self, state):
                    # The composition sets cannot meet the conditions
                    break
                add_metastable_phase(self, state, False)
        if state.free_stable_compset_indices.shape[0] > self.max_num_free_stable_phases:
            # Gibbs phase rule violation in solution
            converged = False
        return converged

    cpdef SystemState get_new_state(self, list compsets):
        return SystemState(self, compsets)

cdef class CompsetState:
    "Energy, moles, their derivatives and the inverse phase matrix of a composition set, with work arrays for its steps."
    cdef double energy
    cdef double[::1] energy_view
    cdef double[::1] grad
    cdef double[:,::1] hess
    cdef double[::1] masses
    cdef double[:,::1] mass_jac
    cdef double[:,::1] phase_matrix
    cdef double[:,::1] full_e_matrix
    cdef double[::1] c_G
    cdef double[:, ::1] c_statevars
    cdef double[:, ::1] c_component
    cdef double[::1] delta_y
    cdef int[::1] held
    cdef double[::1] gradient
    cdef double[::1] gradient_scale
    cdef double[::1] limit_step
    cdef double[:, ::1] free_phase_matrix
    cdef double moles_normalization
    cdef double[::1] constraints
    cdef double[::1] moles_normalization_grad
    cdef int[::1] ipiv
    cdef double[:, ::1] cons_jac_tmp
    cdef double[:, ::1] phase_local_jac_tmp
    cdef double[:, :, ::1] mass_hess_tmp
    cdef double[::1] previous_y
    cdef double[::1] negative_curvature_step
    cdef bint has_negative_curvature
    cdef double[::1, :] restoring_matrix
    cdef double[::1, :] restoring_factor
    cdef double[:, ::1] constraint_basis
    cdef double[::1] restoring_multipliers

    def __cinit__(self, *args, **kwargs):
        self.energy_view = <double[:1]>&self.energy

    def __init__(self, CompositionSet compset):
        cdef int num_statevars = compset.phase_record.num_statevars
        cdef int num_components = len(compset.phase_record.nonvacant_elements)
        cdef int num_dof = compset.phase_record.phase_dof
        cdef int num_internal_cons = compset.phase_record.num_internal_cons
        cdef int num_cons = num_internal_cons + compset.num_phase_local_conditions
        self.energy = 0
        self.grad = np.zeros(num_statevars + num_dof)
        self.hess = np.zeros((num_statevars + num_dof, num_statevars + num_dof))
        self.masses = np.zeros(num_components)
        self.mass_jac = np.zeros((num_components, num_statevars + num_dof))
        self.phase_matrix = np.zeros((num_dof + num_cons, num_dof + num_cons))
        self.full_e_matrix = np.zeros((num_dof + num_cons, num_dof + num_cons))
        self.c_G = np.zeros(num_dof)
        self.c_statevars = np.zeros((num_dof, num_statevars))
        self.c_component = np.zeros((num_components, num_dof))
        self.moles_normalization = 0.0
        self.constraints = np.zeros(num_cons)
        self.moles_normalization_grad = np.zeros(num_statevars + num_dof)
        self.ipiv = np.empty(num_dof + num_cons, dtype=np.int32)
        self.delta_y = np.zeros(num_dof)
        self.held = np.zeros(num_dof, dtype=np.int32)
        self.gradient = np.zeros(num_dof)
        self.gradient_scale = np.zeros(num_dof)
        self.limit_step = np.zeros(num_dof + num_cons)
        self.free_phase_matrix = np.zeros((num_dof + num_cons, num_dof + num_cons))
        self.cons_jac_tmp = np.zeros((num_internal_cons, num_statevars + num_dof))
        self.phase_local_jac_tmp = np.zeros((compset.num_phase_local_conditions, num_statevars + num_dof))
        self.mass_hess_tmp = np.zeros((0 if compset.phase_record.linear_moles else num_components,
                                       num_statevars + num_dof, num_statevars + num_dof))
        self.previous_y = np.zeros(num_dof)
        self.negative_curvature_step = np.zeros(num_dof)
        self.has_negative_curvature = False
        self.restoring_matrix = np.zeros((num_cons, num_cons), order='F')
        self.restoring_factor = np.zeros((num_cons, num_cons), order='F')
        self.constraint_basis = np.zeros((num_cons, num_dof))
        self.restoring_multipliers = np.zeros(num_cons)

    def __getstate__(self):
        return (self.energy, np.array(self.grad), np.array(self.hess),
                np.array(self.phase_matrix), np.array(self.full_e_matrix),
                np.array(self.masses), np.array(self.mass_jac), np.array(self.c_G), np.array(self.c_statevars),
                np.array(self.c_component), self.moles_normalization, np.array(self.constraints), np.array(self.moles_normalization_grad),
                np.array(self.ipiv, dtype=np.int32))
    def __setstate__(self, state):
        (self.energy, self.grad, self.hess, self.phase_matrix, self.full_e_matrix,
         self.masses, self.mass_jac, self.c_G, self.c_statevars,
         self.c_component, self.moles_normalization, self.constraints, self.moles_normalization_grad,
         self.ipiv) = state

    @cython.boundscheck(False)
    cdef void evaluate_constraints(self, CompositionSet compset, double[::1] x):
        "Residuals of the internal constraints, then of the phase-local conditions."
        cdef int num_internal_cons = compset.phase_record.num_internal_cons
        self.constraints[:] = 0
        compset.phase_record.internal_cons_func(self.constraints, x)
        if compset.num_phase_local_conditions > 0:
            compset.phase_record.phase_local_cons_func(self.constraints[num_internal_cons:], x, compset.phase_local_cons_func)

    @cython.boundscheck(False)
    cdef int drop_dependent_constraints(self, int num_dof) noexcept nogil:
        """
        Take out of the phase matrix the constraints that the constituents left in it cannot answer on their own: a
        row of the constraint Jacobian that depends on the rows before it (Gram-Schmidt), like the charge balance of
        a sublattice model left with one constituent per sublattice. Returns how many constraints are left.
        """
        cdef int row, previous, k
        cdef int num_left = self.constraint_basis.shape[0]
        cdef double norm, initial_norm, projection
        for row in range(self.constraint_basis.shape[0]):
            initial_norm = 0
            for k in range(num_dof):
                self.constraint_basis[row, k] = self.phase_matrix[num_dof + row, k]
                initial_norm += self.constraint_basis[row, k] ** 2
            for previous in range(row):
                projection = 0
                for k in range(num_dof):
                    projection += self.constraint_basis[previous, k] * self.constraint_basis[row, k]
                for k in range(num_dof):
                    self.constraint_basis[row, k] -= projection * self.constraint_basis[previous, k]
            norm = 0
            for k in range(num_dof):
                norm += self.constraint_basis[row, k] ** 2
            if norm <= 1e-12 * initial_norm:
                self.constraint_basis[row, :] = 0
                self.phase_matrix[num_dof + row, :] = 0
                self.phase_matrix[:, num_dof + row] = 0
                self.phase_matrix[num_dof + row, num_dof + row] = -1
                num_left -= 1
            else:
                for k in range(num_dof):
                    self.constraint_basis[row, k] /= sqrt(norm)
        return num_left

    @cython.boundscheck(False)
    cdef void evaluate_energy(self, CompositionSet compset, double[::1] x):
        "Compute only the energy and moles at x (state variables, then site fractions)."
        cdef int comp_idx
        self.energy = 0
        compset.phase_record.formulaobj(self.energy_view, x)
        compset.phase_record.formulamoles(self.masses, x)

    @cython.boundscheck(False)
    cdef void evaluate(self, CompositionSet compset, double[::1] x, double[::1] chemical_potentials,
                       bint curvature_correction):
        """
        Compute the energy, moles, derivatives and inverse phase matrix at x (state variables, then site fractions).
        Newton steps need curvature_correction (steps descend, see invert_phase_matrix); derivatives at a solution
        need the exact inverse.
        """
        cdef int num_statevars = compset.phase_record.num_statevars
        cdef int num_components = chemical_potentials.shape[0]
        cdef int num_phase_dof = compset.phase_record.phase_dof
        cdef int comp_idx, i, j, statevar_idx
        cdef int num_constituents = num_phase_dof  # in the phase matrix
        cdef int num_constraints = self.phase_matrix.shape[0] - num_phase_dof
        cdef double step
        self.energy = 0
        self.mass_jac[:,:] = 0
        # Compute phase matrix (LHS of Eq. 41, Sundman 2015)
        self.phase_matrix[:,:] = 0
        self.hess[:,:] = 0
        self.grad[:] = 0

        compset.phase_record.formulaobj(self.energy_view, x)
        compset.phase_record.formulamoles(self.masses, x)
        compset.phase_record.formulamoles_jac(self.mass_jac, x)
        compset.phase_record.formulahess(self.hess, x)
        compset.phase_record.formulagrad(self.grad, x)
        self.evaluate_constraints(compset, x)

        compute_phase_matrix(self.phase_matrix, self.hess, self.cons_jac_tmp, self.phase_local_jac_tmp, self.mass_hess_tmp, compset, num_statevars, chemical_potentials, x)
        # The gradient of G - mu.N in the site fractions (in c_G, which is filled below), and the size of its terms
        for i in range(num_phase_dof):
            self.c_G[i] = self.grad[num_statevars + i]
            self.gradient_scale[i] = fabs(self.grad[num_statevars + i])
            for comp_idx in range(num_components):
                self.c_G[i] -= chemical_potentials[comp_idx] * self.mass_jac[comp_idx, num_statevars + i]
                self.gradient_scale[i] += fabs(chemical_potentials[comp_idx] * self.mass_jac[comp_idx, num_statevars + i])
        # The constituents of an absent component (Conditions.without_absent_components) are no part of the phase:
        # they have no say in the steps of the others
        for i in range(num_phase_dof):
            for comp_idx in range(num_components):
                if chemical_potentials[comp_idx] == ABSENT_POTENTIAL_VALUE and compset.phase_record.element_in_constituent[comp_idx, i]:
                    self.phase_matrix[i, :] = 0
                    self.phase_matrix[:, i] = 0
                    self.phase_matrix[i, i] = 1
                    self.c_G[i] = 0
                    num_constituents -= 1
                    break
        self.invert_with_lower_limits(x[num_statevars:], num_constituents, curvature_correction)

        self.c_G[:] = 0
        self.c_statevars[:,:] = 0
        self.c_component[:,:] = 0
        self.moles_normalization = 0
        self.moles_normalization_grad[:] = 0
        for i in range(num_phase_dof):
            for j in range(num_phase_dof):
                self.c_G[i] -= self.full_e_matrix[i, j] * self.grad[num_statevars+j]
        for i in range(num_phase_dof):
            for j in range(num_phase_dof):
                for statevar_idx in range(num_statevars):
                    self.c_statevars[i, statevar_idx] -= self.full_e_matrix[i, j] * self.hess[num_statevars + j, statevar_idx]
        for comp_idx in range(num_components):
            for i in range(num_phase_dof):
                for j in range(num_phase_dof):
                    self.c_component[comp_idx, i] += self.mass_jac[comp_idx, num_statevars + j] * self.full_e_matrix[i, j]
        for comp_idx in range(num_components):
            self.moles_normalization += self.masses[comp_idx]
            for i in range(num_phase_dof+num_statevars):
                self.moles_normalization_grad[i] += self.mass_jac[comp_idx, i]
        # The constituents of an absent component go to the lower limit
        for comp_idx in range(num_components):
            if chemical_potentials[comp_idx] == ABSENT_POTENTIAL_VALUE:
                for i in range(num_phase_dof):
                    if compset.phase_record.element_in_constituent[comp_idx, i]:
                        self.c_G[i] = x[num_statevars + i] * log(MIN_SITE_FRACTION_LIMIT / x[num_statevars + i])
                        self.c_statevars[i, :] = 0
                        self.c_component[:, i] = 0
        # A site fraction at its lower limit stays there if it is held (invert_with_lower_limits) or if its step with the
        # others would lower it: its step is only its response to a change of the chemical potentials.
        for i in range(num_phase_dof):
            if x[num_statevars + i] <= AT_LOWER_LIMIT:
                step = self.c_G[i]
                for comp_idx in range(num_components):
                    step += self.c_component[comp_idx, i] * chemical_potentials[comp_idx]
                for j in range(self.constraints.shape[0]):
                    step -= self.full_e_matrix[num_phase_dof + j, i] * self.constraints[j]
                if self.held[i] or step < 0:
                    self.c_G[i] -= step

    @cython.boundscheck(False)
    cdef void invert_with_lower_limits(self, double[::1] y, int num_constituents, bint curvature_correction) noexcept nogil:
        """
        Invert the phase matrix (invert_phase_matrix) with the constituents taken out of it that are held at their
        lower limit (`held`). c_G has the gradient of G - mu.N in the site fractions.

        A constituent at the limit is held where the step of the others with it (at these chemical potentials) would
        take it below: the others must not count on a decrease that cannot happen, like the charge that it would
        give up. It keeps its own curvature, by which a change of the chemical potentials still moves it. A held
        constituent comes back where its gradient, with the curvature and the multipliers of the step of the others,
        is negative: next to constituents that would go far below the limit, one that should rise can have a step
        that lowers it. Both are judged again after every change, up to once for every constituent at the limit.
        """
        cdef int num_dof = self.delta_y.shape[0]
        cdef int size = self.phase_matrix.shape[0]
        cdef int num_constraints = size - num_dof
        cdef int i, j, k, attempt
        cdef int num_held = 0
        cdef int num_at_limit = 0
        cdef double step, own_gradient
        cdef bint changed
        for k in range(num_dof):
            self.held[k] = False
            self.gradient[k] = self.c_G[k]
            num_at_limit += y[k] <= AT_LOWER_LIMIT
        if num_at_limit > 0:
            self.free_phase_matrix[:, :] = self.phase_matrix
        for attempt in range(2 * num_at_limit + 1):
            if num_constituents < num_dof or num_held > 0:
                num_constraints = self.drop_dependent_constraints(num_dof)
            self.has_negative_curvature = invert_phase_matrix(
                self.full_e_matrix, self.phase_matrix, y, &self.ipiv[0], curvature_correction, self.negative_curvature_step,
                self.c_G, num_constituents - num_held <= num_constraints)
            if num_at_limit == 0:
                break
            # The step at these chemical potentials, and the multipliers of the constraints with it
            for i in range(size):
                self.limit_step[i] = 0
                for j in range(num_dof):
                    self.limit_step[i] -= self.full_e_matrix[i, j] * self.c_G[j]
                for j in range(size - num_dof):
                    self.limit_step[i] -= self.full_e_matrix[i, num_dof + j] * self.constraints[j]
            changed = False
            for k in range(num_dof):
                if y[k] <= AT_LOWER_LIMIT and not self.held[k] and self.free_phase_matrix[k, k] > 0 and self.limit_step[k] < 0:
                    self.held[k] = 1
                    changed = True
            if not changed:
                for k in range(num_dof):
                    if self.held[k] == 1:
                        own_gradient = self.gradient[k]
                        for j in range(num_dof):
                            if not self.held[j]:
                                own_gradient += self.free_phase_matrix[k, j] * self.limit_step[j]
                        for j in range(size - num_dof):
                            own_gradient += self.free_phase_matrix[num_dof + j, k] * self.limit_step[num_dof + j]
                        if own_gradient < 0:
                            # Back in, and not held again in this evaluation
                            self.held[k] = 2
                            changed = True
            if not changed:
                break
            self.phase_matrix[:, :] = self.free_phase_matrix
            num_held = 0
            for k in range(num_dof):
                self.c_G[k] = self.gradient[k]
                if self.held[k] == 1:
                    self.phase_matrix[k, :] = 0
                    self.phase_matrix[:, k] = 0
                    self.phase_matrix[k, k] = self.free_phase_matrix[k, k]
                    self.c_G[k] = 0
                    num_held += 1
        for k in range(num_dof):
            if self.held[k] == 1:
                self.full_e_matrix[k, k] = 1 / self.phase_matrix[k, k]
            else:
                self.held[k] = False

    @cython.boundscheck(False)
    cdef void newton_step(self, double[::1] chemical_potentials, double[::1] delta_statevars):
        "Site fraction step of Eq. 43, Sundman 2015, into delta_y, with the correction of the constraint residuals."
        cdef int i, idx
        cdef int num_dof = self.delta_y.shape[0]
        for i in range(num_dof):
            self.delta_y[i] = self.c_G[i]
            for idx in range(delta_statevars.shape[0]):
                self.delta_y[i] += self.c_statevars[i, idx] * delta_statevars[idx]
            for idx in range(chemical_potentials.shape[0]):
                self.delta_y[i] += self.c_component[idx, i] * chemical_potentials[idx]
            for idx in range(self.constraints.shape[0]):
                self.delta_y[i] -= self.full_e_matrix[num_dof + idx, i] * self.constraints[idx]


cdef class SystemState:
    def __init__(self, SystemSpecification spec, list compsets):
        cdef CompositionSet compset
        cdef CompsetState csst
        cdef int idx, comp_idx, i
        cdef int max_num_dof = 0
        cdef int num_free = spec.free_chemical_potential_indices.shape[0]
        cdef int num_rows = max(len(compsets), num_free)
        cdef double[::1, :] compositions = np.zeros((num_rows, num_free), order='F')
        cdef double[::1] energies = np.zeros(num_rows)
        cdef bint finite = True
        self.compsets = compsets
        for compset in compsets:
            compset.fixed = False
        for idx in spec.fixed_stable_compset_indices:
            compset = compsets[idx]
            compset.fixed = True
        self.cs_states = [CompsetState(compset) for compset in compsets]
        for compset in compsets:
            max_num_dof = max(max_num_dof, compset.dof.shape[0])
        self.dof = np.zeros((len(compsets), max_num_dof))
        for idx in range(len(compsets)):
            compset = compsets[idx]
            self.dof[idx, :compset.dof.shape[0]] = compset.dof
        self.iteration = 0
        self.times_compset_added = np.zeros(len(compsets), dtype=np.int32)
        # Phase fractions need to be converted to moles of formula
        self.phase_amt = np.array([compset.NP for compset in compsets])
        self.chemical_potentials = np.array(spec.initial_chemical_potentials)
        self.delta_statevars = np.zeros(spec.num_statevars)
        self.last_statevar_step = np.zeros(spec.num_statevars)
        self.statevar_below = np.zeros(spec.num_statevars)
        self.statevar_above = np.zeros(spec.num_statevars)
        self.phase_compositions = np.zeros((len(compsets), spec.num_components))
        self.set_free_stable_compsets(spec, np.nonzero([((compset.fixed==False) and (compset.NP>0)) for compset in compsets])[0])
        self.step_size = 1
        self.largest_internal_step = 0
        self.largest_phase_residual = 0
        self.system_amount = 0
        self.mole_fractions = np.zeros(spec.num_components)

        for idx in range(self.phase_amt.shape[0]):
            compset = self.compsets[idx]
            csst = self.cs_states[idx]
            # The energy tells where a composition set outside the equilibrium is against the hyperplane
            csst.evaluate_energy(compset, self.dof[idx, :compset.dof.shape[0]])
            for comp_idx in range(spec.num_components):
                self.phase_compositions[idx, comp_idx] = csst.masses[comp_idx]
                csst.moles_normalization += csst.masses[comp_idx]
            # Convert phase fractions to formula units
            self.phase_amt[idx] /= csst.moles_normalization
            for i in range(num_free):
                compositions[idx, i] = csst.masses[spec.free_chemical_potential_indices[i]] / csst.moles_normalization
            energies[idx] = csst.energy
            for i in range(spec.fixed_chemical_potential_indices.shape[0]):
                comp_idx = spec.fixed_chemical_potential_indices[i]
                energies[idx] -= self.chemical_potentials[comp_idx] * csst.masses[comp_idx]
            energies[idx] /= csst.moles_normalization
            finite = finite and fabs(energies[idx]) < INFINITY
        # Start from the hyperplane through the composition sets. The solver changes the chemical potentials as little
        # as the equilibrium needs, so where it leaves them undetermined they stay near this starting point. A
        # component that is dilute in every composition set does not tilt it.
        if finite and num_free > 0:
            lstsq(&compositions[0, 0], num_rows, num_free, &energies[0], sqrt(DBL_EPSILON), False)
            for i in range(num_free):
                self.chemical_potentials[spec.free_chemical_potential_indices[i]] = energies[i]

    def __getstate__(self):
        return (self.compsets, self.cs_states, np.asarray(self.dof), self.iteration, np.array(self.times_compset_added),
                np.array(self.phase_amt), np.array(self.chemical_potentials), np.array(self.phase_compositions),
                self.step_size, self.largest_internal_step,
                self.largest_phase_residual, np.array(self.free_stable_compset_indices),
                np.array(self.stable_compset_indices), self.system_amount, np.array(self.mole_fractions))
    def __setstate__(self, state):
        (self.compsets, self.cs_states, self.dof, self.iteration, self.times_compset_added,
         self.phase_amt, self.chemical_potentials, self.phase_compositions,
         self.step_size, self.largest_internal_step,
         self.largest_phase_residual, self.free_stable_compset_indices,
         self.stable_compset_indices, self.system_amount, self.mole_fractions) = state
        self.delta_statevars = np.zeros(self.compsets[0].phase_record.num_statevars)
        self.last_statevar_step = np.zeros_like(self.delta_statevars)
        self.statevar_below = np.full_like(self.delta_statevars, -np.inf)
        self.statevar_above = np.full_like(self.delta_statevars, np.inf)

    cdef void set_free_stable_compsets(self, SystemSpecification spec, object indices):
        "Set the composition sets in the equilibrium whose amounts are free. The others, unless fixed, have no amount."
        cdef CompositionSet compset
        cdef int idx
        self.free_stable_compset_indices = np.array(sorted(indices), dtype=np.int32)
        self.stable_compset_indices = np.union1d(self.free_stable_compset_indices, spec.fixed_stable_compset_indices).astype(np.int32)
        # Where the state variables would go was told by other composition sets (bracket_state_variables)
        self.statevar_below[:] = -INFINITY
        self.statevar_above[:] = INFINITY
        self.statevars_resolved = False
        for idx in range(len(self.compsets)):
            if idx not in self.stable_compset_indices:
                compset = self.compsets[idx]
                compset.NP = 0
                self.phase_amt[idx] = 0

    @cython.boundscheck(False)
    cpdef void recompute(self, SystemSpecification spec, bint curvature_correction=False):
        """
        Evaluate the composition sets in the equilibrium (CompsetState.evaluate) and the system's amount and mole
        fractions. Metastable composition sets are not part of the equilibrium system.
        """
        cdef CompositionSet compset
        cdef CompsetState csst
        cdef double[::1] x
        cdef int i, idx, comp_idx
        for i in range(self.stable_compset_indices.shape[0]):
            idx = self.stable_compset_indices[i]
            compset = self.compsets[idx]
            csst = self.cs_states[idx]
            x = self.dof[idx, :compset.dof.shape[0]]
            csst.evaluate(compset, x, self.chemical_potentials, curvature_correction)
            for comp_idx in range(spec.num_components):
                self.phase_compositions[idx, comp_idx] = csst.masses[comp_idx]
            compset.update(x[spec.num_statevars:], self.phase_amt[idx] * csst.moles_normalization, x[:spec.num_statevars])
        self.sum_amounts()

    @cython.boundscheck(False)
    cdef void sum_amounts(self):
        "The system's amount and mole fractions, from the amounts of the composition sets in the equilibrium."
        cdef CompsetState csst
        cdef int i, idx, comp_idx
        self.mole_fractions[:] = 0
        self.system_amount = 0
        for i in range(self.stable_compset_indices.shape[0]):
            idx = self.stable_compset_indices[i]
            csst = self.cs_states[idx]
            for comp_idx in range(self.mole_fractions.shape[0]):
                self.mole_fractions[comp_idx] += self.phase_amt[idx] * csst.masses[comp_idx]
                self.system_amount += self.phase_amt[idx] * csst.masses[comp_idx]
        for comp_idx in range(self.mole_fractions.shape[0]):
            self.mole_fractions[comp_idx] /= self.system_amount

cdef int equilibrium_system_size(SystemSpecification spec, SystemState state, int num_reserved_rows) except -1:
    cdef int num_stable_phases, num_fixed_phases, num_fixed_mole_fraction_conditions, num_free_variables

    num_stable_phases = state.free_stable_compset_indices.shape[0]
    num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    num_fixed_mole_fraction_conditions = spec.prescribed_mole_fraction_rhs.shape[0]
    num_free_variables = spec.free_chemical_potential_indices.shape[0] + num_stable_phases + \
                         spec.free_statevar_indices.shape[0]
    if num_stable_phases + num_fixed_phases + num_fixed_mole_fraction_conditions + num_reserved_rows \
            + spec.prescribed_mole_amount_rhs.shape[0] + spec.fixed_chempot_rhs.shape[0] != num_free_variables:
        raise ValueError('Conditions do not obey Gibbs Phase Rule')
    return num_free_variables

cpdef construct_equilibrium_system(SystemSpecification spec, SystemState state, int num_reserved_rows) except *:
    cdef int size = equilibrium_system_size(spec, state, num_reserved_rows)
    equilibrium_matrix = np.zeros((size, size), order='F')  # Fortran ordering required by call into lapack
    equilibrium_rhs = np.zeros(size)
    fill_equilibrium_system(equilibrium_matrix, equilibrium_rhs, spec, state,
                            spec.prescribed_mole_fraction_coefficients, spec.prescribed_mole_fraction_rhs)
    return equilibrium_matrix, equilibrium_rhs

cdef void phase_amount_differentials_to_atoms(SystemSpecification spec, SystemState state,
                                               double[::1] delta_chemical_potentials,
                                               double[::1] delta_statevars, double[::1] delta_phase_amounts):
    # The equilibrium system is solved for changes in SystemState.phase_amt (moles of formula units);
    # convert them to changes in CompositionSet.NP (moles of atoms). With M the moles of atoms per
    # formula unit, NP = phase_amt * M, so dNP = d(phase_amt) * M + phase_amt * dM.
    cdef CompsetState csst
    cdef double[::1] delta_y
    cdef double delta_moles
    cdef int idx, i
    for idx in range(len(state.compsets)):
        csst = state.cs_states[idx]
        delta_y = site_fraction_differential(csst, delta_chemical_potentials, delta_statevars)
        delta_moles = 0
        for i in range(delta_y.shape[0]):
            delta_moles += csst.moles_normalization_grad[spec.num_statevars + i] * delta_y[i]
        delta_phase_amounts[idx] = delta_phase_amounts[idx] * csst.moles_normalization + state.phase_amt[idx] * delta_moles

cpdef state_variable_differential(SystemSpecification spec, SystemState state, int target_statevar_index):
    # Sundman et al 2015, Eq. 74
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln, delta_chemical_potentials, delta_statevars, delta_phase_amounts
    cdef int[::1] orig_fixed_statevar_indices, orig_free_statevar_indices
    cdef int chempot_idx, statevar_idx, cs_idx, i

    orig_fixed_statevar_indices = np.array(spec.fixed_statevar_indices)
    orig_free_statevar_indices = np.array(spec.free_statevar_indices)
    delta_chemical_potentials = np.zeros(spec.num_components)
    delta_statevars = np.zeros(spec.num_statevars)
    delta_phase_amounts = np.zeros(len(state.compsets))
    spec.fixed_statevar_indices = np.setdiff1d(spec.fixed_statevar_indices, np.array(target_statevar_index))
    spec.free_statevar_indices = np.append(spec.free_statevar_indices, target_statevar_index).astype(np.int32)

    try:
        equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 1)
        equilibrium_soln[:] = 0
        # target_statevar_index is the last column of the matrix, by construction
        equilibrium_matrix[-1, -1] = 1
        equilibrium_soln[-1] = 1
        lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)
        for i in range(spec.free_chemical_potential_indices.shape[0]):
            chempot_idx = spec.free_chemical_potential_indices[i]
            delta_chemical_potentials[chempot_idx] = equilibrium_soln[i]
        for i in range(state.free_stable_compset_indices.shape[0]):
            cs_idx = state.free_stable_compset_indices[i]
            delta_phase_amounts[cs_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] + i]
        for i in range(spec.free_statevar_indices.shape[0]):
            statevar_idx = spec.free_statevar_indices[i]
            delta_statevars[statevar_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] +
                                                             state.free_stable_compset_indices.shape[0] + i]
        phase_amount_differentials_to_atoms(spec, state, delta_chemical_potentials, delta_statevars, delta_phase_amounts)
        return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)
    finally:
        spec.fixed_statevar_indices = orig_fixed_statevar_indices
        spec.free_statevar_indices = orig_free_statevar_indices

cpdef fixed_component_differential(SystemSpecification spec, SystemState state, int target_component_index):
    # Based on Sundman et al 2015, Eq. 74, with some modifications
    cdef np.ndarray comparison_array = np.zeros(spec.prescribed_mole_fraction_coefficients.shape[1])
    comparison_array[target_component_index] = 1
    cdef int i
    for i in range(spec.prescribed_mole_fraction_coefficients.shape[0]):
        if np.all(np.asarray(spec.prescribed_mole_fraction_coefficients[i]) == comparison_array):
            return fixed_condition_row_differential(spec, state, i)
    if ABSENT_POTENTIAL in np.asarray(spec.initial_chemical_potentials)[spec.fixed_chemical_potential_indices]:
        # A component is absent (Conditions.without_absent_components): on the edge of the composition space
        # there is no derivative along a composition
        return np.full(spec.num_components, np.nan), np.full(spec.num_statevars, np.nan), np.full(len(state.compsets), np.nan)
    raise ValueError('Target component was not fixed in the present calculation')

cpdef fixed_condition_row_differential(SystemSpecification spec, SystemState state, int target_row_index):
    "Differentials for a unit change of the right-hand side of a prescribed combination of mole fractions."
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln, delta_chemical_potentials, delta_statevars, delta_phase_amounts
    cdef int num_stable_phases = state.free_stable_compset_indices.shape[0]
    cdef int num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    cdef int chempot_idx, statevar_idx, cs_idx, i
    if target_row_index < 0 or target_row_index >= spec.prescribed_mole_fraction_rhs.shape[0]:
        raise ValueError('Target condition is not part of the present calculation')

    delta_chemical_potentials = np.zeros(spec.num_components)
    delta_statevars = np.zeros(spec.num_statevars)
    delta_phase_amounts = np.zeros(len(state.compsets))

    equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 0)
    equilibrium_soln[:] = 0
    # delta mole fractions must sum to zero; we have degrees of freedom to decide how to distribute
    # for now, specify one dependent component
    equilibrium_soln[num_stable_phases + num_fixed_phases + target_row_index] = 1
    lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)
    for i in range(spec.free_chemical_potential_indices.shape[0]):
        chempot_idx = spec.free_chemical_potential_indices[i]
        delta_chemical_potentials[chempot_idx] = equilibrium_soln[i]
    for i in range(state.free_stable_compset_indices.shape[0]):
        cs_idx = state.free_stable_compset_indices[i]
        delta_phase_amounts[cs_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] + i]
    for i in range(spec.free_statevar_indices.shape[0]):
        statevar_idx = spec.free_statevar_indices[i]
        delta_statevars[statevar_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] +
                                                            state.free_stable_compset_indices.shape[0] + i]
    phase_amount_differentials_to_atoms(spec, state, delta_chemical_potentials, delta_statevars, delta_phase_amounts)
    return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)

cpdef system_mole_fractions(SystemState state):
    "Mole fractions of the elements in the system."
    return np.array(state.mole_fractions)

cpdef prescribed_mole_fraction_condition_rows(SystemSpecification spec):
    "Coefficients and right-hand sides of the prescribed combinations of mole fractions."
    return np.array(spec.prescribed_mole_fraction_coefficients), np.array(spec.prescribed_mole_fraction_rhs)

cpdef chemical_potential_differential(SystemSpecification spec, SystemState state, int target_component_index):
    # Sundman et al 2015, Eq. 74
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln, delta_chemical_potentials, delta_statevars, delta_phase_amounts
    cdef int[::1] orig_fixed_statevar_indices, orig_free_statevar_indices
    cdef int chempot_idx, statevar_idx, cs_idx, i
    cdef bint component_was_fixed = False

    for i in range(spec.fixed_chemical_potential_indices.shape[0]):
        if spec.fixed_chemical_potential_indices[i] == target_component_index:
            component_was_fixed = True
    if not component_was_fixed:
        raise ValueError('Target chemical potential was not fixed in the present calculation')

    # Release chemical potential condition
    orig_fixed_chemical_potential_indices = np.array(spec.fixed_chemical_potential_indices)
    orig_free_chemical_potential_indices = np.array(spec.free_chemical_potential_indices)
    delta_chemical_potentials = np.zeros(spec.num_components)
    delta_statevars = np.zeros(spec.num_statevars)
    delta_phase_amounts = np.zeros(len(state.compsets))
    spec.fixed_chemical_potential_indices = np.setdiff1d(spec.fixed_chemical_potential_indices, np.array(target_component_index))
    spec.free_chemical_potential_indices = np.append(spec.free_chemical_potential_indices, target_component_index).astype(np.int32)

    try:
        equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 1)
        equilibrium_soln[:] = 0
        equilibrium_matrix[-1, spec.free_chemical_potential_indices.shape[0] - 1] = 1
        equilibrium_soln[-1] = 1
        lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)
        for i in range(spec.free_chemical_potential_indices.shape[0]):
            chempot_idx = spec.free_chemical_potential_indices[i]
            delta_chemical_potentials[chempot_idx] = equilibrium_soln[i]
        for i in range(state.free_stable_compset_indices.shape[0]):
            cs_idx = state.free_stable_compset_indices[i]
            delta_phase_amounts[cs_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] + i]
        for i in range(spec.free_statevar_indices.shape[0]):
            statevar_idx = spec.free_statevar_indices[i]
            delta_statevars[statevar_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] +
                                                             state.free_stable_compset_indices.shape[0] + i]
        phase_amount_differentials_to_atoms(spec, state, delta_chemical_potentials, delta_statevars, delta_phase_amounts)
        return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)
    finally:
        spec.fixed_chemical_potential_indices = orig_fixed_chemical_potential_indices
        spec.free_chemical_potential_indices = orig_free_chemical_potential_indices

cpdef site_fraction_differential(CompsetState csst, double[::1] delta_chempots, double[::1] delta_statevars):
    # Sundman et al 2015, Eq. 78
    cdef double[::1] delta_y = np.zeros(csst.delta_y.shape[0])
    cdef int chempot_idx, statevar_idex

    for i in range(delta_y.shape[0]):
        for statevar_idx in range(delta_statevars.shape[0]):
            delta_y[i] += csst.c_statevars[i, statevar_idx] * delta_statevars[statevar_idx]
        for chempot_idx in range(delta_chempots.shape[0]):
            delta_y[i] += csst.c_component[chempot_idx, i] * delta_chempots[chempot_idx]
    return np.asarray(delta_y)

@cython.boundscheck(False)
cdef void bracket_state_variables(SystemSpecification spec, SystemState state, double[::1] equilibrium_soln) noexcept:
    """
    Cut the solution of the equilibrium system back where the step of a free state variable would leave its bracket,
    and tell whether the free state variables are resolved (state.statevars_resolved).

    The energies jump at the breakpoints of their functions of the state variables: by 1e-3 J/mol at the melting
    point of an element in the unary data. Where the composition sets would come onto one hyperplane at such a jump
    (an element that melts next to a compound), no state has them there, and the step from either side leads to the
    other. The bracket of a state variable is the last state from which its step pointed up and the last from which
    it pointed down. A step back to or beyond the other end goes half way, or onto that end once it is as near as
    state variables are resolved (STATEVAR_RTOL). If the step from there points back, the jump is between the two and
    the state variable is resolved: it stays (solve_state). If the step goes on, that end was out of date.
    """
    cdef int offset = spec.free_chemical_potential_indices.shape[0] + state.free_stable_compset_indices.shape[0]
    cdef int i, idx
    cdef double value, delta, other
    cdef double fraction = 1
    cdef bint toward, near
    if state.statevars_resolved:
        return
    state.statevars_resolved = spec.free_statevar_indices.shape[0] > 0
    for i in range(spec.free_statevar_indices.shape[0]):
        idx = spec.free_statevar_indices[i]
        value = state.dof[0, idx]
        delta = equilibrium_soln[offset + i]
        if delta > 0:
            state.statevar_below[idx] = value
            other = state.statevar_above[idx]
        else:
            state.statevar_above[idx] = value
            other = state.statevar_below[idx]
        toward = (other - value) * delta > 0
        near = fabs(other - value) <= STATEVAR_RTOL * fabs(value)
        # Resolved where the last step came from the other end
        if not (toward and near and fabs(value - state.last_statevar_step[idx] - other) <= 4 * DBL_EPSILON * fabs(value)):
            state.statevars_resolved = False
        if not toward:
            if delta > 0:
                state.statevar_above[idx] = INFINITY
            else:
                state.statevar_below[idx] = -INFINITY
        elif fabs(delta) >= fabs(other - value):
            fraction = fmin(fraction, (1 if near else 0.5) * (other - value) / delta)
    if state.statevars_resolved:
        fraction = 0
    for i in range(equilibrium_soln.shape[0] if fraction < 1 else 0):
        equilibrium_soln[i] *= fraction


cpdef double[::1] solve_state(SystemSpecification spec, SystemState state):
    """
    Solve the linearized equilibrium conditions at the current state for the changes of the free chemical potentials,
    then of the amounts of the free stable composition sets, then of the free state variables.
    """
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln
    cdef int chempot_idx, i, row, cs_idx, size, rank
    cdef int num_phase_rows = state.stable_compset_indices.shape[0]
    cdef CompsetState csst
    cdef CompositionSet compset

    state.recompute(spec, curvature_correction=True)
    # The steps that would bring each stable composition set to internal equilibrium with the chemical potentials
    state.largest_internal_step = 0
    state.delta_statevars[:] = 0
    for i in range(num_phase_rows):
        cs_idx = state.stable_compset_indices[i]
        compset = state.compsets[cs_idx]
        csst = state.cs_states[cs_idx]
        csst.newton_step(state.chemical_potentials, state.delta_statevars)
        state.largest_internal_step = fmax(state.largest_internal_step, largest_relative_step(
            csst, state.dof[cs_idx, spec.num_statevars:compset.dof.shape[0]]))

    if spec.debugging_output:
        for i in range(state.free_stable_compset_indices.shape[0]):
            cs_idx = state.free_stable_compset_indices[i]
            csst = state.cs_states[cs_idx]
            print(state.compsets[cs_idx])
            print(f"phase matrix:\n{np.asarray(csst.phase_matrix)}")
            print(f"inv phase matrix:\n{np.asarray(csst.full_e_matrix)}")

    size = equilibrium_system_size(spec, state, 0)
    if state._equilibrium_size != size:
        state._equilibrium_matrix = np.zeros((size, size), order='F')
        state._equilibrium_rhs = np.zeros(size)
        state._phase_rows = np.zeros((size, size))
        state.unreached_distances = np.zeros(size)
        state._equilibrium_size = size
    else:
        state._equilibrium_matrix[:, :] = 0
        state._equilibrium_rhs[:] = 0
    equilibrium_matrix = state._equilibrium_matrix
    equilibrium_soln = state._equilibrium_rhs
    fill_equilibrium_system(equilibrium_matrix, equilibrium_soln, spec, state, spec.balance_coefficients, spec.balance_rhs)

    # The system is written for the chemical potentials. Solving for their change instead keeps the error of the
    # solve relative to the step: against potentials of 1e5 J/mol, phase amounts would stay above the mass tolerance.
    for i in range(spec.free_chemical_potential_indices.shape[0]):
        chempot_idx = spec.free_chemical_potential_indices[i]
        for row in range(size):
            equilibrium_soln[row] -= equilibrium_matrix[row, i] * state.chemical_potentials[chempot_idx]
    if state.statevars_resolved:
        # The free state variables stay at a jump of the energies (bracket_state_variables). The fixed composition
        # sets are on the hyperplane within the jump, and the others are in equilibrium at these state variables.
        for i in range(spec.fixed_stable_compset_indices.shape[0]):
            row = state.free_stable_compset_indices.shape[0] + i
            equilibrium_soln[row] = 0
            equilibrium_matrix[row, :] = 0
        for i in range(spec.free_statevar_indices.shape[0]):
            equilibrium_matrix[:, size - 1 - i] = 0
    # The first rows are now the distances of the stable composition sets from the hyperplane
    state.largest_phase_residual = 0
    for row in range(num_phase_rows):
        state.largest_phase_residual = fmax(state.largest_phase_residual, fabs(equilibrium_soln[row]))
    # So are the last rows from the prescribed combinations of chemical potentials
    for row in range(size - spec.fixed_chempot_rhs.shape[0], size):
        state.largest_phase_residual = fmax(state.largest_phase_residual, fabs(equilibrium_soln[row]))

    if spec.debugging_output:
        print(f"equilibrium matrix:\n{np.asarray(equilibrium_matrix)}")
        print(f"equilibrium rhs: {np.asarray(equilibrium_soln)}")

    # In J/mol the potentials are four orders of magnitude larger than the amounts, so the rank cutoff of the solve
    # would drop how a phase with a small amount answers to them. They are solved in units near RT (a power of two).
    for i in range(spec.free_chemical_potential_indices.shape[0]):
        for row in range(size):
            equilibrium_matrix[row, i] *= POTENTIAL_SCALE
    for row in range(num_phase_rows):
        state.unreached_distances[row] = equilibrium_soln[row]
        for i in range(size):
            state._phase_rows[row, i] = equilibrium_matrix[row, i]
    rank = lstsq(&equilibrium_matrix[0,0], size, size, &equilibrium_soln[0], size * DBL_EPSILON)
    # What the solution leaves of the distances: nothing but its rounding error, unless a direction of the system was
    # dropped. The composition sets then cannot all be on one hyperplane.
    for row in range(num_phase_rows):
        for i in range(size if rank < size else 0):
            state.unreached_distances[row] -= state._phase_rows[row, i] * equilibrium_soln[i]
        if rank == size:
            state.unreached_distances[row] = 0
    for i in range(spec.free_chemical_potential_indices.shape[0]):
        equilibrium_soln[i] *= POTENTIAL_SCALE
    bracket_state_variables(spec, state, equilibrium_soln)

    if spec.debugging_output:
        print(f"equilibrium solution: {np.asarray(equilibrium_soln)}")
    return equilibrium_soln


@cython.boundscheck(False)
cdef bint step_site_fractions(CompositionSet compset, CompsetState csst, double[::1] x, double step_size,
                              bint exponential_growth):
    """
    Move the site fractions in x from csst.previous_y along step_size * csst.delta_y. Returns whether the internal
    constraints and phase-local conditions hold at the new point.

    Each site fraction changes by a factor. With delta = step_size * delta_y / y, a decrease is y * exp(delta), which
    cannot cross zero. An increase is y * (1 + delta), the Newton step, or with exponential_growth y * exp(delta) too:
    the Newton step in ln(y), which is exact for an ideal solution at fixed potentials and takes a constituent off the
    lower limit in a few steps. The constraints, linear in y, are then restored by Gauss-Newton steps in the metric of
    the site fractions (for a site fraction balance: dividing its sublattice by its sum).
    """
    cdef int num_statevars = compset.phase_record.num_statevars
    cdef int num_dof = csst.delta_y.shape[0]
    cdef int num_cons = csst.constraints.shape[0]
    cdef int i, j, k, iteration
    cdef double delta, largest_residual, correction
    cdef double CONSTRAINT_TOLERANCE = 1e-13
    cdef double[::1] y = x[num_statevars:]
    for k in range(num_dof):
        delta = step_size * csst.delta_y[k] / csst.previous_y[k]
        if delta < 0 or exponential_growth:
            y[k] = csst.previous_y[k] * exp(fmin(delta, 50))
        else:
            y[k] = csst.previous_y[k] * (1 + delta)
        y[k] = fmin(fmax(y[k], MIN_SITE_FRACTION), 1)
    for iteration in range(10):
        csst.evaluate_constraints(compset, x)
        largest_residual = 0
        for i in range(num_cons):
            largest_residual = fmax(largest_residual, fabs(csst.constraints[i]))
        if largest_residual < CONSTRAINT_TOLERANCE:
            return True
        for i in range(num_cons):
            csst.restoring_multipliers[i] = csst.constraints[i]
            for j in range(num_cons):
                csst.restoring_matrix[i, j] = 0
                for k in range(num_dof):
                    csst.restoring_matrix[i, j] += csst.phase_matrix[num_dof + i, k] * y[k] * csst.phase_matrix[num_dof + j, k]
        if not solve_positive_definite(&csst.restoring_matrix[0, 0], num_cons, &csst.restoring_multipliers[0],
                                       &csst.restoring_factor[0, 0], num_cons * DBL_EPSILON):
            lstsq(&csst.restoring_matrix[0, 0], num_cons, num_cons, &csst.restoring_multipliers[0], num_cons * DBL_EPSILON)
        for k in range(num_dof):
            correction = 0
            for i in range(num_cons):
                correction += csst.phase_matrix[num_dof + i, k] * csst.restoring_multipliers[i]
            y[k] = fmin(fmax(y[k] * (1 - correction), MIN_SITE_FRACTION), 1)
    return largest_residual < 1e-9


@cython.boundscheck(False)
cdef double free_energy(CompsetState csst, double[::1] chemical_potentials, double* resolution):
    """
    G - mu.N per formula unit: negative when the composition set is below the hyperplane of the chemical potentials.
    `resolution` is the rounding error of the difference, which is small against its terms near the hyperplane.
    """
    cdef double result = csst.energy
    cdef int comp_idx
    resolution[0] = fabs(csst.energy)
    for comp_idx in range(chemical_potentials.shape[0]):
        result -= chemical_potentials[comp_idx] * csst.masses[comp_idx]
        resolution[0] += fabs(chemical_potentials[comp_idx] * csst.masses[comp_idx])
    resolution[0] *= 100 * DBL_EPSILON
    return result


@cython.boundscheck(False)
cdef bint is_vacant_lattice(PhaseRecord phase_record, double[::1] site_fractions) noexcept:
    """
    Whether every sublattice holds more vacancies than atoms: the pure vacancy endmember with something dissolved in
    it. Like that endmember, which the grid leaves out (calculate), it is not a phase.

    Where the endmember has no energy of its own, G(VA:VA) = 0, the dilute lattice gas in it is RT per mole of atoms
    below every hyperplane and can be on none: the Gibbs energy has no lower bound there.
    """
    cdef int sublattice_idx, k
    cdef double vacancies
    for sublattice_idx in range(phase_record.vacancy_in_sublattice.shape[0]):
        vacancies = 0
        for k in range(phase_record.phase_dof):
            vacancies += phase_record.vacancy_in_sublattice[sublattice_idx, k] * site_fractions[k]
        if vacancies <= 0.5:
            return False
    return True


@cython.boundscheck(False)
cdef double refine_site_fractions(CompsetState csst, CompositionSet compset, double[::1] x,
                                  double[::1] chemical_potentials):
    """
    Minimize G - mu.N of a composition set over its site fractions (x: state variables, then site fractions) at fixed
    chemical potentials and state variables. Returns its driving force per mole of atoms at the minimum.

    Newton steps with the curvature correction, taken in ln(y) (step_site_fractions) with a backtracking line search,
    descend to a minimum. A stationary point with negative curvature left (reached from a symmetric start, like the
    disordered state of an ordered phase) is left along that curvature. A step into the vacant lattice
    (is_vacant_lattice) ends it: from there the phase has no minimum that holds atoms.
    """
    cdef int num_statevars = compset.phase_record.num_statevars
    cdef int num_dof = compset.phase_record.phase_dof
    cdef int num_components = chemical_potentials.shape[0]
    cdef int iteration, k, comp_idx, attempt
    cdef double energy, trial_energy, slope, step_size, largest_step, gradient, resolution
    cdef bint feasible, descended
    cdef double[::1] y = x[num_statevars:]
    cdef double[::1] no_statevar_change = np.zeros(num_statevars)
    cdef int MAX_ITERATIONS = 50
    csst.evaluate(compset, x, chemical_potentials, True)
    energy = free_energy(csst, chemical_potentials, &resolution)
    for iteration in range(MAX_ITERATIONS):
        csst.newton_step(chemical_potentials, no_statevar_change)
        csst.previous_y[:] = y
        slope = 0
        for k in range(num_dof):
            gradient = csst.grad[num_statevars + k]
            for comp_idx in range(num_components):
                gradient -= chemical_potentials[comp_idx] * csst.mass_jac[comp_idx, num_statevars + k]
            slope += gradient * csst.delta_y[k]
        descended = False
        if largest_relative_step(csst, y) > SITE_FRACTION_RTOL:
            # Near the minimum the energy cannot resolve the decrease of a step: steps within its resolution pass
            step_size = 1
            while step_size > 1e-10 and not descended:
                feasible = step_site_fractions(compset, csst, x, step_size, True)
                if is_vacant_lattice(compset.phase_record, y):
                    break
                csst.evaluate(compset, x, chemical_potentials, True)
                trial_energy = free_energy(csst, chemical_potentials, &resolution)
                descended = feasible and trial_energy <= energy + 1e-4 * step_size * slope + resolution
                step_size *= 0.5
        elif csst.has_negative_curvature:
            # A step of at most 0.1 in a site fraction, either way along the direction of most negative curvature
            largest_step = 0
            for k in range(num_dof):
                largest_step = fmax(largest_step, fabs(csst.negative_curvature_step[k]))
            for attempt in range(2):
                step_size = 0.1 / largest_step
                for k in range(num_dof):
                    csst.delta_y[k] = (1 - 2 * attempt) * csst.negative_curvature_step[k]
                while step_size > 1e-11 / largest_step and not descended:
                    feasible = step_site_fractions(compset, csst, x, step_size, False)
                    if is_vacant_lattice(compset.phase_record, y):
                        break
                    csst.evaluate(compset, x, chemical_potentials, True)
                    trial_energy = free_energy(csst, chemical_potentials, &resolution)
                    descended = feasible and trial_energy < energy - resolution
                    step_size *= 0.5
                if descended:
                    break
        if not descended:
            y[:] = csst.previous_y
            csst.evaluate(compset, x, chemical_potentials, True)
            break
        energy = trial_energy
    return -free_energy(csst, chemical_potentials, &resolution) / csst.moles_normalization


cpdef double refine(CompositionSet compset, double[::1] chemical_potentials, CompsetState work=None):
    """
    Minimize the Gibbs energy of a composition set over its site fractions at fixed chemical potentials and state
    variables (the composition set is modified), and return its driving force per mole of atoms: positive when the
    minimum is below the hyperplane of the chemical potentials. `work` can be reused for composition sets of the phase.
    """
    cdef int num_statevars = compset.phase_record.num_statevars
    cdef double[::1] x = compset.dof
    cdef double driving_force
    if work is None:
        work = CompsetState(compset)
    driving_force = refine_site_fractions(work, compset, x, chemical_potentials)
    compset.update(x[num_statevars:], compset.NP, x[:num_statevars])
    return driving_force


@cython.boundscheck(False)
cdef double largest_relative_step(CompsetState csst, double[::1] y) noexcept nogil:
    """
    Largest step of a site fraction (csst.delta_y) relative to its value. Steps count down to the resolution of the
    constraints (MIN_SITE_FRACTION), so the noise of a dilute constituent that balances charge or mass does not.

    A step within the rounding error of its own computation is not a step either. The step is the inverse phase
    matrix times the gradient of G - mu.N, which is what is left of terms that cancel (Eq. 43 of Sundman 2015: what
    the energy asks for against what the chemical potentials ask for). Along a nearly flat direction the inverse is
    large, and so is its product with the rounding error of those terms: the cations of an ionic liquid whose cation
    sublattice has almost no sites move by 1e-6 of their site fractions at every iteration, for no force at all.
    """
    cdef int num_dof = y.shape[0]
    cdef int j, k
    cdef double largest = 0
    cdef double step, rounding_error
    for k in range(num_dof):
        step = fabs(csst.delta_y[k]) / (y[k] + MIN_SITE_FRACTION_LIMIT / SITE_FRACTION_RTOL)
        if step > largest:
            rounding_error = 0
            for j in range(num_dof):
                rounding_error += fabs(csst.full_e_matrix[k, j]) * csst.gradient_scale[j]
            if fabs(csst.delta_y[k]) > 100 * DBL_EPSILON * rounding_error:
                largest = step
    return largest


@cython.boundscheck(False)
cdef void compute_step(SystemSpecification spec, SystemState state, double[::1] equilibrium_soln):
    """
    The Newton step of the solution of the equilibrium system (solve_state), not yet taken: its size and the changes
    of the state variables and site fractions (CompsetState.delta_y). The chemical potentials are updated.

    The step stops where the first phase amount reaches zero. Everything is cut back with it.
    """
    cdef int num_free_chempots = spec.free_chemical_potential_indices.shape[0]
    cdef int num_stable = state.free_stable_compset_indices.shape[0]
    cdef int i, idx
    cdef double delta
    cdef CompsetState csst

    state.step_size = 1
    for i in range(num_stable):
        idx = state.free_stable_compset_indices[i]
        delta = equilibrium_soln[num_free_chempots + i]
        if state.phase_amt[idx] > 0 and state.phase_amt[idx] + delta < 0:
            state.step_size = fmin(state.step_size, -state.phase_amt[idx] / delta)
    state.delta_statevars[:] = 0
    for i in range(spec.free_statevar_indices.shape[0]):
        state.delta_statevars[spec.free_statevar_indices[i]] = equilibrium_soln[num_free_chempots + num_stable + i]
    for i in range(num_free_chempots):
        state.chemical_potentials[spec.free_chemical_potential_indices[i]] += equilibrium_soln[i]
    for i in range(state.stable_compset_indices.shape[0]):
        csst = state.cs_states[state.stable_compset_indices[i]]
        csst.newton_step(state.chemical_potentials, state.delta_statevars)
    if state.step_size < 1:
        for i in range(num_free_chempots):
            state.chemical_potentials[spec.free_chemical_potential_indices[i]] -= (1 - state.step_size) * equilibrium_soln[i]
        for i in range(state.delta_statevars.shape[0]):
            state.delta_statevars[i] *= state.step_size


@cython.boundscheck(False)
cdef void advance_state(SystemSpecification spec, SystemState state, double[::1] equilibrium_soln):
    """
    Take the step of compute_step in the phase amounts, state variables and site fractions (step_site_fractions).

    The site fraction step of a composition set is a Newton step down its G - mu.N at the new chemical potentials.
    Where the curvature is nearly zero (an ordering about to set in) it can overshoot, so it is halved until it
    does go down.
    """
    cdef int num_free_chempots = spec.free_chemical_potential_indices.shape[0]
    cdef int num_statevars = spec.num_statevars
    cdef int i, idx, statevar_idx, k, comp_idx
    cdef CompositionSet compset
    cdef CompsetState csst
    cdef double[::1] x
    cdef double energy, slope, gradient, resolution, step_size, amount
    cdef bint descended
    for i in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[i]
        amount = state.phase_amt[idx] + state.step_size * equilibrium_soln[num_free_chempots + i]
        # The composition set that stops the step (compute_step) has none left: the rest is its rounding error
        state.phase_amt[idx] = amount if amount > DBL_EPSILON * state.phase_amt[idx] else 0
    for idx in range(len(state.compsets)):
        for statevar_idx in range(state.delta_statevars.shape[0]):
            state.dof[idx, statevar_idx] += state.delta_statevars[statevar_idx]
    state.last_statevar_step[:] = state.delta_statevars
    for i in range(state.stable_compset_indices.shape[0]):
        idx = state.stable_compset_indices[i]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        x = state.dof[idx, :compset.dof.shape[0]]
        csst.previous_y[:] = x[num_statevars:]
        energy = free_energy(csst, state.chemical_potentials, &resolution)
        slope = 0
        for k in range(csst.delta_y.shape[0]):
            gradient = csst.grad[num_statevars + k]
            for comp_idx in range(spec.num_components):
                gradient -= state.chemical_potentials[comp_idx] * csst.mass_jac[comp_idx, num_statevars + k]
            slope += gradient * csst.delta_y[k]
        step_size = state.step_size
        # A step that restores constraints need not go down. With free state variables the energy before the step
        # is that of other state variables.
        descended = slope >= 0 or spec.free_statevar_indices.shape[0] > 0
        step_site_fractions(compset, csst, x, step_size, False)
        while not descended and step_size > 1e-3 * state.step_size:
            csst.evaluate_energy(compset, x)
            descended = free_energy(csst, state.chemical_potentials, &resolution) <= energy + 1e-4 * step_size * slope + resolution
            if not descended:
                step_size *= 0.5
                step_site_fractions(compset, csst, x, step_size, False)


cdef void take_last_step(SystemSpecification spec, SystemState state, double[::1] equilibrium_soln):
    """
    Take the Newton step from a state within the tolerances, which leads to rounding error, if it is small. A step
    that is not small is the rounding error of the solve, where the conditions hardly determine an amount or a
    potential: the state then stays as it was checked.
    """
    cdef double SMALL_STEP = 1e-6
    cdef int num_free_chempots = spec.free_chemical_potential_indices.shape[0]
    cdef int num_statevars = spec.num_statevars
    cdef int i, idx, comp_idx
    cdef double largest = 0
    cdef double moles
    cdef CompositionSet compset
    cdef CompsetState csst
    cdef double[::1] x
    cdef double[::1] chemical_potentials = np.array(state.chemical_potentials)
    compute_step(spec, state, equilibrium_soln)
    for i in range(state.free_stable_compset_indices.shape[0]):
        largest = fmax(largest, fabs(equilibrium_soln[num_free_chempots + i]) / state.system_amount)
    for i in range(spec.free_statevar_indices.shape[0]):
        idx = spec.free_statevar_indices[i]
        largest = fmax(largest, fabs(state.delta_statevars[idx]) / fmax(fabs(state.dof[0, idx]), 1))
    for i in range(state.stable_compset_indices.shape[0]):
        idx = state.stable_compset_indices[i]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        largest = fmax(largest, largest_relative_step(csst, state.dof[idx, num_statevars:compset.dof.shape[0]]))
    if state.step_size < 1 or not largest < SMALL_STEP:
        state.chemical_potentials[:] = chemical_potentials
        return
    advance_state(spec, state, equilibrium_soln)
    for i in range(state.stable_compset_indices.shape[0]):
        idx = state.stable_compset_indices[i]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        x = state.dof[idx, :compset.dof.shape[0]]
        csst.evaluate_energy(compset, x)
        moles = 0
        for comp_idx in range(spec.num_components):
            moles += csst.masses[comp_idx]
        compset.update(x[num_statevars:], state.phase_amt[idx] * moles, x[:num_statevars])


cdef bint remove_depleted_phase(SystemSpecification spec, SystemState state, double[::1] equilibrium_soln):
    """
    Remove from the equilibrium the composition set with no amount left that the Newton step would take the most from.

    A composition set whose amount reaches zero stays for the next step. Where the state then meets the conditions
    (check_convergence), it is stable with zero amount and its row keeps the chemical potentials on its hyperplane.
    Where it does not and the step would take more from it, the others can only meet the conditions without it.
    """
    cdef int num_free_chempots = spec.free_chemical_potential_indices.shape[0]
    cdef int i, idx
    cdef int leaving_idx = -1
    cdef double largest_decrease = 0
    for i in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[i]
        if state.phase_amt[idx] <= 0 and -equilibrium_soln[num_free_chempots + i] > largest_decrease:
            largest_decrease = -equilibrium_soln[num_free_chempots + i]
            leaving_idx = idx
    if leaving_idx < 0 or state.stable_compset_indices.shape[0] == 1:
        return False
    state.set_free_stable_compsets(spec, [idx for idx in state.free_stable_compset_indices if idx != leaving_idx])
    return True


cdef bint merge_composition_sets(SystemSpecification spec, SystemState state):
    """
    Composition sets of a phase that reach the same site fractions (a miscibility gap that closed) become one.
    Returns False if one of them is fixed: its condition then asks for a phase that is not there.
    """
    cdef double SAME_SITE_FRACTIONS = 1e-4
    cdef int i, j, k, idx, idx2
    cdef CompositionSet compset, compset2
    cdef double largest_difference
    for i in range(state.stable_compset_indices.shape[0]):
        idx = state.stable_compset_indices[i]
        compset = state.compsets[idx]
        for j in range(i + 1, state.stable_compset_indices.shape[0]):
            idx2 = state.stable_compset_indices[j]
            compset2 = state.compsets[idx2]
            if compset.phase_record is not compset2.phase_record:
                continue
            largest_difference = 0
            for k in range(spec.num_statevars, compset.dof.shape[0]):
                largest_difference = fmax(largest_difference, fabs(state.dof[idx, k] - state.dof[idx2, k]))
            if largest_difference < SAME_SITE_FRACTIONS:
                if compset.fixed or compset2.fixed:
                    return False
                state.phase_amt[idx] += state.phase_amt[idx2]
                state.set_free_stable_compsets(spec, [k for k in state.free_stable_compset_indices if k != idx2])
                return True
    return True


@cython.boundscheck(False)
cdef bint amounts_met(SystemSpecification spec, SystemState state) noexcept:
    "Whether the system's amounts and mole fractions (SystemState.sum_amounts) are the prescribed ones."
    cdef int row_idx, comp_idx
    cdef double residual, scale, term
    cdef double largest
    cdef bint met = True
    for row_idx in range(spec.prescribed_mole_amount_rhs.shape[0]):
        residual = -spec.prescribed_mole_amount_rhs[row_idx]
        scale = 0
        largest = 0
        for comp_idx in range(spec.num_components):
            term = spec.prescribed_mole_amount_coefficients[row_idx, comp_idx] * state.mole_fractions[comp_idx] * state.system_amount
            residual += term
            scale += fabs(term)
            largest = fmax(largest, fabs(spec.prescribed_mole_amount_coefficients[row_idx, comp_idx]))
        # Mole fractions that are only what the lower limit of the site fractions leaves are zero (Conditions): an
        # amount is not met by any amount of that
        met = met and fabs(residual) < MASS_RESIDUAL_RTOL * scale and scale > 100 * MIN_SITE_FRACTION_LIMIT * largest * state.system_amount
    for row_idx in range(spec.prescribed_mole_fraction_rhs.shape[0]):
        residual = -spec.prescribed_mole_fraction_rhs[row_idx]
        scale = 0
        for comp_idx in range(spec.num_components):
            term = spec.prescribed_mole_fraction_coefficients[row_idx, comp_idx] * state.mole_fractions[comp_idx]
            residual += term
            scale += fabs(term)
        met = met and fabs(residual) < MASS_RESIDUAL_RTOL * scale
    return met


@cython.boundscheck(False)
cdef void release_unneeded_amounts(SystemSpecification spec, SystemState state):
    """
    Composition sets that the conditions do not need have no amount. While the others can meet the prescribed amounts
    without the one that has the least, the conditions do not tell its amount from none (1e-10 of a neighbour of a
    stoichiometric phase whose composition is given to ten digits) or do not determine it (two composition sets of
    one composition, as the two ways to order a phase with equivalent sublattices). It stays in the equilibrium with
    no amount, where it holds the chemical potentials.

    The conditions are linear in the amounts N of the composition sets, with their moles M per formula unit:
    sum(N c.M) = rhs where c.n = rhs is prescribed of the moles n of the components (of all of them: the amount of
    the system), and sum(N (c.M - rhs sum(M))) = 0 where c.x = rhs is prescribed of their mole fractions.
    """
    cdef int num_amounts = spec.prescribed_mole_amount_rhs.shape[0]
    cdef int num_rows = num_amounts + spec.prescribed_mole_fraction_rhs.shape[0]
    cdef int i, j, idx, row, comp_idx, least
    cdef double moles, term, scale
    cdef bint needed
    cdef CompositionSet compset
    cdef CompsetState csst
    cdef list others
    cdef double[::1] previous = np.array(state.phase_amt)
    cdef double* matrix = <double*>malloc(num_rows * state.stable_compset_indices.shape[0] * sizeof(double))
    cdef double* amounts = <double*>malloc((num_rows + state.stable_compset_indices.shape[0]) * sizeof(double))
    while True:
        others = [idx for idx in state.free_stable_compset_indices if state.phase_amt[idx] > 0]
        if len(others) < 2:
            break
        least = others[0]
        for idx in others:
            if state.phase_amt[idx] < state.phase_amt[least]:
                least = idx
        others.remove(least)
        for row in range(num_rows):
            amounts[row] = spec.prescribed_mole_amount_rhs[row] if row < num_amounts else 0
        # Columns of the others, and what the composition sets with fixed amounts take of the prescribed amounts
        for j, idx in enumerate(others + list(spec.fixed_stable_compset_indices)):
            csst = state.cs_states[idx]
            moles = 0
            for comp_idx in range(spec.num_components):
                moles += csst.masses[comp_idx]
            for row in range(num_rows):
                term = 0
                if row < num_amounts:
                    for comp_idx in range(spec.num_components):
                        term += spec.prescribed_mole_amount_coefficients[row, comp_idx] * csst.masses[comp_idx]
                else:
                    term = -spec.prescribed_mole_fraction_rhs[row - num_amounts] * moles
                    scale = fabs(term)
                    for comp_idx in range(spec.num_components):
                        term += spec.prescribed_mole_fraction_coefficients[row - num_amounts, comp_idx] * csst.masses[comp_idx]
                        scale += fabs(spec.prescribed_mole_fraction_coefficients[row - num_amounts, comp_idx] * csst.masses[comp_idx])
                    if fabs(term) < 8 * DBL_EPSILON * scale:
                        # Cancelled to rounding error: a composition set at the prescribed composition
                        term = 0
                if j < len(others):
                    matrix[row + j * num_rows] = term
                else:
                    amounts[row] -= state.phase_amt[idx] * term
        # In units of the terms of each condition, which is how they are judged to be met (amounts_met)
        for row in range(num_rows):
            scale = 0
            for comp_idx in range(spec.num_components):
                if row < num_amounts:
                    scale += fabs(spec.prescribed_mole_amount_coefficients[row, comp_idx] * state.mole_fractions[comp_idx])
                else:
                    scale += fabs(spec.prescribed_mole_fraction_coefficients[row - num_amounts, comp_idx] * state.mole_fractions[comp_idx])
            scale *= state.system_amount
            if scale > 0:
                for j in range(len(others)):
                    matrix[row + j * num_rows] /= scale
                amounts[row] /= scale
        lstsq(matrix, num_rows, len(others), amounts, num_rows * DBL_EPSILON, False)
        needed = False
        for j, idx in enumerate(others):
            needed = needed or not amounts[j] >= 0
            state.phase_amt[idx] = amounts[j]
        state.phase_amt[least] = 0
        state.sum_amounts()
        if needed or not (state.system_amount > 0 and amounts_met(spec, state)):
            state.phase_amt[:] = previous
            state.sum_amounts()
            break
        previous[:] = state.phase_amt
        for idx in others + [least]:
            compset = state.compsets[idx]
            csst = state.cs_states[idx]
            moles = 0
            for comp_idx in range(spec.num_components):
                moles += csst.masses[comp_idx]
            compset.NP = state.phase_amt[idx] * moles
    free(matrix)
    free(amounts)


@cython.boundscheck(False)
cdef void scale_to_system_amount(SystemSpecification spec, SystemState state):
    """
    Scale the amounts of the free composition sets so that the system has its prescribed amount to rounding error
    (the first of the prescribed amounts). Amounts are judged to half the digits (amounts_met) and the Newton step
    that gives the rest is not always taken (take_last_step). The amount of the system is only a scale: nothing else
    changes with it.
    """
    cdef int i, idx, comp_idx
    cdef double moles, factor, coefficient
    cdef double free_amount = 0
    cdef double amount = 0
    cdef CompositionSet compset
    cdef CompsetState csst
    if spec.prescribed_mole_amount_rhs.shape[0] == 0:
        return
    for comp_idx in range(spec.num_components):
        coefficient = spec.prescribed_mole_amount_coefficients[0, comp_idx]
        amount += coefficient * state.mole_fractions[comp_idx] * state.system_amount
        for i in range(state.free_stable_compset_indices.shape[0]):
            idx = state.free_stable_compset_indices[i]
            csst = state.cs_states[idx]
            free_amount += coefficient * state.phase_amt[idx] * csst.masses[comp_idx]
    if not free_amount > 0:
        return
    factor = (spec.prescribed_mole_amount_rhs[0] - (amount - free_amount)) / free_amount
    for i in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[i]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        state.phase_amt[idx] *= factor
        moles = 0
        for comp_idx in range(spec.num_components):
            moles += csst.masses[comp_idx]
        compset.NP = state.phase_amt[idx] * moles
    state.sum_amounts()


cdef int ratio_test(SystemSpecification spec, SystemState state, list stable, int entering_cs_idx):
    """
    Return which of the `stable` composition sets the entering composition set replaces, or -1 if none gives way. By
    the simplex ratio test, that is the first to run out as the entering one grows under the prescribed amounts and
    compositions. Those are rows of the equilibrium system, whose columns for the phase amounts give the change of
    every stable amount. The amounts are moved to where it runs out (the pivot), so that none is lost with it.
    """
    cdef int[::1] stable_cs_indices = state.free_stable_compset_indices
    cdef int num_stable = len(stable)
    cdef int first_column = spec.free_chemical_potential_indices.shape[0]
    cdef int first_row = num_stable + 1 + spec.fixed_stable_compset_indices.shape[0]
    cdef int j
    cdef int leaving_cs_idx = -1
    cdef double smallest_ratio = INFINITY
    cdef double[::1] changes
    state.free_stable_compset_indices = np.array(stable + [entering_cs_idx], dtype=np.int32)
    equilibrium_matrix, _ = construct_equilibrium_system(spec, state, 0)
    state.free_stable_compset_indices = stable_cs_indices
    changes = np.linalg.lstsq(equilibrium_matrix[first_row:, first_column:first_column + num_stable],
                              -equilibrium_matrix[first_row:, first_column + num_stable], rcond=None)[0]
    for j in range(num_stable):
        if changes[j] < 0 and state.phase_amt[stable[j]] / -changes[j] < smallest_ratio:
            smallest_ratio = state.phase_amt[stable[j]] / -changes[j]
            leaving_cs_idx = stable[j]
    if leaving_cs_idx >= 0:
        for j in range(num_stable):
            state.phase_amt[stable[j]] += smallest_ratio * changes[j]
        state.phase_amt[entering_cs_idx] += smallest_ratio
    return leaving_cs_idx


cdef bint replace_unreachable_phase(SystemSpecification spec, SystemState state):
    """
    Where the solution of the equilibrium system leaves stable composition sets off the hyperplane, they cannot all be
    on one: their compositions depend on each other (two of the same composition, as when phases of a database
    describe the same one) and their energies do not agree. The one left the furthest below then grows at the
    expense of the others until one of them runs out and leaves the equilibrium (ratio_test). Returns whether one
    left.
    """
    cdef int i, leaving_idx
    cdef int lowest = 0
    cdef double largest_distance = 0
    cdef list stable = list(state.free_stable_compset_indices)
    for i in range(len(stable)):
        largest_distance = fmax(largest_distance, fabs(state.unreached_distances[i]))
        if state.unreached_distances[i] < state.unreached_distances[lowest]:
            lowest = i
    if largest_distance < ALLOWED_PHASE_RESIDUAL or len(stable) < 2:
        return False
    entering_idx = stable.pop(lowest)
    leaving_idx = ratio_test(spec, state, stable, entering_idx)
    if leaving_idx < 0:
        return False
    stable.remove(leaving_idx)
    state.set_free_stable_compsets(spec, stable + [entering_idx])
    return True


cdef bint add_metastable_phase(SystemSpecification spec, SystemState state, bint refined):
    """
    Add to the equilibrium, with zero amount, the metastable composition set with the largest driving force. At the
    Gibbs phase rule limit it takes the place of the stable composition set that the simplex ratio test picks
    (ratio_test).

    At convergence each is first minimized at the chemical potentials (`refined`, refine_site_fractions). Between
    steps only the configurations as they were left are judged: a composition set whose amount ran out on the way
    comes back when the hyperplane moves above it, without which the others may not be able to meet the conditions.
    """
    cdef int MAX_TIMES_COMPSET_ADDED = 4
    cdef int idx, leaving_idx
    cdef int entering_idx = -1
    cdef double driving_force, resolution
    cdef double largest_driving_force = MIN_DRIVING_FORCE
    cdef CompositionSet compset
    cdef CompsetState csst
    cdef double[::1] x
    cdef list stable = list(state.free_stable_compset_indices)
    if not refined and spec.free_statevar_indices.shape[0] > 0:
        # The energies of the configurations left behind are those of other state variables
        return False
    for idx in range(len(state.compsets)):
        compset = state.compsets[idx]
        if idx in state.stable_compset_indices or state.times_compset_added[idx] >= MAX_TIMES_COMPSET_ADDED:
            continue
        csst = state.cs_states[idx]
        if refined:
            x = state.dof[idx, :compset.dof.shape[0]]
            driving_force = refine_site_fractions(csst, compset, x, state.chemical_potentials)
            compset.update(x[spec.num_statevars:], 0, x[:spec.num_statevars])
            state.phase_compositions[idx, :] = csst.masses
        elif csst.moles_normalization > 0:
            driving_force = -free_energy(csst, state.chemical_potentials, &resolution) / csst.moles_normalization
        else:
            continue
        if driving_force > largest_driving_force:
            largest_driving_force = driving_force
            entering_idx = idx
    if entering_idx < 0:
        return False
    if len(stable) >= spec.max_num_free_stable_phases:
        leaving_idx = ratio_test(spec, state, stable, entering_idx)
        if leaving_idx < 0:
            return False
        stable.remove(leaving_idx)
    state.times_compset_added[entering_idx] += 1
    state.set_free_stable_compsets(spec, stable + [entering_idx])
    return True
