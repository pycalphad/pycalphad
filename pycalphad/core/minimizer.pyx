cimport cython
import numpy as np
cimport numpy as np
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.phase_rec cimport PhaseRecord
import pycalphad.core.constants as constants
from scipy.linalg import block_diag
cimport scipy.linalg.cython_lapack as cython_lapack
from libc.stdlib cimport malloc, free
from libc.math cimport isnan, sqrt, fabs, fmax, fmin, exp, log, frexp, ldexp, INFINITY
from libc.float cimport DBL_EPSILON

# The constants as C doubles, for the loops of the solver
cdef double MIN_SITE_FRACTION = constants.MIN_SITE_FRACTION
cdef double MIN_DRIVING_FORCE = constants.MIN_DRIVING_FORCE
cdef double COMPOSITION_RESOLUTION = constants.COMPOSITION_RESOLUTION
cdef double COMP_DIFFERENCE_TOL = constants.COMP_DIFFERENCE_TOL
# The unit (J/mol) of the changes of the chemical potentials in the solve of the equilibrium system. The value is near
# RT at 1000 K, which is the size of a change of a chemical potential in one Newton step. Then the unknowns of the solve
# are near one, like the changes of the amounts. With the changes in J/mol, the rank cutoff of the solve drops the
# response of a phase with a small amount. The value is a power of two, so the scaling adds no rounding error.
cdef double POTENTIAL_SCALE = 8192
# The relative resolution of the Newton iterations. The site fractions have converged when the Newton step of each site
# fraction is smaller than NEWTON_RTOL times the site fraction. A free state variable is resolved within NEWTON_RTOL of
# its value (bracket_state_variables). A prescribed amount is met when its residual is smaller than NEWTON_RTOL times
# the sum of the magnitudes of the terms of its condition, so that trace amounts have a relative tolerance too. The
# value keeps half the digits of the arithmetic, and one more Newton step gives all the digits (take_last_step).
cdef double NEWTON_RTOL = sqrt(DBL_EPSILON)
# The largest distance (J per mole of formula units) of a stable composition set from the hyperplane of the chemical
# potentials
cdef double ALLOWED_PHASE_RESIDUAL = 1e-6
# A backtracking line search multiplies the step by BACKTRACKING_FACTOR until the energy decreases by at least
# SUFFICIENT_DECREASE times the decrease that the slope gives (the Armijo condition)
cdef double BACKTRACKING_FACTOR = 0.5
cdef double SUFFICIENT_DECREASE = 1e-4

cdef inline bint at_lower_limit(double site_fraction) noexcept nogil:
    """
    Whether a site fraction is at its lower limit. A site fraction is at the limit while it has less left to give than
    MIN_SITE_FRACTION. MIN_SITE_FRACTION is the resolution of the constraints, and the response of a held constituent to
    the chemical potentials moves the site fraction within that resolution.
    """
    return site_fraction - MIN_SITE_FRACTION <= MIN_SITE_FRACTION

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

@cython.boundscheck(False)
cdef bint invert_phase_matrix(double[:, ::1] inverse, double[:, ::1] phase_matrix, double[::1] site_fractions,
                              int* ipiv, bint curvature_correction, double[::1] negative_curvature_step,
                              double[::1] gradient, bint fixed_configuration) noexcept nogil:
    """
    Inverse of the phase matrix K = [[H, J^T], [J, 0]] from its symmetric indefinite (Bunch-Kaufman) factorization. K is
    scaled by diag(sqrt(y), 1), which gives each constituent its O(RT) curvature of ideal mixing.

    With curvature_correction, the Newton steps from the inverse go down at fixed chemical potentials. That requires H
    to be positive definite on the null space of J. H is positive definite on that null space if and only if K has as
    many negative eigenvalues as J has rows (Sylvester's law of inertia, for J of full row rank). If K has more negative
    eigenvalues, the function reflects the negative curvature (reflect_negative_curvature, with the `gradient` of G -
    mu.N in the site fractions) before it inverts K. Returns whether it reflected curvature. Then
    negative_curvature_step has the site fraction step along the most negative curvature.

    With fixed_configuration, the constraints leave no freedom to the constituents. Then the response to the chemical
    potentials and to the state variables is exactly zero, where the solve would leave rounding error.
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
    # Solve with the columns of the identity as right-hand sides, because dsytri is inaccurate for a nearly singular K.
    # The inverse is symmetric, so its Fortran order and its C order are the same.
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

@cython.boundscheck(False)
cdef void write_row_prescribed_moles(double[:] out_row, double* out_rhs, double* coefficients, double value,
                                     double per_amount, SystemSpecification spec, SystemState state, int idx):
    """
    Add the terms of composition set `idx` to the row of a prescribed combination of the moles of the components,
    coefficients . n, or of their mole fractions, coefficients . x. For a combination of moles, `value` is 0 and
    `per_amount` is 1. For a combination of mole fractions, `value` is the current value of coefficients . x, and
    `per_amount` is one over the moles of the system.

    The combination changes with the amount of the composition set by the moles of the combination in one formula unit.
    The combination changes with the configuration of the composition set by the moles of the combination in each
    constituent. Either change can be zero. For example, no step of the site fractions that keeps the constraints
    (free_mass_jac) changes the mole fraction of the element alone on a sublattice of a compound. A sum that cancels to
    its rounding error is such a zero. If such sums stay in the row, they are the largest entries of a row without
    information, and the solve scales that row up to an equation (lstsq).
    """
    cdef CompsetState csst = state.cs_states[idx]
    cdef int num_statevars = spec.num_statevars
    cdef int num_components = spec.num_components
    cdef int num_chempots = spec.free_chemical_potential_indices.shape[0]
    cdef int num_compsets = state.free_stable_compset_indices.shape[0]
    cdef int i, j, comp_idx
    cdef double term, moles
    cdef double weight = 0
    cdef double magnitude = 0
    cdef bint configuration_matters = False
    for comp_idx in range(num_components):
        term = (coefficients[comp_idx] - value) * csst.masses[comp_idx]
        weight += term
        magnitude += fabs(term)
    if fabs(weight) > 8 * DBL_EPSILON * magnitude:
        for i in range(num_compsets):
            if state.free_stable_compset_indices[i] == idx:
                out_row[num_chempots + i] += per_amount * weight
    for j in range(csst.c_G.shape[0]):
        weight = magnitude = 0
        for comp_idx in range(num_components):
            moles = csst.mass_jac[comp_idx, num_statevars + j]
            weight += (coefficients[comp_idx] - value) * csst.free_mass_jac[comp_idx, j]
            magnitude += fabs(coefficients[comp_idx] - value) * (fabs(moles) + fabs(moles - csst.free_mass_jac[comp_idx, j]))
        configuration_matters = configuration_matters or fabs(weight) > 8 * DBL_EPSILON * magnitude
    for j in range(csst.c_G.shape[0] if configuration_matters else 0):
        weight = 0
        for comp_idx in range(num_components):
            weight += (coefficients[comp_idx] - value) * csst.mass_jac[comp_idx, num_statevars + j]
        weight *= per_amount * state.phase_amt[idx]
        for i in range(num_chempots):
            out_row[i] += weight * csst.c_component[spec.free_chemical_potential_indices[i], j]
        for i in range(spec.free_statevar_indices.shape[0]):
            out_row[num_chempots + num_compsets + i] += weight * csst.c_statevars[j, spec.free_statevar_indices[i]]
        out_rhs[0] -= weight * csst.c_G[j]
        for i in range(spec.fixed_chemical_potential_indices.shape[0]):
            comp_idx = spec.fixed_chemical_potential_indices[i]
            out_rhs[0] -= weight * state.chemical_potentials[comp_idx] * csst.c_component[comp_idx, j]


cdef void fill_equilibrium_system(double[::1,:] equilibrium_matrix, double[::1] equilibrium_rhs,
                                  SystemSpecification spec, SystemState state,
                                  double[:, ::1] mole_fraction_coefficients, double[::1] mole_fraction_rhs):
    cdef int i, idx, comp_idx, cond_idx
    cdef CompsetState csst
    cdef int num_components = state.chemical_potentials.shape[0]
    cdef int num_free = state.free_stable_compset_indices.shape[0]
    cdef int num_stable = num_free + spec.fixed_stable_compset_indices.shape[0]
    cdef int num_fractions = mole_fraction_rhs.shape[0]
    cdef int num_amounts = spec.prescribed_mole_amount_rhs.shape[0]
    cdef int row = num_stable
    cdef double value

    # Rows of the stable composition sets. The free composition sets come first, then the composition sets with a fixed
    # amount (Eq. 60, Sundman et al 2015).
    for i in range(num_stable):
        idx = state.free_stable_compset_indices[i] if i < num_free else spec.fixed_stable_compset_indices[i - num_free]
        csst = state.cs_states[idx]
        # Each stable composition set is on the hyperplane
        write_row_stable_phase(equilibrium_matrix[i, :], &equilibrium_rhs[i], spec.free_chemical_potential_indices,
                               state.free_stable_compset_indices, spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                               state.chemical_potentials, csst.masses, csst.grad, csst.energy)
        # The terms of each stable composition set in the rows of the prescribed combinations of mole fractions and
        # moles
        for cond_idx in range(num_fractions):
            value = 0
            for comp_idx in range(num_components):
                value += mole_fraction_coefficients[cond_idx, comp_idx] * state.mole_fractions[comp_idx]
            write_row_prescribed_moles(equilibrium_matrix[row + cond_idx, :], &equilibrium_rhs[row + cond_idx],
                                       &mole_fraction_coefficients[cond_idx, 0], value, 1 / state.system_amount, spec, state, idx)
        for cond_idx in range(num_amounts):
            write_row_prescribed_moles(equilibrium_matrix[row + num_fractions + cond_idx, :],
                                       &equilibrium_rhs[row + num_fractions + cond_idx],
                                       &spec.prescribed_mole_amount_coefficients[cond_idx, 0], 0, 1, spec, state, idx)
    # The right-hand side of each combination is the prescribed value minus the current value
    for cond_idx in range(num_fractions):
        value = -mole_fraction_rhs[cond_idx]
        for comp_idx in range(num_components):
            value += mole_fraction_coefficients[cond_idx, comp_idx] * state.mole_fractions[comp_idx]
        equilibrium_rhs[row + cond_idx] -= value
    row += num_fractions
    for cond_idx in range(num_amounts):
        value = -spec.prescribed_mole_amount_rhs[cond_idx]
        for comp_idx in range(num_components):
            value += spec.prescribed_mole_amount_coefficients[cond_idx, comp_idx] * state.mole_fractions[comp_idx] * state.system_amount
        equilibrium_rhs[row + cond_idx] -= value
    row += num_amounts
    # Rows of the prescribed combinations of chemical potentials, which are the chemical potentials of components of
    # several elements
    for cond_idx in range(spec.fixed_chempot_rhs.shape[0]):
        equilibrium_rhs[row + cond_idx] = spec.fixed_chempot_rhs[cond_idx]
        for i in range(spec.free_chemical_potential_indices.shape[0]):
            equilibrium_matrix[row + cond_idx, i] = spec.fixed_chempot_coefs[cond_idx, spec.free_chemical_potential_indices[i]]
        for i in range(spec.fixed_chemical_potential_indices.shape[0]):
            comp_idx = spec.fixed_chemical_potential_indices[i]
            equilibrium_rhs[row + cond_idx] -= spec.fixed_chempot_coefs[cond_idx, comp_idx] * state.chemical_potentials[comp_idx]


cdef class SystemSpecification:
    def __init__(self, int num_statevars, int num_components,
                   double[:, ::1] prescribed_mole_amount_coefficients, double[::1] prescribed_mole_amount_rhs,
                   double[::1] initial_chemical_potentials, double[:, ::1] prescribed_mole_fraction_coefficients,
                   double[::1] prescribed_mole_fraction_rhs, int[::1] free_chemical_potential_indices,
                   int[::1] free_statevar_indices, int[::1] fixed_chemical_potential_indices,
                   int[::1] fixed_statevar_indices, int[::1] fixed_stable_compset_indices,
                   double[:, ::1] fixed_chempot_coefs=None, double[::1] fixed_chempot_rhs=None,
                   tuple condition_names=(), int[::1] absent_element_indices=None, bint debugging_output=False):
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
        # Prescribed linear combinations of the moles of the components and of their chemical potentials. The sum of the
        # moles of all components is the moles of the system.
        self.prescribed_mole_amount_coefficients = prescribed_mole_amount_coefficients
        self.prescribed_mole_amount_rhs = prescribed_mole_amount_rhs
        self.fixed_chempot_coefs = np.zeros((0, num_components)) if fixed_chempot_coefs is None else fixed_chempot_coefs
        self.fixed_chempot_rhs = np.zeros(0) if fixed_chempot_rhs is None else fixed_chempot_rhs
        self.initial_chemical_potentials = initial_chemical_potentials
        self.prescribed_mole_fraction_coefficients = prescribed_mole_fraction_coefficients
        self.prescribed_mole_fraction_rhs = prescribed_mole_fraction_rhs
        # The names of the conditions of the condition rows of the equilibrium system. The rows of the prescribed
        # fractions are first, then the rows of the prescribed amounts, then the rows of the prescribed combinations of
        # chemical potentials.
        self.condition_names = condition_names
        # The elements that only components with no amount have (ConditionRows). Their chemical potentials are fixed.
        self.absent_element_indices = np.zeros(0, dtype=np.int32) if absent_element_indices is None \
            else absent_element_indices
        self.free_chemical_potential_indices = free_chemical_potential_indices
        self.free_statevar_indices = free_statevar_indices
        self.fixed_chemical_potential_indices = fixed_chemical_potential_indices
        self.fixed_statevar_indices = fixed_statevar_indices
        self.fixed_stable_compset_indices = fixed_stable_compset_indices
        # By the Gibbs phase rule, each stable composition set fixes one free potential
        self.max_num_free_stable_phases = len(free_chemical_potential_indices) + len(free_statevar_indices) \
            - len(fixed_stable_compset_indices) - self.fixed_chempot_rhs.shape[0]
        self.debugging_output = debugging_output
        # If the mole fractions of all components but one are prescribed, the Newton steps use the balance of that
        # dependent component in place of the balance of the component with the largest prescribed fraction. Then the
        # balance of a dilute dependent component has its own relative precision, and the largest fraction follows from
        # the other fractions to the same relative precision.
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
        # The elements with a fixed chemical potential must be absent. A present element with a prescribed chemical
        # potential has a free mole fraction, so the dependent component does not have 1 - total.
        mole_fractions = mole_fractions and \
            fixed_chemical_potential_indices.shape[0] == self.absent_element_indices.shape[0]
        if 0 < num_rows == free_chemical_potential_indices.shape[0] - 1 and num_dependent == 1 and mole_fractions \
                and self.fixed_chempot_rhs.shape[0] == 0 and 1 - total < prescribed_mole_fraction_rhs[largest_row]:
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
                np.array(self.fixed_chempot_coefs), np.array(self.fixed_chempot_rhs), self.condition_names,
                np.array(self.absent_element_indices))
    def __setstate__(self, state):
        self.__init__(*state)

    cpdef bint check_convergence(self, SystemState state):
        """
        Whether the state meets the equilibrium conditions within the tolerances. The tests are on the residuals of the
        state (solve_state). The prescribed amounts are met, each stable composition set is on the hyperplane of the
        chemical potentials, and each stable composition set is in internal equilibrium with the chemical potentials.
        """
        cdef bint mass_residuals_converged = amounts_met(self, state)
        cdef bint components_present = True
        cdef CompsetState csst
        cdef int idx, cs_idx, i, k
        cdef double potential
        # A site fraction at its lower limit stands for none of its constituent. The contribution of that site fraction
        # to the distance of its composition set from the hyperplane is the limit times the chemical potential of the
        # constituent. That contribution must be smaller than ALLOWED_PHASE_RESIDUAL. If it is not, the composition set
        # is on the hyperplane only through a constituent that it does not have, for example 1e-14 times a chemical
        # potential of -1e13 J/mol. A combination of the chemical potentials that no constituent has, such as the charge
        # of a salt, cancels in the chemical potential of a constituent.
        for idx in range(state.stable_compset_indices.shape[0]):
            cs_idx = state.stable_compset_indices[idx]
            csst = state.cs_states[cs_idx]
            for k in range(csst.mass_jac.shape[1] - self.num_statevars):
                if at_lower_limit(state.dof[cs_idx, self.num_statevars + k]):
                    potential = 0
                    for i in range(self.free_chemical_potential_indices.shape[0]):
                        potential += state.chemical_potentials[self.free_chemical_potential_indices[i]] * \
                            csst.mass_jac[self.free_chemical_potential_indices[i], self.num_statevars + k]
                    components_present = components_present and \
                        state.dof[cs_idx, self.num_statevars + k] * fabs(potential) < ALLOWED_PHASE_RESIDUAL
        if self.debugging_output:
            print(
                f"largest internal site fraction step={state.largest_internal_step} (passing={state.largest_internal_step < NEWTON_RTOL})\n" \
                f"largest phase residual             ={state.largest_phase_residual} (passing={state.largest_phase_residual < ALLOWED_PHASE_RESIDUAL})\n" \
                f"mole fractions                     ={np.asarray(state.mole_fractions)} (passing={mass_residuals_converged})\n" \
                f"constituents at the lower limit add nothing: {components_present}"
                )
        return (
            (state.largest_internal_step < NEWTON_RTOL) and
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
            # If there are more free stable composition sets than the Gibbs phase rule allows, the composition set with
            # the least amount starts as metastable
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
    cdef double[:,::1] free_mass_jac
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
        self.free_mass_jac = np.zeros((num_components, num_dof))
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
                np.array(self.ipiv, dtype=np.int32), np.array(self.free_mass_jac))
    def __setstate__(self, state):
        (self.energy, self.grad, self.hess, self.phase_matrix, self.full_e_matrix,
         self.masses, self.mass_jac, self.c_G, self.c_statevars,
         self.c_component, self.moles_normalization, self.constraints, self.moles_normalization_grad,
         self.ipiv, self.free_mass_jac) = state

    @cython.boundscheck(False)
    cdef void evaluate_constraints(self, CompositionSet compset, double[::1] x):
        "Residuals of the internal constraints, then of the phase-local conditions."
        cdef int num_internal_cons = compset.phase_record.num_internal_cons
        self.constraints[:] = 0
        compset.phase_record.internal_cons_func(self.constraints, x)
        if compset.num_phase_local_conditions > 0:
            compset.phase_record.phase_local_cons_func(self.constraints[num_internal_cons:], x, compset.phase_local_cons_func)

    @cython.boundscheck(False)
    cdef int independent_constraints(self, int num_dof, bint drop) noexcept nogil:
        """
        Write orthonormal directions of the constraints to constraint_basis, by Gram-Schmidt on the rows of the
        constraint Jacobian in the phase matrix. A row that depends on the rows before it gives no direction. The
        projection leaves only the rounding error of such a row, much less than sqrt(DBL_EPSILON) of its length. The
        rows have small integer coefficients, so that an independent row keeps much more of its length. With
        `drop`, such a row leaves the phase matrix, because the constituents in the phase matrix cannot satisfy that
        constraint independently. An example is the charge balance of a sublattice model with one constituent on each
        sublattice. Returns the number of independent constraints.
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
            if norm <= DBL_EPSILON * initial_norm:
                self.constraint_basis[row, :] = 0
                num_left -= 1
                if drop:
                    self.phase_matrix[num_dof + row, :] = 0
                    self.phase_matrix[:, num_dof + row] = 0
                    self.phase_matrix[num_dof + row, num_dof + row] = -1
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
                       const int[::1] absent_elements, bint curvature_correction):
        """
        Compute the energy, moles, derivatives and inverse phase matrix at x (state variables, then site fractions).
        The constituents that hold one of the absent_elements go to the lower limit.
        Newton steps need curvature_correction, so that the steps go down (invert_phase_matrix). Derivatives at a
        solution need the exact inverse.
        """
        cdef int num_statevars = compset.phase_record.num_statevars
        cdef int num_components = chemical_potentials.shape[0]
        cdef int num_phase_dof = compset.phase_record.phase_dof
        cdef int comp_idx, i, j, k, statevar_idx
        cdef int num_constituents = num_phase_dof  # in the phase matrix
        cdef int num_constraints = self.phase_matrix.shape[0] - num_phase_dof
        cdef double step, projection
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
        # The moles that each constituent adds, without the part along the gradients of the constraints. No step of the
        # site fractions has a part along those gradients.
        self.independent_constraints(num_phase_dof, False)
        for comp_idx in range(num_components):
            for i in range(num_phase_dof):
                self.free_mass_jac[comp_idx, i] = self.mass_jac[comp_idx, num_statevars + i]
            for j in range(self.constraint_basis.shape[0]):
                projection = 0
                for i in range(num_phase_dof):
                    projection += self.constraint_basis[j, i] * self.mass_jac[comp_idx, num_statevars + i]
                for i in range(num_phase_dof):
                    self.free_mass_jac[comp_idx, i] -= projection * self.constraint_basis[j, i]
        # The gradient of G - mu.N in the site fractions goes to c_G, and the sum of the magnitudes of its terms goes to
        # gradient_scale. c_G is filled again below.
        for i in range(num_phase_dof):
            self.c_G[i] = self.grad[num_statevars + i]
            self.gradient_scale[i] = fabs(self.grad[num_statevars + i])
            for comp_idx in range(num_components):
                self.c_G[i] -= chemical_potentials[comp_idx] * self.mass_jac[comp_idx, num_statevars + i]
                self.gradient_scale[i] += fabs(chemical_potentials[comp_idx] * self.mass_jac[comp_idx, num_statevars + i])
        # The constituents of an absent element are not part of the phase matrix. They do not change the steps of the
        # other constituents.
        for i in range(num_phase_dof):
            for k in range(absent_elements.shape[0]):
                if compset.phase_record.constituent_holds_element[i, absent_elements[k]]:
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
        # The constituents of an absent element go to the lower limit
        for k in range(absent_elements.shape[0]):
            for i in range(num_phase_dof):
                if compset.phase_record.constituent_holds_element[i, absent_elements[k]]:
                        self.c_G[i] = x[num_statevars + i] * log(MIN_SITE_FRACTION / x[num_statevars + i])
                        self.c_statevars[i, :] = 0
                        self.c_component[:, i] = 0
        # A site fraction at its lower limit stays at the limit if the constituent is held (invert_with_lower_limits) or
        # if the step with the other constituents would lower it. Then its step is only its response to a change of the
        # chemical potentials.
        for i in range(num_phase_dof):
            if at_lower_limit(x[num_statevars + i]):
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
        Invert the phase matrix (invert_phase_matrix) without the constituents that are held at their lower limit
        (`held`). c_G has the gradient of G - mu.N in the site fractions.

        A constituent at the limit is held if the step of all constituents at these chemical potentials would take that
        constituent below the limit. The other constituents must not use a decrease that cannot occur, for example the
        charge that the held constituent would give up. A held constituent keeps its own curvature, so a change of the
        chemical potentials still moves it. A held constituent is released if its gradient, with the curvature and the
        multipliers of the step of the other constituents, is negative. Next to constituents that would go far below the
        limit, a constituent that must increase can have a step that lowers it. Both tests are done again after each
        change, up to once for each constituent at the limit.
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
            num_at_limit += at_lower_limit(y[k])
        if num_at_limit > 0:
            self.free_phase_matrix[:, :] = self.phase_matrix
        for attempt in range(2 * num_at_limit + 1):
            if num_constituents < num_dof or num_held > 0:
                num_constraints = self.independent_constraints(num_dof, True)
            self.has_negative_curvature = invert_phase_matrix(
                self.full_e_matrix, self.phase_matrix, y, &self.ipiv[0], curvature_correction, self.negative_curvature_step,
                self.c_G, num_constituents - num_held <= num_constraints)
            if num_at_limit == 0:
                break
            # The step at these chemical potentials, and the multipliers of the constraints for that step
            for i in range(size):
                self.limit_step[i] = 0
                for j in range(num_dof):
                    self.limit_step[i] -= self.full_e_matrix[i, j] * self.c_G[j]
                for j in range(size - num_dof):
                    self.limit_step[i] -= self.full_e_matrix[i, num_dof + j] * self.constraints[j]
            changed = False
            for k in range(num_dof):
                if at_lower_limit(y[k]) and not self.held[k] and self.free_phase_matrix[k, k] > 0 and self.limit_step[k] < 0:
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
                            # Released, and not held again in this evaluation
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
        cdef bint linear_moles = True
        cdef int rank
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
            # A step changes a site fraction by a factor (step_site_fractions), so a site fraction must start above zero
            for i in range(spec.num_statevars, compset.dof.shape[0]):
                if not self.dof[idx, i] > 0:
                    self.dof[idx, i] = MIN_SITE_FRACTION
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
            # The driving force of a composition set outside the equilibrium needs its energy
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
            linear_moles = linear_moles and compset.phase_record.linear_moles
        # Start from the hyperplane through the composition sets. The solver changes the chemical potentials only as
        # much as the equilibrium needs. Where the solver leaves a chemical potential undetermined, the chemical
        # potential stays near this start. A component that is dilute in each composition set does not tilt the
        # hyperplane.
        if finite and num_free > 0:
            points = None if linear_moles else np.array(compositions)
            rank = lstsq(&compositions[0, 0], num_rows, num_free, &energies[0], sqrt(DBL_EPSILON), False)
            for i in range(num_free):
                self.chemical_potentials[spec.free_chemical_potential_indices[i]] = energies[i]
            # The step of a composition set whose moles are not linear in its site fractions depends on the starting
            # chemical potentials, because the curvature of the moles times the chemical potentials is part of its phase
            # matrix (compute_phase_matrix)
            if rank < num_free and not linear_moles:
                self.tangent_hyperplane(spec, points, rank)

    cdef void tangent_hyperplane(self, SystemSpecification spec, object points, int rank):
        """
        Set the chemical potentials if the composition sets are too few for one hyperplane through them. `points` has
        the rows of the composition sets in the free chemical potentials, with rank `rank`, and chemical_potentials has
        the hyperplane of least norm through them. Of all hyperplanes through the points, take the hyperplane that the
        composition sets are nearest to internal equilibrium with. For the state of an equilibrium, that hyperplane has
        the chemical potentials of the equilibrium.

        In internal equilibrium, the gradient of G - mu.N of a composition set is along the gradients of its
        constraints. Constituents at the lower limit are not part of that test, because they need not be stationary. The
        least squares are in the natural metric of the site fractions, sqrt(y). Where the gradients do not determine a
        direction, for example the chemical potential of a component that no composition set can take up, the hyperplane
        of least norm stays.
        """
        cdef CompositionSet compset
        cdef CompsetState csst
        cdef double[::1] x
        cdef int idx, i
        cdef int num_statevars = spec.num_statevars
        free = np.asarray(spec.free_chemical_potential_indices)
        open_directions = np.linalg.svd(points)[2][rank:].T
        of_potentials, of_multipliers, gradients = [], [], []
        for idx in range(len(self.compsets)):
            compset = self.compsets[idx]
            csst = self.cs_states[idx]
            x = self.dof[idx, :compset.dof.shape[0]]
            compset.phase_record.formulagrad(csst.grad, x)
            compset.phase_record.formulamoles_jac(csst.mass_jac, x)
            compset.phase_record.internal_cons_jac(csst.cons_jac_tmp, x)
            if compset.num_phase_local_conditions > 0:
                compset.phase_record.phase_local_cons_jac(csst.phase_local_jac_tmp, x, compset.phase_local_cons_jac)
            y = np.asarray(x)[num_statevars:]
            metric = np.array([0.0 if at_lower_limit(value) else sqrt(value) for value in y])[:, np.newaxis]
            moles = np.asarray(csst.mass_jac)[:, num_statevars:]
            constraints = np.concatenate([csst.cons_jac_tmp, csst.phase_local_jac_tmp])[:, num_statevars:]
            of_potentials.append(metric * (moles[free].T @ open_directions))
            of_multipliers.append(metric * constraints.T)
            gradients.append(metric[:, 0] * (np.asarray(csst.grad)[num_statevars:] - np.asarray(self.chemical_potentials) @ moles))
        # The unknowns are the change of the hyperplane along the open directions and the multipliers of the constraints
        # of each composition set
        matrix = np.hstack([np.concatenate(of_potentials), block_diag(*of_multipliers)])
        solution = np.linalg.lstsq(matrix, np.concatenate(gradients), rcond=sqrt(DBL_EPSILON))[0]
        change = open_directions @ solution[:open_directions.shape[1]]
        for i in range(free.shape[0]):
            self.chemical_potentials[free[i]] += change[i]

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
        # The brackets of the state variables (bracket_state_variables) are from other composition sets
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
            csst.evaluate(compset, x, self.chemical_potentials, spec.absent_element_indices, curvature_correction)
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

cpdef fixed_condition_row_differential(SystemSpecification spec, SystemState state, int target_row_index):
    """
    Differentials for a unit change of the right-hand side of a condition row, which is a prescribed combination of
    mole fractions, of moles or of chemical potentials. target_row_index is the row of the condition in
    SystemSpecification.condition_names, or -1 for a condition that is not a row.
    """
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln, delta_chemical_potentials, delta_statevars, delta_phase_amounts
    cdef int num_stable_phases = state.free_stable_compset_indices.shape[0]
    cdef int num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    cdef int chempot_idx, statevar_idx, cs_idx, i
    if target_row_index < 0 or target_row_index >= len(spec.condition_names):
        if spec.absent_element_indices.shape[0] > 0:
            # The fraction is of an absent component (Conditions.without_absent_components). On that edge of the
            # composition space, no derivative along a composition exists.
            return np.full(spec.num_components, np.nan), np.full(spec.num_statevars, np.nan), np.full(len(state.compsets), np.nan)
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
    Shorten the solution of the equilibrium system where the step of a free state variable would leave its bracket, and
    set whether the free state variables are resolved (state.statevars_resolved).

    The energies jump at the breakpoints of their functions of the state variables, for example by 1e-3 J/mol at the
    melting point of an element in the unary data. Where the composition sets would come onto one hyperplane at such a
    jump, for example where an element melts next to a compound, no state has the composition sets on one hyperplane,
    and the step from either side leads to the other side. The bracket of a state variable is the last state from which
    its step pointed up and the last state from which its step pointed down. A step back to the other end of the
    bracket, or beyond that end, goes half way, or onto that end if the end is within NEWTON_RTOL. If the step from
    that end points back, the jump is between the two ends. Then the state variable is resolved and does not change
    (solve_state). If the step continues, that end was out of date.

    A step that changes no energy by more than ALLOWED_PHASE_RESIDUAL is the rounding error of a state variable that
    has converged, not a step across a jump. Such steps point back and forth too, while the rest of the state can
    still be far from the equilibrium. They have no bracket.
    """
    cdef int offset = spec.free_chemical_potential_indices.shape[0] + state.free_stable_compset_indices.shape[0]
    cdef int i, k, idx
    cdef double value, delta, other
    cdef double fraction = 1
    cdef bint toward, near, changes_energies
    cdef CompsetState csst
    if state.statevars_resolved:
        return
    state.statevars_resolved = spec.free_statevar_indices.shape[0] > 0
    for i in range(spec.free_statevar_indices.shape[0]):
        idx = spec.free_statevar_indices[i]
        value = state.dof[0, idx]
        delta = equilibrium_soln[offset + i]
        changes_energies = False
        for k in range(state.stable_compset_indices.shape[0]):
            csst = state.cs_states[state.stable_compset_indices[k]]
            changes_energies = changes_energies or fabs(csst.grad[idx] * delta) > ALLOWED_PHASE_RESIDUAL
        if not changes_energies:
            state.statevars_resolved = False
            continue
        if delta > 0:
            state.statevar_below[idx] = value
            other = state.statevar_above[idx]
        else:
            state.statevar_above[idx] = value
            other = state.statevar_below[idx]
        toward = (other - value) * delta > 0
        near = fabs(other - value) <= NEWTON_RTOL * fabs(value)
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

    # The system is written for the chemical potentials. The solve is for the changes of the chemical potentials, so
    # that the error of the solve is relative to the step. Relative to chemical potentials of 1e5 J/mol, the error of
    # the phase amounts would stay above the mass tolerance.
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
    # The last rows are the residuals of the prescribed combinations of chemical potentials
    for row in range(size - spec.fixed_chempot_rhs.shape[0], size):
        state.largest_phase_residual = fmax(state.largest_phase_residual, fabs(equilibrium_soln[row]))

    if spec.debugging_output:
        print(f"equilibrium matrix:\n{np.asarray(equilibrium_matrix)}")
        print(f"equilibrium rhs: {np.asarray(equilibrium_soln)}")

    # The changes of the free chemical potentials in units of POTENTIAL_SCALE
    for i in range(spec.free_chemical_potential_indices.shape[0]):
        for row in range(size):
            equilibrium_matrix[row, i] *= POTENTIAL_SCALE
    for row in range(num_phase_rows):
        state.unreached_distances[row] = equilibrium_soln[row]
        for i in range(size):
            state._phase_rows[row, i] = equilibrium_matrix[row, i]
    rank = lstsq(&equilibrium_matrix[0,0], size, size, &equilibrium_soln[0], size * DBL_EPSILON)
    # The distances that the solution does not remove. They are only rounding error unless the solve dropped a direction
    # of the system. If the solve dropped a direction, the composition sets cannot all be on one hyperplane.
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
    cannot cross zero. An increase is y * (1 + delta), which is the Newton step. With exponential_growth, an increase is
    y * exp(delta) too. That is the Newton step in ln(y), which is exact for an ideal solution at fixed chemical
    potentials and takes a constituent away from the lower limit in a few steps. Then Gauss-Newton steps in the metric
    of the site fractions restore the constraints, which are linear in y. For a site fraction balance, such a step
    divides the site fractions of the sublattice by their sum.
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
            y[k] = csst.previous_y[k] * exp(delta)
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
    G - mu.N per formula unit, which is negative when the composition set is below the hyperplane of the chemical
    potentials. `resolution` receives the rounding error of the difference. Near the hyperplane the difference is small
    relative to its terms.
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
    Whether each sublattice holds more vacancies than atoms. Such a configuration is the pure vacancy endmember with a
    dilute solution of atoms in it. The grid does not include that endmember (calculate), and the configuration is not a
    phase.

    If the endmember has no energy of its own, G(VA:VA) = 0, the dilute lattice gas in it is RT per mole of atoms below
    each hyperplane and cannot be on a hyperplane. There the Gibbs energy has no lower bound.
    """
    cdef int sublattice_idx, k
    cdef double vacancies
    for sublattice_idx in range(phase_record.constituent_is_vacancy.shape[1]):
        vacancies = 0
        for k in range(phase_record.phase_dof):
            vacancies += phase_record.constituent_is_vacancy[k, sublattice_idx] * site_fractions[k]
        if vacancies <= 0.5:
            return False
    return True


@cython.boundscheck(False)
cdef double refine_site_fractions(CompsetState csst, CompositionSet compset, double[::1] x,
                                  double[::1] chemical_potentials, const int[::1] absent_elements):
    """
    Minimize G - mu.N of a composition set over its site fractions at fixed chemical potentials and state variables. x
    has the state variables, then the site fractions. The constituents of the absent_elements stay at the lower limit.
    Returns the driving force per mole of atoms at the minimum.

    Newton steps with the curvature correction, in ln(y) (step_site_fractions) and with a backtracking line search, go
    down to a minimum. At a stationary point with negative curvature, for example the disordered state of an ordered
    phase from a symmetric start, a step along the negative curvature leaves the stationary point. A step into the
    vacant lattice (is_vacant_lattice) stops the minimization, because from there the phase has no minimum that holds
    atoms.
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
    # The line search along the Newton step stops at this fraction of the Newton step
    cdef double SMALLEST_STEP = 1e-10
    # The first step along the direction of negative curvature changes a site fraction by this amount
    cdef double NEGATIVE_CURVATURE_STEP = 0.1
    csst.evaluate(compset, x, chemical_potentials, absent_elements, True)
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
        if largest_relative_step(csst, y) > NEWTON_RTOL:
            # Near the minimum, the decrease of a step can be smaller than the resolution of the energy. A step within
            # that resolution is accepted.
            step_size = 1
            while step_size > SMALLEST_STEP and not descended:
                feasible = step_site_fractions(compset, csst, x, step_size, True)
                if is_vacant_lattice(compset.phase_record, y):
                    break
                csst.evaluate(compset, x, chemical_potentials, absent_elements, True)
                trial_energy = free_energy(csst, chemical_potentials, &resolution)
                descended = feasible and trial_energy <= energy + SUFFICIENT_DECREASE * step_size * slope + resolution
                step_size *= BACKTRACKING_FACTOR
        elif csst.has_negative_curvature:
            # A step either way along the direction of most negative curvature. The steps stop where they change no
            # site fraction by more than NEWTON_RTOL.
            largest_step = 0
            for k in range(num_dof):
                largest_step = fmax(largest_step, fabs(csst.negative_curvature_step[k]))
            for attempt in range(2):
                step_size = NEGATIVE_CURVATURE_STEP / largest_step
                for k in range(num_dof):
                    csst.delta_y[k] = (1 - 2 * attempt) * csst.negative_curvature_step[k]
                while step_size * largest_step > NEWTON_RTOL and not descended:
                    feasible = step_site_fractions(compset, csst, x, step_size, False)
                    if is_vacant_lattice(compset.phase_record, y):
                        break
                    csst.evaluate(compset, x, chemical_potentials, absent_elements, True)
                    trial_energy = free_energy(csst, chemical_potentials, &resolution)
                    descended = feasible and trial_energy < energy - resolution
                    step_size *= BACKTRACKING_FACTOR
                if descended:
                    break
        if not descended:
            y[:] = csst.previous_y
            csst.evaluate(compset, x, chemical_potentials, absent_elements, True)
            break
        energy = trial_energy
    return -free_energy(csst, chemical_potentials, &resolution) / csst.moles_normalization


cpdef double refine(CompositionSet compset, double[::1] chemical_potentials, const int[::1] absent_elements,
                    CompsetState work=None):
    """
    Minimize the Gibbs energy of a composition set over its site fractions at fixed chemical potentials and state
    variables, and return the driving force per mole of atoms. The constituents of the absent_elements
    (ConditionRows.absent_element_indices) stay at the lower limit. The function changes the composition set. The
    driving force is positive when the minimum is below the hyperplane of the chemical potentials. `work` can be used
    again for other composition sets of the phase.
    """
    cdef int num_statevars = compset.phase_record.num_statevars
    cdef double[::1] x = compset.dof
    cdef double driving_force
    if work is None:
        work = CompsetState(compset)
    driving_force = refine_site_fractions(work, compset, x, chemical_potentials, absent_elements)
    compset.update(x[num_statevars:], compset.NP, x[:num_statevars])
    return driving_force


@cython.boundscheck(False)
cdef double largest_relative_step(CompsetState csst, double[::1] y) noexcept nogil:
    """
    Largest step of a site fraction (csst.delta_y) relative to the site fraction. The relative steps count down to the
    resolution of the constraints (MIN_SITE_FRACTION). Thus the noise of a dilute constituent that balances charge or
    mass does not count.

    A step within the rounding error of its own computation does not count either. The step is the inverse phase matrix
    times the gradient of G - mu.N, and that gradient is the difference of two terms that nearly cancel, the gradient of
    G and the gradient of mu.N (Eq. 43 of Sundman 2015). Along a nearly flat direction the inverse is large, and the
    product of the inverse with the rounding error of those terms is large too. For example, the cations of an ionic
    liquid with almost no cation sites move by 1e-6 of their site fractions at each iteration without a driving force.
    """
    cdef int num_dof = y.shape[0]
    cdef int j, k
    cdef double largest = 0
    cdef double step, rounding_error
    for k in range(num_dof):
        step = fabs(csst.delta_y[k]) / (y[k] + MIN_SITE_FRACTION / NEWTON_RTOL)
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
    Compute the Newton step from the solution of the equilibrium system (solve_state), without taking the step. The
    function sets the step size, the changes of the state variables and the changes of the site fractions
    (CompsetState.delta_y), and it updates the chemical potentials.

    The step stops where the first phase amount becomes zero. All changes are shortened by the same factor.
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

    The site fraction step of a composition set is a Newton step down its G - mu.N at the new chemical potentials. Where
    the curvature is nearly zero, for example where an ordering starts, the site fraction step can go too far. The step
    is then halved until G - mu.N decreases.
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
        # The composition set that stops the step (compute_step) has no amount left. A remainder is the rounding error
        # of that amount.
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
        # A step that restores the constraints need not go down. With free state variables, the energy before the step
        # is the energy at other state variables.
        descended = slope >= 0 or spec.free_statevar_indices.shape[0] > 0
        step_site_fractions(compset, csst, x, step_size, False)
        while not descended and step_size > 1e-3 * state.step_size:
            csst.evaluate_energy(compset, x)
            descended = free_energy(csst, state.chemical_potentials, &resolution) \
                <= energy + SUFFICIENT_DECREASE * step_size * slope + resolution
            if not descended:
                step_size *= BACKTRACKING_FACTOR
                step_site_fractions(compset, csst, x, step_size, False)


cdef void take_last_step(SystemSpecification spec, SystemState state, double[::1] equilibrium_soln):
    """
    Take the Newton step from a state within the tolerances if the step is small. That step takes the state to the
    rounding error. A step that is not small is the rounding error of the solve where the conditions hardly determine an
    amount or a chemical potential. Then the state stays as check_convergence accepted it.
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
    Remove from the equilibrium the composition set that has no amount left and that the Newton step would decrease the
    most.

    A composition set whose amount becomes zero stays for the next step. If the state then meets the conditions
    (check_convergence), the composition set is stable with zero amount, and its row keeps the chemical potentials on
    its hyperplane. If the state does not meet the conditions and the step would decrease the composition set further,
    the other composition sets can meet the conditions only without that composition set.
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
    Composition sets of a phase that have the same site fractions, for example in a miscibility gap that closed, become
    one composition set. Returns False if one of them is fixed, because then its condition requires a phase that does
    not exist.
    """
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
            if largest_difference < COMP_DIFFERENCE_TOL:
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
        # A mole fraction that the lower limit of the site fractions leaves of a component is zero (Conditions). Such
        # mole fractions do not meet a prescribed amount.
        met = met and fabs(residual) < NEWTON_RTOL * scale \
            and scale > COMPOSITION_RESOLUTION * largest * state.system_amount
    for row_idx in range(spec.prescribed_mole_fraction_rhs.shape[0]):
        residual = -spec.prescribed_mole_fraction_rhs[row_idx]
        scale = 0
        for comp_idx in range(spec.num_components):
            term = spec.prescribed_mole_fraction_coefficients[row_idx, comp_idx] * state.mole_fractions[comp_idx]
            residual += term
            scale += fabs(term)
        met = met and fabs(residual) < NEWTON_RTOL * scale
    return met


@cython.boundscheck(False)
cdef void release_unneeded_amounts(SystemSpecification spec, SystemState state):
    """
    Composition sets that the conditions do not need get zero amount. Take the composition set with the least amount. If
    the other composition sets can meet the prescribed amounts without it, the conditions cannot distinguish its amount
    from zero, or do not determine its amount. Examples are 1e-10 of a neighbour of a stoichiometric phase whose
    composition is given to ten digits, and two composition sets of one composition, such as the two orderings of a
    phase with equivalent sublattices. The composition set stays in the equilibrium with zero amount, and its row keeps
    the chemical potentials on its hyperplane.

    The conditions are linear in the amounts N of the composition sets, with their moles M per formula unit. For a
    prescribed combination of the moles n of the components, c.n = rhs, the row is sum(N c.M) = rhs. The moles of the
    system are such a combination. For a prescribed combination of the mole fractions, c.x = rhs, the row is sum(N (c.M
    - rhs sum(M))) = 0.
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
        # The columns of the other composition sets, and the parts of the prescribed amounts that the composition sets
        # with fixed amounts hold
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
                        # The term cancels to rounding error for a composition set at the prescribed composition
                        term = 0
                if j < len(others):
                    matrix[row + j * num_rows] = term
                else:
                    amounts[row] -= state.phase_amt[idx] * term
        # Scale each row by the magnitudes of the terms of its condition, as amounts_met does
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
    Scale the amounts of the free composition sets so that the system has its prescribed amount to rounding error. The
    prescribed amount is the first of the prescribed amounts. amounts_met accepts amounts to half the digits, and
    take_last_step does not always take the Newton step that gives the remaining digits. The amount of the system is
    only a scale, so no other property changes with it.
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
    Return the composition set of `stable` that the entering composition set replaces, or -1 if no composition set
    leaves. By the simplex ratio test, the leaving composition set is the first whose amount becomes zero as the
    entering composition set grows under the prescribed amounts and compositions. The prescribed amounts and
    compositions are rows of the equilibrium system, and the columns of these rows for the phase amounts give the change
    of each stable amount. The amounts move to the pivot, where the leaving amount becomes zero, so that no amount is
    lost.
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
    If the solution of the equilibrium system leaves stable composition sets off the hyperplane, the composition sets
    cannot all be on one hyperplane. Their compositions are linearly dependent, and their energies do not agree with
    that dependence. An example is two composition sets of one composition, as when two phases of a database describe
    the same phase. The composition set that is furthest below the hyperplane then grows, and the other composition sets
    decrease, until one of them has no amount and leaves the equilibrium (ratio_test). Returns whether a composition set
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
    Add the metastable composition set with the largest driving force to the equilibrium, with zero amount. At the limit
    of the Gibbs phase rule, it replaces the stable composition set that the simplex ratio test selects (ratio_test).

    At convergence (`refined`), each metastable composition set is first minimized at the chemical potentials
    (refine_site_fractions). Between steps, the configurations are tested as they are. Thus a composition set whose
    amount became zero during the iterations comes back when the hyperplane moves above it. Without that composition
    set, the other composition sets possibly cannot meet the conditions.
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
        # The energies of the metastable configurations are at other state variables
        return False
    for idx in range(len(state.compsets)):
        compset = state.compsets[idx]
        if idx in state.stable_compset_indices or state.times_compset_added[idx] >= MAX_TIMES_COMPSET_ADDED:
            continue
        csst = state.cs_states[idx]
        if refined:
            x = state.dof[idx, :compset.dof.shape[0]]
            driving_force = refine_site_fractions(csst, compset, x, state.chemical_potentials,
                                                  spec.absent_element_indices)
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
