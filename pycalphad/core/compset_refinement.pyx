"One composition set at fixed chemical potentials: its phase matrix, Newton steps and minimization (refine)."
cimport cython
import threading
import numpy as np
cimport numpy as np
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.phase_rec cimport PhaseRecord
cimport scipy.linalg.cython_lapack as cython_lapack
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
from libc.math cimport isnan, sqrt, fabs, fmax, fmin, exp, log, INFINITY
from libc.float cimport DBL_EPSILON
from pycalphad.core.problem cimport EquilibriumProblem, PhaseConditions
from pycalphad.core.linalg cimport lstsq, solve_positive_definite, num_negative_eigenvalues, reflect_negative_curvature
from pycalphad.core.tolerances cimport MIN_SITE_FRACTION, NEWTON_RTOL, BACKTRACKING_FACTOR, SUFFICIENT_DECREASE, \
    COMPOSITION_RESOLUTION


@cython.boundscheck(False)
cdef bint has_nan(double[:, ::1] matrix) noexcept nogil:
    cdef int i, j
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if isnan(matrix[i, j]):
                return True
    return False


@cython.boundscheck(False)
cdef void scaled_copy(double* out, double[:, ::1] matrix, double* scale) noexcept nogil:
    cdef int N = matrix.shape[0]
    cdef int i, j
    for i in range(N):
        for j in range(N):
            out[i * N + j] = scale[i] * matrix[i, j] * scale[j]


@cython.boundscheck(False)
cdef bint invert_phase_matrix(double[:, ::1] inverse, double[:, ::1] phase_matrix, double[::1] site_fractions,
                              int* ipiv, bint curvature_correction, double[::1] negative_curvature_step,
                              double[::1] gradient, bint fixed_configuration) noexcept nogil:
    """
    Inverse of the phase matrix K = [[H, J^T], [J, 0]], scaled by diag(sqrt(y), 1), from its Bunch-Kaufman
    factorization. With curvature_correction, the negative curvature of H on the null space of J is reflected first
    (reflect_negative_curvature, with the `gradient` of G - mu.N), so that the Newton steps go down. By Sylvester's law
    of inertia, H has such curvature if K has more negative eigenvalues than J has rows. Returns whether curvature was
    reflected; then negative_curvature_step is the step along the most negative curvature. With fixed_configuration, the
    response of the site fractions is exactly zero and not rounding error.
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
    if has_nan(phase_matrix):
        inverse[:, :] = 0
        return False
    scale = <double*>malloc((N + N * N + lwork) * sizeof(double))
    factor = scale + N
    work = factor + N * N
    for i in range(N):
        scale[i] = sqrt(site_fractions[i]) if i < num_dof else 1.0
    scaled_copy(factor, phase_matrix, scale)
    cython_lapack.dsytrf(&uplo, &N, factor, &N, ipiv, work, &lwork, &info)
    # Constraints that fix the configuration (num_dof <= num_cons) leave no direction to correct
    if curvature_correction and num_dof > num_cons and info == 0 and \
            num_negative_eigenvalues(factor, ipiv, N) > num_cons:
        scaled_copy(factor, phase_matrix, scale)
        for i in range(num_dof):
            work[i] = scale[i] * gradient[i]
        reflect_negative_curvature(factor, num_dof, num_cons, &negative_curvature_step[0], work)
        for i in range(num_dof):
            negative_curvature_step[i] *= scale[i]
        corrected = True
        cython_lapack.dsytrf(&uplo, &N, factor, &N, ipiv, work, &lwork, &info)
    # The columns of the identity are the right-hand sides, because dsytri is inaccurate for a nearly singular K. The
    # inverse is symmetric, so its C order is its Fortran order.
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
cdef void compute_phase_matrix(double[:, ::1] phase_matrix, double[:, ::1] hess, double[:, ::1] constraint_jac,
                               double[:, :, ::1] mass_hess, CompositionSet compset, double[::1] chemical_potentials,
                               double[::1] x) noexcept nogil:
    "Compute the LHS of Eq. 41, Sundman 2015."
    cdef int num_statevars = compset.phase_record.num_statevars
    cdef int num_dof = compset.phase_record.phase_dof
    cdef int el, i, j
    for i in range(num_dof):
        for j in range(num_dof):
            phase_matrix[i, j] = hess[num_statevars + i, num_statevars + j]
    # The moles of an ionic liquid are not linear in its site fractions. Their curvature, times the chemical potentials
    # of the last iteration, is then part of the expansion of G - mu.N (Eq. 37 of Sundman 2015 expands only G).
    if not compset.phase_record.linear_moles:
        compset.phase_record.moles_hessian(&mass_hess[0, 0, 0], &x[0])
        for el in range(chemical_potentials.shape[0]):
            for i in range(num_dof):
                for j in range(num_dof):
                    phase_matrix[i, j] -= chemical_potentials[el] * mass_hess[el, num_statevars + i, num_statevars + j]
    for i in range(constraint_jac.shape[0]):
        for j in range(num_dof):
            phase_matrix[num_dof + i, j] = phase_matrix[j, num_dof + i] = constraint_jac[i, num_statevars + j]


@cython.boundscheck(False)
cdef void compute_free_mass_jac(CompositionSetWork csst, int num_statevars) noexcept nogil:
    """
    The moles that each constituent adds, without the part along the constraints, which no step of the site fractions
    has.
    """
    cdef int el, i, j
    cdef int num_dof = csst.free_mass_jac.shape[1]
    cdef double projection
    for el in range(csst.free_mass_jac.shape[0]):
        for i in range(num_dof):
            csst.free_mass_jac[el, i] = csst.mass_jac[el, num_statevars + i]
        for j in range(csst.constraint_basis.shape[0]):
            projection = 0
            for i in range(num_dof):
                projection += csst.constraint_basis[j, i] * csst.mass_jac[el, num_statevars + i]
            for i in range(num_dof):
                csst.free_mass_jac[el, i] -= projection * csst.constraint_basis[j, i]


@cython.boundscheck(False)
cdef void compute_gradient(CompositionSetWork csst, int num_statevars, double[::1] chemical_potentials) noexcept nogil:
    """
    The gradient of G - mu.N in the site fractions in c_G, and the sum of the magnitudes of its terms in
    gradient_scale.
    """
    cdef int el, i
    for i in range(csst.c_G.shape[0]):
        csst.c_G[i] = csst.grad[num_statevars + i]
        csst.gradient_scale[i] = fabs(csst.grad[num_statevars + i])
        for el in range(chemical_potentials.shape[0]):
            csst.c_G[i] -= chemical_potentials[el] * csst.mass_jac[el, num_statevars + i]
            csst.gradient_scale[i] += fabs(chemical_potentials[el] * csst.mass_jac[el, num_statevars + i])


@cython.boundscheck(False)
cdef void compute_responses(CompositionSetWork csst, int num_statevars) noexcept nogil:
    "The terms of the site fraction step of Eq. 43, Sundman 2015, from the inverse phase matrix, and the moles."
    cdef int num_dof = csst.c_G.shape[0]
    cdef int el, i, j, statevar_idx
    csst.c_G[:] = 0
    csst.c_statevars[:, :] = 0
    csst.c_chempots[:, :] = 0
    csst.moles_normalization = 0
    csst.moles_normalization_grad[:] = 0
    for i in range(num_dof):
        for j in range(num_dof):
            csst.c_G[i] -= csst.full_e_matrix[i, j] * csst.grad[num_statevars + j]
    for i in range(num_dof):
        for j in range(num_dof):
            for statevar_idx in range(num_statevars):
                csst.c_statevars[i, statevar_idx] -= (csst.full_e_matrix[i, j]
                                                      * csst.hess[num_statevars + j, statevar_idx])
    for el in range(csst.c_chempots.shape[0]):
        for i in range(num_dof):
            for j in range(num_dof):
                csst.c_chempots[el, i] += csst.mass_jac[el, num_statevars + j] * csst.full_e_matrix[i, j]
    for el in range(csst.c_chempots.shape[0]):
        csst.moles_normalization += csst.masses[el]
        for i in range(num_dof + num_statevars):
            csst.moles_normalization_grad[i] += csst.mass_jac[el, i]


@cython.boundscheck(False)
cdef void keep_at_lower_limit(CompositionSetWork csst, double[::1] y, double[::1] chemical_potentials) noexcept nogil:
    """
    A site fraction at its lower limit keeps only its response to a change of the chemical potentials if it is held
    (invert_with_lower_limits) or if the step would lower it.
    """
    cdef int num_dof = csst.c_G.shape[0]
    cdef int el, i, j
    cdef double step
    for i in range(num_dof):
        if at_lower_limit(y[i]):
            step = csst.c_G[i]
            for el in range(chemical_potentials.shape[0]):
                step += csst.c_chempots[el, i] * chemical_potentials[el]
            for j in range(csst.constraints.shape[0]):
                step -= csst.full_e_matrix[num_dof + j, i] * csst.constraints[j]
            if csst.held[i] or step < 0:
                csst.c_G[i] -= step


@cython.boundscheck(False)
cdef int without_fixed_constituents(CompositionSetWork csst, PhaseRecord phase_record,
                                     const int[::1] fixed_constituents) noexcept nogil:
    """
    The phase matrix without the constituents that the conditions fix at the lower limit (csst.fixed_constituent), which
    then do not change the steps of the other constituents. Returns the number of the other constituents.
    """
    cdef int i
    cdef int num_constituents = phase_record.phase_dof
    for i in range(phase_record.phase_dof):
        csst.fixed_constituent[i] = fixed_constituents.shape[0] > 0 and fixed_constituents[i]
        if csst.fixed_constituent[i]:
            csst.phase_matrix[i, :] = 0
            csst.phase_matrix[:, i] = 0
            csst.phase_matrix[i, i] = 1
            csst.c_G[i] = 0
            num_constituents -= 1
    return num_constituents


@cython.boundscheck(False)
cdef void fixed_constituents_to_limit(CompositionSetWork csst, double[::1] y) noexcept nogil:
    """
    The steps that take the fixed constituents (csst.fixed_constituent) to the lower limit, at any chemical potentials.
    A decrease of a site fraction is y * exp(delta_y / y) (step_site_fractions), so the full step
    y * ln(MIN_SITE_FRACTION / y) ends at the lower limit. A fixed constituent has no response to a change of the
    energy either, so its row and column of the inverse phase matrix are zero, not the placeholder of
    without_fixed_constituents.
    """
    cdef int i
    for i in range(y.shape[0]):
        if csst.fixed_constituent[i]:
            csst.c_G[i] = y[i] * log(MIN_SITE_FRACTION / y[i])
            csst.c_statevars[i, :] = 0
            csst.c_chempots[:, i] = 0
            csst.full_e_matrix[i, :] = 0
            csst.full_e_matrix[:, i] = 0


@cython.boundscheck(False)
cdef void compute_limit_step(CompositionSetWork csst) noexcept nogil:
    "The step at the chemical potentials of c_G, and the multipliers of the constraints for that step"
    cdef int num_dof = csst.delta_y.shape[0]
    cdef int size = csst.phase_matrix.shape[0]
    cdef int i, j
    for i in range(size):
        csst.limit_step[i] = 0
        for j in range(num_dof):
            csst.limit_step[i] -= csst.full_e_matrix[i, j] * csst.c_G[j]
        for j in range(size - num_dof):
            csst.limit_step[i] -= csst.full_e_matrix[i, num_dof + j] * csst.constraints[j]


@cython.boundscheck(False)
cdef bint hold_constituents(CompositionSetWork csst, double[::1] y) noexcept nogil:
    "Hold the constituents at the lower limit that limit_step would take below it. Returns whether one is new."
    cdef int k
    cdef bint changed = False
    for k in range(csst.delta_y.shape[0]):
        if at_lower_limit(y[k]) and not csst.held[k] and csst.free_phase_matrix[k, k] > 0 and csst.limit_step[k] < 0:
            csst.held[k] = 1
            changed = True
    return changed


@cython.boundscheck(False)
cdef bint cannot_increase(CompositionSetWork csst, int k) noexcept nogil:
    """
    Whether a constraint of the held constituent k has only held constituents, with coefficients of one sign. Then no
    step that keeps the constraint increases k, because the other constituents of the constraint cannot decrease. An
    example is the charge balance of the cations of a phase without anions. That constraint has no multiplier in
    limit_step, because the constraint is empty without the held constituents.
    """
    cdef int num_dof = csst.delta_y.shape[0]
    cdef int j, row
    cdef double coefficient
    cdef bint one_sign
    for row in range(num_dof, csst.free_phase_matrix.shape[0]):
        coefficient = csst.free_phase_matrix[row, k]
        one_sign = coefficient != 0
        for j in range(num_dof):
            if csst.free_phase_matrix[row, j] != 0:
                one_sign = one_sign and csst.held[j] == 1 and csst.free_phase_matrix[row, j] * coefficient > 0
        if one_sign:
            return True
    return False


@cython.boundscheck(False)
cdef bint release_constituents(CompositionSetWork csst) noexcept nogil:
    """
    Release the held constituent whose gradient, with the curvature and the multipliers of limit_step, is the most
    negative, unless no step can increase it (cannot_increase). One at a time, because the multipliers change with each
    release. A released constituent is not held again in this evaluation. Returns whether one was released.
    """
    cdef int num_dof = csst.delta_y.shape[0]
    cdef int j, k
    cdef int released = -1
    cdef double own_gradient
    cdef double most_negative = 0
    for k in range(num_dof):
        if csst.held[k] == 1 and not cannot_increase(csst, k):
            own_gradient = csst.gradient[k]
            for j in range(num_dof):
                if not csst.held[j]:
                    own_gradient += csst.free_phase_matrix[k, j] * csst.limit_step[j]
            for j in range(csst.phase_matrix.shape[0] - num_dof):
                own_gradient += csst.free_phase_matrix[num_dof + j, k] * csst.limit_step[num_dof + j]
            if own_gradient < most_negative:
                most_negative = own_gradient
                released = k
    if released >= 0:
        csst.held[released] = 2
    return released >= 0


@cython.boundscheck(False)
cdef int without_held_constituents(CompositionSetWork csst) noexcept nogil:
    "The phase matrix and c_G without the coupling of the held constituents. Returns the number of held constituents."
    cdef int k
    cdef int num_held = 0
    csst.phase_matrix[:, :] = csst.free_phase_matrix
    for k in range(csst.delta_y.shape[0]):
        csst.c_G[k] = csst.gradient[k]
        if csst.held[k] == 1:
            csst.phase_matrix[k, :] = 0
            csst.phase_matrix[:, k] = 0
            csst.phase_matrix[k, k] = csst.free_phase_matrix[k, k]
            csst.c_G[k] = 0
            num_held += 1
    return num_held


cdef tuple work_shape(CompositionSet compset, PhaseConditions phase):
    "The sizes of the work arrays of a composition set under the conditions of its phase"
    cdef PhaseRecord phase_record = compset.phase_record
    return (phase_record.num_statevars, phase_record.num_elements, phase_record.phase_dof,
            phase_record.num_internal_cons + phase.num_conditions, phase_record.linear_moles)


cdef object thread_pool = threading.local()


cdef dict pool_of_thread():
    "The work of composition sets that this thread does not use, by work_shape"
    try:
        return thread_pool.works
    except AttributeError:
        thread_pool.works = {}
        return thread_pool.works


cdef CompositionSetWork take_work(CompositionSet compset, PhaseConditions phase):
    """
    Work arrays for a composition set under the conditions of its phase, from the pool of this thread. The work holds
    only scratch values, which a refinement or a solve writes before it reads them.
    """
    cdef tuple shape = work_shape(compset, phase)
    cdef list free = pool_of_thread().get(shape)
    cdef CompositionSetWork work = free.pop() if free else CompositionSetWork(shape)
    work.phase = phase
    return work


cdef void release_work(CompositionSetWork work):
    "Give the work back to the pool of this thread."
    pool_of_thread().setdefault(work.shape, []).append(work)


cdef class CompositionSetWork:
    """
    Energy, moles, their derivatives and the inverse phase matrix of a composition set, with work arrays for its
    steps.
    """

    def __init__(self, tuple shape):
        cdef int num_statevars, num_elements, num_dof, num_cons
        cdef bint linear_moles
        num_statevars, num_elements, num_dof, num_cons, linear_moles = shape
        self.shape = shape
        self.energy = 0
        self.grad = np.zeros(num_statevars + num_dof)
        self.hess = np.zeros((num_statevars + num_dof, num_statevars + num_dof))
        self.masses = np.zeros(num_elements)
        self.mass_jac = np.zeros((num_elements, num_statevars + num_dof))
        self.free_mass_jac = np.zeros((num_elements, num_dof))
        self.phase_matrix = np.zeros((num_dof + num_cons, num_dof + num_cons))
        self.full_e_matrix = np.zeros((num_dof + num_cons, num_dof + num_cons))
        self.c_G = np.zeros(num_dof)
        self.c_statevars = np.zeros((num_dof, num_statevars))
        self.c_chempots = np.zeros((num_elements, num_dof))
        self.moles_normalization = 0.0
        self.constraints = np.zeros(num_cons)
        self.moles_normalization_grad = np.zeros(num_statevars + num_dof)
        self.ipiv = np.empty(num_dof + num_cons, dtype=np.int32)
        self.delta_y = np.zeros(num_dof)
        self.held = np.zeros(num_dof, dtype=np.int32)
        self.fixed_constituent = np.zeros(num_dof, dtype=np.int32)
        self.gradient = np.zeros(num_dof)
        self.gradient_scale = np.zeros(num_dof)
        self.limit_step = np.zeros(num_dof + num_cons)
        self.free_phase_matrix = np.zeros((num_dof + num_cons, num_dof + num_cons))
        self.constraint_jac = np.zeros((num_cons, num_statevars + num_dof))
        self.mass_hess_tmp = np.zeros((0 if linear_moles else num_elements,
                                       num_statevars + num_dof, num_statevars + num_dof))
        self.previous_y = np.zeros(num_dof)
        self.negative_curvature_step = np.zeros(num_dof)
        self.has_negative_curvature = False
        self.restoring_matrix = np.zeros((num_cons, num_cons), order='F')
        self.restoring_factor = np.zeros((num_cons, num_cons), order='F')
        self.constraint_basis = np.zeros((num_cons, num_dof))
        self.restoring_multipliers = np.zeros(num_cons)
        self.condition_moles = np.zeros(num_elements)
        self.condition_moles_jac = np.zeros((num_elements, num_statevars + num_dof))
        self.no_statevar_change = np.zeros(num_statevars)

    @cython.boundscheck(False)
    cdef void evaluate_constraints(self, CompositionSet compset, double[::1] x) noexcept nogil:
        "Residuals of the internal constraints, then of the phase-local conditions (PhaseConditions)."
        cdef int row = compset.phase_record.num_internal_cons
        cdef int i, el
        if self.constraints.shape[0] == 0:
            return
        self.constraints[:] = 0
        compset.phase_record.constraints(&self.constraints[0], &x[0])
        if self.phase.num_conditions == 0:
            return
        compset.phase_record.moles(&self.condition_moles[0], &x[0])
        for i in range(self.phase.moles_coefficients.shape[0]):
            for el in range(self.condition_moles.shape[0]):
                self.constraints[row] += self.phase.moles_coefficients[i, el] * self.condition_moles[el]
            row += 1
        for i in range(self.phase.site_fraction_indices.shape[0]):
            self.constraints[row] = x[compset.phase_record.num_statevars + self.phase.site_fraction_indices[i]] - \
                self.phase.site_fraction_values[i]
            row += 1

    @cython.boundscheck(False)
    cdef void evaluate_constraint_jac(self, CompositionSet compset, double[::1] x) noexcept nogil:
        "Gradients of the internal constraints, then of the phase-local conditions (PhaseConditions)."
        cdef int row = compset.phase_record.num_internal_cons
        cdef int i, el, k
        if self.constraint_jac.shape[0] == 0:
            return
        compset.phase_record.constraint_jacobian(&self.constraint_jac[0, 0], &x[0])
        if self.phase.num_conditions == 0:
            return
        compset.phase_record.moles_jacobian(&self.condition_moles_jac[0, 0], &x[0])
        for i in range(self.phase.moles_coefficients.shape[0]):
            self.constraint_jac[row, :] = 0
            for el in range(self.condition_moles_jac.shape[0]):
                for k in range(self.constraint_jac.shape[1]):
                    self.constraint_jac[row, k] += (self.phase.moles_coefficients[i, el]
                                                    * self.condition_moles_jac[el, k])
            row += 1
        for i in range(self.phase.site_fraction_indices.shape[0]):
            self.constraint_jac[row, :] = 0
            self.constraint_jac[row, compset.phase_record.num_statevars + self.phase.site_fraction_indices[i]] = 1
            row += 1

    @cython.boundscheck(False)
    cdef int independent_constraints(self, int num_dof, bint drop) noexcept nogil:
        """
        Orthonormal directions of the constraint rows of the phase matrix in constraint_basis, by Gram-Schmidt. A row
        that depends on the rows before it keeps only rounding error, much less than sqrt(DBL_EPSILON) of its length,
        and gives no direction. With `drop`, such a row leaves the phase matrix, for example the charge balance of a
        sublattice model with one constituent on each sublattice. Returns the number of independent constraints.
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
    cdef void evaluate_energy(self, CompositionSet compset, double[::1] x) noexcept nogil:
        "Compute only the energy and moles at x (state variables, then site fractions)."
        self.energy = 0
        compset.phase_record.energy(&self.energy, &x[0])
        compset.phase_record.moles(&self.masses[0], &x[0])

    @cython.boundscheck(False)
    cdef void evaluate(self, CompositionSet compset, double[::1] x, double[::1] chemical_potentials,
                       bint curvature_correction) noexcept nogil:
        """
        Compute the energy, moles, derivatives and inverse phase matrix at x (state variables, then site fractions).
        The constituents that the conditions fix (PhaseConditions.fixed_constituents) go to the lower limit. Newton
        steps need curvature_correction (invert_phase_matrix), and derivatives at a solution need the exact inverse.
        """
        cdef int num_statevars = compset.phase_record.num_statevars
        cdef int num_constituents
        self.energy = 0
        self.mass_jac[:,:] = 0
        self.phase_matrix[:,:] = 0
        self.hess[:,:] = 0
        self.grad[:] = 0
        compset.phase_record.energy(&self.energy, &x[0])
        compset.phase_record.moles(&self.masses[0], &x[0])
        compset.phase_record.moles_jacobian(&self.mass_jac[0, 0], &x[0])
        compset.phase_record.energy_hessian(&self.hess[0, 0], &x[0])
        compset.phase_record.energy_gradient(&self.grad[0], &x[0])
        self.evaluate_constraints(compset, x)
        self.evaluate_constraint_jac(compset, x)
        compute_phase_matrix(self.phase_matrix, self.hess, self.constraint_jac, self.mass_hess_tmp, compset,
                             chemical_potentials, x)
        self.independent_constraints(compset.phase_record.phase_dof, False)
        compute_free_mass_jac(self, num_statevars)
        compute_gradient(self, num_statevars, chemical_potentials)
        num_constituents = without_fixed_constituents(self, compset.phase_record, self.phase.fixed_constituents)
        self.invert_with_lower_limits(x[num_statevars:], num_constituents, curvature_correction)
        compute_responses(self, num_statevars)
        fixed_constituents_to_limit(self, x[num_statevars:])
        keep_at_lower_limit(self, x[num_statevars:], chemical_potentials)

    @cython.boundscheck(False)
    cdef void invert_with_lower_limits(self, double[::1] y, int num_constituents,
                                       bint curvature_correction) noexcept nogil:
        """
        Invert the phase matrix (invert_phase_matrix) without the constituents held at the lower limit. A constituent
        at the limit is held if the step at these chemical potentials would take it below the limit, so that the other
        constituents do not use a decrease that cannot occur, for example of charge. A held constituent keeps its own
        curvature, so a change of the chemical potentials still moves it. A release (release_constituents) comes before
        new holds, because a constituent can stay at the limit only through a held constituent, for example a cation
        through a held anion of its charge balance. The tests are done again after each change. c_G has the gradient
        of G - mu.N in the site fractions.
        """
        cdef int num_dof = self.delta_y.shape[0]
        cdef int num_constraints = self.phase_matrix.shape[0] - num_dof
        cdef int k, attempt
        cdef int num_held = 0
        cdef int num_at_limit = 0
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
                self.full_e_matrix, self.phase_matrix, y, &self.ipiv[0], curvature_correction,
                self.negative_curvature_step, self.c_G, num_constituents - num_held <= num_constraints)
            if num_at_limit == 0:
                break
            compute_limit_step(self)
            if not (release_constituents(self) or hold_constituents(self, y)):
                break
            num_held = without_held_constituents(self)
        for k in range(num_dof):
            if self.held[k] == 1:
                self.full_e_matrix[k, k] = 1 / self.phase_matrix[k, k]
            else:
                self.held[k] = False

    @cython.boundscheck(False)
    cdef void newton_step(self, double[::1] chemical_potentials, double[::1] delta_statevars) noexcept nogil:
        "Site fraction step of Eq. 43, Sundman 2015, into delta_y, with the correction of the constraint residuals."
        cdef int i, idx
        cdef int num_dof = self.delta_y.shape[0]
        for i in range(num_dof):
            self.delta_y[i] = self.c_G[i]
            for idx in range(delta_statevars.shape[0]):
                self.delta_y[i] += self.c_statevars[i, idx] * delta_statevars[idx]
            for idx in range(chemical_potentials.shape[0]):
                self.delta_y[i] += self.c_chempots[idx, i] * chemical_potentials[idx]
            for idx in range(self.constraints.shape[0]):
                self.delta_y[i] -= self.full_e_matrix[num_dof + idx, i] * self.constraints[idx]


@cython.boundscheck(False)
cdef bint step_site_fractions(CompositionSet compset, CompositionSetWork csst, double[::1] x, double step_size,
                              bint exponential_growth) noexcept nogil:
    """
    Move the site fractions in x from csst.previous_y along step_size * csst.delta_y, and restore the constraints.
    Returns whether the constraints hold. Each site fraction changes by a factor, so that it cannot cross zero. With
    delta = step_size * delta_y / y, a decrease is y * exp(delta) and an increase is y * (1 + delta). With
    exponential_growth, an increase is y * exp(delta) too, the Newton step in ln(y), which is exact for an ideal
    solution and takes a constituent away from the lower limit in a few steps.
    """
    cdef int k
    cdef double delta
    cdef double[::1] y = x[compset.phase_record.num_statevars:]
    for k in range(csst.delta_y.shape[0]):
        delta = step_size * csst.delta_y[k] / csst.previous_y[k]
        if delta < 0 or exponential_growth:
            y[k] = csst.previous_y[k] * exp(delta)
        else:
            y[k] = csst.previous_y[k] * (1 + delta)
        y[k] = fmin(fmax(y[k], MIN_SITE_FRACTION), 1)
    return restore_constraints(compset, csst, x, y)


@cython.boundscheck(False)
cdef double largest_constraint_residual(CompositionSetWork csst) noexcept nogil:
    "The largest magnitude of the residuals of the constraints (evaluate_constraints)."
    cdef double largest = 0
    cdef int i
    for i in range(csst.constraints.shape[0]):
        largest = fmax(largest, fabs(csst.constraints[i]))
    return largest


@cython.boundscheck(False)
cdef bint restore_constraints(CompositionSet compset, CompositionSetWork csst, double[::1] x,
                              double[::1] y) noexcept nogil:
    """
    Gauss-Newton steps in the metric of the site fractions y (the end of x) onto the constraints, which are linear in
    the site fractions. For a site fraction balance, such a step divides the site fractions of the sublattice by their
    sum. Returns whether the constraints hold to COMPOSITION_RESOLUTION, the residual that the constituents at the
    lower limit of their site fractions can leave, for example in the charge balance of a phase without anions.
    """
    cdef int num_dof = csst.delta_y.shape[0]
    cdef int num_cons = csst.constraints.shape[0]
    cdef int i, j, k, iteration
    cdef double largest_residual, correction
    cdef int MAX_STEPS = 10
    cdef double CONSTRAINT_TOLERANCE = 1e-13
    for iteration in range(MAX_STEPS):
        csst.evaluate_constraints(compset, x)
        largest_residual = largest_constraint_residual(csst)
        if largest_residual < CONSTRAINT_TOLERANCE:
            return True
        for i in range(num_cons):
            csst.restoring_multipliers[i] = csst.constraints[i]
            for j in range(num_cons):
                csst.restoring_matrix[i, j] = 0
                for k in range(num_dof):
                    csst.restoring_matrix[i, j] += (csst.phase_matrix[num_dof + i, k] * y[k]
                                                    * csst.phase_matrix[num_dof + j, k])
        if not solve_positive_definite(&csst.restoring_matrix[0, 0], num_cons, &csst.restoring_multipliers[0],
                                       &csst.restoring_factor[0, 0], num_cons * DBL_EPSILON):
            lstsq(&csst.restoring_matrix[0, 0], num_cons, num_cons, &csst.restoring_multipliers[0],
                  num_cons * DBL_EPSILON)
        for k in range(num_dof):
            correction = 0
            for i in range(num_cons):
                correction += csst.phase_matrix[num_dof + i, k] * csst.restoring_multipliers[i]
            y[k] = fmin(fmax(y[k] * (1 - correction), MIN_SITE_FRACTION), 1)
    return largest_residual < COMPOSITION_RESOLUTION


@cython.boundscheck(False)
cdef double free_energy(CompositionSetWork csst, double[::1] chemical_potentials, double* resolution) noexcept nogil:
    """
    G - mu.N per formula unit, which is negative below the hyperplane of the chemical potentials. `resolution` receives
    the rounding error of the difference.
    """
    cdef double result = csst.energy
    cdef int el
    resolution[0] = fabs(csst.energy)
    for el in range(chemical_potentials.shape[0]):
        result -= chemical_potentials[el] * csst.masses[el]
        resolution[0] += fabs(chemical_potentials[el] * csst.masses[el])
    resolution[0] *= 100 * DBL_EPSILON
    return result


@cython.boundscheck(False)
cdef double free_energy_gradient(CompositionSetWork csst, double[::1] chemical_potentials, int k) noexcept nogil:
    "Derivative of G - mu.N in site fraction k."
    cdef int num_statevars = csst.grad.shape[0] - csst.delta_y.shape[0]
    cdef int el
    cdef double gradient = csst.grad[num_statevars + k]
    for el in range(chemical_potentials.shape[0]):
        gradient -= chemical_potentials[el] * csst.mass_jac[el, num_statevars + k]
    return gradient


@cython.boundscheck(False)
cdef double slope_of_step(CompositionSetWork csst, double[::1] chemical_potentials) noexcept nogil:
    "Derivative of G - mu.N along the site fraction step csst.delta_y."
    cdef int k
    cdef double slope = 0
    for k in range(csst.delta_y.shape[0]):
        slope += free_energy_gradient(csst, chemical_potentials, k) * csst.delta_y[k]
    return slope


@cython.boundscheck(False)
cdef bint is_vacant_lattice(PhaseRecord phase_record, double[::1] site_fractions) noexcept nogil:
    """
    Whether each sublattice holds more vacancies than atoms. That configuration is a dilute solution of atoms in the
    pure vacancy endmember.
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


cdef bint unbounded_vacant_lattice(PhaseRecord phase_record, double[::1] x) noexcept nogil:
    """
    Returns True if G(VA:...:VA) <= 0 at the state variables of x. In that case, GM per mole of atoms has no lower bound
    in the vacant lattice (is_vacant_lattice), and a composition set in the vacant lattice is not a valid stable
    CompositionSet.
    """
    cdef double energy = 0
    cdef int num_statevars = phase_record.num_statevars
    cdef double* vacant
    if phase_record.vacancy_endmember.shape[0] == 0:
        return False
    vacant = <double*> malloc((num_statevars + phase_record.phase_dof) * sizeof(double))
    memcpy(vacant, &x[0], num_statevars * sizeof(double))
    memcpy(vacant + num_statevars, &phase_record.vacancy_endmember[0], phase_record.phase_dof * sizeof(double))
    phase_record.energy(&energy, vacant)
    free(vacant)
    return energy <= 0


@cython.boundscheck(False)
cdef int trial_step(CompositionSetWork csst, CompositionSet compset, double[::1] x, double[::1] y, double step_size,
                    bint in_log, double[::1] chemical_potentials, double* trial_energy,
                    double* resolution) noexcept nogil:
    """
    G - mu.N in `trial_energy`, with its resolution, after a step of step_size along csst.delta_y (in ln(y) if in_log)
    from y into x (step_site_fractions). Returns -1 if the step leaves a vacant lattice with no bound on its energy
    (unbounded_vacant_lattice), else whether the step is feasible.
    """
    cdef bint feasible = step_site_fractions(compset, csst, x, step_size, in_log)
    if is_vacant_lattice(compset.phase_record, y) and unbounded_vacant_lattice(compset.phase_record, x):
        return -1
    csst.evaluate(compset, x, chemical_potentials, True)
    trial_energy[0] = free_energy(csst, chemical_potentials, resolution)
    return feasible


@cython.boundscheck(False)
cdef bint newton_line_search(CompositionSetWork csst, CompositionSet compset, double[::1] x, double[::1] y,
                             double[::1] chemical_potentials, double* energy) noexcept nogil:
    """
    Backtracking line search along the Newton step in ln(y). Near the minimum, the decrease of a step can be smaller
    than the resolution of the energy, so a step within that resolution is accepted. Returns whether a step was
    accepted, with its G - mu.N in `energy`.
    """
    cdef double slope = slope_of_step(csst, chemical_potentials)
    cdef double step_size = 1
    cdef double trial_energy, resolution
    cdef int feasible
    cdef double SMALLEST_STEP = 1e-10
    while step_size > SMALLEST_STEP:
        feasible = trial_step(csst, compset, x, y, step_size, True, chemical_potentials, &trial_energy, &resolution)
        if feasible < 0:
            return False
        if feasible and trial_energy <= energy[0] + SUFFICIENT_DECREASE * step_size * slope + resolution:
            energy[0] = trial_energy
            return True
        step_size *= BACKTRACKING_FACTOR
    return False


@cython.boundscheck(False)
cdef bint negative_curvature_search(CompositionSetWork csst, CompositionSet compset, double[::1] x, double[::1] y,
                                    double[::1] chemical_potentials, double* energy) noexcept nogil:
    """
    Backtracking line search either way along the direction of most negative curvature, which leaves a stationary
    point such as the disordered state of an ordered phase. The first step changes a site fraction by
    NEGATIVE_CURVATURE_STEP, and the last step by NEWTON_RTOL. Returns whether a step decreased G - mu.N by more than
    its resolution, with that G - mu.N in `energy`.
    """
    cdef int num_dof = csst.delta_y.shape[0]
    cdef double largest_step = 0
    cdef double step_size, trial_energy, resolution
    cdef int k, side, feasible
    cdef double NEGATIVE_CURVATURE_STEP = 0.1
    for k in range(num_dof):
        largest_step = fmax(largest_step, fabs(csst.negative_curvature_step[k]))
        csst.delta_y[k] = csst.negative_curvature_step[k]
    for side in range(2):
        step_size = NEGATIVE_CURVATURE_STEP / largest_step
        while step_size * largest_step > NEWTON_RTOL:
            feasible = trial_step(csst, compset, x, y, step_size, False, chemical_potentials, &trial_energy,
                                  &resolution)
            if feasible < 0:
                break
            if feasible and trial_energy < energy[0] - resolution:
                energy[0] = trial_energy
                return True
            step_size *= BACKTRACKING_FACTOR
        # The evaluations overwrite negative_curvature_step, so the opposite direction is from delta_y
        for k in range(num_dof):
            csst.delta_y[k] = -csst.delta_y[k]
    return False


@cython.boundscheck(False)
cdef double refine_site_fractions(CompositionSetWork csst, CompositionSet compset, double[::1] x,
                                  double[::1] chemical_potentials, const int[::1] absent_elements,
                                  bint leave_saddle_points=True) noexcept nogil:
    """
    Minimize G - mu.N of a composition set over its site fractions at fixed chemical potentials and state variables,
    under the conditions of the phase (csst.phase). x has the state variables, then the site fractions. The constituents
    that the conditions fix stay at the lower limit. A start off the constraints, for example a configuration under
    other phase-local conditions, goes onto them first (restore_constraints), so that the descent compares
    configurations that meet them. Returns the driving force per mole of atoms at the minimum, or -inf if no
    configuration near the start meets the constraints, or if the minimum holds more of an absent element than
    COMPOSITION_RESOLUTION, because the potential of an absent element is not determined. Where GM has no lower bound in
    the vacant lattice (unbounded_vacant_lattice), a step into the vacant lattice ends the minimization, because the
    phase has no minimum that holds atoms in the vacant lattice.
    """
    cdef int num_statevars = compset.phase_record.num_statevars
    cdef int iteration, k
    cdef double energy, resolution
    cdef bint descended
    cdef double[::1] y = x[num_statevars:]
    cdef int MAX_ITERATIONS = 50
    csst.evaluate(compset, x, chemical_potentials, True)
    if largest_constraint_residual(csst) > COMPOSITION_RESOLUTION:
        if not restore_constraints(compset, csst, x, y):
            return -INFINITY
        csst.evaluate(compset, x, chemical_potentials, True)
    energy = free_energy(csst, chemical_potentials, &resolution)
    for iteration in range(MAX_ITERATIONS):
        csst.newton_step(chemical_potentials, csst.no_statevar_change)
        csst.previous_y[:] = y
        if largest_relative_step(csst, y) > NEWTON_RTOL:
            descended = newton_line_search(csst, compset, x, y, chemical_potentials, &energy)
        elif leave_saddle_points and csst.has_negative_curvature:
            descended = negative_curvature_search(csst, compset, x, y, chemical_potentials, &energy)
        else:
            break
        if not descended:
            y[:] = csst.previous_y
            csst.evaluate(compset, x, chemical_potentials, True)
            break
    for k in range(absent_elements.shape[0]):
        if csst.masses[absent_elements[k]] > COMPOSITION_RESOLUTION * csst.moles_normalization:
            return -INFINITY
    return -free_energy(csst, chemical_potentials, &resolution) / csst.moles_normalization


cpdef double refine(CompositionSet compset, EquilibriumProblem problem, double[::1] chemical_potentials,
                    bint leave_saddle_points=True):
    """
    Minimize the Gibbs energy of a composition set over its site fractions at fixed chemical potentials and state
    variables, under the conditions of the problem on its phase (refine_site_fractions). Returns the driving force per
    mole of atoms, which is positive below the hyperplane. The function changes the composition set. The chemical
    potentials of the absent elements, which are no part of the calculation, do not count. Without
    leave_saddle_points, the minimization descends only along the gradient, so that it stops at a saddle point.
    """
    return refine_at(compset, problem, problem.internal_potentials(chemical_potentials), leave_saddle_points)


cdef double refine_at(CompositionSet compset, EquilibriumProblem problem, double[::1] internal_potentials,
                      bint leave_saddle_points=True):
    "refine at the internal potentials of the problem (EquilibriumProblem.internal_potentials)."
    cdef int num_statevars = compset.phase_record.num_statevars
    cdef double[::1] x = compset.dof
    cdef double driving_force
    cdef const int[::1] absent_elements = problem.absent_element_indices
    cdef CompositionSetWork work = take_work(compset, problem.of_phase(compset.phase_record.phase_name))
    with nogil:
        driving_force = refine_site_fractions(work, compset, x, internal_potentials, absent_elements,
                                              leave_saddle_points)
    release_work(work)
    compset.update(x[num_statevars:], compset.NP, x[:num_statevars])
    return driving_force


@cython.boundscheck(False)
cdef double largest_relative_step(CompositionSetWork csst, double[::1] y) noexcept nogil:
    """
    Largest step of a site fraction (csst.delta_y) relative to the site fraction. The relative steps count down to the
    resolution of the constraints (MIN_SITE_FRACTION), so the noise of a dilute constituent that balances charge or mass
    does not count. A step within the rounding error of its own computation, the inverse phase matrix times the rounding
    error of the gradient of G - mu.N, does not count either. Along a nearly flat direction that error is large, for
    example for the cations of an ionic liquid with almost no cation sites.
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
