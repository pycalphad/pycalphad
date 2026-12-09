"One composition set at fixed chemical potentials: its phase matrix, Newton steps and minimization (refine)."
cimport cython
import numpy as np
cimport numpy as np
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.phase_rec cimport PhaseRecord
cimport scipy.linalg.cython_lapack as cython_lapack
from libc.stdlib cimport malloc, free
from libc.math cimport isnan, sqrt, fabs, fmax, fmin, exp, log
from libc.float cimport DBL_EPSILON
from pycalphad.core.linalg cimport lstsq, solve_positive_definite, num_negative_eigenvalues, reflect_negative_curvature
from pycalphad.core.tolerances cimport MIN_SITE_FRACTION, NEWTON_RTOL, BACKTRACKING_FACTOR, SUFFICIENT_DECREASE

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

cdef class CompsetState:
    "Energy, moles, their derivatives and the inverse phase matrix of a composition set, with work arrays for its steps."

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

