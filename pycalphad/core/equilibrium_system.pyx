"""
The equilibrium system of Sundman et al. (2015): the state of the iterations (LocalEquilibriumState) under the conditions of an
EquilibriumProblem, the rows of the system, and the differentials of an equilibrium.
"""
cimport cython
import numpy as np
cimport numpy as np
from pycalphad.core.composition_set cimport CompositionSet
from scipy.linalg import block_diag
from libc.math cimport sqrt, fabs, INFINITY


# The singular values of the equilibrium system below SENSITIVITY_RCOND times the largest are the null space of an
# equilibrium
SENSITIVITY_RCOND = 1e-16
# A sum of squared residuals of the solution of a unit change above INFEASIBLE_RESIDUAL shows that no change of the
# equilibrium meets the change of the condition
INFEASIBLE_RESIDUAL = 1e-6
from libc.float cimport DBL_EPSILON
from pycalphad.core.linalg cimport lstsq
from pycalphad.core.compset_refinement cimport CompositionSetWork, at_lower_limit, take_work, release_work, \
    pool_of_thread
from pycalphad.core.tolerances cimport MIN_SITE_FRACTION, SUM_RTOL
from pycalphad.core.problem cimport EquilibriumProblem


cdef inline int stable_compset(LocalEquilibriumState state, int[::1] free_stable, int i) noexcept:
    "The ith stable composition set, where the free composition sets come before those with a fixed amount"
    return free_stable[i] if i < free_stable.shape[0] else state.fixed_stable_compset_indices[i - free_stable.shape[0]]


cdef void write_row_stable_phase(double[:] out_row, double* out_rhs, EquilibriumProblem problem,
                                 CompositionSetWork csst, int num_stable):
    """
    The row of a stable composition set, which is on the hyperplane of the chemical potentials: M . mu - G = 0 to first
    order in the state variables. The columns are the chemical potentials of the present elements, the amounts of the
    stable composition sets and all state variables (equilibrium_system_size).
    """
    cdef int num_present = problem.present_element_indices.shape[0]
    cdef int first_statevar = num_present + num_stable
    cdef int k, sv
    for k in range(num_present):
        out_row[k] = csst.masses[problem.present_element_indices[k]]
    for sv in range(problem.num_statevars):
        out_row[first_statevar + sv] = -csst.grad[sv]
    out_rhs[0] = csst.energy


@cython.boundscheck(False)
cdef bint configuration_matters(CompositionSetWork csst, double* coefficients, double value, int num_statevars) noexcept nogil:
    """
    Whether a step of the site fractions that keeps the constraints (free_mass_jac) changes (coefficients - value) . n
    by more than the rounding error of the sum. For example, no such step changes the mole fraction of the element
    alone on a sublattice of a compound.
    """
    cdef int comp_idx, j
    cdef double weight, magnitude, moles
    for j in range(csst.c_G.shape[0]):
        weight = magnitude = 0
        for comp_idx in range(csst.masses.shape[0]):
            moles = csst.mass_jac[comp_idx, num_statevars + j]
            weight += (coefficients[comp_idx] - value) * csst.free_mass_jac[comp_idx, j]
            magnitude += fabs(coefficients[comp_idx] - value) * (fabs(moles) + fabs(moles - csst.free_mass_jac[comp_idx, j]))
        if fabs(weight) > SUM_RTOL * magnitude:
            return True
    return False


@cython.boundscheck(False)
cdef void write_row_prescribed_moles(double[:] out_row, double* out_rhs, double* coefficients, double value,
                                     double per_amount, EquilibriumProblem problem, LocalEquilibriumState state,
                                     int idx, int column, int num_stable):
    """
    Add the terms of composition set `idx` to the row of a fixed combination of the moles of the elements,
    coefficients . n (`value` 0, `per_amount` 1), or of their mole fractions, coefficients . x (`value` the current
    coefficients . x, `per_amount` one over the moles of the system). `column` is the column of the amount of the
    composition set. A term that cancels to its rounding error is zero, because the solve (lstsq) would scale a row of
    such terms up to an equation. The site fractions respond to the chemical potentials of all elements and to all
    state variables (Sundman et al., 2015, Eq. 43).
    """
    cdef CompositionSetWork csst = state.cs_states[idx]
    cdef int num_statevars = problem.num_statevars
    cdef int num_elements = problem.num_elements
    cdef int num_present = problem.present_element_indices.shape[0]
    cdef int first_statevar = num_present + num_stable
    cdef int i, j, comp_idx
    cdef double term
    cdef double weight = 0
    cdef double magnitude = 0
    for comp_idx in range(num_elements):
        term = (coefficients[comp_idx] - value) * csst.masses[comp_idx]
        weight += term
        magnitude += fabs(term)
    if fabs(weight) > SUM_RTOL * magnitude:
        out_row[column] += per_amount * weight
    if not configuration_matters(csst, coefficients, value, num_statevars):
        return
    for j in range(csst.c_G.shape[0]):
        weight = 0
        for comp_idx in range(num_elements):
            weight += (coefficients[comp_idx] - value) * csst.mass_jac[comp_idx, num_statevars + j]
        weight *= per_amount * state.phase_amt[idx]
        for i in range(num_present):
            out_row[i] += weight * csst.c_component[problem.present_element_indices[i], j]
        for i in range(num_statevars):
            out_row[first_statevar + i] += weight * csst.c_statevars[j, i]
        out_rhs[0] -= weight * csst.c_G[j]


cdef int fill_rows_of_fixed_values(double[::1,:] equilibrium_matrix, double[::1] equilibrium_rhs, int row,
                                   EquilibriumProblem problem, LocalEquilibriumState state, int num_free):
    """
    The rows of the fixed combinations of chemical potentials, of the fixed chemical potentials of single elements, of
    the fixed state variables and of the amounts of the fixed composition sets, from `row`. The right-hand sides of the
    chemical potentials are their values, and those of the state variables and amounts are changes. Returns the next row.
    """
    cdef int num_present = problem.present_element_indices.shape[0]
    cdef int num_stable = num_free + state.fixed_stable_compset_indices.shape[0]
    cdef int i, k
    for i in range(problem.chempot_rhs.shape[0]):
        for k in range(num_present):
            equilibrium_matrix[row, k] = problem.chempot_coefficients[i, problem.present_element_indices[k]]
        equilibrium_rhs[row] = problem.chempot_rhs[i]
        row += 1
    for i in range(problem.fixed_chempot_indices.shape[0]):
        equilibrium_matrix[row, problem.element_columns[problem.fixed_chempot_indices[i]]] = 1
        equilibrium_rhs[row] = problem.fixed_chempot_values[i]
        row += 1
    for i in range(problem.fixed_statevar_indices.shape[0]):
        equilibrium_matrix[row, num_present + num_stable + problem.fixed_statevar_indices[i]] = 1
        equilibrium_rhs[row] = problem.fixed_statevar_values[i] - state.dof[0, problem.fixed_statevar_indices[i]]
        row += 1
    for i in range(state.fixed_stable_compset_indices.shape[0]):
        equilibrium_matrix[row, num_present + num_free + i] = 1
        equilibrium_rhs[row] = state.fixed_amounts[i] - state.phase_amt[state.fixed_stable_compset_indices[i]]
        row += 1
    return row


cdef void fill_equilibrium_system(double[::1,:] equilibrium_matrix, double[::1] equilibrium_rhs,
                                  EquilibriumProblem problem, LocalEquilibriumState state, int[::1] free_stable,
                                  bint dependent_balance):
    """
    Write the equilibrium system at the state, with the free stable composition sets `free_stable`. Every condition is a
    row, and every chemical potential, amount of a stable composition set and state variable is an unknown
    (equilibrium_system_size). The rows are of the stable composition sets (Eq. 60, Sundman et al 2015), then of the
    fixed mole fractions, amounts and combinations of chemical potentials, then of the fixed chemical potentials of
    single elements, state variables and amounts of fixed composition sets (fill_rows_of_fixed_values). With
    dependent_balance, the rows of the mole fractions are those of the Newton steps
    (EquilibriumProblem.balance_coefficients), else those of EquilibriumProblem.condition_names.
    """
    cdef double[:, ::1] mole_fraction_coefficients = problem.balance_coefficients if dependent_balance \
        else problem.fraction_coefficients
    cdef double[::1] mole_fraction_rhs = problem.balance_rhs if dependent_balance else problem.fraction_rhs
    cdef int i, idx, comp_idx, cond_idx
    cdef int num_elements = problem.num_elements
    cdef int num_present = problem.present_element_indices.shape[0]
    cdef int num_free = free_stable.shape[0]
    cdef int num_stable = num_free + state.fixed_stable_compset_indices.shape[0]
    cdef int num_fractions = mole_fraction_rhs.shape[0]
    cdef int num_amounts = problem.amount_rhs.shape[0]
    cdef int row = num_stable
    cdef double value
    for i in range(num_stable):
        idx = stable_compset(state, free_stable, i)
        write_row_stable_phase(equilibrium_matrix[i, :], &equilibrium_rhs[i], problem, state.cs_states[idx], num_stable)
        for cond_idx in range(num_fractions):
            value = 0
            for comp_idx in range(num_elements):
                value += mole_fraction_coefficients[cond_idx, comp_idx] * state.mole_fractions[comp_idx]
            write_row_prescribed_moles(equilibrium_matrix[row + cond_idx, :], &equilibrium_rhs[row + cond_idx],
                                       &mole_fraction_coefficients[cond_idx, 0], value, 1 / state.system_amount, problem,
                                       state, idx, num_present + i, num_stable)
        for cond_idx in range(num_amounts):
            write_row_prescribed_moles(equilibrium_matrix[row + num_fractions + cond_idx, :],
                                       &equilibrium_rhs[row + num_fractions + cond_idx],
                                       &problem.amount_coefficients[cond_idx, 0], 0, 1, problem, state, idx,
                                       num_present + i, num_stable)
    # The right-hand side of each combination is the fixed value minus the current value
    for cond_idx in range(num_fractions):
        value = -mole_fraction_rhs[cond_idx]
        for comp_idx in range(num_elements):
            value += mole_fraction_coefficients[cond_idx, comp_idx] * state.mole_fractions[comp_idx]
        equilibrium_rhs[row + cond_idx] -= value
    row += num_fractions
    for cond_idx in range(num_amounts):
        value = -problem.amount_rhs[cond_idx]
        for comp_idx in range(num_elements):
            value += problem.amount_coefficients[cond_idx, comp_idx] * state.mole_fractions[comp_idx] * state.system_amount
        equilibrium_rhs[row + cond_idx] -= value
    fill_rows_of_fixed_values(equilibrium_matrix, equilibrium_rhs, row + num_amounts, problem, state, num_free)


cdef class Equilibrium:
    """
    One live equilibrium: its composition sets, the problem that it solves, its chemical potentials and whether the
    solve converged. The composition sets are those in the equilibrium, fixed composition sets included.
    """
    def __init__(self, list composition_sets, EquilibriumProblem problem, chemical_potentials, bint converged):
        self.composition_sets = composition_sets
        self.problem = problem
        self.chemical_potentials = np.asarray(chemical_potentials, dtype=np.float64)
        self.converged = converged
        self._sensitivities = None

    def sensitivities(self):
        "The EquilibriumSensitivities of the equilibrium, computed once and kept."
        if self._sensitivities is None:
            self._sensitivities = EquilibriumSensitivities(self)
        return self._sensitivities

    def __repr__(self):
        return f"Equilibrium({self.composition_sets}, chemical_potentials={self.chemical_potentials.tolist()}, " \
               f"converged={self.converged})"


cdef class LocalEquilibriumWork:
    "The equilibrium system of a Newton step, its solution and a copy of the rows of the stable composition sets."
    def __init__(self, int size):
        self.size = size
        self.matrix = np.zeros((size, size), order='F')  # Fortran ordering required by call into lapack
        self.rhs = np.zeros(size)
        self.phase_rows = np.zeros((size, size))


cdef LocalEquilibriumWork take_solve_work(int size):
    "Work for an equilibrium system of the size from the pool of this thread, with a zero matrix and right-hand side."
    cdef LocalEquilibriumWork work
    cdef list free = pool_of_thread().get(size)
    if not free:
        return LocalEquilibriumWork(size)
    work = free.pop()
    work.matrix[:, :] = 0
    work.rhs[:] = 0
    return work


cdef void release_solve_work(LocalEquilibriumWork work):
    "Give the work back to the pool of this thread."
    pool_of_thread().setdefault(work.size, []).append(work)


cdef double[:, ::1] starting_dof(EquilibriumProblem problem, list compsets):
    """
    The state variables and site fractions of the composition sets. The conditions give the fixed state variables, and
    the first composition set the free state variables. A step changes a site fraction by a factor
    (step_site_fractions), so a site fraction starts above zero.
    """
    cdef CompositionSet compset
    cdef int idx, i
    cdef double[:, ::1] dof = np.zeros((len(compsets), max([c.dof.shape[0] for c in compsets], default=0)))
    for idx in range(len(compsets)):
        compset = compsets[idx]
        dof[idx, :compset.dof.shape[0]] = compset.dof
        for i in range(problem.num_statevars):
            dof[idx, i] = compsets[0].dof[i]
        for i in range(problem.fixed_statevar_indices.shape[0]):
            dof[idx, problem.fixed_statevar_indices[i]] = problem.fixed_statevar_values[i]
        for i in range(problem.num_statevars, compset.dof.shape[0]):
            if not dof[idx, i] > 0:
                dof[idx, i] = MIN_SITE_FRACTION
    return dof


cdef void start_on_hyperplane(LocalEquilibriumState state, EquilibriumProblem problem):
    """
    Start from the hyperplane through the composition sets. The solver changes the chemical potentials only as much as
    the equilibrium needs, so a chemical potential that it leaves undetermined stays near this start. A component that
    is dilute in each composition set does not tilt the hyperplane.
    """
    cdef CompositionSet compset
    cdef CompositionSetWork csst
    cdef int num_free = problem.free_chempot_indices.shape[0]
    cdef int num_rows = max(len(state.compsets), num_free)
    cdef double[::1, :] compositions = np.zeros((num_rows, num_free), order='F')
    cdef double[::1] energies = np.zeros(num_rows)
    cdef bint finite = True
    cdef bint linear_moles = True
    cdef int idx, i, comp_idx, rank
    for idx in range(len(state.compsets)):
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        for i in range(num_free):
            compositions[idx, i] = csst.masses[problem.free_chempot_indices[i]] / csst.moles_normalization
        energies[idx] = csst.energy
        for i in range(problem.fixed_chempot_indices.shape[0]):
            comp_idx = problem.fixed_chempot_indices[i]
            energies[idx] -= state.chemical_potentials[comp_idx] * csst.masses[comp_idx]
        energies[idx] /= csst.moles_normalization
        finite = finite and fabs(energies[idx]) < INFINITY
        linear_moles = linear_moles and compset.phase_record.linear_moles
    if not finite or num_free == 0:
        return
    points = None if linear_moles else np.array(compositions)
    rank = lstsq(&compositions[0, 0], num_rows, num_free, &energies[0], sqrt(DBL_EPSILON), False)
    for i in range(num_free):
        state.chemical_potentials[problem.free_chempot_indices[i]] = energies[i]
    # The curvature of moles that are not linear in the site fractions, times the chemical potentials, is part of the
    # phase matrix (compute_phase_matrix), so the steps depend on the starting chemical potentials
    if rank < num_free and not linear_moles:
        tangent_hyperplane(state, problem, points, rank)


cdef void tangent_hyperplane(LocalEquilibriumState state, EquilibriumProblem problem, object points, int rank):
    """
    The chemical potentials where the composition sets are too few for one hyperplane through them. `points` has the
    compositions in the free chemical potentials, of rank `rank`, and chemical_potentials has the hyperplane of least
    norm through them. Of all hyperplanes through the points, take the one that the composition sets are nearest to
    internal equilibrium with, where the gradient of G - mu.N is along the gradients of the constraints. The least
    squares are in the metric sqrt(y) of the site fractions, without the constituents at the lower limit. At an
    equilibrium, that hyperplane has its chemical potentials.
    """
    cdef CompositionSet compset
    cdef CompositionSetWork csst
    cdef double[::1] x
    cdef int idx, i
    cdef int num_statevars = problem.num_statevars
    free = np.asarray(problem.free_chempot_indices)
    open_directions = np.linalg.svd(points)[2][rank:].T
    of_potentials, of_multipliers, gradients = [], [], []
    for idx in range(len(state.compsets)):
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        x = state.dof[idx, :compset.dof.shape[0]]
        compset.phase_record.energy_gradient(&csst.grad[0], &x[0])
        compset.phase_record.moles_jacobian(&csst.mass_jac[0, 0], &x[0])
        csst.evaluate_constraint_jac(compset, x)
        y = np.asarray(x)[num_statevars:]
        metric = np.array([0.0 if at_lower_limit(value) else sqrt(value) for value in y])[:, np.newaxis]
        moles = np.asarray(csst.mass_jac)[:, num_statevars:]
        constraints = np.asarray(csst.constraint_jac)[:, num_statevars:]
        of_potentials.append(metric * (moles[free].T @ open_directions))
        of_multipliers.append(metric * constraints.T)
        gradients.append(metric[:, 0] * (np.asarray(csst.grad)[num_statevars:] - np.asarray(state.chemical_potentials) @ moles))
    # The unknowns are the change of the hyperplane along the open directions and the multipliers of the constraints
    matrix = np.hstack([np.concatenate(of_potentials), block_diag(*of_multipliers)])
    solution = np.linalg.lstsq(matrix, np.concatenate(gradients), rcond=sqrt(DBL_EPSILON))[0]
    change = open_directions @ solution[:open_directions.shape[1]]
    for i in range(free.shape[0]):
        state.chemical_potentials[free[i]] += change[i]


cdef class LocalEquilibriumState:
    def __init__(self, EquilibriumProblem problem, list compsets):
        cdef CompositionSet compset
        cdef CompositionSetWork csst
        cdef int idx, comp_idx
        self.compsets = compsets
        self.fixed_stable_compset_indices = np.array([i for i, compset in enumerate(compsets) if compset.fixed],
                                                     dtype=np.int32)
        self.fixed_amounts = np.zeros(self.fixed_stable_compset_indices.shape[0])
        # By the Gibbs phase rule, each stable composition set fixes one free potential
        self.max_num_free_stable_phases = problem.free_chempot_indices.shape[0] + \
            problem.free_statevar_indices.shape[0] - self.fixed_stable_compset_indices.shape[0] - \
            problem.chempot_rhs.shape[0]
        self.cs_states = [take_work(compset, problem.of_phase(compset.phase_record.phase_name)) for compset in compsets]
        self.work = None
        self.dof = starting_dof(problem, compsets)
        self.iteration = 0
        self.times_compset_added = np.zeros(len(compsets), dtype=np.int32)
        self.phase_amt = np.array([compset.NP for compset in compsets])
        self.chemical_potentials = problem.chemical_potentials()
        self.next_chemical_potentials = np.zeros(problem.num_elements)
        self.delta_statevars = np.zeros(problem.num_statevars)
        self.last_statevar_step = np.zeros(problem.num_statevars)
        self.statevar_below = np.zeros(problem.num_statevars)
        self.statevar_above = np.zeros(problem.num_statevars)
        self.phase_compositions = np.zeros((len(compsets), problem.num_elements))
        # A composition set of a phase that the absent elements keep from forming is not part of the equilibrium
        self.set_free_stable_compsets(problem, [idx for idx, compset in enumerate(compsets) if not compset.fixed and
                                                compset.NP > 0 and
                                                problem.of_phase(compset.phase_record.phase_name).can_form])
        self.system_amount = 0
        self.mole_fractions = np.zeros(problem.num_elements)
        for idx in range(len(compsets)):
            compset = compsets[idx]
            csst = self.cs_states[idx]
            # The driving force of a composition set outside the equilibrium needs its energy
            csst.evaluate_energy(compset, self.dof[idx, :compset.dof.shape[0]])
            csst.moles_normalization = 0
            for comp_idx in range(problem.num_elements):
                self.phase_compositions[idx, comp_idx] = csst.masses[comp_idx]
                csst.moles_normalization += csst.masses[comp_idx]
            # The amounts of the state are in formula units, those of the composition sets in moles of atoms
            self.phase_amt[idx] /= csst.moles_normalization
        for idx in range(self.fixed_stable_compset_indices.shape[0]):
            self.fixed_amounts[idx] = self.phase_amt[self.fixed_stable_compset_indices[idx]]
        start_on_hyperplane(self, problem)

    def release(self):
        "Give the work of the composition sets and of the solve back to the pool of this thread."
        cdef CompositionSetWork csst
        for csst in self.cs_states:
            release_work(csst)
        self.cs_states = []
        if self.work is not None:
            release_solve_work(self.work)
            self.work = None

    cdef void set_free_stable_compsets(self, EquilibriumProblem problem, object indices):
        "Set the composition sets in the equilibrium whose amounts are free. The others, unless fixed, have no amount."
        cdef int idx
        self.free_stable_compset_indices = np.array(sorted(indices), dtype=np.int32)
        self.stable_compset_indices = np.union1d(self.free_stable_compset_indices, self.fixed_stable_compset_indices).astype(np.int32)
        # The brackets of the state variables (bracket_state_variables) are from other composition sets
        self.statevar_below[:] = -INFINITY
        self.statevar_above[:] = INFINITY
        self.statevars_resolved = False
        for idx in range(len(self.compsets)):
            if idx not in self.stable_compset_indices:
                self.phase_amt[idx] = 0

    @cython.boundscheck(False)
    cpdef void recompute(self, EquilibriumProblem problem, bint curvature_correction=False):
        """
        Evaluate the composition sets in the equilibrium (CompositionSetWork.evaluate) and the system's amount and mole
        fractions. Metastable composition sets are not part of the equilibrium system.
        """
        cdef CompositionSet compset
        cdef CompositionSetWork csst
        cdef double[::1] x
        cdef int i, idx, comp_idx
        for i in range(self.stable_compset_indices.shape[0]):
            idx = self.stable_compset_indices[i]
            compset = self.compsets[idx]
            csst = self.cs_states[idx]
            x = self.dof[idx, :compset.dof.shape[0]]
            csst.evaluate(compset, x, self.chemical_potentials, curvature_correction)
            for comp_idx in range(problem.num_elements):
                self.phase_compositions[idx, comp_idx] = csst.masses[comp_idx]
        self.sum_amounts()

    @cython.boundscheck(False)
    cpdef void update_composition_sets(self, EquilibriumProblem problem):
        "Write the state variables, site fractions and amounts of the state to its composition sets."
        cdef CompositionSet compset
        cdef CompositionSetWork csst
        cdef double[::1] x
        cdef double moles
        cdef int idx, comp_idx
        for idx in range(len(self.compsets)):
            compset = self.compsets[idx]
            csst = self.cs_states[idx]
            x = self.dof[idx, :compset.dof.shape[0]]
            csst.evaluate_energy(compset, x)
            moles = 0
            for comp_idx in range(problem.num_elements):
                moles += csst.masses[comp_idx]
            compset.update(x[problem.num_statevars:], self.phase_amt[idx] * moles, x[:problem.num_statevars])

    @cython.boundscheck(False)
    cdef void sum_amounts(self):
        "The system's amount and mole fractions, from the amounts of the composition sets in the equilibrium."
        cdef CompositionSetWork csst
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

cdef int equilibrium_system_size(EquilibriumProblem problem, LocalEquilibriumState state, int num_free_stable) except -1:
    """
    The size of the equilibrium system with num_free_stable free stable composition sets. The unknowns are the chemical
    potentials of the present elements, the amounts of the stable composition sets and all state variables. Each
    condition is a row, and so is each stable composition set.
    """
    cdef int num_stable = num_free_stable + state.fixed_stable_compset_indices.shape[0]
    cdef int num_unknowns = problem.present_element_indices.shape[0] + num_stable + problem.num_statevars
    if num_stable + problem.fraction_rhs.shape[0] + problem.amount_rhs.shape[0] + problem.chempot_rhs.shape[0] \
            + problem.fixed_chempot_indices.shape[0] + problem.fixed_statevar_indices.shape[0] \
            + state.fixed_stable_compset_indices.shape[0] != num_unknowns:
        raise ValueError('Conditions do not obey Gibbs Phase Rule')
    return num_unknowns


cpdef construct_equilibrium_system(EquilibriumProblem problem, LocalEquilibriumState state, object free_stable=None):
    """
    The equilibrium system at the state, with the fixed mole fractions in the order of the conditions. The free stable
    composition sets are `free_stable`, or those of the state.
    """
    cdef int[::1] free = state.free_stable_compset_indices if free_stable is None else np.asarray(free_stable, dtype=np.int32)
    cdef int size = equilibrium_system_size(problem, state, free.shape[0])
    equilibrium_matrix = np.zeros((size, size), order='F')  # Fortran ordering required by call into lapack
    equilibrium_rhs = np.zeros(size)
    fill_equilibrium_system(equilibrium_matrix, equilibrium_rhs, problem, state, free, False)
    return equilibrium_matrix, equilibrium_rhs


def configuration_weights(EquilibriumProblem problem, LocalEquilibriumState state):
    """
    For each composition set, the coefficients of the changes of its site fractions in each row of the equilibrium
    system (write_row_prescribed_moles): zero but in the rows of the fixed mole fractions and amounts of the stable
    composition sets.
    """
    cdef CompositionSetWork csst
    cdef int i, idx, row, num_fractions = problem.fraction_rhs.shape[0]
    cdef int num_stable = state.stable_compset_indices.shape[0]
    cdef double value
    cdef double[::1] row_coefficients
    num_rows = num_stable + num_fractions + problem.amount_rhs.shape[0] + problem.chempot_rhs.shape[0] + \
        problem.fixed_chempot_indices.shape[0] + problem.fixed_statevar_indices.shape[0] + \
        state.fixed_stable_compset_indices.shape[0]
    weights = [np.zeros((num_rows, csst.delta_y.shape[0])) for csst in state.cs_states]
    # The rows of the fractions are of x, one over the moles of the system for each mole, and those of the amounts of n
    rows = [(np.array(problem.fraction_coefficients[row]), True) for row in range(num_fractions)] + \
        [(np.array(problem.amount_coefficients[row]), False) for row in range(problem.amount_rhs.shape[0])]
    for idx in state.stable_compset_indices:
        csst = state.cs_states[idx]
        moles_jac = np.asarray(csst.mass_jac)[:, problem.num_statevars:]
        for row, (coefficients, of_fractions) in enumerate(rows):
            per_amount = 1 / state.system_amount if of_fractions else 1.0
            value = coefficients @ np.asarray(state.mole_fractions) if of_fractions else 0.0
            row_coefficients = coefficients
            if configuration_matters(csst, &row_coefficients[0], value, problem.num_statevars):
                weights[idx][num_stable + row] = per_amount * state.phase_amt[idx] * ((coefficients - value) @ moles_jac)
    return weights


cdef class EquilibriumSensitivities:
    """
    The sensitivities of an equilibrium to its conditions, from one singular value decomposition of its equilibrium
    system (Sundman et al., 2015, Eqs. 73, 74 and 78). Each condition is a row of the system, so a unit change of the
    right-hand side of its row gives the changes of the chemical potentials of all elements, of the state variables, of
    the amounts of the composition sets (moles of atoms) and of their site fractions, with the phases held fixed. Where
    the equilibrium does not determine an unknown, the sensitivities are the least-norm solution, and `null_space` has
    the changes of the unknowns that the equilibrium leaves free (rows). Where the change of a condition has no solution,
    all sensitivities to it are NaN. Each sensitivity checks that the composition sets and chemical potentials of the
    equilibrium and the parameters of its phases did not change.
    """
    def __init__(self, Equilibrium equilibrium):
        cdef LocalEquilibriumState state
        cdef CompositionSetWork csst
        problem = equilibrium.problem
        cdef double[::1] chemical_potentials = problem.internal_potentials(equilibrium.chemical_potentials)
        compsets = equilibrium.composition_sets
        self.problem = problem
        self.num_elements, self.num_statevars = problem.num_elements, problem.num_statevars
        state = LocalEquilibriumState(problem, compsets)
        state.chemical_potentials[:] = chemical_potentials
        state.recompute(problem)
        self.num_stable = state.stable_compset_indices.shape[0]
        self.stable = np.concatenate([state.free_stable_compset_indices, state.fixed_stable_compset_indices]).astype(int)
        self.phase_amounts = np.array(state.phase_amt)
        self.responses = [(np.array(csst.c_component), np.array(csst.c_statevars), csst.moles_normalization,
                           np.array(csst.moles_normalization_grad)) for csst in state.cs_states]
        self.inverse_phase_matrices = [np.array(csst.full_e_matrix)[:csst.delta_y.shape[0], :csst.delta_y.shape[0]]
                                       for csst in state.cs_states]
        self.configuration_weights = configuration_weights(problem, state)
        matrix, _ = construct_equilibrium_system(problem, state)
        state.release()
        self.matrix = np.asarray(matrix)
        # Rows scaled by powers of two near their largest entries, exactly (linalg.equilibrate_rows)
        largest = np.max(np.abs(self.matrix), axis=1)
        self.row_scale = np.where(largest > 0, np.ldexp(1.0, -np.frexp(largest)[1]), 1.0)
        self.U, self.singular_values, self.Vt = np.linalg.svd(self.matrix * self.row_scale[:, np.newaxis])
        rank = int(np.count_nonzero(self.singular_values > SENSITIVITY_RCOND * self.singular_values[0])) \
            if self.singular_values.shape[0] > 0 else 0
        self.rank = rank
        self.null_space = self.Vt[rank:]
        self.undetermined = np.any(np.abs(self.null_space) > sqrt(DBL_EPSILON), axis=0)
        # The rows that determine one unknown alone (fill_rows_of_fixed_values) give it exactly
        single = np.count_nonzero(self.matrix, axis=1) == 1
        self.single_rows = np.flatnonzero(single)
        self.single_columns = np.argmax(self.matrix[single] != 0, axis=1)
        self.snapshot = self._state(equilibrium)

    def _state(self, Equilibrium equilibrium):
        return ([np.array(compset.dof) for compset in equilibrium.composition_sets],
                [compset.NP for compset in equilibrium.composition_sets], np.array(equilibrium.chemical_potentials),
                [np.array(compset.phase_record.parameters) for compset in equilibrium.composition_sets])
        
    def check(self, Equilibrium equilibrium):
        "Raise a ValueError if the composition sets, chemical potentials or parameters changed since the decomposition."
        dofs, amounts, potentials, parameters = self._state(equilibrium)
        old_dofs, old_amounts, old_potentials, old_parameters = self.snapshot
        if not (all(np.array_equal(a, b) for a, b in zip(dofs, old_dofs)) and amounts == old_amounts and
                np.array_equal(potentials, old_potentials) and
                all(np.array_equal(a, b) for a, b in zip(parameters, old_parameters))):
            raise ValueError('The equilibrium changed since its sensitivities were computed')

    def of_row(self, int row):
        """
        The changes of the chemical potentials (all elements), of the state variables, of the amounts of the
        composition sets (moles of atoms) and of the site fractions of each composition set for a unit change of the
        right-hand side of `row` of the equilibrium system.
        """
        rhs = np.zeros(self.matrix.shape[0])
        rhs[row] = 1
        solution = self._solve(rhs)[:, np.newaxis]
        moved = [np.zeros((c_component.shape[1], 1)) for c_component, _, _, _ in self.responses]
        delta_chemical_potentials, delta_statevars, delta_phase_amounts, delta_site_fractions = \
            self._deltas(solution, moved)
        return (delta_chemical_potentials[:, 0], delta_statevars[:, 0], delta_phase_amounts[:, 0],
                [delta_y[:, 0] for delta_y in delta_site_fractions])

    def of_unknowns(self):
        """
        The changes of the chemical potentials, state variables, amounts and site fractions (as in of_parameters) for a
        unit change of each unknown of the equilibrium system.
        """
        moved = [np.zeros((c_component.shape[1], self.matrix.shape[1])) for c_component, _, _, _ in self.responses]
        return self._deltas(np.eye(self.matrix.shape[1]), moved)

    def determines(self, responses):
        """
        Whether the equilibrium determines a property, from the changes of the property for a unit change of each
        unknown (of_unknowns). The property is determined if it does not change along the null space.
        """
        responses = np.asarray(responses, dtype=np.float64)
        return not np.any(np.abs(self.null_space @ responses) > sqrt(DBL_EPSILON) * np.linalg.norm(responses))

    def _solve(self, rhs):
        """
        The least-norm solution of the equilibrium system for the right-hand side, where a row that determines one
        unknown alone gives it exactly, or NaN if the change of the conditions has no solution.
        """
        projected = self.U[:, :self.rank].T @ (rhs * self.row_scale)
        solution = self.Vt[:self.rank].T @ (projected / self.singular_values[:self.rank])
        if np.sum(np.square(self.matrix @ solution - rhs)) > INFEASIBLE_RESIDUAL:
            solution[:] = np.nan
        solution[self.single_columns] = rhs[self.single_rows] / self.matrix[self.single_rows, self.single_columns]
        return solution

    def _deltas(self, solutions, moved):
        """
        The changes of the chemical potentials, state variables, amounts and site fractions for each column of the
        solutions of the equilibrium system, with `moved`, the changes of the site fractions of each composition set at
        fixed chemical potentials and state variables.
        """
        cdef int i, idx
        cdef int num_present = self.problem.present_element_indices.shape[0]
        # The chemical potential of an absent element is -inf, which no condition changes
        delta_chemical_potentials = np.zeros((self.num_elements, solutions.shape[1]))
        delta_chemical_potentials[np.asarray(self.problem.present_element_indices)] = solutions[:num_present]
        delta_statevars = solutions[num_present + self.num_stable:]
        delta_site_fractions = [c_statevars @ delta_statevars + c_component.T @ delta_chemical_potentials + move
                                for (c_component, c_statevars, _, _), move in zip(self.responses, moved)]
        delta_phase_amounts = np.zeros((len(self.responses), solutions.shape[1]))
        for i in range(self.num_stable):
            idx = self.stable[i]
            _, _, moles, moles_grad = self.responses[idx]
            # From the change of the amount in formula units to the change of NP = amount * M, with M the moles per
            # formula unit
            delta_phase_amounts[idx] = solutions[num_present + i] * moles + \
                self.phase_amounts[idx] * (moles_grad[self.num_statevars:] @ delta_site_fractions[idx])
        return delta_chemical_potentials, delta_statevars, delta_phase_amounts, delta_site_fractions

    def of_parameters(self, list energy_gradients, list mixed_hessians):
        """
        The derivatives of the chemical potentials (elements x parameters), of the state variables, of the amounts of
        the composition sets (moles of atoms) and of the site fractions of each composition set with respect to the
        parameters of the energy. energy_gradients has dG/dp of each composition set, and mixed_hessians has the
        derivatives of the gradient of G in the site fractions with respect to the parameters (site fractions x
        parameters). A parameter moves the energy of a stable composition set off the hyperplane, and the minimum of
        each composition set by -E d(grad G)/dp, with E the inverse phase matrix.
        """
        cdef int i, idx
        num_parameters = energy_gradients[0].shape[0] if len(energy_gradients) > 0 else 0
        moved = [-inverse @ hessian for inverse, hessian in zip(self.inverse_phase_matrices, mixed_hessians)]
        rhs = np.zeros((self.matrix.shape[0], num_parameters))
        for i in range(self.num_stable):
            idx = self.stable[i]
            rhs[i] = energy_gradients[idx]
            rhs -= self.configuration_weights[idx] @ moved[idx]
        solutions = np.empty((self.matrix.shape[1], num_parameters))
        for k in range(num_parameters):
            solutions[:, k] = self._solve(rhs[:, k])
        return self._deltas(solutions, moved)

    def of_condition(self, str name):
        "The sensitivities (of_row) to the condition of that name, a fixed fraction, amount or combination of potentials."
        if name not in self.problem.condition_names:
            if self.problem.absent_element_indices.shape[0] > 0:
                # The condition is of an absent component, and no derivative along a composition exists on that edge of
                # the composition space
                return tuple(np.full(n, np.nan) for n in (self.num_elements, self.num_statevars, len(self.responses))) \
                    + ([np.full(response[0].shape[1], np.nan) for response in self.responses],)
            raise ValueError(f'{name} is not a condition of the present calculation')
        return self.of_row(self.num_stable + self.problem.condition_names.index(name))

    def of_chemical_potential(self, int element):
        "The sensitivities (of_row) to the fixed chemical potential of an element."
        fixed = list(np.asarray(self.problem.fixed_chempot_indices))
        if element not in fixed:
            raise ValueError('The chemical potential is not a condition of the present calculation')
        return self.of_row(self.num_stable + len(self.problem.condition_names) + fixed.index(element))

    def of_state_variable(self, int statevar):
        "The sensitivities (of_row) to a fixed state variable, by its index."
        fixed = list(np.asarray(self.problem.fixed_statevar_indices))
        if statevar not in fixed:
            raise ValueError('The state variable is not a condition of the present calculation')
        return self.of_row(self.num_stable + len(self.problem.condition_names) +
                           self.problem.fixed_chempot_indices.shape[0] + fixed.index(statevar))
