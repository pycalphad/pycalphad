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
from libc.float cimport DBL_EPSILON
from pycalphad.core.linalg cimport lstsq, lstsq_check_infeasible
from pycalphad.core.compset_refinement cimport CompositionSetWork, at_lower_limit, take_work, release_work, \
    pool_of_thread
from pycalphad.core.tolerances cimport MIN_SITE_FRACTION, SUM_RTOL
from pycalphad.core.problem cimport EquilibriumProblem


cdef inline int stable_compset(LocalEquilibriumState state, int[::1] free_stable, int i) noexcept:
    "The ith stable composition set, where the free composition sets come before those with a fixed amount"
    return free_stable[i] if i < free_stable.shape[0] else state.fixed_stable_compset_indices[i - free_stable.shape[0]]


cdef void write_row_stable_phase(double[:] out_row, double* out_rhs, EquilibriumProblem problem, LocalEquilibriumState state,
                                 CompositionSetWork csst):
    "The row of a stable composition set, which is on the hyperplane of the chemical potentials"
    cdef int first_statevar = out_row.shape[0] - problem.free_statevar_indices.shape[0]
    cdef int i, comp_idx
    for i in range(problem.free_chempot_indices.shape[0]):
        out_row[i] = csst.masses[problem.free_chempot_indices[i]]
    for i in range(problem.free_statevar_indices.shape[0]):
        out_row[first_statevar + i] = -csst.grad[problem.free_statevar_indices[i]]
    out_rhs[0] = csst.energy
    for i in range(problem.fixed_chempot_indices.shape[0]):
        comp_idx = problem.fixed_chempot_indices[i]
        out_rhs[0] -= csst.masses[comp_idx] * state.chemical_potentials[comp_idx]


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
                                     double per_amount, EquilibriumProblem problem, LocalEquilibriumState state, int idx,
                                     int column):
    """
    Add the terms of composition set `idx` to the row of a prescribed combination of the moles of the components,
    coefficients . n (`value` 0, `per_amount` 1), or of their mole fractions, coefficients . x (`value` the current
    coefficients . x, `per_amount` one over the moles of the system). `column` is the column of the amount of a free
    composition set, else -1. A term that cancels to its rounding error is zero, because the solve (lstsq) would scale
    a row of such terms up to an equation.
    """
    cdef CompositionSetWork csst = state.cs_states[idx]
    cdef int num_statevars = problem.num_statevars
    cdef int num_chempots = problem.free_chempot_indices.shape[0]
    cdef int first_statevar = out_row.shape[0] - problem.free_statevar_indices.shape[0]
    cdef int i, j, comp_idx
    cdef double term
    cdef double weight = 0
    cdef double magnitude = 0
    for comp_idx in range(problem.num_elements):
        term = (coefficients[comp_idx] - value) * csst.masses[comp_idx]
        weight += term
        magnitude += fabs(term)
    if column >= 0 and fabs(weight) > SUM_RTOL * magnitude:
        out_row[num_chempots + column] += per_amount * weight
    if not configuration_matters(csst, coefficients, value, num_statevars):
        return
    for j in range(csst.c_G.shape[0]):
        weight = 0
        for comp_idx in range(problem.num_elements):
            weight += (coefficients[comp_idx] - value) * csst.mass_jac[comp_idx, num_statevars + j]
        weight *= per_amount * state.phase_amt[idx]
        for i in range(num_chempots):
            out_row[i] += weight * csst.c_component[problem.free_chempot_indices[i], j]
        for i in range(problem.free_statevar_indices.shape[0]):
            out_row[first_statevar + i] += weight * csst.c_statevars[j, problem.free_statevar_indices[i]]
        out_rhs[0] -= weight * csst.c_G[j]
        for i in range(problem.fixed_chempot_indices.shape[0]):
            comp_idx = problem.fixed_chempot_indices[i]
            out_rhs[0] -= weight * state.chemical_potentials[comp_idx] * csst.c_component[comp_idx, j]


cdef void write_rows_prescribed_potentials(double[::1,:] equilibrium_matrix, double[::1] equilibrium_rhs, int row,
                                           EquilibriumProblem problem, LocalEquilibriumState state):
    "The rows of the prescribed combinations of chemical potentials, of the components of several elements"
    cdef int cond_idx, i, comp_idx
    for cond_idx in range(problem.chempot_rhs.shape[0]):
        equilibrium_rhs[row + cond_idx] = problem.chempot_rhs[cond_idx]
        for i in range(problem.free_chempot_indices.shape[0]):
            equilibrium_matrix[row + cond_idx, i] = problem.chempot_coefficients[cond_idx, problem.free_chempot_indices[i]]
        for i in range(problem.fixed_chempot_indices.shape[0]):
            comp_idx = problem.fixed_chempot_indices[i]
            equilibrium_rhs[row + cond_idx] -= problem.chempot_coefficients[cond_idx, comp_idx] * state.chemical_potentials[comp_idx]


cdef void fill_equilibrium_system(double[::1,:] equilibrium_matrix, double[::1] equilibrium_rhs,
                                  EquilibriumProblem problem, LocalEquilibriumState state, int[::1] free_stable,
                                  bint dependent_balance):
    """
    Write the equilibrium system at the state, with the free stable composition sets `free_stable`. The rows are of the
    stable composition sets (Eq. 60, Sundman et al 2015), then of the prescribed mole fractions, amounts and
    combinations of chemical potentials. With dependent_balance, the rows of the mole fractions are those of the Newton
    steps (EquilibriumProblem.balance_coefficients), else those of EquilibriumProblem.condition_names.
    """
    cdef double[:, ::1] mole_fraction_coefficients = problem.balance_coefficients if dependent_balance \
        else problem.fraction_coefficients
    cdef double[::1] mole_fraction_rhs = problem.balance_rhs if dependent_balance else problem.fraction_rhs
    cdef int i, idx, column, comp_idx, cond_idx
    cdef int num_components = state.chemical_potentials.shape[0]
    cdef int num_free = free_stable.shape[0]
    cdef int num_stable = num_free + state.fixed_stable_compset_indices.shape[0]
    cdef int num_fractions = mole_fraction_rhs.shape[0]
    cdef int num_amounts = problem.amount_rhs.shape[0]
    cdef int row = num_stable
    cdef double value
    for i in range(num_stable):
        idx = stable_compset(state, free_stable, i)
        column = i if i < num_free else -1
        write_row_stable_phase(equilibrium_matrix[i, :], &equilibrium_rhs[i], problem, state, state.cs_states[idx])
        for cond_idx in range(num_fractions):
            value = 0
            for comp_idx in range(num_components):
                value += mole_fraction_coefficients[cond_idx, comp_idx] * state.mole_fractions[comp_idx]
            write_row_prescribed_moles(equilibrium_matrix[row + cond_idx, :], &equilibrium_rhs[row + cond_idx],
                                       &mole_fraction_coefficients[cond_idx, 0], value, 1 / state.system_amount, problem,
                                       state, idx, column)
        for cond_idx in range(num_amounts):
            write_row_prescribed_moles(equilibrium_matrix[row + num_fractions + cond_idx, :],
                                       &equilibrium_rhs[row + num_fractions + cond_idx],
                                       &problem.amount_coefficients[cond_idx, 0], 0, 1, problem, state, idx,
                                       column)
    # The right-hand side of each combination is the prescribed value minus the current value
    for cond_idx in range(num_fractions):
        value = -mole_fraction_rhs[cond_idx]
        for comp_idx in range(num_components):
            value += mole_fraction_coefficients[cond_idx, comp_idx] * state.mole_fractions[comp_idx]
        equilibrium_rhs[row + cond_idx] -= value
    row += num_fractions
    for cond_idx in range(num_amounts):
        value = -problem.amount_rhs[cond_idx]
        for comp_idx in range(num_components):
            value += problem.amount_coefficients[cond_idx, comp_idx] * state.mole_fractions[comp_idx] * state.system_amount
        equilibrium_rhs[row + cond_idx] -= value
    write_rows_prescribed_potentials(equilibrium_matrix, equilibrium_rhs, row + num_amounts, problem, state)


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
        self.set_free_stable_compsets(problem, np.nonzero([((compset.fixed==False) and (compset.NP>0)) for compset in compsets])[0])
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

cdef int equilibrium_system_size(EquilibriumProblem problem, LocalEquilibriumState state, int num_free_stable,
                                 int num_reserved_rows) except -1:
    "The size of the equilibrium system with num_free_stable free stable composition sets."
    cdef int num_free_variables = problem.free_chempot_indices.shape[0] + num_free_stable + \
        problem.free_statevar_indices.shape[0]
    if num_free_stable + state.fixed_stable_compset_indices.shape[0] + problem.fraction_rhs.shape[0] \
            + num_reserved_rows + problem.amount_rhs.shape[0] + problem.chempot_rhs.shape[0] \
            != num_free_variables:
        raise ValueError('Conditions do not obey Gibbs Phase Rule')
    return num_free_variables


cpdef construct_equilibrium_system(EquilibriumProblem problem, LocalEquilibriumState state, int num_reserved_rows,
                                   object free_stable=None):
    """
    The equilibrium system at the state, with the prescribed mole fractions in the order of the conditions, and
    num_reserved_rows empty rows at the end. The free stable composition sets are `free_stable`, or those of the state.
    """
    cdef int[::1] free = state.free_stable_compset_indices if free_stable is None else np.asarray(free_stable, dtype=np.int32)
    cdef int size = equilibrium_system_size(problem, state, free.shape[0], num_reserved_rows)
    equilibrium_matrix = np.zeros((size, size), order='F')  # Fortran ordering required by call into lapack
    equilibrium_rhs = np.zeros(size)
    fill_equilibrium_system(equilibrium_matrix, equilibrium_rhs, problem, state, free, False)
    return equilibrium_matrix, equilibrium_rhs


cdef void phase_amount_differentials_to_atoms(EquilibriumProblem problem, LocalEquilibriumState state,
                                               double[::1] delta_chemical_potentials,
                                               double[::1] delta_statevars, double[::1] delta_phase_amounts):
    "The changes of the amounts in formula units to changes of NP = phase_amt * M, with M the moles per formula unit"
    cdef CompositionSetWork csst
    cdef double[::1] delta_y
    cdef double delta_moles
    cdef int idx, i
    for idx in range(len(state.compsets)):
        csst = state.cs_states[idx]
        delta_y = site_fraction_differential(csst, delta_chemical_potentials, delta_statevars)
        delta_moles = 0
        for i in range(delta_y.shape[0]):
            delta_moles += csst.moles_normalization_grad[problem.num_statevars + i] * delta_y[i]
        delta_phase_amounts[idx] = delta_phase_amounts[idx] * csst.moles_normalization + state.phase_amt[idx] * delta_moles

cdef EquilibriumProblem releasing(EquilibriumProblem problem, int statevar_idx, int component_idx):
    """
    The problem with the fixed state variable `statevar_idx` and the fixed chemical potential of the component
    `component_idx` free (-1 for neither). The released variable is the last of its kind, so its column is the last of
    the state variables or of the chemical potentials in the equilibrium system.
    """
    cdef EquilibriumProblem released = problem.copy()
    fixed_statevars = np.asarray(problem.fixed_statevar_indices)
    fixed_potentials = np.asarray(problem.fixed_chempot_indices)
    kept = fixed_statevars != statevar_idx
    if statevar_idx >= 0:
        released.free_statevar_indices = np.append(problem.free_statevar_indices, statevar_idx).astype(np.int32)
        released.fixed_statevar_indices = fixed_statevars[kept].astype(np.int32)
        released.fixed_statevar_values = np.asarray(problem.fixed_statevar_values)[kept].astype(float)
    if component_idx >= 0:
        released.free_chempot_indices = np.append(problem.free_chempot_indices, component_idx).astype(np.int32)
        released.fixed_chempot_values = np.asarray(problem.fixed_chempot_values)[fixed_potentials != component_idx]
        released.fixed_chempot_indices = fixed_potentials[fixed_potentials != component_idx].astype(np.int32)
    return released


cdef tuple unit_change_differentials(EquilibriumProblem problem, LocalEquilibriumState state, double[::1, :] equilibrium_matrix,
                                     double[::1] equilibrium_rhs):
    """
    Solve the equilibrium system for the unit change of a condition in its right-hand side. Returns the changes of the
    chemical potentials, of the state variables and of the amounts of the composition sets (moles of atoms).
    """
    cdef int num_potentials = problem.free_chempot_indices.shape[0]
    cdef int num_free_stable = state.free_stable_compset_indices.shape[0]
    cdef double[::1] delta_chemical_potentials = np.zeros(problem.num_elements)
    cdef double[::1] delta_statevars = np.zeros(problem.num_statevars)
    cdef double[::1] delta_phase_amounts = np.zeros(len(state.compsets))
    cdef int i
    lstsq_check_infeasible(equilibrium_matrix, equilibrium_rhs, equilibrium_rhs)
    for i in range(num_potentials):
        delta_chemical_potentials[problem.free_chempot_indices[i]] = equilibrium_rhs[i]
    for i in range(num_free_stable):
        delta_phase_amounts[state.free_stable_compset_indices[i]] = equilibrium_rhs[num_potentials + i]
    for i in range(problem.free_statevar_indices.shape[0]):
        delta_statevars[problem.free_statevar_indices[i]] = equilibrium_rhs[num_potentials + num_free_stable + i]
    phase_amount_differentials_to_atoms(problem, state, delta_chemical_potentials, delta_statevars, delta_phase_amounts)
    return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)


cpdef state_variable_differential(EquilibriumProblem problem, LocalEquilibriumState state, int target_statevar_index):
    "Differentials for a unit change of a fixed state variable (Sundman et al 2015, Eq. 74)."
    cdef EquilibriumProblem released = releasing(problem, target_statevar_index, -1)
    equilibrium_matrix, equilibrium_rhs = construct_equilibrium_system(released, state, 1)
    equilibrium_rhs[:] = 0
    # The target state variable is the last column
    equilibrium_matrix[-1, -1] = 1
    equilibrium_rhs[-1] = 1
    return unit_change_differentials(released, state, equilibrium_matrix, equilibrium_rhs)


cpdef fixed_condition_row_differential(EquilibriumProblem problem, LocalEquilibriumState state, int target_row_index):
    """
    Differentials for a unit change of the right-hand side of a condition row, which is a prescribed combination of
    mole fractions, of moles or of chemical potentials. target_row_index is the row of the condition in
    EquilibriumProblem.condition_names, or -1 for a condition that is not a row.
    """
    if target_row_index < 0 or target_row_index >= len(problem.condition_names):
        if problem.absent_element_indices.shape[0] > 0:
            # The fraction is of an absent component (without_absent_components). No derivative along a composition
            # exists on that edge of the composition space.
            return np.full(problem.num_elements, np.nan), np.full(problem.num_statevars, np.nan), np.full(len(state.compsets), np.nan)
        raise ValueError('Target condition is not part of the present calculation')
    equilibrium_matrix, equilibrium_rhs = construct_equilibrium_system(problem, state, 0)
    equilibrium_rhs[:] = 0
    # The condition rows follow the rows of the stable composition sets
    equilibrium_rhs[state.free_stable_compset_indices.shape[0] + state.fixed_stable_compset_indices.shape[0]
                    + target_row_index] = 1
    return unit_change_differentials(problem, state, equilibrium_matrix, equilibrium_rhs)


cpdef chemical_potential_differential(EquilibriumProblem problem, LocalEquilibriumState state, int target_component_index):
    "Differentials for a unit change of a fixed chemical potential (Sundman et al 2015, Eq. 74)."
    if target_component_index not in np.asarray(problem.fixed_chempot_indices):
        raise ValueError('Target chemical potential was not fixed in the present calculation')
    cdef EquilibriumProblem released = releasing(problem, -1, target_component_index)
    equilibrium_matrix, equilibrium_rhs = construct_equilibrium_system(released, state, 1)
    equilibrium_rhs[:] = 0
    # The target chemical potential is the last column of the chemical potentials
    equilibrium_matrix[-1, released.free_chempot_indices.shape[0] - 1] = 1
    equilibrium_rhs[-1] = 1
    return unit_change_differentials(released, state, equilibrium_matrix, equilibrium_rhs)


cpdef site_fraction_differential(CompositionSetWork csst, double[::1] delta_chempots, double[::1] delta_statevars):
    "Sundman et al 2015, Eq. 78"
    cdef double[::1] delta_y = np.zeros(csst.delta_y.shape[0])
    cdef int i, chempot_idx, statevar_idx
    for i in range(delta_y.shape[0]):
        for statevar_idx in range(delta_statevars.shape[0]):
            delta_y[i] += csst.c_statevars[i, statevar_idx] * delta_statevars[statevar_idx]
        for chempot_idx in range(delta_chempots.shape[0]):
            delta_y[i] += csst.c_component[chempot_idx, i] * delta_chempots[chempot_idx]
    return np.asarray(delta_y)


def state_at_solution(list compsets, EquilibriumProblem problem, double[::1] chemical_potentials):
    "The evaluated state of an equilibrium of the problem: its composition sets and chemical potentials."
    state = LocalEquilibriumState(problem, compsets)
    state.chemical_potentials[:] = chemical_potentials
    state.recompute(problem)
    return state
