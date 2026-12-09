"""
The equilibrium system of Sundman et al. (2015): the conditions of a calculation (SystemSpecification), the state of
the iterations (SystemState), the rows of the system, and the differentials of an equilibrium.
"""
cimport cython
import numpy as np
cimport numpy as np
from pycalphad.core.composition_set cimport CompositionSet
from scipy.linalg import block_diag
from libc.math cimport sqrt, fabs, INFINITY
from libc.float cimport DBL_EPSILON
from pycalphad.core.linalg cimport lstsq, lstsq_check_infeasible
from pycalphad.core.compset_refinement cimport CompsetState, at_lower_limit
from pycalphad.core.tolerances cimport MIN_SITE_FRACTION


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
                                  SystemSpecification spec, SystemState state, bint dependent_balance):
    """
    Write the equilibrium system at the state. With dependent_balance, the rows of the prescribed mole fractions are the
    rows of the Newton steps (SystemSpecification.balance_coefficients). Otherwise these rows are the prescribed mole
    fractions in the order of SystemSpecification.condition_names.
    """
    cdef double[:, ::1] mole_fraction_coefficients = spec.balance_coefficients if dependent_balance \
        else spec.prescribed_mole_fraction_coefficients
    cdef double[::1] mole_fraction_rhs = spec.balance_rhs if dependent_balance else spec.prescribed_mole_fraction_rhs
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
                   int[::1] fixed_statevar_indices, double[::1] fixed_statevar_values,
                   int[::1] fixed_stable_compset_indices,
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
        # The values of the fixed state variables, in the order of fixed_statevar_indices
        self.fixed_statevar_values = fixed_statevar_values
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
                np.array(self.fixed_statevar_indices), np.array(self.fixed_statevar_values),
                np.array(self.fixed_stable_compset_indices),
                np.array(self.fixed_chempot_coefs), np.array(self.fixed_chempot_rhs), self.condition_names,
                np.array(self.absent_element_indices))
    def __setstate__(self, state):
        self.__init__(*state)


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
        self.cs_states = [CompsetState(compset) for compset in compsets]
        for compset in compsets:
            max_num_dof = max(max_num_dof, compset.dof.shape[0])
        self.dof = np.zeros((len(compsets), max_num_dof))
        for idx in range(len(compsets)):
            compset = compsets[idx]
            self.dof[idx, :compset.dof.shape[0]] = compset.dof
            # The state variables are those of the system. The conditions give the fixed state variables, and the first
            # composition set gives the start of the free state variables.
            for i in range(spec.num_statevars):
                self.dof[idx, i] = compsets[0].dof[i]
            for i in range(spec.fixed_statevar_indices.shape[0]):
                self.dof[idx, spec.fixed_statevar_indices[i]] = spec.fixed_statevar_values[i]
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
        cdef int idx
        self.free_stable_compset_indices = np.array(sorted(indices), dtype=np.int32)
        self.stable_compset_indices = np.union1d(self.free_stable_compset_indices, spec.fixed_stable_compset_indices).astype(np.int32)
        # The brackets of the state variables (bracket_state_variables) are from other composition sets
        self.statevar_below[:] = -INFINITY
        self.statevar_above[:] = INFINITY
        self.statevars_resolved = False
        for idx in range(len(self.compsets)):
            if idx not in self.stable_compset_indices:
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
        self.sum_amounts()

    @cython.boundscheck(False)
    cpdef void update_composition_sets(self, SystemSpecification spec):
        "Write the state variables, site fractions and amounts of the state to its composition sets."
        cdef CompositionSet compset
        cdef CompsetState csst
        cdef double[::1] x
        cdef double moles
        cdef int idx, comp_idx
        for idx in range(len(self.compsets)):
            compset = self.compsets[idx]
            csst = self.cs_states[idx]
            x = self.dof[idx, :compset.dof.shape[0]]
            csst.evaluate_energy(compset, x)
            moles = 0
            for comp_idx in range(spec.num_components):
                moles += csst.masses[comp_idx]
            compset.update(x[spec.num_statevars:], self.phase_amt[idx] * moles, x[:spec.num_statevars])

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
    fill_equilibrium_system(equilibrium_matrix, equilibrium_rhs, spec, state, False)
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
