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
from pycalphad.core.condition_rows import condition_rows
import pycalphad.variables as v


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
                                     double per_amount, SystemSpecification spec, SystemState state,
                                     int[::1] free_stable, int idx):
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
    cdef int num_compsets = free_stable.shape[0]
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
            if free_stable[i] == idx:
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
                                  SystemSpecification spec, SystemState state, int[::1] free_stable,
                                  bint dependent_balance):
    """
    Write the equilibrium system at the state, with the free stable composition sets `free_stable`. With
    dependent_balance, the rows of the prescribed mole fractions are the
    rows of the Newton steps (SystemSpecification.balance_coefficients). Otherwise these rows are the prescribed mole
    fractions in the order of SystemSpecification.condition_names.
    """
    cdef double[:, ::1] mole_fraction_coefficients = spec.balance_coefficients if dependent_balance \
        else spec.prescribed_mole_fraction_coefficients
    cdef double[::1] mole_fraction_rhs = spec.balance_rhs if dependent_balance else spec.prescribed_mole_fraction_rhs
    cdef int i, idx, comp_idx, cond_idx
    cdef CompsetState csst
    cdef int num_components = state.chemical_potentials.shape[0]
    cdef int num_free = free_stable.shape[0]
    cdef int num_stable = num_free + spec.fixed_stable_compset_indices.shape[0]
    cdef int num_fractions = mole_fraction_rhs.shape[0]
    cdef int num_amounts = spec.prescribed_mole_amount_rhs.shape[0]
    cdef int row = num_stable
    cdef double value

    # Rows of the stable composition sets. The free composition sets come first, then the composition sets with a fixed
    # amount (Eq. 60, Sundman et al 2015).
    for i in range(num_stable):
        idx = free_stable[i] if i < num_free else spec.fixed_stable_compset_indices[i - num_free]
        csst = state.cs_states[idx]
        # Each stable composition set is on the hyperplane
        write_row_stable_phase(equilibrium_matrix[i, :], &equilibrium_rhs[i], spec.free_chemical_potential_indices,
                               free_stable, spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                               state.chemical_potentials, csst.masses, csst.grad, csst.energy)
        # The terms of each stable composition set in the rows of the prescribed combinations of mole fractions and
        # moles
        for cond_idx in range(num_fractions):
            value = 0
            for comp_idx in range(num_components):
                value += mole_fraction_coefficients[cond_idx, comp_idx] * state.mole_fractions[comp_idx]
            write_row_prescribed_moles(equilibrium_matrix[row + cond_idx, :], &equilibrium_rhs[row + cond_idx],
                                       &mole_fraction_coefficients[cond_idx, 0], value, 1 / state.system_amount, spec, state, free_stable, idx)
        for cond_idx in range(num_amounts):
            write_row_prescribed_moles(equilibrium_matrix[row + num_fractions + cond_idx, :],
                                       &equilibrium_rhs[row + num_fractions + cond_idx],
                                       &spec.prescribed_mole_amount_coefficients[cond_idx, 0], 0, 1, spec, state, free_stable, idx)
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
        self.next_chemical_potentials = np.zeros(spec.num_components)
        self.delta_statevars = np.zeros(spec.num_statevars)
        self.last_statevar_step = np.zeros(spec.num_statevars)
        self.statevar_below = np.zeros(spec.num_statevars)
        self.statevar_above = np.zeros(spec.num_statevars)
        self.phase_compositions = np.zeros((len(compsets), spec.num_components))
        self.set_free_stable_compsets(spec, np.nonzero([((compset.fixed==False) and (compset.NP>0)) for compset in compsets])[0])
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
                np.array(self.free_stable_compset_indices),
                np.array(self.stable_compset_indices), self.system_amount, np.array(self.mole_fractions))
    def __setstate__(self, state):
        (self.compsets, self.cs_states, self.dof, self.iteration, self.times_compset_added,
         self.phase_amt, self.chemical_potentials, self.phase_compositions,
         self.free_stable_compset_indices,
         self.stable_compset_indices, self.system_amount, self.mole_fractions) = state
        self.delta_statevars = np.zeros(self.compsets[0].phase_record.num_statevars)
        self.last_statevar_step = np.zeros_like(self.delta_statevars)
        self.statevar_below = np.full_like(self.delta_statevars, -np.inf)
        self.statevar_above = np.full_like(self.delta_statevars, np.inf)
        self.next_chemical_potentials = np.zeros_like(self.chemical_potentials)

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

cdef int equilibrium_system_size(SystemSpecification spec, int num_free_stable, int num_reserved_rows) except -1:
    "The size of the equilibrium system with num_free_stable free stable composition sets."
    cdef int num_free_variables = spec.free_chemical_potential_indices.shape[0] + num_free_stable + \
        spec.free_statevar_indices.shape[0]
    if num_free_stable + spec.fixed_stable_compset_indices.shape[0] + spec.prescribed_mole_fraction_rhs.shape[0] \
            + num_reserved_rows + spec.prescribed_mole_amount_rhs.shape[0] + spec.fixed_chempot_rhs.shape[0] \
            != num_free_variables:
        raise ValueError('Conditions do not obey Gibbs Phase Rule')
    return num_free_variables


cpdef construct_equilibrium_system(SystemSpecification spec, SystemState state, int num_reserved_rows,
                                   object free_stable=None):
    """
    The equilibrium system at the state, with the prescribed mole fractions in the order of the conditions, and
    num_reserved_rows empty rows at the end. The free stable composition sets are `free_stable`, or those of the state.
    """
    cdef int[::1] free = state.free_stable_compset_indices if free_stable is None else np.asarray(free_stable, dtype=np.int32)
    cdef int size = equilibrium_system_size(spec, free.shape[0], num_reserved_rows)
    equilibrium_matrix = np.zeros((size, size), order='F')  # Fortran ordering required by call into lapack
    equilibrium_rhs = np.zeros(size)
    fill_equilibrium_system(equilibrium_matrix, equilibrium_rhs, spec, state, free, False)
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

cdef SystemSpecification releasing(SystemSpecification spec, int statevar_idx, int component_idx):
    """
    The specification with the fixed state variable `statevar_idx` and the fixed chemical potential of the component
    `component_idx` free (-1 for neither). The released variable is the last of its kind, so its column is the last of
    the state variables or of the chemical potentials in the equilibrium system.
    """
    fixed_statevars = np.asarray(spec.fixed_statevar_indices)
    fixed_potentials = np.asarray(spec.fixed_chemical_potential_indices)
    kept = fixed_statevars != statevar_idx
    free_statevars = np.asarray(spec.free_statevar_indices)
    free_potentials = np.asarray(spec.free_chemical_potential_indices)
    if statevar_idx >= 0:
        free_statevars = np.append(free_statevars, statevar_idx)
    if component_idx >= 0:
        free_potentials = np.append(free_potentials, component_idx)
    return SystemSpecification(spec.num_statevars, spec.num_components, spec.prescribed_mole_amount_coefficients,
                               spec.prescribed_mole_amount_rhs, spec.initial_chemical_potentials,
                               spec.prescribed_mole_fraction_coefficients, spec.prescribed_mole_fraction_rhs,
                               free_potentials.astype(np.int32), free_statevars.astype(np.int32),
                               fixed_potentials[fixed_potentials != component_idx].astype(np.int32),
                               fixed_statevars[kept].astype(np.int32),
                               np.asarray(spec.fixed_statevar_values)[kept].astype(float),
                               spec.fixed_stable_compset_indices, spec.fixed_chempot_coefs, spec.fixed_chempot_rhs,
                               spec.condition_names, spec.absent_element_indices)


cdef tuple unit_change_differentials(SystemSpecification spec, SystemState state, double[::1, :] equilibrium_matrix,
                                     double[::1] equilibrium_rhs):
    """
    Solve the equilibrium system for the unit change of a condition in its right-hand side. Returns the changes of the
    chemical potentials, of the state variables and of the amounts of the composition sets (moles of atoms).
    """
    cdef int num_potentials = spec.free_chemical_potential_indices.shape[0]
    cdef int num_free_stable = state.free_stable_compset_indices.shape[0]
    cdef double[::1] delta_chemical_potentials = np.zeros(spec.num_components)
    cdef double[::1] delta_statevars = np.zeros(spec.num_statevars)
    cdef double[::1] delta_phase_amounts = np.zeros(len(state.compsets))
    cdef int i
    lstsq_check_infeasible(equilibrium_matrix, equilibrium_rhs, equilibrium_rhs)
    for i in range(num_potentials):
        delta_chemical_potentials[spec.free_chemical_potential_indices[i]] = equilibrium_rhs[i]
    for i in range(num_free_stable):
        delta_phase_amounts[state.free_stable_compset_indices[i]] = equilibrium_rhs[num_potentials + i]
    for i in range(spec.free_statevar_indices.shape[0]):
        delta_statevars[spec.free_statevar_indices[i]] = equilibrium_rhs[num_potentials + num_free_stable + i]
    phase_amount_differentials_to_atoms(spec, state, delta_chemical_potentials, delta_statevars, delta_phase_amounts)
    return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)


cpdef state_variable_differential(SystemSpecification spec, SystemState state, int target_statevar_index):
    "Differentials for a unit change of a fixed state variable (Sundman et al 2015, Eq. 74)."
    cdef SystemSpecification released = releasing(spec, target_statevar_index, -1)
    equilibrium_matrix, equilibrium_rhs = construct_equilibrium_system(released, state, 1)
    equilibrium_rhs[:] = 0
    # The target state variable is the last column
    equilibrium_matrix[-1, -1] = 1
    equilibrium_rhs[-1] = 1
    return unit_change_differentials(released, state, equilibrium_matrix, equilibrium_rhs)


cpdef fixed_condition_row_differential(SystemSpecification spec, SystemState state, int target_row_index):
    """
    Differentials for a unit change of the right-hand side of a condition row, which is a prescribed combination of
    mole fractions, of moles or of chemical potentials. target_row_index is the row of the condition in
    SystemSpecification.condition_names, or -1 for a condition that is not a row.
    """
    if target_row_index < 0 or target_row_index >= len(spec.condition_names):
        if spec.absent_element_indices.shape[0] > 0:
            # The fraction is of an absent component (Conditions.without_absent_components). On that edge of the
            # composition space, no derivative along a composition exists.
            return np.full(spec.num_components, np.nan), np.full(spec.num_statevars, np.nan), np.full(len(state.compsets), np.nan)
        raise ValueError('Target condition is not part of the present calculation')
    equilibrium_matrix, equilibrium_rhs = construct_equilibrium_system(spec, state, 0)
    equilibrium_rhs[:] = 0
    # The condition rows follow the rows of the stable composition sets
    equilibrium_rhs[state.free_stable_compset_indices.shape[0] + spec.fixed_stable_compset_indices.shape[0]
                    + target_row_index] = 1
    return unit_change_differentials(spec, state, equilibrium_matrix, equilibrium_rhs)


cpdef chemical_potential_differential(SystemSpecification spec, SystemState state, int target_component_index):
    "Differentials for a unit change of a fixed chemical potential (Sundman et al 2015, Eq. 74)."
    if target_component_index not in np.asarray(spec.fixed_chemical_potential_indices):
        raise ValueError('Target chemical potential was not fixed in the present calculation')
    cdef SystemSpecification released = releasing(spec, -1, target_component_index)
    equilibrium_matrix, equilibrium_rhs = construct_equilibrium_system(released, state, 1)
    equilibrium_rhs[:] = 0
    # The target chemical potential is the last column of the chemical potentials
    equilibrium_matrix[-1, released.free_chemical_potential_indices.shape[0] - 1] = 1
    equilibrium_rhs[-1] = 1
    return unit_change_differentials(released, state, equilibrium_matrix, equilibrium_rhs)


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


def set_phase_local_conditions(list compsets, object conditions):
    "Give each composition set the phase-local conditions of its phase."
    for compset in compsets:
        local = {key: value for key, value in conditions.items()
                 if getattr(key, 'phase_name', None) == compset.phase_record.phase_name}
        if len(local) > 0:
            compset.set_local_conditions(local)


def system_specification(list compsets, object conditions, bint debugging_output=False):
    """
    The SystemSpecification of the conditions for these composition sets. The composition sets with compset.fixed are
    the stable composition sets with a fixed amount. The phase-local conditions are those of the composition sets
    (set_phase_local_conditions).
    """
    phase_record = compsets[0].phase_record
    state_variables = phase_record.state_variables
    num_statevars = len(state_variables)
    num_components = len(phase_record.nonvacant_elements)
    rows = condition_rows(conditions, phase_record)
    fixed_chemical_potential_indices = np.sort(rows.fixed_chempot_indices)
    free_chemical_potential_indices = np.array(sorted(set(range(num_components)) - set(fixed_chemical_potential_indices)), dtype=np.int32)
    values = {str(key): value for key, value in conditions.items()}
    fixed_statevar_indices = [statevar_idx for statevar_idx, statevar in enumerate(state_variables)
                              if str(statevar) in values]
    fixed_statevar_values = np.array([float(np.asarray(values[str(state_variables[idx])]).flat[0])
                                      for idx in fixed_statevar_indices])
    free_statevar_indices = np.array(sorted(set(range(num_statevars)) - set(fixed_statevar_indices)), dtype=np.int32)
    fixed_statevar_indices = np.array(fixed_statevar_indices, dtype=np.int32)
    fixed_stable_compset_indices = np.array([i for i, compset in enumerate(compsets) if compset.fixed], dtype=np.int32)
    return SystemSpecification(num_statevars, num_components, rows.amount_coefficients, rows.amount_rhs,
                               rows.chemical_potentials(), rows.fraction_coefficients, rows.fraction_rhs,
                               free_chemical_potential_indices, free_statevar_indices,
                               fixed_chemical_potential_indices, fixed_statevar_indices, fixed_statevar_values,
                               fixed_stable_compset_indices, rows.chempot_coefficients, rows.chempot_rhs,
                               rows.fraction_names + rows.amount_names + rows.chempot_names,
                               rows.absent_element_indices, debugging_output=debugging_output)


def state_at_solution(list compsets, object conditions, double[::1] chemical_potentials):
    "The specification and the evaluated state of an equilibrium: its composition sets and chemical potentials."
    set_phase_local_conditions(compsets, conditions)
    spec = system_specification(compsets, conditions)
    state = SystemState(spec, compsets)
    state.chemical_potentials[:] = chemical_potentials
    state.recompute(spec)
    return spec, state


def differentials(SystemSpecification spec, SystemState state, object condition):
    """
    The changes of the chemical potentials, of the state variables, of the amounts of the composition sets (moles of
    atoms) and of the site fractions of each composition set for a unit change of `condition`, one of the conditions of
    the specification (Sundman et al., 2015, Eqs. 73, 74 and 78).
    """
    if isinstance(condition, v.ChemicalPotential):
        factory = state.compsets[0].phase_record.phase_record_factory
        row = factory.component_basis[factory.basis_component_index[str(condition.species)]]
        if np.count_nonzero(row) > 1:
            deltas = fixed_condition_row_differential(spec, state, spec.condition_names.index(str(condition)))
        else:
            # The chemical potential of a component of one element, for example O2, fixes the chemical potential of
            # the element
            el = int(np.flatnonzero(row)[0])
            deltas = tuple(delta / row[el] for delta in chemical_potential_differential(spec, state, el))
    elif isinstance(condition, v.MolesRatio):
        _, denominator = condition.coefficients(state.compsets[0].phase_record)
        row_index = spec.condition_names.index(str(condition)) if str(condition) in spec.condition_names else -1
        deltas = fixed_condition_row_differential(spec, state, row_index)
        if denominator is not None:
            # The row of the fraction is (numerator - value * denominator) . x. A unit change of the value changes the
            # row by denominator . x. The row of an amount is numerator . n = value.
            moles = sum(compset.NP * np.asarray(compset.X) for compset in state.compsets)
            scale = denominator @ moles / moles.sum()
            deltas = tuple(scale * delta for delta in deltas)
    else:
        state_variables = state.compsets[0].phase_record.state_variables
        deltas = state_variable_differential(spec, state, sorted(state_variables, key=str).index(condition))
    delta_chemical_potentials, delta_statevars, delta_phase_amounts = deltas
    delta_site_fractions = [site_fraction_differential(csst, delta_chemical_potentials, delta_statevars)
                            for csst in state.cs_states]
    return delta_chemical_potentials, delta_statevars, delta_phase_amounts, delta_site_fractions
