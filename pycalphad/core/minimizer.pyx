"""
The Newton iterations of the solver on an equilibrium system (minimize): steps, the composition sets that enter and
leave the equilibrium, and the end of the iterations.
"""
cimport cython
import numpy as np
cimport numpy as np
from pycalphad.core.composition_set cimport CompositionSet
from libc.stdlib cimport malloc, free
from libc.math cimport isnan, sqrt, fabs, fmax, fmin, INFINITY
from libc.float cimport DBL_EPSILON
from pycalphad.core.linalg cimport lstsq
from pycalphad.core.compset_refinement cimport CompsetState, at_lower_limit, step_site_fractions, free_energy, \
    refine_site_fractions, largest_relative_step
from pycalphad.core.equilibrium_system cimport SystemSpecification, SystemState, fill_equilibrium_system, \
    equilibrium_system_size, construct_equilibrium_system
from pycalphad.core.tolerances cimport MIN_DRIVING_FORCE, COMPOSITION_RESOLUTION, COMP_DIFFERENCE_TOL, \
    POTENTIAL_SCALE, NEWTON_RTOL, ALLOWED_PHASE_RESIDUAL, BACKTRACKING_FACTOR, SUFFICIENT_DECREASE


cdef bint check_convergence(SystemSpecification spec, SystemState state):
    """
    Whether the state meets the equilibrium conditions within the tolerances. The tests are on the residuals of the
    state (solve_state). The prescribed amounts are met, each stable composition set is on the hyperplane of the
    chemical potentials, and each stable composition set is in internal equilibrium with the chemical potentials.
    """
    cdef bint mass_residuals_converged = amounts_met(spec, state)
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
        for k in range(csst.mass_jac.shape[1] - spec.num_statevars):
            if at_lower_limit(state.dof[cs_idx, spec.num_statevars + k]):
                potential = 0
                for i in range(spec.free_chemical_potential_indices.shape[0]):
                    potential += state.chemical_potentials[spec.free_chemical_potential_indices[i]] * \
                        csst.mass_jac[spec.free_chemical_potential_indices[i], spec.num_statevars + k]
                components_present = components_present and \
                    state.dof[cs_idx, spec.num_statevars + k] * fabs(potential) < ALLOWED_PHASE_RESIDUAL
    if spec.debugging_output:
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


cpdef bint minimize(SystemSpecification spec, SystemState state, int max_iterations):
    """
    Newton iterations on the stable composition sets until they meet the equilibrium conditions
    (check_convergence) and no metastable composition set has a driving force. Composition sets leave when their
    amount runs out (remove_depleted_phase) and enter at convergence (add_metastable_phase).
    """
    cdef double[::1] eq_soln
    cdef bint converged = False
    cdef size_t iteration
    cdef int idx
    while state.free_stable_compset_indices.shape[0] > spec.max_num_free_stable_phases:
        # If there are more free stable composition sets than the Gibbs phase rule allows, the composition set with
        # the least amount starts as metastable
        idx = state.free_stable_compset_indices[np.argmin(np.asarray(state.phase_amt)[state.free_stable_compset_indices])]
        state.set_free_stable_compsets(spec, [i for i in state.free_stable_compset_indices if i != idx])
    for iteration in range(max_iterations if state.stable_compset_indices.shape[0] > 0 else 0):
        if spec.debugging_output:
            print(f"---------------")
            print(f"iteration {iteration+1}")
        state.iteration = iteration
        eq_soln = solve_state(spec, state)
        if check_convergence(spec, state):
            if not add_metastable_phase(spec, state, True):
                converged = True
                take_last_step(spec, state, eq_soln)
                release_unneeded_amounts(spec, state)
                scale_to_system_amount(spec, state)
                break
        elif not (replace_unreachable_phase(spec, state) or remove_depleted_phase(spec, state, eq_soln)):
            compute_step(spec, state, eq_soln)
            advance_state(spec, state, eq_soln)
            if np.sum(state.phase_amt) <= 0 or not merge_composition_sets(spec, state):
                # The composition sets cannot meet the conditions
                break
            add_metastable_phase(spec, state, False)
    if state.free_stable_compset_indices.shape[0] > spec.max_num_free_stable_phases:
        # Gibbs phase rule violation in solution
        converged = False
    return converged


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
        # The moles of the composition sets at the new site fractions, for release_unneeded_amounts
        csst.evaluate_energy(compset, x)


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
