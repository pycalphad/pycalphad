"""
The Newton iterations of the solver on an equilibrium system (minimize): steps, the composition sets that enter and
leave the equilibrium, and the end of the iterations.
"""
cimport cython
import numpy as np
cimport numpy as np
from pycalphad.core.composition_set cimport CompositionSet
from libc.math cimport fabs, fmax, fmin, INFINITY
from libc.float cimport DBL_EPSILON
from pycalphad.core.linalg cimport lstsq
from pycalphad.core.compset_refinement cimport CompositionSetWork, take_work, release_work, at_lower_limit, \
    step_site_fractions, free_energy, \
    slope_of_step, refine_site_fractions, largest_relative_step, is_vacant_lattice, unbounded_vacant_lattice, \
    free_energy_gradient
from pycalphad.core.problem cimport EquilibriumProblem, PhaseConditions
from pycalphad.core.equilibrium_system cimport Equilibrium, LocalEquilibriumState, LocalEquilibriumWork, fill_equilibrium_system, \
    take_solve_work, \
    release_solve_work, \
    equilibrium_system_size, construct_equilibrium_system
from pycalphad.core.tolerances cimport MIN_DRIVING_FORCE, COMPOSITION_RESOLUTION, COMP_DIFFERENCE_TOL, \
    POTENTIAL_SCALE, NEWTON_RTOL, ALLOWED_PHASE_RESIDUAL, BACKTRACKING_FACTOR, SUFFICIENT_DECREASE, SUM_RTOL


cdef bint held_by_stable_compset(LocalEquilibriumState state, int el) noexcept:
    "Whether a stable composition set holds more of the element than the lower limit of its site fractions leaves"
    cdef CompositionSetWork csst
    cdef int idx
    for idx in range(state.stable_compset_indices.shape[0]):
        csst = state.cs_states[state.stable_compset_indices[idx]]
        if csst.masses[el] > COMPOSITION_RESOLUTION * csst.moles_normalization:
            return True
    return False


@cython.boundscheck(False)
cdef bint undetermined_potentials_add_nothing(EquilibriumProblem problem, LocalEquilibriumState state):
    """
    Whether each site fraction at its lower limit that holds an element with an undetermined chemical potential, times
    the gradient of G - mu.N in that site fraction, is smaller than ALLOWED_PHASE_RESIDUAL. A free potential is
    undetermined if no stable composition set holds its element (held_by_stable_compset). Else a composition set is on
    the hyperplane only through a constituent that it does not have, for example 1e-14 times a chemical potential of
    -1e13 J/mol. A constant added to the energy of an element in every phase does not change that gradient.
    """
    cdef CompositionSetWork csst
    cdef int i, el, idx, cs_idx, k
    cdef double y
    for i in range(problem.free_chempot_indices.shape[0]):
        el = problem.free_chempot_indices[i]
        if held_by_stable_compset(state, el):
            continue
        for idx in range(state.stable_compset_indices.shape[0]):
            cs_idx = state.stable_compset_indices[idx]
            csst = state.cs_states[cs_idx]
            for k in range(csst.delta_y.shape[0]):
                y = state.dof[cs_idx, problem.num_statevars + k]
                if csst.mass_jac[el, problem.num_statevars + k] != 0 and at_lower_limit(y) and \
                        not y * fabs(free_energy_gradient(csst, state.chemical_potentials, k)) < ALLOWED_PHASE_RESIDUAL:
                    return False
    return True


cdef bint potentials_converged(EquilibriumProblem problem, LocalEquilibriumState state) noexcept:
    "Whether the Newton step changes each free chemical potential by at most NEWTON_RTOL of its value."
    cdef int i, el
    for i in range(problem.free_chempot_indices.shape[0]):
        el = problem.free_chempot_indices[i]
        if not fabs(state.work.step[problem.element_columns[el]]) <= NEWTON_RTOL * fabs(state.chemical_potentials[el]):
            return False
    return True


cdef bint check_convergence(EquilibriumProblem problem, LocalEquilibriumState state):
    """
    Whether the state meets the prescribed amounts, and each stable composition set is on the hyperplane of the
    chemical potentials and in internal equilibrium with them, within the tolerances. While the residual of the amounts
    still decreases and is above its rounding error (SUM_RTOL), the free chemical potentials must also have converged
    (potentials_converged). The chemical potentials of a phase near a stoichiometric composition follow from dilute
    constituents, and a residual of the amounts within NEWTON_RTOL can leave them kJ/mol away (gh-766).
    """
    cdef double previous_residual = state.amounts_residual
    cdef bint mass_residuals_converged = amounts_met(problem, state)
    cdef bint components_present = undetermined_potentials_add_nothing(problem, state)
    state.amounts_residual = largest_amounts_residual(problem, state)
    return (
        (state.work.largest_internal_step < NEWTON_RTOL) and
        (state.work.largest_phase_residual < ALLOWED_PHASE_RESIDUAL) and
        mass_residuals_converged and components_present and
        (not SUM_RTOL < state.amounts_residual < previous_residual or potentials_converged(problem, state))
    )


cpdef Equilibrium local_equilibrium(list composition_sets, EquilibriumProblem problem):
    """
    The equilibrium among the composition sets under the conditions of the problem. The function decides alone which
    composition sets are stable, and adds none. The equilibrium can be metastable. The composition sets change in place:
    those that leave the equilibrium keep their last state with no amount.
    """
    cdef int MAX_ITERATIONS = 100
    cdef LocalEquilibriumState state = LocalEquilibriumState(problem, composition_sets)
    cdef bint converged = minimize(problem, state, MAX_ITERATIONS)
    state.update_composition_sets(problem)
    stable = [composition_sets[idx] for idx in state.stable_compset_indices]
    chemical_potentials = problem.reported_potentials(state.chemical_potentials)
    state.release()
    return Equilibrium(stable, problem, chemical_potentials, converged)


cdef bint minimize(EquilibriumProblem problem, LocalEquilibriumState state, int max_iterations):
    """
    Newton iterations on the stable composition sets until they meet the equilibrium conditions
    (check_convergence), each is at a minimum (leave_saddle_points), and no metastable composition set has a driving
    force. Composition sets leave when their amount runs out (remove_depleted_phase) and enter at convergence
    (add_metastable_phase).
    """
    cdef bint converged = False
    cdef size_t iteration
    cdef double step_size
    for iteration in range(max_iterations if state.stable_compset_indices.shape[0] > 0 else 0):
        state.iteration = iteration
        solve_state(problem, state)
        if check_convergence(problem, state):
            if leave_saddle_points(problem, state):
                continue
            if not add_metastable_phase(problem, state, True):
                converged = True
                merge_same_compositions(problem, state)
                release_negligible_amounts(problem, state)
                scale_to_system_amount(problem, state)
                break
        elif not (replace_unreachable_phase(problem, state) or remove_depleted_phase(problem, state, state.work.step)):
            step_size = compute_step(problem, state, state.work.step)
            advance_state(problem, state, state.work.step, step_size)
            if np.sum(state.phase_amt) <= 0 or not merge_composition_sets(problem, state):
                # The composition sets cannot meet the conditions
                break
            add_metastable_phase(problem, state, False)
    # The Gibbs phase rule allows no more free stable composition sets
    return converged and state.free_stable_compset_indices.shape[0] <= state.max_num_free_stable_phases


cdef PhaseConditions at_fixed_composition(PhaseConditions phase, const double[::1] mole_fractions):
    """
    The conditions of the phase with rows that keep its mole fractions, (e_el - x_el) . M = 0 for each element but the
    one with the largest fraction, which follows from the others.
    """
    cdef int num_elements = mole_fractions.shape[0]
    x = np.asarray(mole_fractions)
    rows = [np.eye(num_elements)[el] - x[el] for el in range(num_elements) if el != int(np.argmax(x))]
    existing = np.asarray(phase.moles_coefficients).reshape(-1, num_elements)
    return PhaseConditions(phase.fixed_constituents, np.ascontiguousarray(np.concatenate([existing, rows]), dtype=np.float64),
                           phase.site_fraction_indices, phase.site_fraction_values, phase.can_form)


cdef bint leave_saddle_points(EquilibriumProblem problem, LocalEquilibriumState state):
    """
    Move each stable composition set that is at a saddle point of its Gibbs energy at its composition to the minimum
    below it, and return whether one moved. At a saddle point, such as the disordered configuration of an ordered phase
    below its ordering temperature, the gradient has no component along the direction of negative curvature, so the
    Newton steps stay. Only a composition set whose phase matrix has negative curvature
    (CompositionSetWork.has_negative_curvature) can be at a saddle point. Its minimum at the chemical potentials and at
    its own composition (refine_site_fractions, at_fixed_composition) is below the hyperplane by more than
    MIN_DRIVING_FORCE if it was at a saddle point. A direction of negative curvature that changes the composition, as in
    a spinodal, leads to another composition set, which a local equilibrium does not add.
    """
    cdef CompositionSet compset
    cdef CompositionSetWork csst, trial
    cdef int i, idx
    cdef double driving_force
    cdef double[::1] x, mole_fractions
    cdef bint moved = False
    for i in range(state.stable_compset_indices.shape[0]):
        idx = state.stable_compset_indices[i]
        csst = state.cs_states[idx]
        if not csst.has_negative_curvature:
            continue
        compset = state.compsets[idx]
        x = np.array(state.dof[idx, :compset.dof.shape[0]])
        mole_fractions = np.zeros(problem.num_elements)
        compset.phase_record.mole_fractions_at(&mole_fractions[0], &x[0])
        trial = take_work(compset, at_fixed_composition(csst.phase, mole_fractions))
        driving_force = refine_site_fractions(trial, compset, x, state.chemical_potentials,
                                              problem.absent_element_indices)
        release_work(trial)
        if driving_force > MIN_DRIVING_FORCE:
            state.dof[idx, problem.num_statevars:compset.dof.shape[0]] = x[problem.num_statevars:]
            moved = True
    return moved


cdef bint changes_energies(LocalEquilibriumState state, int statevar_idx, double delta) noexcept:
    "Whether a step of a state variable changes the energy of a stable composition set by more than ALLOWED_PHASE_RESIDUAL"
    cdef CompositionSetWork csst
    cdef int k
    for k in range(state.stable_compset_indices.shape[0]):
        csst = state.cs_states[state.stable_compset_indices[k]]
        if fabs(csst.grad[statevar_idx] * delta) > ALLOWED_PHASE_RESIDUAL:
            return True
    return False


@cython.boundscheck(False)
cdef void bracket_state_variables(EquilibriumProblem problem, LocalEquilibriumState state, double[::1] equilibrium_soln) noexcept:
    """
    Shorten the solution where the step of a free state variable would leave its bracket, and set whether the free
    state variables are resolved (state.statevars_resolved).

    The energies jump at the breakpoints of their functions of the state variables, for example by 1e-3 J/mol at the
    melting point of an element. Where the composition sets would be on one hyperplane only at such a jump, the step
    from either side leads to the other side. The bracket of a state variable is the last state from which its step
    pointed up and the last state from which it pointed down. A step to or beyond the other end of the bracket goes
    half way, or onto that end within NEWTON_RTOL. If the step from that end points back, the jump is between the two
    ends, and the state variable is resolved. A step that changes no energy by more than ALLOWED_PHASE_RESIDUAL is
    rounding error and has no bracket.
    """
    cdef int offset = problem.present_element_indices.shape[0] + state.stable_compset_indices.shape[0]
    cdef int i, idx
    cdef double value, delta, other
    cdef double fraction = 1
    cdef bint toward, near
    if state.statevars_resolved:
        return
    state.statevars_resolved = problem.free_statevar_indices.shape[0] > 0
    for i in range(problem.free_statevar_indices.shape[0]):
        idx = problem.free_statevar_indices[i]
        value = state.dof[0, idx]
        delta = equilibrium_soln[offset + idx]
        if not changes_energies(state, idx, delta):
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


@cython.boundscheck(False)
cdef double largest_internal_step(EquilibriumProblem problem, LocalEquilibriumState state):
    "The Newton step of each stable composition set to internal equilibrium, and the largest relative step"
    cdef double largest = 0
    cdef int i, cs_idx
    cdef CompositionSetWork csst
    cdef CompositionSet compset
    state.delta_statevars[:] = 0
    for i in range(state.stable_compset_indices.shape[0]):
        cs_idx = state.stable_compset_indices[i]
        compset = state.compsets[cs_idx]
        csst = state.cs_states[cs_idx]
        csst.newton_step(state.chemical_potentials, state.delta_statevars)
        largest = fmax(largest, largest_relative_step(csst, state.dof[cs_idx, problem.num_statevars:compset.dof.shape[0]]))
    return largest


@cython.boundscheck(False)
cdef void subtract_known_unknowns(EquilibriumProblem problem, LocalEquilibriumState state, double[::1, :] matrix,
                                  double[::1] rhs, int num_rows, double[::1] solution):
    """
    Move the unknowns that a row determines alone to the right-hand side of the first num_rows rows: the fixed chemical
    potentials of single elements, then the changes of the fixed state variables and of the amounts of the fixed
    composition sets, which `solution` receives, then the free chemical potentials, so that the unknowns of those are
    their changes.
    """
    cdef int num_present = problem.present_element_indices.shape[0]
    cdef int num_free = state.free_stable_compset_indices.shape[0]
    cdef int first_statevar = num_present + state.stable_compset_indices.shape[0]
    cdef int i, row, col, el
    solution[:] = 0
    for i in range(problem.fixed_statevar_indices.shape[0]):
        solution[first_statevar + problem.fixed_statevar_indices[i]] = \
            problem.fixed_statevar_values[i] - state.dof[0, problem.fixed_statevar_indices[i]]
    for i in range(state.fixed_stable_compset_indices.shape[0]):
        solution[num_present + num_free + i] = \
            state.fixed_amounts[i] - state.phase_amt[state.fixed_stable_compset_indices[i]]
    for i in range(problem.fixed_chempot_indices.shape[0]):
        el = problem.fixed_chempot_indices[i]
        for row in range(num_rows):
            rhs[row] -= matrix[row, problem.element_columns[el]] * state.chemical_potentials[el]
    for col in range(num_present, solution.shape[0]):
        for row in range(num_rows if solution[col] != 0 else 0):
            rhs[row] -= matrix[row, col] * solution[col]
    for i in range(problem.free_chempot_indices.shape[0]):
        el = problem.free_chempot_indices[i]
        for row in range(num_rows):
            rhs[row] -= matrix[row, problem.element_columns[el]] * state.chemical_potentials[el]


@cython.boundscheck(False)
cdef int write_newton_system(EquilibriumProblem problem, LocalEquilibriumState state, double[::1] solution):
    """
    The system of the Newton step in state.work, from the equilibrium system (fill_equilibrium_system) without the rows
    that determine one unknown alone: the fixed chemical potentials of single elements, the fixed state variables and
    the amounts of the fixed composition sets (subtract_known_unknowns). `solution`, in the layout of the equilibrium
    system, receives their changes. The rows of single unknowns leave the solve because with them the regression suite
    finds the Newton steps less stable, and the smaller solve costs less. The unknowns are the changes of the chemical
    potentials, so that the error of the solve is relative to the step. Relative to chemical potentials of 1e5 J/mol,
    the error of the phase amounts would stay above the mass tolerance. Returns the size of the system.
    """
    cdef int num_present = problem.present_element_indices.shape[0]
    cdef int num_free = state.free_stable_compset_indices.shape[0]
    cdef int num_stable = state.stable_compset_indices.shape[0]
    cdef int i, j, row
    cdef LocalEquilibriumWork full = take_solve_work(solution.shape[0])
    cdef list columns = [problem.element_columns[problem.free_chempot_indices[i]]
                         for i in range(problem.free_chempot_indices.shape[0])] + \
        list(range(num_present, num_present + num_free)) + \
        [num_present + num_stable + problem.free_statevar_indices[i] for i in range(problem.free_statevar_indices.shape[0])]
    cdef int size = len(columns)
    fill_equilibrium_system(full.matrix, full.rhs, problem, state, state.free_stable_compset_indices)
    subtract_known_unknowns(problem, state, full.matrix, full.rhs, size, solution)
    if state.work is not None:
        release_solve_work(state.work)
    state.work = take_solve_work(size)
    for j in range(size):
        for row in range(size):
            state.work.matrix[row, j] = full.matrix[row, columns[j]]
    state.work.rhs[:] = full.rhs[:size]
    release_solve_work(full)
    if state.statevars_resolved:
        # The free state variables stay at a jump of the energies (bracket_state_variables). The fixed composition
        # sets are on the hyperplane within the jump, and the others are in equilibrium at these state variables.
        for i in range(state.fixed_stable_compset_indices.shape[0]):
            state.work.rhs[num_free + i] = 0
            state.work.matrix[num_free + i, :] = 0
        for i in range(problem.free_statevar_indices.shape[0]):
            state.work.matrix[:, size - 1 - i] = 0
    return size


@cython.boundscheck(False)
cdef void solve_state(EquilibriumProblem problem, LocalEquilibriumState state):
    """
    Solve the linearized equilibrium conditions at the current state (write_newton_system) for the changes of the
    chemical potentials, then of the amounts of the stable composition sets, then of the state variables, in the layout
    of the equilibrium system (equilibrium_system_size), into state.work (LocalEquilibriumWork).
    """
    cdef double[::1,:] equilibrium_matrix
    cdef double[::1] equilibrium_soln
    cdef int i, row, size, rank, num_present
    cdef int num_phase_rows = state.stable_compset_indices.shape[0]
    cdef int num_free_chempots = problem.free_chempot_indices.shape[0]
    cdef int num_free = state.free_stable_compset_indices.shape[0]
    cdef double internal_step
    cdef double[::1] step = np.zeros(equilibrium_system_size(problem, state, num_free))
    cdef LocalEquilibriumWork work
    state.recompute(problem, curvature_correction=True)
    internal_step = largest_internal_step(problem, state)
    size = write_newton_system(problem, state, step)
    work = state.work
    work.step = step
    work.largest_internal_step = internal_step
    equilibrium_matrix = work.matrix
    equilibrium_soln = work.rhs
    # The first rows are the distances of the stable composition sets from the hyperplane, and the last rows the
    # residuals of the fixed combinations of chemical potentials
    work.largest_phase_residual = 0
    for row in range(num_phase_rows):
        work.largest_phase_residual = fmax(work.largest_phase_residual, fabs(equilibrium_soln[row]))
    for row in range(size - problem.chempot_rhs.shape[0], size):
        work.largest_phase_residual = fmax(work.largest_phase_residual, fabs(equilibrium_soln[row]))
    # The changes of the free chemical potentials in units of POTENTIAL_SCALE
    for i in range(num_free_chempots):
        for row in range(size):
            equilibrium_matrix[row, i] *= POTENTIAL_SCALE
    work.unreached_distances = np.zeros(num_phase_rows)
    for row in range(num_phase_rows):
        work.unreached_distances[row] = equilibrium_soln[row]
        for i in range(size):
            work.phase_rows[row, i] = equilibrium_matrix[row, i]
    rank = lstsq(&equilibrium_matrix[0,0], size, size, &equilibrium_soln[0], size * DBL_EPSILON)
    # The distances that the solution leaves are rounding error unless the solve dropped a direction of the system.
    # Then the composition sets cannot all be on one hyperplane.
    for row in range(num_phase_rows):
        for i in range(size):
            work.unreached_distances[row] -= work.phase_rows[row, i] * equilibrium_soln[i]
    if rank == size:
        work.unreached_distances[:] = 0
    for i in range(num_free_chempots):
        equilibrium_soln[i] *= POTENTIAL_SCALE
    # The solution in the layout of the equilibrium system
    num_present = problem.present_element_indices.shape[0]
    for i in range(num_free_chempots):
        work.step[problem.element_columns[problem.free_chempot_indices[i]]] = equilibrium_soln[i]
    for i in range(num_free):
        work.step[num_present + i] = equilibrium_soln[num_free_chempots + i]
    for i in range(problem.free_statevar_indices.shape[0]):
        work.step[num_present + num_phase_rows + problem.free_statevar_indices[i]] = \
            equilibrium_soln[num_free_chempots + num_free + i]
    bracket_state_variables(problem, state, work.step)


@cython.boundscheck(False)
cdef double compute_step(EquilibriumProblem problem, LocalEquilibriumState state, double[::1] equilibrium_soln):
    """
    The size of the Newton step of the solution (solve_state), which stops where the first phase amount becomes zero.
    Sets the changes of the state variables, the changes of the site fractions (CompositionSetWork.delta_y) and the chemical
    potentials after the step (state.next_chemical_potentials), all shortened by that size. The row of a fixed chemical
    potential of an element or of a fixed state variable determines that unknown alone, so the step takes it exactly to
    its value.
    """
    cdef int num_present = problem.present_element_indices.shape[0]
    cdef int num_free = state.free_stable_compset_indices.shape[0]
    cdef int first_statevar = num_present + state.stable_compset_indices.shape[0]
    cdef int i, idx
    cdef double delta
    cdef double step_size = 1
    cdef CompositionSetWork csst
    for i in range(num_free):
        idx = state.free_stable_compset_indices[i]
        delta = equilibrium_soln[num_present + i]
        if state.phase_amt[idx] > 0 and state.phase_amt[idx] + delta < 0:
            step_size = fmin(step_size, -state.phase_amt[idx] / delta)
    state.delta_statevars[:] = 0
    for i in range(problem.free_statevar_indices.shape[0]):
        idx = problem.free_statevar_indices[i]
        state.delta_statevars[idx] = equilibrium_soln[first_statevar + idx]
    for i in range(problem.fixed_statevar_indices.shape[0]):
        idx = problem.fixed_statevar_indices[i]
        state.delta_statevars[idx] = problem.fixed_statevar_values[i] - state.dof[0, idx]
    state.next_chemical_potentials[:] = state.chemical_potentials
    for i in range(problem.free_chempot_indices.shape[0]):
        idx = problem.free_chempot_indices[i]
        state.next_chemical_potentials[idx] += equilibrium_soln[problem.element_columns[idx]]
    for i in range(problem.fixed_chempot_indices.shape[0]):
        state.next_chemical_potentials[problem.fixed_chempot_indices[i]] = problem.fixed_chempot_values[i]
    for i in range(state.stable_compset_indices.shape[0]):
        csst = state.cs_states[state.stable_compset_indices[i]]
        csst.newton_step(state.next_chemical_potentials, state.delta_statevars)
    if step_size < 1:
        for i in range(problem.free_chempot_indices.shape[0]):
            idx = problem.free_chempot_indices[i]
            state.next_chemical_potentials[idx] -= (1 - step_size) * equilibrium_soln[problem.element_columns[idx]]
        for i in range(problem.free_statevar_indices.shape[0]):
            state.delta_statevars[problem.free_statevar_indices[i]] *= step_size
    return step_size


@cython.boundscheck(False)
cdef void step_down(EquilibriumProblem problem, LocalEquilibriumState state, int idx, double step):
    """
    The site fraction step of a stable composition set, a Newton step down its G - mu.N at the new chemical
    potentials. Where the curvature is nearly zero, for example where an ordering starts, the step can go too far, so
    it is halved until G - mu.N decreases. If the step ends in the vacant lattice where GM has no lower bound
    (unbounded_vacant_lattice), the composition set keeps its site fractions.
    """
    cdef CompositionSet compset = state.compsets[idx]
    cdef CompositionSetWork csst = state.cs_states[idx]
    cdef double[::1] x = state.dof[idx, :compset.dof.shape[0]]
    cdef double energy, slope, resolution
    cdef double step_size = step
    cdef bint descended
    cdef double SMALLEST_STEP = 1e-3
    csst.previous_y[:] = x[problem.num_statevars:]
    energy = free_energy(csst, state.chemical_potentials, &resolution)
    slope = slope_of_step(csst, state.chemical_potentials)
    # A step that restores the constraints need not go down. With free state variables, the energy before the step is
    # the energy at other state variables.
    descended = slope >= 0 or problem.free_statevar_indices.shape[0] > 0
    step_site_fractions(compset, csst, x, step_size, False)
    while not descended and step_size > SMALLEST_STEP * step:
        csst.evaluate_energy(compset, x)
        descended = free_energy(csst, state.chemical_potentials, &resolution) \
            <= energy + SUFFICIENT_DECREASE * step_size * slope + resolution
        if not descended:
            step_size *= BACKTRACKING_FACTOR
            step_site_fractions(compset, csst, x, step_size, False)
    if is_vacant_lattice(compset.phase_record, x[problem.num_statevars:]) \
            and unbounded_vacant_lattice(compset.phase_record, x):
        x[problem.num_statevars:] = csst.previous_y


@cython.boundscheck(False)
cdef void advance_state(EquilibriumProblem problem, LocalEquilibriumState state, double[::1] equilibrium_soln, double step):
    "Take the step of compute_step, of size `step`, in the chemical potentials, amounts, state variables and site fractions."
    cdef int num_present = problem.present_element_indices.shape[0]
    cdef int i, idx, statevar_idx
    cdef double amount
    state.chemical_potentials[:] = state.next_chemical_potentials
    for i in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[i]
        amount = state.phase_amt[idx] + step * equilibrium_soln[num_present + i]
        # The amount of the composition set that stops the step (compute_step) is zero to its rounding error
        state.phase_amt[idx] = amount if amount > DBL_EPSILON * state.phase_amt[idx] else 0
    for idx in range(len(state.compsets)):
        for statevar_idx in range(state.delta_statevars.shape[0]):
            state.dof[idx, statevar_idx] += state.delta_statevars[statevar_idx]
    state.last_statevar_step[:] = state.delta_statevars
    for i in range(state.stable_compset_indices.shape[0]):
        step_down(problem, state, state.stable_compset_indices[i], step)


cdef bint remove_depleted_phase(EquilibriumProblem problem, LocalEquilibriumState state, double[::1] equilibrium_soln):
    """
    Remove the composition set that has no amount left and that the Newton step would decrease the most. A composition
    set whose amount becomes zero stays for the next step, because at convergence it is stable with zero amount. If the
    step would decrease it further, the other composition sets can meet the conditions only without it.
    """
    cdef int num_present = problem.present_element_indices.shape[0]
    cdef int i, idx
    cdef int leaving_idx = -1
    cdef double largest_decrease = 0
    for i in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[i]
        if state.phase_amt[idx] <= 0 and -equilibrium_soln[num_present + i] > largest_decrease:
            largest_decrease = -equilibrium_soln[num_present + i]
            leaving_idx = idx
    if leaving_idx < 0 or state.stable_compset_indices.shape[0] == 1:
        return False
    state.set_free_stable_compsets(problem, [idx for idx in state.free_stable_compset_indices if idx != leaving_idx])
    return True


cdef double site_fraction_distance(EquilibriumProblem problem, LocalEquilibriumState state, int idx, int other) noexcept:
    "The largest difference of a site fraction of two composition sets of one phase"
    cdef CompositionSet compset = state.compsets[idx]
    cdef double largest = 0
    cdef int k
    for k in range(problem.num_statevars, compset.dof.shape[0]):
        largest = fmax(largest, fabs(state.dof[idx, k] - state.dof[other, k]))
    return largest


cdef bint merge_composition_sets(EquilibriumProblem problem, LocalEquilibriumState state):
    """
    Composition sets of a phase that have the same site fractions, for example in a miscibility gap that closed, become
    one composition set. Returns False if one of them is fixed, because then its condition requires a phase that does
    not exist.
    """
    cdef int i, j, idx, other
    cdef CompositionSet compset, other_compset
    for i in range(state.stable_compset_indices.shape[0]):
        idx = state.stable_compset_indices[i]
        compset = state.compsets[idx]
        for j in range(i + 1, state.stable_compset_indices.shape[0]):
            other = state.stable_compset_indices[j]
            other_compset = state.compsets[other]
            if compset.phase_record is not other_compset.phase_record or \
                    not site_fraction_distance(problem, state, idx, other) < COMP_DIFFERENCE_TOL:
                continue
            if compset.fixed or other_compset.fixed:
                return False
            state.phase_amt[idx] += state.phase_amt[other]
            state.set_free_stable_compsets(problem, [k for k in state.free_stable_compset_indices if k != other])
            return True
    return True


cdef bint amounts_met(EquilibriumProblem problem, LocalEquilibriumState state) noexcept:
    "Whether the system's amounts and mole fractions (LocalEquilibriumState.sum_amounts) are the prescribed ones."
    return rows_met(problem.amount_coefficients, problem.amount_rhs, state.mole_fractions, state.system_amount) and \
        rows_met(problem.fraction_coefficients, problem.fraction_rhs, state.mole_fractions, 1)


cdef double largest_amounts_residual(EquilibriumProblem problem, LocalEquilibriumState state) noexcept:
    "The largest residual of the rows on the amounts and on the fractions (largest_row_residual)."
    return fmax(largest_row_residual(problem.amount_coefficients, problem.amount_rhs, state.mole_fractions,
                                     state.system_amount),
                largest_row_residual(problem.fraction_coefficients, problem.fraction_rhs, state.mole_fractions, 1))


@cython.boundscheck(False)
cdef double largest_row_residual(double[:, ::1] coefficients, double[::1] rhs, double[::1] mole_fractions,
                                 double system_amount) noexcept:
    "The largest residual of coefficients . (system_amount * x) = rhs, relative to the sum of the magnitudes of the terms."
    cdef int row_idx, comp_idx
    cdef double residual, scale, term
    cdef double largest = 0
    for row_idx in range(rhs.shape[0]):
        residual = -rhs[row_idx]
        scale = 0
        for comp_idx in range(mole_fractions.shape[0]):
            term = coefficients[row_idx, comp_idx] * mole_fractions[comp_idx] * system_amount
            residual += term
            scale += fabs(term)
        if scale > 0:
            largest = fmax(largest, fabs(residual) / scale)
    return largest


@cython.boundscheck(False)
cdef bint rows_met(double[:, ::1] coefficients, double[::1] rhs, double[::1] mole_fractions,
                   double system_amount) noexcept:
    """
    Whether coefficients . (system_amount * x) = rhs holds to NEWTON_RTOL of the sum of the magnitudes of the terms of
    each row.
    """
    cdef int row_idx, comp_idx
    cdef double residual, scale, term
    cdef bint met = True
    for row_idx in range(rhs.shape[0]):
        residual = -rhs[row_idx]
        scale = 0
        for comp_idx in range(mole_fractions.shape[0]):
            term = coefficients[row_idx, comp_idx] * mole_fractions[comp_idx] * system_amount
            residual += term
            scale += fabs(term)
        met = met and fabs(residual) < NEWTON_RTOL * scale
    return met


@cython.boundscheck(False)
cdef void merge_same_compositions(EquilibriumProblem problem, LocalEquilibriumState state):
    """
    Of two free composition sets with the same mole fractions, the one with the larger amount takes the amount of the
    other: the conditions do not tell their amounts apart. Mole fractions are the same to NEWTON_RTOL relative to their
    size, which is the resolution of the conditions, or to COMPOSITION_RESOLUTION. Examples are two orderings of a phase
    with equivalent sublattices and two phases of a database that describe the same phase.
    """
    cdef CompositionSetWork csst, other
    cdef int i, j, comp_idx, idx, other_idx
    cdef double x, other_x, moles, other_moles
    cdef bint same
    for i in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[i]
        csst = state.cs_states[idx]
        for j in range(i + 1, state.free_stable_compset_indices.shape[0]):
            other_idx = state.free_stable_compset_indices[j]
            other = state.cs_states[other_idx]
            same = True
            for comp_idx in range(problem.num_elements):
                x = csst.masses[comp_idx] / csst.moles_normalization
                other_x = other.masses[comp_idx] / other.moles_normalization
                same = same and (fabs(x - other_x) < COMPOSITION_RESOLUTION or
                                 fabs(x - other_x) < NEWTON_RTOL * fmax(x, other_x))
            if not same:
                continue
            moles = state.phase_amt[idx] * csst.moles_normalization
            other_moles = state.phase_amt[other_idx] * other.moles_normalization
            if moles >= other_moles:
                state.phase_amt[idx] = (moles + other_moles) / csst.moles_normalization
                state.phase_amt[other_idx] = 0
            else:
                state.phase_amt[other_idx] = (moles + other_moles) / other.moles_normalization
                state.phase_amt[idx] = 0
    state.sum_amounts()


@cython.boundscheck(False)
cdef void release_negligible_amounts(EquilibriumProblem problem, LocalEquilibriumState state):
    """
    The free composition sets that together hold no more of each element than NEWTON_RTOL times the moles of that
    element in the system, or COMPOSITION_RESOLUTION of the system, get zero amount: the conditions, which are met to
    NEWTON_RTOL, do not need them. An example is 1e-10 of the neighbour of a stoichiometric phase at the composition of
    the phase given to ten digits. Each element counts on its own, so a composition set that holds most of a trace
    element stays.
    """
    cdef CompositionSetWork csst
    cdef int i, idx, comp_idx
    cdef bint negligible
    cdef double[::1] released = np.zeros(problem.num_elements)
    for i in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[i]
        csst = state.cs_states[idx]
        negligible = True
        for comp_idx in range(problem.num_elements):
            negligible = negligible and released[comp_idx] + state.phase_amt[idx] * csst.masses[comp_idx] <= \
                fmax(NEWTON_RTOL * state.mole_fractions[comp_idx], COMPOSITION_RESOLUTION) * state.system_amount
        if negligible:
            for comp_idx in range(problem.num_elements):
                released[comp_idx] += state.phase_amt[idx] * csst.masses[comp_idx]
            state.phase_amt[idx] = 0
    state.sum_amounts()


@cython.boundscheck(False)
cdef void scale_to_system_amount(EquilibriumProblem problem, LocalEquilibriumState state):
    """
    Scale the amounts of the free composition sets so that the system has the first prescribed amount to rounding
    error, where amounts_met accepts it to NEWTON_RTOL. The amount of the system is only a scale.
    """
    cdef int i, idx, comp_idx
    cdef double factor, coefficient
    cdef double free_amount = 0
    cdef double amount = 0
    cdef CompositionSetWork csst
    if problem.amount_rhs.shape[0] == 0:
        return
    for comp_idx in range(problem.num_elements):
        coefficient = problem.amount_coefficients[0, comp_idx]
        amount += coefficient * state.mole_fractions[comp_idx] * state.system_amount
        for i in range(state.free_stable_compset_indices.shape[0]):
            idx = state.free_stable_compset_indices[i]
            csst = state.cs_states[idx]
            free_amount += coefficient * state.phase_amt[idx] * csst.masses[comp_idx]
    if not free_amount > 0:
        return
    factor = (problem.amount_rhs[0] - (amount - free_amount)) / free_amount
    for i in range(state.free_stable_compset_indices.shape[0]):
        state.phase_amt[state.free_stable_compset_indices[i]] *= factor
    state.sum_amounts()


cdef int ratio_test(EquilibriumProblem problem, LocalEquilibriumState state, list stable, int entering_cs_idx):
    """
    The composition set of `stable` that the entering composition set replaces, or -1. By the simplex ratio test, it is
    the first whose amount becomes zero as the entering composition set grows under the prescribed amounts and
    compositions, which are rows of the equilibrium system. The amounts move to that pivot, so that no amount is lost.
    """
    cdef int num_stable = len(stable)
    cdef int first_column = problem.present_element_indices.shape[0]
    cdef int first_row = num_stable + 1 + state.fixed_stable_compset_indices.shape[0]
    cdef int j
    cdef int leaving_cs_idx = -1
    cdef double smallest_ratio = INFINITY
    cdef double[::1] changes
    equilibrium_matrix, _ = construct_equilibrium_system(problem, state, stable + [entering_cs_idx])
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


cdef bint enter_composition_set(EquilibriumProblem problem, LocalEquilibriumState state, list stable, int entering_idx,
                                bint replace):
    """
    Make the composition set stable with the free composition sets in `stable`. With `replace`, it takes the place of
    the composition set that the ratio test selects (ratio_test). Returns False if no composition set can leave.
    """
    cdef int leaving_idx
    if replace:
        leaving_idx = ratio_test(problem, state, stable, entering_idx)
        if leaving_idx < 0:
            return False
        stable.remove(leaving_idx)
    state.set_free_stable_compsets(problem, stable + [entering_idx])
    return True


cdef bint replace_unreachable_phase(EquilibriumProblem problem, LocalEquilibriumState state):
    """
    If the solution leaves stable composition sets off the hyperplane, their compositions are linearly dependent and
    their energies do not agree with that dependence, for example two phases of a database that describe the same
    phase. The composition set furthest below the hyperplane then enters by the ratio test (ratio_test). Returns whether
    a composition set left.
    """
    cdef int i
    cdef int lowest = 0
    cdef double largest_distance = 0
    cdef list stable = list(state.free_stable_compset_indices)
    for i in range(len(stable)):
        largest_distance = fmax(largest_distance, fabs(state.work.unreached_distances[i]))
        if state.work.unreached_distances[i] < state.work.unreached_distances[lowest]:
            lowest = i
    if largest_distance < ALLOWED_PHASE_RESIDUAL or len(stable) < 2:
        return False
    return enter_composition_set(problem, state, stable, stable.pop(lowest), True)


cdef bint add_metastable_phase(EquilibriumProblem problem, LocalEquilibriumState state, bint refined):
    """
    Add the metastable composition set with the largest driving force to the equilibrium, with zero amount. At the limit
    of the Gibbs phase rule, it replaces the composition set that the ratio test selects (ratio_test).

    At convergence (`refined`), each metastable composition set is first minimized at the chemical potentials
    (refine_site_fractions). Between steps, a composition set whose amount became zero comes back as it is when the
    hyperplane moves above it, because the others possibly cannot meet the conditions without it.
    """
    cdef int MAX_TIMES_COMPSET_ADDED = 4
    cdef int idx
    cdef int entering_idx = -1
    cdef double driving_force, resolution
    cdef double largest_driving_force = MIN_DRIVING_FORCE
    cdef CompositionSet compset
    cdef CompositionSetWork csst
    cdef list stable = list(state.free_stable_compset_indices)
    if not refined and problem.free_statevar_indices.shape[0] > 0:
        # The energies of the metastable configurations are at other state variables
        return False
    for idx in range(len(state.compsets)):
        compset = state.compsets[idx]
        if idx in state.stable_compset_indices or state.times_compset_added[idx] >= MAX_TIMES_COMPSET_ADDED:
            continue
        csst = state.cs_states[idx]
        if refined:
            driving_force = refine_site_fractions(csst, compset, state.dof[idx, :compset.dof.shape[0]],
                                                  state.chemical_potentials, problem.absent_element_indices)
            state.phase_compositions[idx, :] = csst.masses
        elif csst.moles_normalization > 0:
            driving_force = -free_energy(csst, state.chemical_potentials, &resolution) / csst.moles_normalization
        else:
            continue
        if driving_force > largest_driving_force:
            largest_driving_force = driving_force
            entering_idx = idx
    if entering_idx < 0 or not enter_composition_set(problem, state, stable, entering_idx,
                                                     len(stable) >= state.max_num_free_stable_phases):
        return False
    state.times_compset_added[entering_idx] += 1
    return True
