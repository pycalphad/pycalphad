# distutils: language = c++
"""
Equilibrium at each point of the conditions. The local equilibrium (local_equilibrium) takes the composition sets of the
starting point to an equilibrium. The minima of the phases below the hyperplane of that equilibrium (find_candidates)
join the composition sets, and the local equilibrium runs again, until no minimum is below the hyperplane
(global_equilibrium).
"""
import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport INFINITY
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.grid cimport Grid
from pycalphad.core.problem cimport EquilibriumProblem, PhaseConditions
from pycalphad.core.compset_refinement cimport refine, refine_at
from pycalphad.core.tolerances cimport COMP_DIFFERENCE_TOL, COMPOSITION_RESOLUTION, FICTITIOUS_ENERGY, \
    MIN_DRIVING_FORCE, MIN_PHASE_AMOUNT, NEWTON_RTOL
from pycalphad.core.hyperplane cimport hyperplane
from pycalphad.core.minimizer cimport local_equilibrium, largest_row_residual
from pycalphad.core.equilibrium_system cimport Equilibrium
from pycalphad.core.constants import MIN_FRACTION_CONDITION


@cython.boundscheck(False)
cdef bint is_endmember(const double[:, ::1] site_fractions, int idx, int num_dof) noexcept:
    cdef int k
    for k in range(num_dof):
        if COMPOSITION_RESOLUTION < site_fractions[idx, k] < 1 - COMPOSITION_RESOLUTION:
            return False
    return True


@cython.boundscheck(False)
cdef bint is_distinct(const double[:, ::1] site_fractions, int idx, int num_dof, list taken, int first):
    """
    Whether the grid point differs by at least MIN_SITE_FRACTION_DISTANCE in a site fraction from each grid point in
    `taken` from index `first` on, which usually leads to another minimum. An endmember differs from each other grid
    point.
    """
    cdef double MIN_SITE_FRACTION_DISTANCE = 0.4
    cdef bint endmember = is_endmember(site_fractions, idx, num_dof)
    cdef double distance
    cdef int j, k, other
    for j in range(first, len(taken)):
        other = taken[j]
        distance = 0
        for k in range(num_dof):
            distance = max(distance, abs(site_fractions[idx, k] - site_fractions[other, k]))
        if distance < MIN_SITE_FRACTION_DISTANCE and (distance == 0 or not endmember):
            return False
    return True


@cython.boundscheck(False)
cdef inline bint one_state(const double[::1] x, double driving_force, const double[::1] other_x,
                           double other_driving_force) noexcept:
    """
    Whether two minima of a phase at the same chemical potentials, with the mole fractions x and other_x, are one
    state: their mole fractions differ by less than COMP_DIFFERENCE_TOL and their driving forces by less than
    MIN_DRIVING_FORCE. Equivalent configurations, such as one configuration on other, equivalent sublattices, are one
    state.
    """
    cdef int k
    for k in range(x.shape[0]):
        if not abs(x[k] - other_x[k]) < COMP_DIFFERENCE_TOL:
            return False
    return abs(driving_force - other_driving_force) < MIN_DRIVING_FORCE


@cython.boundscheck(False)
cdef int best_distinct_point(double[::1] driving_forces, const double[:, ::1] site_fractions,
                             const double[:, ::1] compositions, int start, int num_dof, list taken,
                             int[::1] distinct_from):
    """
    Index of the grid point from start on with the largest driving force that is distinct from the grid points in
    `taken` (is_distinct), or -1. A grid point with a driving force of -inf, which holds an absent element
    (candidate_energies), or of NaN is not a start. The function adds the index to `taken`, with the grid points at the
    same composition and driving force, which are the images of the configuration on other, equivalent sublattices.
    `taken` only grows, so distinct_from keeps for each grid point the number of grid points of `taken` that it is
    distinct from, or -1 if it is not distinct, and each grid point is compared with each grid point of `taken` at most
    once.
    """
    cdef int idx
    cdef int best = -1
    cdef list ties = []
    for idx in range(start, start + distinct_from.shape[0]):
        if best >= 0 and not (driving_forces[idx] > driving_forces[best]):
            if driving_forces[best] - driving_forces[idx] < MIN_DRIVING_FORCE:
                ties.append(idx)
            continue
        if distinct_from[idx - start] < 0:
            continue
        if not (driving_forces[idx] > -INFINITY
                and is_distinct(site_fractions, idx, num_dof, taken, distinct_from[idx - start])):
            distinct_from[idx - start] = -1
            continue
        distinct_from[idx - start] = len(taken)
        if best >= 0 and driving_forces[idx] - driving_forces[best] < MIN_DRIVING_FORCE:
            ties.append(best)
        elif len(ties) > 0:
            ties = []
        best = idx
    if best < 0:
        return best
    taken.append(best)
    for idx in ties:
        if one_state(compositions[idx], driving_forces[idx], compositions[best], driving_forces[best]):
            taken.append(idx)
    return best


@cython.boundscheck(False)
cpdef CompositionSet same_state(CompositionSet compset, double driving_force, list others,
                                double[::1] chemical_potentials):
    """
    The one of the other composition sets that is the same phase in the same state (one_state) as the composition set,
    whose driving force is given, at these chemical potentials, or None.
    """
    cdef CompositionSet other
    cdef int k
    cdef double other_driving_force
    for other in others:
        if compset.phase_record is other.phase_record:
            other_driving_force = -other.energy
            for k in range(compset.X.shape[0]):
                other_driving_force += chemical_potentials[k] * other.X[k]
            if one_state(compset.X, driving_force, other.X, other_driving_force):
                return other
    return None


cdef CompositionSet grid_composition_set(Grid grid, int point, double amount):
    "A composition set at the configuration of the grid point and the state variables of the grid."
    cdef CompositionSet compset = CompositionSet(grid.phase_records[grid.phase_name(point)])
    compset.update(grid.site_fractions[point, :compset.phase_record.phase_dof], amount, grid.state_variables)
    return compset


cdef void add_minima(str phase_name, list composition_sets, EquilibriumProblem problem, Grid grid,
                     np.ndarray chemical_potentials, double[::1] driving_forces, const double[:, ::1] site_fractions,
                     const double[:, ::1] compositions):
    """
    Minimize the grid points of the phase with the largest driving forces at the chemical potentials (refine), until
    NUM_MINIMA of them lead to valid states that composition_sets does not have (same_state). A grid point is near the
    minimum of its phase only where the grid is dense. Add the minima with a driving force larger than
    MIN_DRIVING_FORCE to composition_sets, because then composition_sets is not the equilibrium. A phase of
    composition_sets gets more starts, because most of its grid points with the largest driving forces lead to its
    composition sets.
    """
    cdef CompositionSet compset
    cdef int idx
    cdef double driving_force
    cdef list taken = []
    cdef list minima = []
    cdef int[::1] distinct_from
    cdef int NUM_MINIMA = 2
    cdef int MAX_STARTS = 4
    if any(other.phase_record.phase_name == phase_name for other in composition_sets):
        MAX_STARTS = 8
    phase_indices = grid.phase_slices.get(phase_name, slice(0, 0))
    distinct_from = np.zeros(phase_indices.stop - phase_indices.start, dtype=np.int32)
    for _ in range(MAX_STARTS):
        if len(minima) == NUM_MINIMA:
            break
        idx = best_distinct_point(driving_forces, site_fractions, compositions, phase_indices.start,
                                  grid.phase_records[phase_name].phase_dof, taken, distinct_from)
        if idx < 0:
            break
        compset = grid_composition_set(grid, idx, 0.0)
        driving_force = refine_at(compset, problem, chemical_potentials)
        if driving_force == -INFINITY or \
                same_state(compset, driving_force, composition_sets + minima, chemical_potentials) is not None:
            continue
        minima.append(compset)
        if driving_force > MIN_DRIVING_FORCE:
            composition_sets.append(compset)


def find_candidates(list composition_sets, EquilibriumProblem problem, chemical_potentials, Grid grid):
    """
    The minima of the phases below the hyperplane of the chemical potentials, found by refinement from the points of
    the grid with the largest driving forces (add_minima), with zero amount. The composition sets of the given list are
    not candidates, nor are candidates in the same state as one of them.
    """
    cdef np.ndarray internal_potentials = problem.internal_potentials(chemical_potentials)
    cdef double[::1] driving_forces = np.dot(grid.compositions, internal_potentials) - candidate_energies(
        grid.compositions, grid.energies, np.asarray(problem.absent_element_indices))
    cdef list candidates = list(composition_sets)
    for phase_name in grid.phase_names:
        if problem.of_phase(phase_name).can_form:
            add_minima(phase_name, candidates, problem, grid, internal_potentials, driving_forces, grid.site_fractions,
                       grid.compositions)
    return candidates[len(composition_sets):]


cdef bint amounts_from_lower_hull(list composition_sets, EquilibriumProblem problem, Grid grid):
    """
    Give the composition sets the amounts that they have on their lower convex hull under the conditions, zero if not
    on the hull. A fraction is zero if it is smaller than NEWTON_RTOL and the hull without its point meets the
    conditions to NEWTON_RTOL, as the composition sets of a solve do. If the composition sets cannot meet the
    conditions, the hull is of the composition sets and of the grid (if a grid is given), and the grid points of the
    hull join the composition sets, refined at the chemical potentials of the hull. Returns whether a hull exists.
    """
    num_elements = problem.num_elements
    system_amount = problem.system_amount
    if len(composition_sets) <= 1:
        return True
    coefficients, rhs = problem.of_mole_fractions()
    # As in the grid, the first points are one fictitious point for each element, and these points are the
    # first simplex
    other_points = [(np.eye(num_elements), np.full(num_elements, FICTITIOUS_ENERGY))]
    if grid is not None:
        other_points.append((grid.compositions, grid.energies))
    for compositions, energies in other_points:
        num_points = len(energies)
        compositions = np.concatenate([compositions, [np.asarray(compset.X) for compset in composition_sets]])
        chemical_potentials, simplex, fractions = hull_of(
            problem, compositions, np.concatenate([energies, [compset.energy for compset in composition_sets]]))
        simplex = simplex[:num_elements - len(hull_fixed_indices(problem))]
        fractions = fractions[:len(simplex)]
        points = compositions[simplex]
        hull = fractions @ points
        unneeded = np.array([abs(fraction) < NEWTON_RTOL and largest_row_residual(
                                 coefficients, rhs, (hull - fraction * point) / (1 - fraction), 1) < NEWTON_RTOL
                             for fraction, point in zip(fractions, points)])
        # With fewer composition sets than elements, the simplex keeps fictitious points with zero amount
        if np.all(np.isfinite(fractions)) and np.all(unneeded[simplex < num_elements]) \
                and np.all((fractions >= 0) | unneeded):
            break
    else:
        return False
    # The hull gives fractions. The solver meets the fixed amounts other than the amount of the system.
    fractions[unneeded] = 0
    for idx, compset in enumerate(composition_sets):
        compset.NP = system_amount * fractions[simplex == num_points + idx].sum()
    for idx, fraction in zip(simplex, fractions):
        if num_elements <= idx < num_points:
            compset = grid_composition_set(grid, idx, system_amount * fraction)
            refine(compset, problem, chemical_potentials)
            composition_sets.append(compset)
    return True


cdef tuple hull_of(EquilibriumProblem problem, compositions, energies, dict basis_compositions=None):
    """
    The lower convex hull of the points under the conditions of the problem (hyperplane): the chemical potentials of its
    hyperplane, the points of its simplex and their fractions. hyperplane() fixes chemical potentials along composition
    axes. In the basis of potential_basis, each fixed combination of chemical potentials is the chemical potential of an
    axis. In that basis the compositions are x inv(basis), a condition c.x = rhs is (c basis.T).y = rhs, and the
    chemical potentials are basis mu. basis_compositions keeps the compositions of the points in each basis, by the
    basis, for the problems that share the points.
    """
    coefficients, rhs = problem.of_mole_fractions()
    fractions = np.zeros(problem.num_elements + 1)
    simplex = np.zeros(problem.num_elements + 1, dtype=np.int32)
    energies = candidate_energies(compositions, energies, np.asarray(problem.absent_element_indices))
    if problem.chempot_rhs.shape[0] == 0:
        chemical_potentials = problem.chemical_potentials()
        hyperplane(compositions, energies, chemical_potentials, hull_fixed_indices(problem), coefficients, rhs,
                   fractions, simplex)
        return chemical_potentials, simplex, fractions
    basis, potentials, fixed = potential_basis(problem, problem.chemical_potentials())
    key = basis.tobytes()
    if key not in basis_compositions:
        basis_compositions[key] = np.ascontiguousarray(compositions @ np.linalg.inv(basis))
    hyperplane(basis_compositions[key], energies, potentials, fixed,
               np.ascontiguousarray(coefficients @ basis.T), rhs, fractions, simplex)
    return np.linalg.solve(basis, potentials), simplex, fractions


cdef object hull_fixed_indices(EquilibriumProblem problem):
    """
    The elements with a fixed chemical potential and the absent elements, whose chemical potentials are zero in the
    calculation. The hull is in the space of the other elements.
    """
    return np.union1d(problem.fixed_chempot_indices, problem.absent_element_indices).astype(np.uintp)


cdef bint has_potential_conditions(EquilibriumProblem problem) noexcept:
    "Whether the conditions fix a chemical potential or a combination of chemical potentials."
    return problem.fixed_chempot_indices.shape[0] > 0 or problem.chempot_rhs.shape[0] > 0


cdef bint depends_on_amount(EquilibriumProblem problem, int element):
    """
    Whether a fraction condition depends on the amount of the element: its row on the moles of the elements
    ((numerator - value * denominator) . n = 0) has a coefficient for the element.
    """
    rows = np.asarray(problem.fraction_coefficients) - np.asarray(problem.fraction_rhs)[:, np.newaxis]
    return bool(np.any(rows[:, element] != 0))


cdef bint at_fixed_chemical_potential(list composition_sets, EquilibriumProblem problem, Grid grid):
    """
    Find the mole fraction of the element whose chemical potential the problem fixes at which the equilibrium has the
    fixed chemical potential within POTENTIAL_TOLERANCE, among the mole fractions that the other conditions allow
    (EquilibriumProblem.attainable_range). The search is necessary because a fraction condition depends on the amount
    of the element (depends_on_amount), so the conditions are no Legendre transform of G and G - mu.N has no minimum
    under them. Each step is a Newton step with the slope of the chemical potential in the mole fraction
    (EquilibriumSensitivities), or a bisection of the bracket where the Newton step leaves it. With three or more
    elements, the chemical potential need not increase with the mole fraction under the other conditions, so the
    bracket can hold several mole fractions with the fixed chemical potential, and the search gives the one that its
    steps reach from the composition of the composition sets. Returns whether an equilibrium was found.
    """
    MAX_STEPS = 50
    POTENTIAL_TOLERANCE = 1e-2  # J/mol
    cdef Equilibrium result
    element = problem.fixed_chempot_indices[0]
    target = problem.fixed_chempot_values[0]
    smallest, largest = problem.attainable_range(np.eye(problem.num_elements)[element])
    cdef double lower = smallest + MIN_FRACTION_CONDITION
    cdef double upper = largest - MIN_FRACTION_CONDITION
    if not lower < upper:
        return False
    moles = sum(compset.NP * np.asarray(compset.X) for compset in composition_sets)
    mole_fraction = min(max(float(moles[element] / moles.sum()), lower), upper)
    for _ in range(MAX_STEPS):
        result = global_equilibrium_from(composition_sets, problem.with_mole_fraction(element, mole_fraction), grid, {})
        residual = target - result.chemical_potentials[element]
        if not result.converged or abs(residual) < POTENTIAL_TOLERANCE:
            return result.converged
        if residual > 0:
            lower = mole_fraction
        else:
            upper = mole_fraction
        step = mole_fraction + residual / result.sensitivities().of_condition(f'X_{element}')[0][element]
        mole_fraction = step if lower < step < upper else 0.5 * (lower + upper)
    return False


cdef object candidate_energies(compositions, energies, absent_element_indices):
    """
    The energies of the points for hyperplane(). The energy is infinite where a point holds an absent element, which
    is no part of the calculation. The first points are the fictitious points.
    """
    if len(absent_element_indices) == 0:
        return energies
    holds_absent = compositions[:, absent_element_indices].sum(axis=1) > COMPOSITION_RESOLUTION
    holds_absent[:compositions.shape[1]] = False
    return np.where(holds_absent, np.inf, energies)


cdef tuple potential_basis(EquilibriumProblem problem, chemical_potentials):
    """
    A basis of the composition space, with its rows over the elements, in which each fixed chemical potential of the
    problem is the chemical potential of a basis vector. Each fixed combination of chemical potentials replaces an
    element that is in the combination and whose own chemical potential is not fixed. Returns the basis, the chemical
    potentials in the basis (only the fixed chemical potentials are set) and the indices of the fixed chemical
    potentials.
    """
    num_elements = problem.num_elements
    basis = np.eye(num_elements)
    potentials = np.array(chemical_potentials, dtype=np.float64)
    fixed = [int(idx) for idx in hull_fixed_indices(problem)]
    for coefficients, rhs in zip(np.asarray(problem.chempot_coefficients), np.asarray(problem.chempot_rhs)):
        coordinates = coefficients @ np.linalg.inv(basis)
        free = [idx for idx in range(num_elements) if idx not in fixed]
        idx = max(free, key=lambda i: abs(coordinates[i]), default=None)
        if idx is not None:
            basis[idx] = coefficients
        if idx is None or np.linalg.matrix_rank(basis) < num_elements:
            raise ValueError('A fixed chemical potential follows from the others')
        potentials[idx] = rhs
        fixed.append(idx)
    return basis, potentials, np.array(sorted(fixed), dtype=np.uintp)


cdef list starting_composition_sets(EquilibriumProblem problem, Grid grid, dict basis_compositions):
    """
    The composition sets of the lower convex hull of the grid (hull_of). Each point of the hull goes to its minimum at
    the chemical potentials of the hull, and points of a phase that reach the same state are one composition set. A
    point with no valid minimum (refine) is left out.
    Without potential conditions, the composition sets get the amounts of their own lower convex hull.
    """
    cdef double amount, driving_force
    cdef CompositionSet compset
    chemical_potentials, simplex, fractions = hull_of(problem, grid.compositions, grid.energies, basis_compositions)
    chemical_potentials[np.asarray(problem.fixed_chempot_indices)] = problem.fixed_chempot_values
    composition_sets = []
    # The simplex has one point for each free chemical potential, and the first points are fictitious
    for point, amount in zip(simplex[:problem.num_elements], fractions):
        if point < problem.num_elements:
            continue
        # An amount below MIN_PHASE_AMOUNT is the rounding error of zero, for a grid point on the starting hyperplane
        amount = (0 if amount < MIN_PHASE_AMOUNT else amount) * problem.system_amount
        compset = grid_composition_set(grid, point, amount)
        driving_force = refine(compset, problem, chemical_potentials)
        if driving_force == -INFINITY:
            continue
        other = same_state(compset, driving_force, composition_sets, chemical_potentials)
        if other is None:
            composition_sets.append(compset)
        else:
            other.NP += compset.NP
    if not has_potential_conditions(problem):
        # The refined points of the starting hull have their own hull, and that hull does not need the grid
        amounts_from_lower_hull(composition_sets, problem, None)
    return composition_sets


cdef Grid grid_at_solution(Grid grid, list composition_sets, EquilibriumProblem problem):
    "The grid at the solved state variables of the composition sets if a state variable is free, else the grid."
    if problem.free_statevar_indices.shape[0] == 0 or len(composition_sets) == 0:
        return grid
    return grid.at(composition_sets[0].dof[:problem.num_statevars])


cdef Equilibrium global_equilibrium_from(list composition_sets, EquilibriumProblem problem, Grid grid,
                                         dict basis_compositions):
    """
    The global equilibrium (global_equilibrium) from the composition sets, which the list keeps, or from the lower
    convex hull of the grid if the list has no composition set of a phase that can form (starting_composition_sets).
    Without potential conditions and with every state variable fixed, each round gives the composition sets the amounts
    of their lower convex hull (amounts_from_lower_hull). At a fixed chemical potential, an exchange of composition sets
    does not always lower the Gibbs energy, so the local equilibrium can stop where candidates stay below the
    hyperplane. Then the search continues by composition (at_fixed_chemical_potential).
    """
    cdef int MAX_ROUNDS = 20
    cdef int ROUNDS_BEFORE_COMPOSITION_SEARCH = 2
    cdef Equilibrium result
    if problem.fixes_negative_composition():
        return Equilibrium(composition_sets, problem, np.full(problem.num_elements, np.nan), False)
    composition_sets[:] = [compset for compset in composition_sets if compset.fixed or
                           problem.of_phase(compset.phase_record.phase_name).can_form]
    if len(composition_sets) == 0:
        composition_sets[:] = starting_composition_sets(problem, grid, basis_compositions)
        if len(composition_sets) == 0:
            return Equilibrium([], problem, np.full(problem.num_elements, np.nan), False)
    # With a free state variable, the energies of the grid are at other state variables than those of the solve, and
    # the grid points do not have a lower convex hull at the conditions
    hull_amounts = problem.free_statevar_indices.shape[0] == 0 and not has_potential_conditions(problem)
    for round_idx in range(MAX_ROUNDS):
        result = local_equilibrium(composition_sets, problem)
        composition_sets[:] = result.composition_sets
        grid = grid_at_solution(grid, composition_sets, problem)
        # The chemical potentials of composition sets that cannot reach an equilibrium are NaN, which no candidate is
        # below
        candidates = find_candidates(composition_sets, problem, result.chemical_potentials, grid)
        if len(candidates) == 0:
            return Equilibrium(composition_sets, problem, result.chemical_potentials, result.converged)
        composition_sets.extend(candidates)
        if hull_amounts:
            amounts_from_lower_hull(composition_sets, problem, grid)
        # The search applies when the conditions fix the chemical potential of one element, no other potential, and a
        # fraction that depends on the amount of that element
        if round_idx >= ROUNDS_BEFORE_COMPOSITION_SEARCH and problem.chempot_rhs.shape[0] == 0 \
                and problem.fixed_chempot_indices.shape[0] == 1 \
                and depends_on_amount(problem, problem.fixed_chempot_indices[0]) \
                and not at_fixed_chemical_potential(composition_sets, problem, grid):
            break
    return Equilibrium(composition_sets, problem, result.chemical_potentials, False)


def global_equilibrium(list composition_sets, EquilibriumProblem problem, Grid grid):
    """
    The global equilibrium under the conditions of the problem, from the composition sets, which change in place, or
    from the lower convex hull of the grid if no composition sets are given (starting_composition_sets). Rounds of a
    local equilibrium, the candidates below its hyperplane (find_candidates) and the amounts of the lower convex hull
    end where no candidate is below the hyperplane. The grid is at the state variables of the problem. With a free state
    variable, the equilibrium is global over the configurations of the grid. With the chemical potential of one element
    fixed, the search goes through problems at fixed mole fractions of that element (at_fixed_chemical_potential).
    """
    return global_equilibrium_from(list(composition_sets), problem, grid, {})


def global_equilibria(problems, Grid grid):
    """
    A list of one current Equilibrium for each problem, from the lower convex hull of the grid (global_equilibrium). The
    problems share the grid, which is at their state variables and the values of their phase-local conditions.
    """
    cdef dict basis_compositions = {}
    return [global_equilibrium_from([], problem, grid, basis_compositions) for problem in problems]
