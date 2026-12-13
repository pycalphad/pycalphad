# distutils: language = c++
"""
Equilibrium at each point of the conditions. The local equilibrium (minimizer.minimize) takes the composition sets of the
starting point to an equilibrium. The minima of the phases below the hyperplane of that equilibrium (CandidateSearch)
join the composition sets, and the local equilibrium runs again, until no minimum is below the hyperplane.
"""
import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport INFINITY
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.grid cimport Grid
from pycalphad.core.problem cimport EquilibriumProblem, PhaseConditions
from pycalphad.core.problem import phase_absence
from pycalphad.core.compset_refinement import refine
from pycalphad.core.tolerances cimport COMP_DIFFERENCE_TOL, COMPOSITION_RESOLUTION, FICTITIOUS_ENERGY, MIN_DRIVING_FORCE, \
    MIN_PHASE_AMOUNT, NEWTON_RTOL
from pycalphad.core.hyperplane import hyperplane
from pycalphad.core.minimizer import fractions_met
from pycalphad.core.minimizer import local_equilibrium
from pycalphad.core.equilibrium_system cimport Equilibrium


@cython.boundscheck(False)
cdef bint is_endmember(const double[:, ::1] site_fractions, int idx, int num_dof) noexcept:
    cdef int k
    for k in range(num_dof):
        if COMPOSITION_RESOLUTION < site_fractions[idx, k] < 1 - COMPOSITION_RESOLUTION:
            return False
    return True


@cython.boundscheck(False)
cdef bint is_distinct(const double[:, ::1] site_fractions, int idx, int num_dof, list taken):
    """
    Whether the grid point differs by at least MIN_SITE_FRACTION_DISTANCE in a site fraction from each grid point in
    `taken`, which usually leads to another minimum. An endmember differs from each other grid point.
    """
    cdef double MIN_SITE_FRACTION_DISTANCE = 0.4
    cdef bint endmember = is_endmember(site_fractions, idx, num_dof)
    cdef double distance
    cdef int k, other
    for other in taken:
        distance = 0
        for k in range(num_dof):
            distance = max(distance, abs(site_fractions[idx, k] - site_fractions[other, k]))
        if distance < MIN_SITE_FRACTION_DISTANCE and (distance == 0 or not endmember):
            return False
    return True


@cython.boundscheck(False)
cdef int best_distinct_point(double[::1] driving_forces, const double[:, ::1] site_fractions,
                             const double[:, ::1] compositions, int start, int stop, int num_dof, list taken):
    """
    Index of the grid point in [start, stop) with the largest driving force that is distinct from the grid points in
    `taken` (is_distinct), or -1. The function adds the index to `taken`, with the grid points at the same composition
    and driving force, which are the images of the configuration on other, equivalent sublattices.
    """
    cdef int idx, k
    cdef int best = -1
    cdef double distance
    cdef list ties = []
    for idx in range(start, stop):
        if best >= 0 and not (driving_forces[idx] > driving_forces[best]):
            if driving_forces[best] - driving_forces[idx] < MIN_DRIVING_FORCE:
                ties.append(idx)
            continue
        if is_distinct(site_fractions, idx, num_dof, taken) and driving_forces[idx] == driving_forces[idx]:
            if best >= 0 and driving_forces[idx] - driving_forces[best] < MIN_DRIVING_FORCE:
                ties.append(best)
            elif len(ties) > 0:
                ties = []
            best = idx
    if best < 0:
        return best
    taken.append(best)
    for idx in ties:
        distance = abs(driving_forces[best] - driving_forces[idx]) / MIN_DRIVING_FORCE
        for k in range(compositions.shape[1]):
            distance = max(distance, abs(compositions[best, k] - compositions[idx, k]) / COMP_DIFFERENCE_TOL)
        if distance < 1:
            taken.append(idx)
    return best


@cython.boundscheck(False)
cdef CompositionSet same_state(CompositionSet compset, double driving_force, list others,
                               double[::1] chemical_potentials):
    """
    The one of the other composition sets that is the same phase at the same composition with the same driving force
    at these chemical potentials, or None. Such a composition set has the same configuration or an equivalent
    configuration, for example the same configuration on other, equivalent sublattices.
    """
    cdef CompositionSet other
    cdef int k
    cdef double distance, other_driving_force
    for other in others:
        if compset.phase_record is other.phase_record:
            other_driving_force = -other.energy
            distance = 0
            for k in range(compset.X.shape[0]):
                other_driving_force += chemical_potentials[k] * other.X[k]
                distance = max(distance, abs(compset.X[k] - other.X[k]))
            if distance < COMP_DIFFERENCE_TOL and abs(driving_force - other_driving_force) < MIN_DRIVING_FORCE:
                return other
    return None


cdef class CandidateSearch:
    """
    The composition sets that the grid gives at one point of the conditions, which are the minima of the phases at the
    chemical potentials of a solve (add_candidates). The search remembers its last search of each phase.

    Parameters
    ----------
    grid : Grid or None
        The grid at the state variables of the point. None if there is no grid, for example for
        lower_hull(with_grid=False) alone.
    problem : EquilibriumProblem
        The problem of the point
    """
    cdef readonly Grid grid
    cdef readonly EquilibriumProblem problem
    cdef readonly dict last_searches
    cdef readonly bint grid_at_state_variables

    def __init__(self, grid, problem):
        self.grid = grid
        self.problem = problem
        # With a free state variable, the energies of the grid are at other state variables than those of the solve, and
        # the grid points do not have a lower convex hull at the conditions
        self.grid_at_state_variables = problem.free_statevar_indices.shape[0] == 0
        # Phase name to the largest driving force and the chemical potentials of its last search
        self.last_searches = {}

    cpdef CompositionSet new_composition_set(self, str phase_name, const double[::1] site_fractions, double amount):
        "A composition set of the phase at the state variables of the grid."
        cdef CompositionSet compset = CompositionSet(self.grid.phase_records[phase_name])
        compset.update(site_fractions, amount, self.grid.state_variables)
        return compset

    cpdef double refine(self, CompositionSet compset, double[::1] chemical_potentials):
        "Minimize the composition set at the chemical potentials (refine). Returns its driving force."
        return refine(compset, self.problem, chemical_potentials)

    def add_candidates(self, list composition_sets, np.ndarray[ndim=1, dtype=np.float64_t] chemical_potentials):
        """
        Add to composition_sets, with zero amount, the minima of the phases that are below the hyperplane of the
        chemical potentials (add_minima). Returns whether the function added a composition set.

        The driving force of a configuration, mu.x - G, increases by no more than the largest increase of a chemical
        potential. A phase is searched again only if the largest driving force of its last search plus the largest
        increase of a chemical potential since that search is at least MIN_DRIVING_FORCE.
        """
        cdef const double[:, ::1] compositions = self.grid.compositions
        cdef const double[:, ::1] site_fractions = self.grid.site_fractions
        cdef double[::1] driving_forces = np.dot(compositions, chemical_potentials) - candidate_energies(
            np.asarray(compositions), self.grid.energies, np.asarray(self.problem.absent_element_indices))
        cdef double largest
        cdef bint added = False
        cdef dict rises = {}
        for phase_name in self.grid.phase_names:
            if not self.problem.of_phase(phase_name).can_form:
                continue
            if phase_name in self.last_searches:
                largest, potentials = self.last_searches[phase_name]
                if id(potentials) not in rises:
                    rises[id(potentials)] = np.max(chemical_potentials - potentials)
                if largest + rises[id(potentials)] < MIN_DRIVING_FORCE:
                    continue
            added = self.add_minima(phase_name, composition_sets, chemical_potentials, driving_forces, site_fractions,
                                    compositions) or added
        return added

    cdef bint add_minima(self, str phase_name, list composition_sets, np.ndarray chemical_potentials,
                         double[::1] driving_forces, const double[:, ::1] site_fractions,
                         const double[:, ::1] compositions):
        """
        Minimize the grid points of the phase with the largest driving forces at the chemical potentials (refine), until
        NUM_MINIMA of them lead to states that composition_sets does not have (same_state). A grid point is near the
        minimum of its phase only where the grid is dense. Add the minima with a driving force larger than
        MIN_DRIVING_FORCE, because then composition_sets is not the equilibrium.
        """
        cdef CompositionSet compset
        cdef int idx
        cdef int num_dof = self.grid.phase_records[phase_name].phase_dof
        cdef double driving_force
        cdef double largest = -INFINITY
        cdef list taken = []
        cdef list minima = []
        cdef bint added = False
        cdef int NUM_MINIMA = 2
        cdef int MAX_STARTS = 4
        phase_indices = self.grid.phase_slices.get(phase_name, slice(0, 0))
        for _ in range(MAX_STARTS):
            if len(minima) == NUM_MINIMA:
                break
            idx = best_distinct_point(driving_forces, site_fractions, compositions, phase_indices.start,
                                      phase_indices.stop, num_dof, taken)
            if idx < 0:
                break
            compset = self.new_composition_set(phase_name, site_fractions[idx, :num_dof], 0.0)
            driving_force = self.refine(compset, chemical_potentials)
            if driving_force > largest:
                largest = driving_force
            if same_state(compset, driving_force, composition_sets, chemical_potentials) is not None or \
                    same_state(compset, driving_force, minima, chemical_potentials) is not None:
                continue
            minima.append(compset)
            if driving_force > MIN_DRIVING_FORCE:
                composition_sets.append(compset)
                added = True
        if largest > -INFINITY:
            self.last_searches[phase_name] = (largest, chemical_potentials)
        return added

    def lower_hull(self, composition_sets, EquilibriumProblem rows, with_grid=True):
        """
        Give the composition sets the amounts that they have on their lower convex hull under the conditions, zero if
        not on the hull. A fraction is zero if it is smaller than NEWTON_RTOL and the hull without its point meets the
        conditions to NEWTON_RTOL, as the composition sets of a solve do. If the composition sets cannot meet the
        conditions, the hull is of the composition sets and of the grid (with_grid), and the grid points of the hull
        join the composition sets, refined at the chemical potentials of the hull. Returns whether a hull exists.
        """
        num_comps = rows.num_elements
        system_amount = rows.system_amount
        if len(composition_sets) == 1:
            return True
        chemical_potentials = rows.chemical_potentials()
        coefficients, rhs = rows.of_mole_fractions()
        fixed_chempot_indices = hull_fixed_indices(rows)
        # As in the grid, the first points are one fictitious point for each pure component, and these points are the
        # first simplex
        other_points = [(np.eye(num_comps), np.full(num_comps, FICTITIOUS_ENERGY))]
        if with_grid:
            other_points.append((self.grid.compositions, self.grid.energies))
        for compositions, energies in other_points:
            num_points = len(energies)
            fractions = np.zeros(num_comps + 1)
            simplex = np.zeros(num_comps + 1, dtype=np.int32)
            compositions = np.concatenate([compositions, [np.asarray(compset.X) for compset in composition_sets]])
            energies = np.concatenate([energies, [compset.energy for compset in composition_sets]])
            hyperplane(compositions, candidate_energies(compositions, energies, np.asarray(rows.absent_element_indices)),
                       chemical_potentials, fixed_chempot_indices, coefficients, rhs, fractions, simplex)
            simplex = simplex[:num_comps - len(fixed_chempot_indices)]
            fractions = fractions[:len(simplex)]
            points = compositions[simplex]
            hull = fractions @ points
            unneeded = np.array([abs(fraction) < NEWTON_RTOL
                                 and fractions_met(coefficients, rhs, (hull - fraction * point) / (1 - fraction))
                                 for fraction, point in zip(fractions, points)])
            # With fewer composition sets than components, the simplex keeps fictitious points with zero amount
            if np.all(np.isfinite(fractions)) and np.all(unneeded[simplex < num_comps]) \
                    and np.all((fractions >= 0) | unneeded):
                break
        else:
            return False
        # The hull gives fractions. The solver meets the prescribed amounts other than the amount of the system.
        fractions[unneeded] = 0
        for idx, compset in enumerate(composition_sets):
            compset.NP = system_amount * fractions[simplex == num_points + idx].sum()
        for idx, fraction in zip(simplex, fractions):
            if num_comps <= idx < num_points:
                phase_name = self.grid.phase_name(idx)
                num_dof = self.grid.phase_records[phase_name].phase_dof
                compset = self.new_composition_set(phase_name, self.grid.site_fractions[idx, :num_dof],
                                                   system_amount * fraction)
                refine(compset, rows, chemical_potentials)
                composition_sets.append(compset)
        return True


cdef object hull_fixed_indices(EquilibriumProblem problem):
    """
    The elements whose chemical potentials a hyperplane keeps: the fixed chemical potentials and the absent elements,
    whose chemical potentials are zero in the calculation, so that the hull is in the space of the other elements.
    """
    return np.union1d(problem.fixed_chempot_indices, problem.absent_element_indices).astype(np.uintp)


cdef bint at_one_chemical_potential(EquilibriumProblem problem) noexcept:
    "Whether the conditions fix the chemical potential of one element, and no other chemical potential."
    return problem.chempot_rhs.shape[0] == 0 and problem.fixed_chempot_indices.shape[0] == 1


def equilibrate(list composition_sets, EquilibriumProblem problem, CandidateSearch search):
    """
    Take the composition sets to the equilibrium under the conditions of the problem. Each round takes a local
    equilibrium, adds the candidates below the hyperplane (CandidateSearch.add_candidates) and gives all composition
    sets the amounts of their lower convex hull (CandidateSearch.lower_hull), until no candidate is below the
    hyperplane. Returns the last local equilibrium and whether it is the global equilibrium.

    At a fixed chemical potential, an exchange of composition sets does not always lower the Gibbs energy, so the
    local equilibrium can stop where candidates stay below the hyperplane. Then the search continues by composition
    (at_fixed_chemical_potential).
    """
    MAX_ROUNDS = 20
    ROUNDS_BEFORE_COMPOSITION_SEARCH = 2
    cdef Equilibrium result
    potential_conditions = problem.fixed_chempot_indices.shape[0] > 0 or problem.chempot_rhs.shape[0] > 0
    for round_idx in range(MAX_ROUNDS):
        result = local_equilibrium(composition_sets, problem)
        composition_sets[:] = result.composition_sets
        chemical_potentials = problem.internal_potentials(result.chemical_potentials)
        # Composition sets that cannot reach an equilibrium miss a composition set too
        if not (np.all(np.isfinite(chemical_potentials)) and
                search.add_candidates(composition_sets, chemical_potentials)):
            return result, result.converged
        if search.grid_at_state_variables and not potential_conditions:
            search.lower_hull(composition_sets, problem)
        if at_one_chemical_potential(problem) and round_idx >= ROUNDS_BEFORE_COMPOSITION_SEARCH \
                and not at_fixed_chemical_potential(composition_sets, problem, search):
            break
    return result, False


cdef EquilibriumProblem closed_problem(EquilibriumProblem problem, int element, double mole_fraction, Grid grid):
    """
    The problem with the mole fraction of the element in place of its fixed chemical potential. At a mole fraction of
    zero, the element is absent, with the constituents that hold it fixed in each phase of the grid.
    """
    cdef int k
    num_fractions = problem.fraction_rhs.shape[0]
    fractions, rhs, names = np.array(problem.fraction_coefficients), np.array(problem.fraction_rhs), problem.condition_names
    fixed = [k for k in range(problem.fixed_chempot_indices.shape[0]) if problem.fixed_chempot_indices[k] != element]
    fixed_indices = np.asarray(problem.fixed_chempot_indices)[fixed].astype(np.int32)
    fixed_values = np.asarray(problem.fixed_chempot_values)[fixed].astype(np.float64)
    absent = np.array(problem.absent_element_indices)
    phases = problem.phases
    if mole_fraction == 0:
        absent = np.append(absent, element).astype(np.int32)
        # The phase-local conditions of a phase are the first rows of its moles, and the rows of the absence follow
        phases = {name: phase_absence(phase_record, absent, problem.of_phase(name).moles_coefficients,
                                      problem.of_phase(name).site_fraction_indices,
                                      problem.of_phase(name).site_fraction_values)
                  for name, phase_record in grid.phase_records.items()}
    else:
        fractions = np.concatenate([fractions, np.eye(problem.num_elements)[element:element + 1]])
        rhs = np.append(rhs, mole_fraction)
        names = names[:num_fractions] + (f'X_{element}',) + names[num_fractions:]
    return EquilibriumProblem(problem.num_statevars, fractions, rhs, np.array(problem.amount_coefficients),
                              np.array(problem.amount_rhs), np.array(problem.chempot_coefficients),
                              np.array(problem.chempot_rhs), names, fixed_indices, fixed_values, absent,
                              np.array(problem.fixed_statevar_indices), np.array(problem.fixed_statevar_values),
                              problem.system_amount, phases)


def at_fixed_chemical_potential(list composition_sets, EquilibriumProblem problem, CandidateSearch search):
    """
    Find the mole fraction of the element whose chemical potential the problem fixes at which the equilibrium has the
    fixed chemical potential within POTENTIAL_TOLERANCE. Each step is a Newton step with the slope of the chemical
    potential in the mole fraction (EquilibriumSensitivities), or a bisection of the bracket where the Newton step
    leaves it. The chemical potential of an element increases with its amount, also where composition sets enter and
    leave. The search is necessary because a row on fractions depends on the amount of the element, so the conditions
    are no Legendre transform of G and G - mu.N has no minimum under them. Returns whether an equilibrium was found.
    """
    MAX_STEPS = 50
    POTENTIAL_TOLERANCE = 1e-2  # J/mol
    MINIMUM_COMPOSITION = 1e-10
    cdef CompositionSet compset
    element = problem.fixed_chempot_indices[0]
    target = problem.fixed_chempot_values[0]
    plain = [row for row in range(problem.fraction_rhs.shape[0])
             if sorted(problem.fraction_coefficients[row])[-2:] == [0, 1]]
    cdef double lower = MINIMUM_COMPOSITION
    upper = 1 - MINIMUM_COMPOSITION - sum(problem.fraction_rhs[row] for row in plain)
    moles = np.zeros(problem.num_elements)
    for compset in composition_sets:
        if compset.NP != 0 or compset.fixed:
            moles += compset.NP * np.asarray(compset.X)
    mole_fraction = float(np.eye(problem.num_elements)[element] @ moles / (np.ones(problem.num_elements) @ moles))
    for _ in range(MAX_STEPS):
        closed = closed_problem(problem, element, mole_fraction, search.grid)
        # The candidates are minima under the conditions of the closed problem, which can make the element absent
        closed_search = CandidateSearch(search.grid, closed)
        if closed_search.grid_at_state_variables:
            # The composition sets were found at another composition
            closed_search.lower_hull(composition_sets, closed)
        result, converged = equilibrate(composition_sets, closed, closed_search)
        residual = target - result.chemical_potentials[element]
        if not converged or abs(residual) < POTENTIAL_TOLERANCE:
            return converged
        if residual > 0:
            lower = mole_fraction
        else:
            upper = mole_fraction
        step = mole_fraction + residual / result.sensitivities().of_condition(f'X_{element}')[0][element] \
            if mole_fraction > 0 else lower
        mole_fraction = step if lower < step < upper else 0.5 * (lower + upper)
    return False


def find_candidates(list composition_sets, EquilibriumProblem problem, chemical_potentials, Grid grid):
    """
    The minima of the phases below the hyperplane of the chemical potentials, found by refinement from the points of
    the grid with the largest driving forces (CandidateSearch.add_candidates), with zero amount. The composition sets
    of the given list are not candidates, nor are candidates in the same state as one of them.
    """
    candidates = list(composition_sets)
    CandidateSearch(grid, problem).add_candidates(candidates, problem.internal_potentials(chemical_potentials))
    return candidates[len(composition_sets):]


def candidate_energies(compositions: np.ndarray, energies: np.ndarray, absent_element_indices: np.ndarray) -> np.ndarray:
    """
    The energies of the points for hyperplane(). The energy is infinite where a point holds an absent element, which
    is no part of the calculation. The first points are the fictitious points.
    """
    if len(absent_element_indices) == 0:
        return energies
    holds_absent = compositions[:, absent_element_indices].sum(axis=1) > COMPOSITION_RESOLUTION
    holds_absent[:compositions.shape[1]] = False
    return np.where(holds_absent, np.inf, energies)


def potential_basis(EquilibriumProblem problem, chemical_potentials):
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


def grid_hull(EquilibriumProblem problem, Grid grid, dict basis_compositions):
    """
    The lower convex hull of the grid under the conditions of the problem: the chemical potentials of its hyperplane,
    the points of its simplex and their fractions, or None if the conditions fix a negative mole fraction of an
    element. hyperplane() fixes chemical potentials along composition axes. In the basis of potential_basis, each fixed
    combination of chemical potentials is the chemical potential of an axis. In that basis the compositions are
    x inv(basis), a condition c.x = rhs is (c basis.T).y = rhs, and the chemical potentials are basis mu.
    basis_compositions keeps the compositions of the grid in that basis, which is the same for all points of a grid.
    """
    num_elements = problem.num_elements
    chemical_potentials = problem.chemical_potentials()
    coefficients, rhs = problem.of_mole_fractions()
    if problem.fixes_negative_composition():
        return None
    fractions = np.zeros(num_elements + 1)
    simplex = np.zeros(num_elements + 1, dtype=np.int32)
    energies = candidate_energies(grid.compositions, grid.energies, np.asarray(problem.absent_element_indices))
    if problem.chempot_rhs.shape[0] > 0:
        basis, potentials, fixed = potential_basis(problem, chemical_potentials)
        if 'compositions' not in basis_compositions:
            basis_compositions['compositions'] = np.ascontiguousarray(grid.compositions @ np.linalg.inv(basis))
        hyperplane(basis_compositions['compositions'], energies, potentials, fixed,
                   np.ascontiguousarray(coefficients @ basis.T), rhs, fractions, simplex)
        chemical_potentials = np.linalg.solve(basis, potentials)
    else:
        hyperplane(grid.compositions, energies, chemical_potentials, hull_fixed_indices(problem), coefficients, rhs,
                   fractions, simplex)
    return chemical_potentials, simplex, fractions


def starting_composition_sets(EquilibriumProblem problem, Grid grid, dict basis_compositions):
    """
    The composition sets of the lower convex hull of the grid (grid_hull). Each point of the hull goes to its minimum at
    the chemical potentials of the hull, and points of a phase that reach the same state are one composition set.
    """
    cdef double amount
    cdef CompositionSet compset
    cdef CandidateSearch search = CandidateSearch(grid, problem)
    hull = grid_hull(problem, grid, basis_compositions)
    if hull is None:
        return []
    chemical_potentials, simplex, fractions = hull
    chemical_potentials[np.asarray(problem.fixed_chempot_indices)] = problem.fixed_chempot_values
    composition_sets = []
    # The simplex has one point for each free chemical potential, and the first points are fictitious
    for point, amount in zip(simplex[:problem.num_elements], fractions):
        if point < problem.num_elements:
            continue
        phase_name = grid.phase_name(point)
        num_dof = grid.phase_records[phase_name].phase_dof
        # An amount below MIN_PHASE_AMOUNT is the rounding error of zero, for a grid point on the starting hyperplane
        amount = (0 if amount < MIN_PHASE_AMOUNT else amount) * problem.system_amount
        compset = search.new_composition_set(phase_name, grid.site_fractions[point, :num_dof], amount)
        other = same_state(compset, search.refine(compset, chemical_potentials), composition_sets, chemical_potentials)
        if other is None:
            composition_sets.append(compset)
        else:
            other.NP += compset.NP
    return composition_sets


cdef Equilibrium global_equilibrium_from(list composition_sets, EquilibriumProblem problem, Grid grid,
                                         dict basis_compositions):
    cdef CandidateSearch search = CandidateSearch(grid, problem)
    if len(composition_sets) == 0:
        composition_sets = starting_composition_sets(problem, grid, basis_compositions)
        if len(composition_sets) == 0:
            return Equilibrium([], problem, np.full(problem.num_elements, np.nan), False)
    composition_sets = list(composition_sets)
    if problem.fixed_chempot_indices.shape[0] == 0 and problem.chempot_rhs.shape[0] == 0:
        # The refined points of the starting hull have their own hull, and that hull does not need the grid
        search.lower_hull(composition_sets, problem, with_grid=False)
    result, converged = equilibrate(composition_sets, problem, search)
    return Equilibrium(composition_sets, problem, result.chemical_potentials, converged)


def global_equilibrium(list composition_sets, EquilibriumProblem problem, Grid grid):
    """
    The global equilibrium under the conditions of the problem, from the composition sets, which change in place, or
    from the lower convex hull of the grid if no composition sets are given (starting_composition_sets). Rounds of a
    local equilibrium, the candidates below its hyperplane and the amounts of the lower convex hull end where no
    candidate is below the hyperplane (equilibrate). The grid is at the state variables of the problem. With a free
    state variable, the equilibrium is global over the configurations of the grid. Without fixed chemical potentials,
    the composition sets start with the amounts of their lower convex hull. The global minimization never changes the
    conditions of the problem.
    """
    return global_equilibrium_from(composition_sets, problem, grid, {})


def global_equilibria(problems, Grid grid):
    """
    One live Equilibrium for each problem, from the lower convex hull of the grid (global_equilibrium). The problems
    share the grid, which is at their state variables and the values of their phase-local conditions.
    """
    cdef dict basis_compositions = {}
    for problem in problems:
        yield global_equilibrium_from([], problem, grid, basis_compositions)
