# distutils: language = c++
"""
Equilibrium at each point of the conditions. The solver (Solver) takes the composition sets of the starting point to an
equilibrium. The minima of the phases below the hyperplane of that equilibrium (CandidateSearch) join the composition
sets, and the solver runs again, until no minimum is below the hyperplane.
"""
from collections import OrderedDict
import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport INFINITY
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.compset_refinement import CompsetState, refine
from pycalphad.core.conditions import Conditions
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.tolerances cimport COMP_DIFFERENCE_TOL, COMPOSITION_RESOLUTION, FICTITIOUS_ENERGY, MIN_DRIVING_FORCE, \
    MIN_PHASE_AMOUNT, NEWTON_RTOL
from pycalphad.core.hyperplane import hyperplane
from pycalphad.core.lower_convex_hull import candidate_energies
from pycalphad.core.minimizer import fractions_met
from pycalphad.core.solver import Solver
from pycalphad.variables import ChemicalPotential, MoleFraction, SystemMolesType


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
    chemical potentials of a solve (add_candidates). The searches of all points share `work`, one CompsetState for each
    phase.

    Parameters
    ----------
    phase_records : PhaseRecordFactory
    grid : LightDataset or None
        The grid of the starting point. None if there is no grid, for example for lower_hull(with_grid=False) alone.
    grid_index : tuple of int
        The index of the point in the grid, by the phase-local conditions and the state variables of the conditions
    state_variables : ndarray
        The values of the state variables of the point
    conditions : dict
        The conditions of the point. Only the phase-local conditions apply to a new composition set.
    absent_elements : ndarray of int
        The absent elements of the conditions (EquilibriumProblem.absent_element_indices)
    work : dict
        Phase name to the CompsetState of the phase. The search adds to it.
    grid_at_state_variables : bool
        True if the energies of the grid are at the state variables of the point. False if a state variable is free.
        Then the grid points do not have a lower convex hull at the conditions.
    """
    cdef readonly object phase_records, grid
    cdef readonly tuple grid_index
    cdef readonly double[::1] state_variables
    cdef readonly const int[::1] absent_elements
    cdef readonly dict phase_local_conditions, work, last_searches
    cdef readonly bint grid_at_state_variables, verbose

    def __init__(self, phase_records, grid, grid_index, state_variables, conditions, absent_elements, work,
                 grid_at_state_variables=True, verbose=False):
        self.phase_records = phase_records
        self.grid = grid
        self.grid_index = tuple(grid_index)
        self.state_variables = state_variables
        self.phase_local_conditions = {key: value for key, value in conditions.items()
                                       if getattr(key, 'phase_name', None) is not None}
        self.absent_elements = absent_elements
        self.work = work
        self.grid_at_state_variables = grid_at_state_variables
        self.verbose = verbose
        # Phase name to the largest driving force and the chemical potentials of its last search
        self.last_searches = {}

    cpdef CompositionSet new_composition_set(self, str phase_name, const double[::1] site_fractions, double amount):
        "A composition set of the phase at the state variables of the point, under its phase-local conditions."
        cdef CompositionSet compset = CompositionSet(self.phase_records[phase_name])
        local = {key: value for key, value in self.phase_local_conditions.items() if key.phase_name == phase_name}
        if len(local) > 0:
            compset.set_local_conditions(local)
        compset.update(site_fractions, amount, self.state_variables)
        if phase_name not in self.work:
            self.work[phase_name] = CompsetState(compset)
        return compset

    cpdef double refine(self, CompositionSet compset, double[::1] chemical_potentials):
        "Minimize the composition set at the chemical potentials (refine). Returns its driving force."
        return refine(compset, chemical_potentials, self.absent_elements,
                      self.work[compset.phase_record.phase_name])

    def add_candidates(self, list composition_sets, np.ndarray[ndim=1, dtype=np.float64_t] chemical_potentials):
        """
        Add to composition_sets, with zero amount, the minima of the phases that are below the hyperplane of the
        chemical potentials (add_minima). Returns whether the function added a composition set.

        The driving force of a configuration, mu.x - G, increases by no more than the largest increase of a chemical
        potential. A phase is searched again only if the largest driving force of its last search plus the largest
        increase of a chemical potential since that search is at least MIN_DRIVING_FORCE.
        """
        cdef const double[:, ::1] compositions = self.grid.X[(*self.grid_index, Ellipsis)]
        cdef const double[:, ::1] site_fractions = self.grid.Y[(*self.grid_index, Ellipsis)]
        cdef double[::1] driving_forces = np.dot(compositions, chemical_potentials) - candidate_energies(
            np.asarray(compositions), self.grid.GM[(*self.grid_index, Ellipsis)], np.asarray(self.absent_elements))
        cdef double largest
        cdef bint added = False
        cdef dict rises = {}
        for phase_name in sorted(self.phase_records.keys()):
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
        cdef int num_dof = self.phase_records[phase_name].phase_dof
        cdef double driving_force
        cdef double largest = -INFINITY
        cdef list taken = []
        cdef list minima = []
        cdef bint added = False
        cdef int NUM_MINIMA = 2
        cdef int MAX_STARTS = 4
        phase_indices = self.grid.attrs['phase_indices'].get(phase_name, slice(0, 0))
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
                if self.verbose:
                    print('Adding metastable ' + repr(compset) + ' Driving force: ' + str(driving_force))
        if largest > -INFINITY:
            self.last_searches[phase_name] = (largest, chemical_potentials)
        return added

    def lower_hull(self, composition_sets, conditions, rows, with_grid=True):
        """
        Give the composition sets the amounts that they have on their lower convex hull under the conditions, zero if
        not on the hull. A fraction is zero if it is smaller than NEWTON_RTOL and the hull without its point meets the
        conditions to NEWTON_RTOL, as the composition sets of a solve do. If the composition sets cannot meet the
        conditions, the hull is of the composition sets and of the grid (with_grid), and the grid points of the hull
        join the composition sets, refined at the chemical potentials of the hull. Returns whether a hull exists.
        """
        num_comps = len(self.phase_records.nonvacant_elements)
        system_amount = float(conditions.get(SystemMolesType(), 1.0))
        if len(composition_sets) == 1:
            return True
        chemical_potentials = rows.chemical_potentials()
        coefficients, rhs = rows.of_mole_fractions()
        fixed_chempot_indices = np.asarray(rows.fixed_chempot_indices).astype(np.uintp)
        # As in the grid, the first points are one fictitious point for each pure component, and these points are the
        # first simplex
        other_points = [(np.eye(num_comps), np.full(num_comps, FICTITIOUS_ENERGY))]
        if with_grid:
            other_points.append((self.grid.X[(*self.grid_index, Ellipsis)], self.grid.GM[(*self.grid_index, Ellipsis)]))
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
                phase_name = str(self.grid.Phase[(*self.grid_index, idx)])
                num_dof = self.phase_records[phase_name].phase_dof
                compset = self.new_composition_set(phase_name, self.grid.Y[(*self.grid_index, idx, slice(0, num_dof))],
                                                   system_amount * fraction)
                refine(compset, chemical_potentials, rows.absent_element_indices, self.work[phase_name])
                composition_sets.append(compset)
        return True


def equilibrate(list composition_sets, object conditions, object rows, object solver, CandidateSearch search):
    """
    Take the composition sets to the equilibrium under the conditions. Each round runs the solver, adds the candidates
    below the hyperplane (CandidateSearch.add_candidates) and gives all composition sets the amounts of their lower
    convex hull (CandidateSearch.lower_hull), until no candidate is below the hyperplane. Returns the last result of the
    solver and whether that result is the equilibrium.

    At a prescribed chemical potential, an exchange of composition sets does not always lower the Gibbs energy, so the
    solver can stop where candidates stay below the hyperplane. Then the search continues by composition
    (at_prescribed_potential).
    """
    MAX_ROUNDS = 20
    ROUNDS_BEFORE_COMPOSITION_SEARCH = 2
    potential_conditions = [key for key in conditions if isinstance(key, ChemicalPotential)]
    for round_idx in range(MAX_ROUNDS):
        result = solver.solve(composition_sets, conditions)
        chemical_potentials = np.array(result.chemical_potentials)
        # Composition sets that cannot reach an equilibrium miss a composition set too
        if not (np.all(np.isfinite(chemical_potentials)) and
                search.add_candidates(composition_sets, chemical_potentials)):
            return result, result.converged
        if search.grid_at_state_variables and len(potential_conditions) == 0:
            search.lower_hull(composition_sets, conditions, rows)
        if len(potential_conditions) == 1 and len(set(potential_conditions[0].species.constituents) - {'VA'}) == 1 \
                and round_idx >= ROUNDS_BEFORE_COMPOSITION_SEARCH and not at_prescribed_potential(
                composition_sets, conditions, potential_conditions[0], solver, search):
            break
    return result, False


def at_prescribed_potential(list composition_sets, object conditions, object potential, object solver,
                            CandidateSearch search):
    """
    Bisect the mole fraction of the component of `potential`, a chemical potential condition, to the equilibrium that
    has the prescribed chemical potential within POTENTIAL_TOLERANCE. The chemical potential of a component increases
    with its amount, also where composition sets enter and leave. Returns whether an equilibrium was found.
    """
    MAX_STEPS = 50
    POTENTIAL_TOLERANCE = 1e-2  # J/mol
    # The component of the potential is one element, or several atoms of one element, for example O2
    (element, multiplicity), = [(el, amount) for el, amount in potential.species.constituents.items() if el != 'VA']
    component_idx = search.phase_records.nonvacant_elements.index(element)
    target = float(conditions[potential]) / multiplicity
    cdef double lower = Conditions.minimum_composition
    upper = 1 - Conditions.minimum_composition - sum(float(value) for key, value in conditions.items()
                                                     if isinstance(key, MoleFraction) and key.phase_name is None)
    closed = OrderedDict((key, value) for key, value in conditions.items() if key is not potential)
    mole_fraction = float(MoleFraction(potential.species).compute_property(composition_sets, conditions, None)[0])
    for _ in range(MAX_STEPS):
        closed[MoleFraction(potential.species)] = mole_fraction
        closed_rows = equilibrium_problem(closed, search.phase_records)
        if search.grid_at_state_variables:
            # The composition sets were found at another composition
            search.lower_hull(composition_sets, closed, closed_rows)
        result, converged = equilibrate(composition_sets, closed, closed_rows, solver, search)
        residual = target - result.chemical_potentials[component_idx]
        if not converged or abs(residual) < POTENTIAL_TOLERANCE:
            return converged
        if residual > 0:
            lower = mole_fraction
        else:
            upper = mole_fraction
        mole_fraction = 0.5 * (lower + upper)
    return False


def starting_composition_sets(properties, tuple index, CandidateSearch search, double[::1] chemical_potentials,
                              object conditions, bint refined):
    """
    The composition sets of the starting point at `index`. With `refined`, each grid point goes to its minimum at the
    starting chemical potentials, and grid points of a phase that reach the same state are one composition set.
    """
    cdef double amount
    cdef CompositionSet compset
    composition_sets = []
    for phase_idx, phase_name in enumerate(properties.Phase[index]):
        if phase_name == '' or phase_name == '_FAKE_':
            continue
        num_dof = search.phase_records[phase_name].phase_dof
        amount = properties.NP[index + np.index_exp[phase_idx]]
        # An amount below MIN_PHASE_AMOUNT is the rounding error of zero, for a grid point on the starting hyperplane.
        # The amounts of the starting point are fractions (lower_hull).
        amount = (0 if amount < MIN_PHASE_AMOUNT else amount) * float(conditions.get(SystemMolesType(), 1.0))
        compset = search.new_composition_set(str(phase_name), properties.Y[index + np.index_exp[phase_idx, :num_dof]],
                                             amount)
        other = same_state(compset, search.refine(compset, chemical_potentials), composition_sets,
                           chemical_potentials) if refined else None
        if other is None:
            composition_sets.append(compset)
        else:
            other.NP += compset.NP
    return composition_sets


def write_equilibrium(properties, tuple index, list composition_sets, chemical_potentials, list str_state_variables,
                      bint verbose):
    "Write the composition sets that have an amount, the chemical potentials and the free state variables at `index`."
    cdef CompositionSet compset
    system_amount = sum(compset.NP for compset in composition_sets)
    composition_sets = [compset for compset in composition_sets if compset.NP > MIN_PHASE_AMOUNT * system_amount]
    if verbose:
        print('Composition Sets', composition_sets)
    properties.MU[index] = chemical_potentials
    properties.Phase[index] = ''
    properties.NP[index + np.index_exp[:len(composition_sets)]] = [compset.NP for compset in composition_sets]
    properties.NP[index + np.index_exp[len(composition_sets):]] = np.nan
    properties.Y[index] = np.nan
    properties.X[index + np.index_exp[:]] = 0
    properties.GM[index] = 0
    # All composition sets have the state variables of the first one
    for sv_idx, ssv in enumerate(str_state_variables):
        if properties.data_vars.get(ssv, None) is not None:
            properties.data_vars[ssv][1][index] = composition_sets[0].dof[sv_idx]
    for phase_idx in range(len(composition_sets), properties.Phase.shape[-1]):
        properties.X[index + np.index_exp[phase_idx, :]] = np.nan
    for phase_idx, compset in enumerate(composition_sets):
        properties.Phase[index + np.index_exp[phase_idx]] = compset.phase_record.phase_name
        properties.Y[index + np.index_exp[phase_idx, :compset.phase_record.phase_dof]] = \
            compset.dof[len(compset.phase_record.state_variables):]
        properties.X[index + np.index_exp[phase_idx, :]] = compset.X
        properties.GM[index] += compset.NP * compset.energy / system_amount


def _solve_eq_at_conditions(properties, phase_records, grid, conds_keys, state_variables, verbose, solver=None):
    """
    Compute equilibrium for the given conditions.
    This private function is meant to be called from a worker subprocess.
    For that case, usually only a small slice of the master 'properties' is provided.
    Since that slice will be copied, we also return the modified 'properties'.

    Parameters
    ----------
    properties : Dataset
        Will be modified! Thermodynamic properties and conditions.
    phase_records : dict of PhaseRecord
        Details on phase callables.
    grid : Dataset
        Sample of energy landscape of the system.
    conds_keys : List[v.StateVariable]
        List of conditions sorted in dimension order.
    state_variables : List[v.StateVariable]
        List of state variables sorted in dimension order.
    verbose : bool
        Print details.
    solver : pycalphad.core.solver.SolverBase
        Instance of a SolverBase subclass. If None is supplied, defaults to a Solver.

    Returns
    -------
    properties : Dataset
        Modified with equilibrium values.
    """
    cdef bint converged
    cdef np.ndarray[ndim=1, dtype=np.float64_t] chemical_potentials
    cdef CandidateSearch search
    iter_solver = solver if solver is not None else Solver(verbose=verbose, remove_metastable=True)
    str_state_variables = [str(k) for k in state_variables if str(k) in grid.coords.keys()]
    grid_at_state_variables = len(str_state_variables) == len(state_variables)
    it = np.nditer(properties.GM, flags=['multi_index'])
    work = {}  # phase name -> CompsetState, reused for every refinement of the phase
    while not it.finished:
        # A lot of this code relies on cur_conds being ordered!
        cur_conds = OrderedDict(zip(conds_keys,
                                    [np.asarray(properties.coords[str(b)][a], dtype=np.float64)
                                     for a, b in zip(it.multi_index, conds_keys)]))
        # The grid is indexed by the phase-local conditions, then by the state variables
        grid_index = [it.multi_index[i] for i, key in enumerate(conds_keys) if getattr(key, 'phase_name', None) is not None] \
            + [it.multi_index[i] for i, key in enumerate(conds_keys) if str(key) in str_state_variables]
        state_variable_values = np.array([cur_conds[state_variables[str_state_variables.index(key)]]
                                          for key in str_state_variables])
        chemical_potentials = properties.MU[it.multi_index]
        rows = equilibrium_problem(cur_conds, phase_records)
        chemical_potentials[np.asarray(rows.fixed_chempot_indices)] = rows.fixed_chempot_values
        search = CandidateSearch(phase_records, grid, grid_index, state_variable_values, cur_conds,
                                 rows.absent_element_indices, work, grid_at_state_variables, verbose)
        composition_sets = starting_composition_sets(properties, it.multi_index, search, chemical_potentials, cur_conds,
                                                     not iter_solver.ignore_convergence)
        converged = iter_solver.ignore_convergence
        if len(composition_sets) > 0 and not converged:
            if not any(isinstance(key, ChemicalPotential) for key in cur_conds):
                # The refined points of the starting hull have their own hull, and that hull does not need the grid
                search.lower_hull(composition_sets, cur_conds, rows, with_grid=False)
            result, converged = equilibrate(composition_sets, cur_conds, rows, iter_solver, search)
            chemical_potentials[:] = result.chemical_potentials
        if converged:
            write_equilibrium(properties, it.multi_index, composition_sets, chemical_potentials, str_state_variables,
                              verbose)
        else:
            for values in (properties.MU, properties.NP, properties.X, properties.Y, properties.GM):
                values[it.multi_index] = np.nan
            properties.Phase[it.multi_index] = ''
        it.iternext()
    return properties
