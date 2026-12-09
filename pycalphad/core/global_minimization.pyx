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
from pycalphad.core.condition_rows import condition_rows
from pycalphad.core.tolerances cimport COMP_DIFFERENCE_TOL, COMPOSITION_RESOLUTION, FICTITIOUS_ENERGY, MIN_DRIVING_FORCE, \
    MIN_PHASE_AMOUNT, NEWTON_RTOL
from pycalphad.core.hyperplane import hyperplane
from pycalphad.core.lower_convex_hull import candidate_energies
from pycalphad.core.solver import Solver
from pycalphad.variables import ChemicalPotential, MoleFraction, SystemMolesType


@cython.boundscheck(False)
cdef int best_distinct_point(double[::1] driving_forces, const double[:, ::1] site_fractions,
                             const double[:, ::1] compositions, int start, int stop, int num_dof, list taken):
    """
    Index of the grid point in [start, stop) with the largest driving force that differs by at least
    MIN_SITE_FRACTION_DISTANCE in a site fraction from each grid point in `taken`, or -1. Grid points nearer to each
    other usually lead to the same minimum.

    The function adds the index to `taken`. It also adds the grid points at the same composition with the same driving
    force. These grid points are the images of the configuration on other, equivalent sublattices, and they lead to the
    same state.
    """
    cdef double MIN_SITE_FRACTION_DISTANCE = 0.4
    cdef int idx, k, other
    cdef int best = -1
    cdef double distance
    cdef bint distinct, endmember
    cdef list ties = []
    for idx in range(start, stop):
        if best >= 0 and not (driving_forces[idx] > driving_forces[best]):
            if driving_forces[best] - driving_forces[idx] < MIN_DRIVING_FORCE:
                ties.append(idx)
            continue
        distinct = True
        endmember = True
        for k in range(num_dof):
            if COMPOSITION_RESOLUTION < site_fractions[idx, k] < 1 - COMPOSITION_RESOLUTION:
                endmember = False
                break
        for other in taken:
            distance = 0
            for k in range(num_dof):
                distance = max(distance, abs(site_fractions[idx, k] - site_fractions[other, k]))
            if distance < MIN_SITE_FRACTION_DISTANCE and (distance == 0 or not endmember):
                distinct = False
                break
        if distinct and driving_forces[idx] == driving_forces[idx]:
            if best >= 0 and driving_forces[idx] - driving_forces[best] < MIN_DRIVING_FORCE:
                ties.append(best)
            elif len(ties) > 0:
                ties = []
            best = idx
    if best >= 0:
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
    The composition sets that the grid gives at one point of the conditions.

    The candidates are the minima of the phases at the chemical potentials of a solve (add_candidates). The searches
    of one point skip a phase whose driving force cannot have reached MIN_DRIVING_FORCE since its last search. The
    searches of all points share `work`, with one CompsetState for each phase.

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
        The absent elements of the conditions (ConditionRows.absent_element_indices)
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
        # Phase name to the largest driving force and the chemical potentials of the last search of the phase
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
        chemical potentials. Returns whether the function added a composition set.

        A grid point is near the minimum of its phase only where the grid is dense. Thus the grid points of each phase
        with the largest driving forces are minimized at the chemical potentials (refine), until two of them lead to
        states that composition_sets does not have (same_state). If a minimum has a driving force larger than
        MIN_DRIVING_FORCE, composition_sets is not the equilibrium.

        The driving force of a configuration, mu.x - G, increases by no more than the largest increase of a chemical
        potential. A phase is searched again only if the largest driving force of its last search plus the largest
        increase of a chemical potential since that search is at least MIN_DRIVING_FORCE.
        """
        cdef const double[:, ::1] compositions = self.grid.X[(*self.grid_index, Ellipsis)]
        cdef const double[:, ::1] site_fractions = self.grid.Y[(*self.grid_index, Ellipsis)]
        cdef double[::1] driving_forces = np.dot(self.grid.X[(*self.grid_index, Ellipsis)], chemical_potentials) \
            - self.grid.GM[(*self.grid_index, Ellipsis)]
        cdef CompositionSet compset
        cdef int idx, num_dof
        cdef double driving_force, largest
        cdef list taken, minima
        cdef int NUM_MINIMA = 2
        cdef int MAX_STARTS = 4
        cdef bint added = False
        cdef dict rises = {}
        for phase_name in sorted(self.phase_records.keys()):
            if phase_name in self.last_searches:
                largest, potentials = self.last_searches[phase_name]
                if id(potentials) not in rises:
                    rises[id(potentials)] = np.max(chemical_potentials - potentials)
                if largest + rises[id(potentials)] < MIN_DRIVING_FORCE:
                    continue
            phase_indices = self.grid.attrs['phase_indices'].get(phase_name, slice(0, 0))
            num_dof = self.phase_records[phase_name].phase_dof
            taken, minima = [], []
            largest = -INFINITY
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
        Give the composition sets the amounts that they have on their lower convex hull under the conditions. A
        composition set that is not on the hull gets zero amount. The solver can still add it, possibly after the
        compositions of the other composition sets change.

        A fraction on the hull that is smaller than NEWTON_RTOL is zero. The composition sets of a solve meet the
        conditions only to NEWTON_RTOL, and at the conditions the hull gives other points such fractions to make up
        the difference.

        If the composition sets cannot meet the conditions, for example at another composition than the composition
        where they were found, the hull is of the composition sets and of the grid (with_grid). Then the grid points of
        the hull join the composition sets, refined at the chemical potentials of the hull. Returns whether a hull
        exists. A single composition set gets the amount of the system, and the solver takes it to the conditions.
        """
        num_comps = len(self.phase_records.nonvacant_elements)
        system_amount = float(conditions.get(SystemMolesType(), 1.0))
        if len(composition_sets) == 1:
            return True
        chemical_potentials = rows.chemical_potentials()
        coefficients, rhs = rows.of_mole_fractions()
        fixed_chempot_indices = rows.fixed_chempot_indices.astype(np.uintp)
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
            hyperplane(compositions, candidate_energies(compositions, energies, rows.absent_element_indices),
                       chemical_potentials, fixed_chempot_indices, coefficients, rhs, fractions, simplex)
            simplex = simplex[:num_comps - len(fixed_chempot_indices)]
            fractions = fractions[:len(simplex)]
            # With fewer composition sets than components, the simplex keeps fictitious points with zero amount
            if np.all(np.isfinite(fractions)) and np.all(fractions[simplex < num_comps] < NEWTON_RTOL) \
                    and np.all(fractions > -NEWTON_RTOL):
                break
        else:
            return False
        # The hull gives fractions. The solver meets the prescribed amounts other than the amount of the system.
        fractions[fractions < NEWTON_RTOL] = 0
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
    Take the composition sets to the equilibrium under the conditions. Each round runs the solver from the amounts
    that the composition sets have, adds the candidates that are below the hyperplane (CandidateSearch.add_candidates),
    and gives all composition sets the amounts of their lower convex hull (CandidateSearch.lower_hull). The rounds stop
    when no candidate is below the hyperplane. Returns the last result of the solver and whether that result is the
    equilibrium.

    At a prescribed composition, each exchange of composition sets lowers the Gibbs energy. At a prescribed chemical
    potential, an exchange does not always lower the Gibbs energy, and the solver can stop on a branch where
    candidates stay below the hyperplane after each exchange. If candidates come back after
    ROUNDS_BEFORE_COMPOSITION_SEARCH rounds, the search continues by composition (at_prescribed_potential).
    """
    MAX_ROUNDS = 20
    ROUNDS_BEFORE_COMPOSITION_SEARCH = 2
    potential_conditions = [key for key in conditions if isinstance(key, ChemicalPotential)]
    for round_idx in range(MAX_ROUNDS):
        result = solver.solve(composition_sets, conditions)
        chemical_potentials = np.array(result.chemical_potentials)
        # If the composition sets cannot reach an equilibrium, a composition set is missing too. Each configuration
        # below their hyperplane gives the next solve more composition sets.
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
    Find the mole fraction of the component of `potential`, a chemical potential condition, at which the equilibrium at
    that prescribed mole fraction has the prescribed chemical potential. The search stops within POTENTIAL_TOLERANCE.
    Then the solver removes the remaining difference under the original conditions. Returns whether an equilibrium was
    found.

    The search is a bisection on the mole fraction. It starts at the mole fraction of the composition sets and goes
    toward the side of the prescribed chemical potential, because the chemical potential of a component increases with
    its amount, also where composition sets enter and leave.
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
        closed_rows = condition_rows(closed, search.phase_records)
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
    cdef double phase_amt, system_amount, driving_force
    cdef int phase_idx
    cdef bint converged
    cdef CompositionSet compset
    cdef np.ndarray[ndim=1, dtype=np.float64_t] chemical_potentials
    cdef CandidateSearch search
    iter_solver = solver if solver is not None else Solver(verbose=verbose, remove_metastable=True)

    # Factored out via profiling
    prop_MU_values = properties.MU
    prop_NP_values = properties.NP
    prop_Phase_values = properties.Phase
    prop_X_values = properties.X
    prop_Y_values = properties.Y
    prop_GM_values = properties.GM
    str_state_variables = [str(k) for k in state_variables if str(k) in grid.coords.keys()]
    grid_at_state_variables = len(str_state_variables) == len(state_variables)
    it = np.nditer(prop_GM_values, flags=['multi_index'])
    work = {}  # phase name -> CompsetState, reused for every refinement of the phase

    while not it.finished:
        # A lot of this code relies on cur_conds being ordered!
        converged = False
        cur_conds = OrderedDict(zip(conds_keys,
                                    [np.asarray(properties.coords[str(b)][a], dtype=np.float64)
                                     for a, b in zip(it.multi_index, conds_keys)]))
        # assume 'points' and other dimensions (internal dof, etc.) always follow
        local_idx = [it.multi_index[i] for i, key in enumerate(conds_keys)
                     if getattr(key, 'phase_name', None) is not None]
        sv_idx = [it.multi_index[i] for i, key in enumerate(conds_keys)
                  if (str(key) in str_state_variables)]
        curr_idx = local_idx + sv_idx
        state_variable_values = [cur_conds[state_variables[str_state_variables.index(key)]] for key in str_state_variables]
        state_variable_values = np.array(state_variable_values)
        chemical_potentials = prop_MU_values[it.multi_index]
        rows = condition_rows(cur_conds, phase_records)
        chemical_potentials[rows.fixed_chempot_indices] = rows.fixed_chempot_values
        search = CandidateSearch(phase_records, grid, curr_idx, state_variable_values, cur_conds, rows.absent_element_indices, work,
                                 grid_at_state_variables, verbose)
        composition_sets = []
        for phase_idx, phase_name in enumerate(prop_Phase_values[it.multi_index]):
            if phase_name == '' or phase_name == '_FAKE_':
                continue
            phase_record = phase_records[phase_name]
            sfx = prop_Y_values[it.multi_index + np.index_exp[phase_idx, :phase_record.phase_dof]]
            phase_amt = prop_NP_values[it.multi_index + np.index_exp[phase_idx]]
            if phase_amt < MIN_PHASE_AMOUNT:
                # An amount below MIN_PHASE_AMOUNT is the rounding error of zero, for a grid point on the starting
                # hyperplane
                phase_amt = 0
            # The amounts of the starting point are fractions (lower_hull)
            phase_amt *= float(cur_conds.get(SystemMolesType(), 1.0))
            compset = search.new_composition_set(str(phase_name), sfx, phase_amt)
            if not iter_solver.ignore_convergence:
                # Each grid point of the starting point goes to its minimum at the starting chemical potentials. Grid
                # points of a phase that reach the same state are one composition set (same_state).
                driving_force = search.refine(compset, chemical_potentials)
                other = same_state(compset, driving_force, composition_sets, chemical_potentials)
                if other is None:
                    composition_sets.append(compset)
                else:
                    other.NP += compset.NP
            else:
                composition_sets.append(compset)
        converged = iter_solver.ignore_convergence
        if len(composition_sets) > 0 and not converged:
            if not any(isinstance(key, ChemicalPotential) for key in cur_conds):
                # The refined points of the starting hull have their own hull, and that hull does not need the grid
                search.lower_hull(composition_sets, cur_conds, rows, with_grid=False)
            result, converged = equilibrate(composition_sets, cur_conds, rows, iter_solver, search)
            chemical_potentials[:] = result.chemical_potentials
        if converged:
            system_amount = sum(compset.NP for compset in composition_sets)
            composition_sets = [compset for compset in composition_sets if compset.NP > MIN_PHASE_AMOUNT * system_amount]
            if verbose:
                print('Composition Sets', composition_sets)
            prop_MU_values[it.multi_index] = chemical_potentials
            prop_Phase_values[it.multi_index] = ''
            prop_NP_values[it.multi_index + np.index_exp[:len(composition_sets)]] = [compset.NP for compset in composition_sets]
            prop_NP_values[it.multi_index + np.index_exp[len(composition_sets):]] = np.nan
            prop_Y_values[it.multi_index] = np.nan
            prop_X_values[it.multi_index + np.index_exp[:]] = 0
            prop_GM_values[it.multi_index] = 0
            # Copy out any free state variables (P, T, etc.)
            # All CompositionSets should have equal state variable values, so we copy from the first one
            for sv_idx, ssv in enumerate(str_state_variables):
                # If the state variable is listed as a free variable in our results
                # The LightDataset interface is not clear here
                if properties.data_vars.get(ssv, None) is not None:
                    properties.data_vars[ssv][1][it.multi_index] = composition_sets[0].dof[sv_idx]
            for phase_idx in range(len(composition_sets)):
                prop_Phase_values[it.multi_index + np.index_exp[phase_idx]] = composition_sets[phase_idx].phase_record.phase_name
            for phase_idx in range(len(composition_sets), prop_Phase_values.shape[-1]):
                prop_Phase_values[it.multi_index + np.index_exp[phase_idx]] = ''
                prop_X_values[it.multi_index + np.index_exp[phase_idx, :]] = np.nan
            for phase_idx in range(len(composition_sets)):
                compset = composition_sets[phase_idx]
                prop_Y_values[it.multi_index + np.index_exp[phase_idx, :compset.phase_record.phase_dof]] = \
                    compset.dof[len(compset.phase_record.state_variables):]
                prop_X_values[it.multi_index + np.index_exp[phase_idx, :]] = compset.X
                prop_GM_values[it.multi_index] += compset.NP * compset.energy / system_amount
        else:
            prop_MU_values[it.multi_index] = np.nan
            prop_NP_values[it.multi_index] = np.nan
            prop_X_values[it.multi_index] = np.nan
            prop_Y_values[it.multi_index] = np.nan
            prop_GM_values[it.multi_index] = np.nan
            prop_Phase_values[it.multi_index] = ''
        it.iternext()
    return properties
