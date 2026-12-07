# distutils: language = c++
from collections import OrderedDict
import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport INFINITY
from pycalphad.core.solver import Solver
from pycalphad.core.hyperplane import hyperplane
from pycalphad.core.lower_convex_hull import candidate_energies
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.minimizer import CompsetState, refine
from pycalphad.core.phase_rec cimport PhaseRecord
from pycalphad.core.conditions import Conditions, condition_rows
import pycalphad.core.constants as constants
from pycalphad.variables import ChemicalPotential, MoleFraction, SystemMolesType

# The constants as C doubles, for the loops of the solver
cdef double COMP_DIFFERENCE_TOL = constants.COMP_DIFFERENCE_TOL
cdef double MIN_DRIVING_FORCE = constants.MIN_DRIVING_FORCE
cdef double MIN_PHASE_AMOUNT = constants.MIN_PHASE_AMOUNT
cdef double MIN_COMPOSITION = Conditions.minimum_composition
cdef double FICTITIOUS_ENERGY = constants.FICTITIOUS_ENERGY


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
    cdef double MIN_SITE_FRACTION_DISTANCE = 0.5
    cdef int idx, k, other
    cdef int best = -1
    cdef double distance
    cdef bint distinct
    cdef list ties = []
    for idx in range(start, stop):
        if best >= 0 and not (driving_forces[idx] > driving_forces[best]):
            if driving_forces[best] - driving_forces[idx] < MIN_DRIVING_FORCE:
                ties.append(idx)
            continue
        distinct = True
        for other in taken:
            distance = 0
            for k in range(num_dof):
                distance = max(distance, abs(site_fractions[idx, k] - site_fractions[other, k]))
            if distance < MIN_SITE_FRACTION_DISTANCE:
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
cdef bint same_state(CompositionSet compset, double driving_force, list others, double[::1] chemical_potentials):
    """
    Whether one of the other composition sets is the same phase at the same composition with the same driving force at
    these chemical potentials. Such a composition set has the same configuration or an equivalent configuration, for
    example the same configuration on other, equivalent sublattices.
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
                return True
    return False


@cython.boundscheck(False)
cdef CompositionSet same_configuration(CompositionSet compset, list others):
    "The one of the other composition sets that is the same phase with the same site fractions, or None."
    cdef CompositionSet other
    cdef int k
    cdef bint same
    for other in others:
        if compset.phase_record is other.phase_record:
            same = True
            for k in range(compset.dof.shape[0]):
                if abs(compset.dof[k] - other.dof[k]) > COMP_DIFFERENCE_TOL:
                    same = False
                    break
            if same:
                return other
    return None


cdef CompositionSet new_composition_set(PhaseRecord phase_record, const double[::1] site_fractions, double amount,
                                        double[::1] state_variables, object conditions, dict work):
    """
    A new composition set under the phase-local conditions of its phase. work gets a CompsetState for the phase if work
    does not have one.
    """
    cdef CompositionSet compset = CompositionSet(phase_record)
    phase_local_conditions = {key: value for key, value in conditions.items()
                              if getattr(key, 'phase_name', None) == phase_record.phase_name}
    if len(phase_local_conditions) > 0:
        compset.set_local_conditions(phase_local_conditions)
    compset.update(site_fractions, amount, state_variables)
    if phase_record.phase_name not in work:
        work[phase_record.phase_name] = CompsetState(compset)
    return compset


def add_candidates(list composition_sets, object phase_records, object grid, object current_idx,
                   np.ndarray[ndim=1, dtype=np.float64_t] chemical_potentials, double[::1] state_variables,
                   object conditions, dict work, dict last_searches, bint verbose):
    """
    Add to composition_sets, with zero amount, the configurations below the hyperplane of the chemical potentials.
    Returns whether the function added a configuration.

    A grid point is near the minimum of its phase only where the grid is dense. Thus the grid points of each phase with
    the largest driving forces are minimized at the chemical potentials (refine), until two of them lead to states that
    composition_sets does not have (same_state). If a minimized configuration has a driving force larger than
    MIN_DRIVING_FORCE, composition_sets is not the equilibrium.

    The driving force of a configuration, mu.x - G, increases by no more than the largest increase of a chemical
    potential. `last_searches` has, for each phase, the largest driving force of its last search and the chemical
    potentials of that search, at the same state variables. A phase is searched again only if that driving force plus
    the largest increase of a chemical potential since that search is at least MIN_DRIVING_FORCE.
    """
    cdef int NUM_MINIMA = 2
    cdef int MAX_STARTS = 4
    cdef const double[:, ::1] current_grid_Y = grid.Y[*current_idx, ...]
    cdef const double[:, ::1] current_grid_X = grid.X[*current_idx, ...]
    cdef double[::1] driving_forces = np.dot(grid.X[*current_idx, ...], chemical_potentials) - grid.GM[*current_idx, ...]
    cdef CompositionSet compset
    cdef PhaseRecord phase_record
    cdef int idx, num_dof, num_starts
    cdef double driving_force, largest
    cdef list taken, minima
    cdef bint added = False
    cdef dict rises = {}
    # Only the phase-local conditions apply to a new composition set. Select them once, because there are many starts.
    phase_local_conditions = {key: value for key, value in conditions.items() if getattr(key, 'phase_name', None) is not None}
    for phase_name in sorted(phase_records.keys()):
        if phase_name in last_searches:
            largest, potentials = last_searches[phase_name]
            if id(potentials) not in rises:
                rises[id(potentials)] = np.max(chemical_potentials - potentials)
            if largest + rises[id(potentials)] < MIN_DRIVING_FORCE:
                continue
        phase_indices = grid.attrs['phase_indices'].get(phase_name, slice(0, 0))
        phase_record = phase_records[phase_name]
        num_dof = phase_record.phase_dof
        taken, minima = [], []
        largest = -INFINITY
        for num_starts in range(MAX_STARTS):
            if len(minima) == NUM_MINIMA:
                break
            idx = best_distinct_point(driving_forces, current_grid_Y, current_grid_X, phase_indices.start,
                                      phase_indices.stop, num_dof, taken)
            if idx < 0:
                break
            compset = new_composition_set(phase_record, current_grid_Y[idx, :num_dof], 0.0, state_variables,
                                          phase_local_conditions, work)
            driving_force = refine(compset, chemical_potentials, work[phase_name])
            if driving_force > largest:
                largest = driving_force
            if same_state(compset, driving_force, composition_sets, chemical_potentials) or \
                    same_state(compset, driving_force, minima, chemical_potentials):
                continue
            minima.append(compset)
            if driving_force > MIN_DRIVING_FORCE:
                composition_sets.append(compset)
                added = True
                if verbose:
                    print('Adding metastable ' + repr(compset) + ' Driving force: ' + str(driving_force))
        if largest > -INFINITY:
            last_searches[phase_name] = (largest, chemical_potentials)
    return added


def lower_hull(list composition_sets, object conditions, object phase_records, object grid, object current_idx,
               double[::1] state_variables, dict work):
    """
    Give the composition sets the amounts that they have on their lower convex hull under the conditions, as the
    starting point does for the grid points from which the composition sets are refined. A composition set that is not
    on the hull gets zero amount. The solver can still add it, possibly after the compositions of the other composition
    sets change.

    If the composition sets cannot meet the conditions, for example at another composition than the composition where
    they were found, the hull is of the composition sets and of the grid, if a grid is given. Then the grid points of
    the hull join the composition sets, refined at the chemical potentials of the hull. Returns whether a hull exists. A
    single composition set gets the amount of the system, and the solver takes it to the conditions.
    """
    cdef int num_comps = len(phase_records.nonvacant_elements)
    cdef double system_amount = float(conditions.get(SystemMolesType(), 1.0))
    cdef int num_points, idx
    cdef CompositionSet compset
    if len(composition_sets) == 1:
        return True
    chemical_potentials = np.zeros(num_comps)
    rows = condition_rows(conditions, phase_records, chemical_potentials)
    coefficients, rhs = rows.of_mole_fractions()
    fixed_chempot_indices = rows.fixed_chempot_indices.astype(np.uintp)
    # As in the grid, the first points are one fictitious point for each pure component, and these points are the first
    # simplex
    other_points = [(np.eye(num_comps), np.full(num_comps, FICTITIOUS_ENERGY))]
    if grid is not None:
        other_points.append((grid.X[*current_idx, ...], grid.GM[*current_idx, ...]))
    for compositions, energies in other_points:
        num_points = len(energies)
        fractions = np.zeros(num_comps + 1)
        simplex = np.zeros(num_comps + 1, dtype=np.int32)
        compositions = np.concatenate([compositions, [np.asarray(compset.X) for compset in composition_sets]])
        energies = np.concatenate([energies, [compset.energy for compset in composition_sets]])
        hyperplane(compositions, candidate_energies(compositions, energies, chemical_potentials, fixed_chempot_indices),
                   chemical_potentials, fixed_chempot_indices, coefficients, rhs, fractions, simplex)
        simplex = simplex[:num_comps - len(fixed_chempot_indices)]
        fractions = fractions[:len(simplex)]
        # With fewer composition sets than components, the simplex keeps fictitious points with zero amount
        if np.all(np.isfinite(fractions)) and np.all(fractions[simplex < num_comps] < MIN_PHASE_AMOUNT) \
                and np.all(fractions > -MIN_PHASE_AMOUNT):
            break
    else:
        return False
    # The hull gives fractions. The solver meets the prescribed amounts other than the amount of the system.
    for idx, compset in enumerate(composition_sets):
        compset.NP = system_amount * max(fractions[simplex == num_points + idx].sum(), 0.0)
    for idx, fraction in zip(simplex, fractions):
        if num_comps <= idx < num_points:
            phase_name = str(grid.Phase[*current_idx, idx])
            compset = new_composition_set(phase_records[phase_name], grid.Y[*current_idx, idx, :phase_records[phase_name].phase_dof],
                                          system_amount * max(fraction, 0.0), state_variables, conditions, work)
            refine(compset, chemical_potentials, work[phase_name])
            composition_sets.append(compset)
    return True


def equilibrate(list composition_sets, object conditions, object solver, object phase_records, object grid,
                object current_idx, double[::1] state_variables, dict work, dict last_searches, bint verbose,
                bint grid_at_state_variables):
    """
    Take the composition sets to the equilibrium under the conditions. Each round runs the solver from the amounts
    that the composition sets have, adds the candidates that are below the hyperplane (add_candidates), and gives all
    composition sets the amounts of their lower convex hull (lower_hull). The rounds stop when no candidate is below
    the hyperplane. Returns the last result of the solver and whether that result is the equilibrium.

    At a prescribed composition, each exchange of composition sets lowers the Gibbs energy. At a prescribed chemical
    potential, an exchange does not always lower the Gibbs energy, and the solver can stop on a branch where
    candidates stay below the hyperplane after each exchange. If candidates come back after
    ROUNDS_BEFORE_COMPOSITION_SEARCH rounds, the search continues by composition (at_prescribed_potential).

    Parameters
    ----------
    last_searches : dict
        Phase name to the largest driving force and the chemical potentials of the last candidate search of the phase
        (add_candidates). The function adds to it.
    grid_at_state_variables : bool
        True if the energies of the grid are at the state variables of the conditions. False if a state variable is
        free. Then the grid points do not have a lower convex hull at the conditions.
    """
    cdef int MAX_ROUNDS = 20
    cdef int ROUNDS_BEFORE_COMPOSITION_SEARCH = 2
    cdef int round_idx
    potential_conditions = [key for key in conditions if isinstance(key, ChemicalPotential)]
    for round_idx in range(MAX_ROUNDS):
        result = solver.solve(composition_sets, conditions)
        chemical_potentials = np.array(result.chemical_potentials)
        # If the composition sets cannot reach an equilibrium, a composition set is missing too. Each configuration
        # below their hyperplane gives the next solve more composition sets.
        if not (np.all(np.isfinite(chemical_potentials)) and add_candidates(
                composition_sets, phase_records, grid, current_idx, chemical_potentials, state_variables, conditions,
                work, last_searches, verbose)):
            return result, result.converged
        if grid_at_state_variables and len(potential_conditions) == 0:
            lower_hull(composition_sets, conditions, phase_records, grid, current_idx, state_variables, work)
        if len(potential_conditions) == 1 and len(set(potential_conditions[0].species.constituents) - {'VA'}) == 1 \
                and round_idx >= ROUNDS_BEFORE_COMPOSITION_SEARCH and not at_prescribed_potential(
                composition_sets, conditions, potential_conditions[0], solver, phase_records, grid, current_idx,
                state_variables, work, last_searches, verbose, grid_at_state_variables):
            break
    return result, False


def at_prescribed_potential(list composition_sets, object conditions, object potential, object solver,
                            object phase_records, object grid, object current_idx, double[::1] state_variables,
                            dict work, dict last_searches, bint verbose, bint grid_at_state_variables):
    """
    Find the mole fraction of the component of `potential`, a chemical potential condition, at which the equilibrium at
    that prescribed mole fraction has the prescribed chemical potential. The search stops within POTENTIAL_TOLERANCE.
    Then the solver removes the remaining difference under the original conditions. Returns whether an equilibrium was
    found.

    The search is a bisection on the mole fraction. It starts at the mole fraction of the composition sets and goes
    toward the side of the prescribed chemical potential, because the chemical potential of a component increases with
    its amount, also where composition sets enter and leave.
    """
    cdef int MAX_STEPS = 50
    cdef double POTENTIAL_TOLERANCE = 1e-2  # J/mol
    # The component of the potential is one element, or several atoms of one element, for example O2
    (element, multiplicity), = [(el, amount) for el, amount in potential.species.constituents.items() if el != 'VA']
    cdef int component_idx = phase_records.nonvacant_elements.index(element)
    cdef double target = float(conditions[potential]) / multiplicity
    cdef double lower = MIN_COMPOSITION
    cdef double upper = 1 - MIN_COMPOSITION - sum(float(value) for key, value in conditions.items()
                                                  if isinstance(key, MoleFraction) and key.phase_name is None)
    cdef double mole_fraction, residual
    closed = OrderedDict((key, value) for key, value in conditions.items() if key is not potential)
    # The mole fraction of the component, in the components of the conditions
    name = str(potential.species) if str(potential.species) in phase_records.basis_component_index else element
    mole_fraction = MoleFraction(name).compute_property(composition_sets, conditions, None)[0]
    for _ in range(MAX_STEPS):
        closed[MoleFraction(name)] = mole_fraction
        if grid_at_state_variables:
            # The composition sets were found at another composition
            lower_hull(composition_sets, closed, phase_records, grid, current_idx, state_variables, work)
        result, converged = equilibrate(composition_sets, closed, solver, phase_records, grid, current_idx,
                                        state_variables, work, last_searches, verbose, grid_at_state_variables)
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
    cdef double indep_sum, phase_amt, system_amount
    cdef int phase_idx
    cdef bint converged
    cdef PhaseRecord phase_record
    cdef CompositionSet compset
    cdef np.ndarray[ndim=1, dtype=np.float64_t] chemical_potentials
    iter_solver = solver if solver is not None else Solver(verbose=verbose, remove_metastable=True)

    # Factored out via profiling
    prop_MU_values = properties.MU
    prop_NP_values = properties.NP
    prop_Phase_values = properties.Phase
    prop_X_values = properties.X
    prop_Y_values = properties.Y
    prop_GM_values = properties.GM
    str_state_variables = [str(k) for k in state_variables if str(k) in grid.coords.keys()]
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
        # sum of independently specified components
        indep_sum = np.sum([float(val) for i, val in cur_conds.items() if str(i).startswith('X_')])
        if indep_sum > 1 + MIN_COMPOSITION:
            # Sum of independent component mole fractions greater than one
            # Skip this condition set
            # We silently allow this to make 2-D composition mapping easier
            prop_MU_values[it.multi_index] = np.nan
            prop_NP_values[it.multi_index + np.index_exp[:]] = np.nan
            prop_Phase_values[it.multi_index + np.index_exp[:]] = ''
            prop_X_values[it.multi_index + np.index_exp[:]] = np.nan
            prop_Y_values[it.multi_index] = np.nan
            prop_GM_values[it.multi_index] = np.nan
            it.iternext()
            continue

        chemical_potentials = prop_MU_values[it.multi_index]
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
            compset = new_composition_set(phase_record, sfx, phase_amt, state_variable_values, cur_conds, work)
            if not iter_solver.ignore_convergence:
                # Each grid point of the starting point goes to its minimum at the starting chemical potentials. Grid
                # points of a phase that reach the same minimum are one composition set.
                refine(compset, chemical_potentials, work[phase_name])
                other = same_configuration(compset, composition_sets)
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
                lower_hull(composition_sets, cur_conds, phase_records, None, curr_idx, state_variable_values, work)
            result, converged = equilibrate(composition_sets, cur_conds, iter_solver, phase_records, grid, curr_idx,
                                            state_variable_values, work, {}, verbose,
                                            len(str_state_variables) == len(state_variables))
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
