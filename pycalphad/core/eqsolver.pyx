# distutils: language = c++
from collections import OrderedDict
import numpy as np
cimport numpy as np
cimport cython
from pycalphad.core.solver import Solver
from pycalphad.core.hyperplane import hyperplane
from pycalphad.core.lower_convex_hull import condition_rows
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.minimizer import CompsetState, refine
from pycalphad.core.phase_rec cimport PhaseRecord
from pycalphad.core.conditions import Conditions
from pycalphad.core.constants import COMP_DIFFERENCE_TOL, MIN_DRIVING_FORCE, MIN_PHASE_AMOUNT

cdef double MIN_COMPOSITION = Conditions.minimum_composition


@cython.boundscheck(False)
cdef int best_distinct_point(double[::1] driving_forces, double[:, ::1] site_fractions, int start, int stop, int num_dof,
                             list taken) noexcept:
    """
    Index of the grid point in [start, stop) with the largest driving force that differs from each of the site
    fraction arrays in `taken` by at least half in some site fraction, or -1. Points that close mostly lead to the
    same minimum.
    """
    cdef double MIN_SITE_FRACTION_DISTANCE = 0.5
    cdef int idx, k
    cdef int best = -1
    cdef double distance
    cdef double[::1] other
    cdef bint distinct
    for idx in range(start, stop):
        if best >= 0 and not (driving_forces[idx] > driving_forces[best]):
            continue
        distinct = True
        for other in taken:
            distance = 0
            for k in range(num_dof):
                distance = max(distance, abs(site_fractions[idx, k] - other[k]))
            if distance < MIN_SITE_FRACTION_DISTANCE:
                distinct = False
                break
        if distinct and driving_forces[idx] == driving_forces[idx]:
            best = idx
    return best


cdef bint same_configuration(CompositionSet compset, CompositionSet other):
    "Whether two composition sets are the same phase with the same site fractions."
    return compset.phase_record is other.phase_record and np.allclose(compset.dof, other.dof, rtol=0, atol=COMP_DIFFERENCE_TOL)


cdef CompositionSet new_composition_set(PhaseRecord phase_record, double[::1] site_fractions, double amount,
                                        double[::1] state_variables, object conditions, dict work):
    "A composition set under the phase-local conditions of its phase, with a CompsetState for it in work."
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
                   object conditions, dict work, bint verbose):
    """
    Add to composition_sets, with zero amount, the configurations found below the hyperplane of the chemical potentials.

    A grid point only shows a phase near its minimum where the grid happens to be dense, so the grid points of every
    phase with the largest driving forces are minimized at the chemical potentials (refine), until two of them have
    led to minima that composition_sets does not have. Any composition set with a driving force left after that proves
    that composition_sets is not the equilibrium. Returns whether one was found.
    """
    cdef int NUM_MINIMA = 2
    cdef int MAX_STARTS = 4
    cdef double[:, ::1] current_grid_Y = grid.Y[*current_idx, ...]
    cdef double[::1] driving_forces = np.dot(grid.X[*current_idx, ...], chemical_potentials) - grid.GM[*current_idx, ...]
    cdef CompositionSet compset
    cdef PhaseRecord phase_record
    cdef int idx, num_dof
    cdef double driving_force
    cdef list starts, minima
    cdef bint added = False
    for phase_name in sorted(phase_records.keys()):
        phase_indices = grid.attrs['phase_indices'].get(phase_name, slice(0, 0))
        phase_record = phase_records[phase_name]
        num_dof = phase_record.phase_dof
        starts, minima = [], []
        while len(starts) < MAX_STARTS and len(minima) < NUM_MINIMA:
            idx = best_distinct_point(driving_forces, current_grid_Y, phase_indices.start, phase_indices.stop, num_dof, starts)
            if idx < 0:
                break
            starts.append(current_grid_Y[idx, :num_dof])
            compset = new_composition_set(phase_record, current_grid_Y[idx, :num_dof], 0.0, state_variables, conditions, work)
            driving_force = refine(compset, chemical_potentials, work[phase_name])
            if any(same_configuration(compset, other) for other in composition_sets + minima):
                continue
            minima.append(compset)
            if driving_force > MIN_DRIVING_FORCE:
                composition_sets.append(compset)
                added = True
                if verbose:
                    print('Adding metastable ' + repr(compset) + ' Driving force: ' + str(driving_force))
    return added


def lower_hull(list composition_sets, object conditions, object phase_record_factory):
    """
    Give the composition sets the amounts they have on their lower convex hull under the conditions and keep those on
    it, like the starting point from the grid whose refined points they are. The solver then only has to take them
    to equilibrium with each other. Returns False, with nothing changed, if no hull of theirs meets the conditions.
    """
    cdef int num_comps = len(phase_record_factory.nonvacant_elements)
    cdef double FICTITIOUS_ENERGY = 1e10
    chemical_potentials = np.zeros(num_comps)
    coefficients, rhs, fixed_chempot_indices = condition_rows(conditions, phase_record_factory.nonvacant_elements,
                                                              phase_record_factory.molar_masses, chemical_potentials)
    # Like the grid, the points start with a fictitious one of each pure component, which are the first simplex
    compositions = np.concatenate([np.eye(num_comps), [np.asarray(compset.X) for compset in composition_sets]])
    energies = np.concatenate([np.full(num_comps, FICTITIOUS_ENERGY), [compset.energy for compset in composition_sets]])
    fractions = np.zeros(num_comps + 1)
    simplex = np.zeros(num_comps + 1, dtype=np.int32)
    hyperplane(compositions, energies, chemical_potentials, fixed_chempot_indices, coefficients, rhs, fractions, simplex)
    simplex = simplex[:num_comps - len(fixed_chempot_indices)] - num_comps
    if np.any(simplex < 0) or not np.all(np.isfinite(fractions)):
        return False
    for idx, compset in enumerate(composition_sets):
        compset.NP = max(fractions[:len(simplex)][simplex == idx].sum(), 0.0)
    composition_sets[:] = [composition_sets[idx] for idx in sorted(set(simplex.tolist()))]
    return True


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
    cdef double indep_sum, phase_amt
    cdef int phase_idx
    cdef bint converged, changed_phases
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
        changed_phases = False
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
                # The rounding error of an amount of zero: a grid point the starting hyperplane touches
                phase_amt = 0
            compset = new_composition_set(phase_record, sfx, phase_amt, state_variable_values, cur_conds, work)
            if not iter_solver.ignore_convergence:
                # The grid points of the starting point, each brought to its minimum at the starting chemical
                # potentials: points of a phase that reach the same minimum are one composition set
                refine(compset, chemical_potentials, work[phase_name])
                for other in composition_sets:
                    if same_configuration(compset, other):
                        other.NP += compset.NP
                        break
                else:
                    composition_sets.append(compset)
            else:
                composition_sets.append(compset)
        iterations = 0
        changed_phases = len(composition_sets) > 0
        while changed_phases and (iterations < 20) and (not iter_solver.ignore_convergence):
            if len(str_state_variables) == len(state_variables):
                lower_hull(composition_sets, cur_conds, phase_records)
            result = iter_solver.solve(composition_sets, cur_conds)
            chemical_potentials[:] = result.chemical_potentials
            # Composition sets that cannot reach an equilibrium are missing one as well: any configuration below
            # their hyperplane, such as it is, gives the next solve more to work with
            changed_phases = np.all(np.isfinite(chemical_potentials)) and add_candidates(
                composition_sets, phase_records, grid, curr_idx, chemical_potentials, state_variable_values, cur_conds,
                work, verbose)
            iterations += 1
        # A composition set with a driving force left means the last solve is not the equilibrium
        converged = iter_solver.ignore_convergence or (len(composition_sets) > 0 and result.converged and not changed_phases)
        if converged:
            composition_sets = [compset for compset in composition_sets if compset.NP > MIN_PHASE_AMOUNT]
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
                prop_GM_values[it.multi_index] += compset.NP * compset.energy
        else:
            prop_MU_values[it.multi_index] = np.nan
            prop_NP_values[it.multi_index] = np.nan
            prop_X_values[it.multi_index] = np.nan
            prop_Y_values[it.multi_index] = np.nan
            prop_GM_values[it.multi_index] = np.nan
            prop_Phase_values[it.multi_index] = ''
        it.iternext()
    return properties
