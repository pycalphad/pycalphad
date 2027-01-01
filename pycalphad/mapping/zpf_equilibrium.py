import copy
import logging

import numpy as np

from pycalphad import variables as v
from pycalphad.core.grid import Grid
from pycalphad.core.sampling import point_sample, sample_phase_record
from pycalphad.core.utils import potential_sum
from pycalphad.core.minimizer import local_equilibrium
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.problem import EquilibriumProblem
from pycalphad.core.global_minimization import find_candidates, same_state
from pycalphad.core.compset_refinement import refine
from pycalphad.core.constants import STARTING_GRID_DENSITY, STARTING_GRID_LINE_POINTS
from pycalphad.core.constants import MIN_DRIVING_FORCE
from pycalphad.property_framework.computed_property import JanssonDerivative

from pycalphad.mapping.primitives import Node, Point, NEAR_STATE_TOL
import pycalphad.mapping.utils as map_utils

_log = logging.getLogger(__name__)

def _refined_copy(cs: CompositionSet, chemical_potentials, state_variables, problem: EquilibriumProblem = None,
                  leave_saddle_points: bool = True):
    """
    Copy of the composition set at the state variables, at the minimum of G - mu.N that refine finds from its site
    fractions, and the driving force of that minimum. Without leave_saddle_points, the refinement stops at a saddle
    point.
    """
    copy_cs = CompositionSet(cs.phase_record)
    copy_cs.update(cs.dof[cs.phase_record.num_statevars:], cs.NP, state_variables)
    problem = equilibrium_problem({}, cs.phase_record) if problem is None else problem
    return copy_cs, refine(copy_cs, problem, np.asarray(chemical_potentials, dtype=np.float64), leave_saddle_points)

def _continues(cs: CompositionSet, point: Point, problem: EquilibriumProblem = None):
    """
    Whether the state of the composition set continues at the point. Refined at the chemical potentials and state
    variables of the point, the composition set has the composition and the driving force of a composition set of the
    point (same_state), or is below the hyperplane of the point, where the global minimum check finds it.
    The refinement descends only along the gradient, so a state that ends between the two points, as the B2 ordering
    where it becomes a saddle point above D03, stops at the saddle point and is no state of the point.
    """
    phase_record = cs.phase_record
    problem = equilibrium_problem({}, phase_record) if problem is None else problem
    chemical_potentials = problem.internal_potentials(np.atleast_1d(np.squeeze(point.chemical_potentials)))
    state_variables = point.stable_composition_sets[0].dof[:phase_record.num_statevars]
    moved, driving_force = _refined_copy(cs, chemical_potentials, state_variables, problem, leave_saddle_points=False)
    if driving_force > MIN_DRIVING_FORCE or same_state(moved, driving_force, list(point.stable_composition_sets),
                                                       chemical_potentials) is not None:
        return True
    _log.info('%s refined at the conditions of the other point is %s, which is not a state of that point', cs, moved)
    return False

def changed_state(last_point: Point, new_point: Point, problem: EquilibriumProblem = None):
    """
    Index of a composition set that the step from last_point to new_point took from one state of its phase to another,
    or None. The composition sets of the two points are in the same order.

    The state of each composition set of one point continues at the other point (_continues), unless the step crossed a
    first-order change between two states of one phase, for example the two-phase field of L12 and A1. The solver can
    take a composition set over such a change with no change in the phases. Two composition sets of one phase that
    change places, as past a critical point, keep their states.
    """
    for i, (before, after) in enumerate(zip(last_point.stable_composition_sets, new_point.stable_composition_sets)):
        # A phase with fixed site fractions has one state
        if before.phase_record.phase_dof == before.phase_record.num_internal_cons:
            continue
        if not (_continues(before, new_point, problem) and _continues(after, last_point, problem)):
            return i
    return None

def update_equilibrium_with_new_conditions(point: Point, new_conditions: dict[v.StateVariable, str], free_vars: list[v.StateVariable] = (),
                                           problem: EquilibriumProblem = None):
    """
    Update the point with a new set of conditions.

    This function assumes that the new conditions are a small distance away from the current conditions.

    Parameters
    ----------
    point : Point
        The point to update.
    new_conditions : dict[v.StateVariable, str]
        The new set of conditions to apply.
    free_vars : list[v.StateVariable], optional
        The variables to free when updating conditions, one per fixed composition set,
        so that the Gibbs phase rule is conserved.
    problem : EquilibriumProblem, optional
        The problem of the fixed conditions of the map, for the absent elements (MapStrategy.system_info)

    Returns
    -------
    tuple or None
        A tuple containing:
            - new_point (Point): The point with updated composition sets and conditions.
            - orig_cs (list): The original list of composition sets. The degrees of freedom 
              in the composition sets will be updated with the new point conditions, 
              including any composition sets that became unstable after the update.

        If the equilibrium fails, the function returns None.
    """
    # Update composition sets with new state variables
    comp_sets = copy.deepcopy(point.stable_composition_sets)
    for cs in comp_sets:
        state_variables = cs.phase_record.state_variables
        new_state_conds = map_utils.get_statevars_array(new_conditions, state_variables)
        cs.update(cs.dof[len(state_variables):], cs.NP, new_state_conds)

    # Remove the conditions on the free variables, which assumes that the Gibbs phase rule holds without them
    for free_var in free_vars:
        del new_conditions[free_var]

    # Keep track of original composition sets (these will be updated with the solver, but the original list will remain even if a phase becomes unstable)
    orig_cs = [cs for cs in comp_sets]
    results = local_equilibrium(comp_sets, equilibrium_problem(new_conditions, comp_sets[0].phase_record))
    comp_sets = results.composition_sets
    if not results.converged:
        return None

    # Restore the conditions on the free variables, at their values in the new point
    for free_var in free_vars:
        new_conditions[free_var] = free_var.compute_property(comp_sets, new_conditions, results.chemical_potentials)

    new_point = Point(new_conditions, np.array(results.chemical_potentials), [cs for cs in comp_sets if cs.fixed], [cs for cs in comp_sets if not cs.fixed])
    return new_point, orig_cs

def _grid(system_info: dict, pdens: int, phases: dict):
    """
    The grid of the global minimum check, sampled once for each density as the starting grid of an equilibrium
    calculation under the phase-local conditions of the map (the PhaseConditions `phases` of its problem).
    """
    grids = system_info.setdefault("grids", {})
    if pdens not in grids:
        phase_records = system_info["phase_records"]
        grids[pdens] = Grid(phase_records, {name: sample_phase_record(phase_records[name], phases.get(name),
                                                                      point_sample, STARTING_GRID_LINE_POINTS, pdens)
                                            for name in phase_records.keys()})
    return grids[pdens]

def _grid_at(system_info: dict, pdens: int, state_variables, phases: dict):
    """
    The grid of the global minimum check at the state variables. The grid of the last state variables is kept, because
    the steps of a map at a fixed temperature, such as an isothermal section, share it.
    """
    key = (pdens, tuple(np.asarray(state_variables, dtype=np.float64)))
    last = system_info.get("grid_at")
    if last is None or last[0] != key:
        last = system_info["grid_at"] = (key, _grid(system_info, pdens, phases).at(state_variables))
    return last[1]

def _find_global_min_cs(point: Point, system_info: dict, pdens = None, tol = 1e-5):
    """
    The composition set that an equilibrium calculation would add to the point, if any. The candidates are the grid
    points of each phase with the largest driving forces, minimized at the chemical potentials of the point
    (find_candidates).

    Parameters
    ----------
    point : Point
        Point to check global min
    system_info : dict
        Dictionary containing information for pycalphad.calculate, and the absent elements of the map (MapStrategy)
    pdens : int
        Sampling density. By default the sampling density of the starting grid of an equilibrium calculation.
    tol : float
        Tolerance for whether a new CS is considered stable

    Returns
    -------
    (cs, dG) : (potential new composition set, driving force of composition set)

    or

    None : if no composition set was found below the current chemical potential hyperplane
    """
    phase_records = system_info["phase_records"]
    chemical_potentials = np.array(np.atleast_1d(np.squeeze(point.chemical_potentials)), dtype=np.float64)
    problem = system_info.get("problem") or equilibrium_problem({}, phase_records)
    state_variables = map_utils.get_statevars_array(point.global_conditions, phase_records.state_variables)
    grid = _grid_at(system_info, STARTING_GRID_DENSITY if pdens is None else pdens, state_variables, problem.phases)
    candidates = find_candidates(list(point.stable_composition_sets), problem, chemical_potentials, grid)
    cs = None
    dG = 0
    for test_cs in candidates:
        test_dg = potential_sum(chemical_potentials, test_cs.X) - test_cs.energy
        _log.debug('Testing phase %s with dG=%s for global min.', test_cs.phase_record.phase_name, test_dg)
        if test_dg > dG:
            dG = test_dg
            cs = test_cs

    # If driving force is above tolerance, then create a new point with the additional composition set
    if dG < tol:
        return None
    else:
        map_utils.update_cs_phase_frac(cs, 1.0)
        return cs, dG
    
def find_global_min_point(point: Point, system_info: dict, pdens = None, tol = 1e-5):
    """
    Checks global min on current point and attempts to find a new point 
    with a new composition set if current point is not global min

    1. Find potential new composition set for global min (_find_global_min_cs)
    2. If no composition set is found, then return
    3. If composition set is found, check that the new CS doesn't match
       with a currently stable CS (_detect_degenerate_phase)

    Parameters
    ----------
    point : Point
        Point to check global min
    system_info : dict
        Dictionary containing information for pycalphad.calculate
    pdens : int
        Sampling density
    tol : float
        Tolerance for whether a new CS is considered stable

    Returns
    -------
    new_point : Point with added composition set

    or

    None : if point is global min or global min was unable to be found
    """
    min_cs_result = _find_global_min_cs(point, system_info, pdens, tol)
    if min_cs_result is None:
        return None
    cs, dG = min_cs_result
    _log.info('Global min potentially detected. %s + %s (%s) with dG = %s', point.stable_phases, cs.phase_record.phase_name, cs, dG)
    if not _detect_degenerate_phase(point.stable_composition_sets, cs):
        _log.info('Global min was falsely detected. No global min found')
        return None
    new_point = Point(point.global_conditions, point.chemical_potentials, point.fixed_composition_sets, point.free_composition_sets)
    map_utils.update_cs_phase_frac(cs, 1e-6)
    new_point._free_composition_sets.append(cs)
    return new_point

def _detect_degenerate_phase(comp_sets: list[CompositionSet], new_cs: CompositionSet):
    """
    Check that the new composition set detected during global min check is truly a new CS, and not a CS of the point
    with the same phase and site fractions

    The new CS is below the hyperplane of the point, so a CS of the same phase with other site fractions is another
    state, for example on the other side of a miscibility gap, or the ordered state below a disordered CS at a saddle
    point.

    Parameters
    ----------
    comp_sets : [CompositionSet]
        Composition sets of the point to compare new composition set against
    new_cs : CompositionSet
        Composition set to compare against the point

    Returns
    -------
    bool
        True if new_cs is valid
        False if new_cs is the same CS as one already in the point
    """
    num_sv = new_cs.phase_record.num_statevars
    for cs in comp_sets:
        if new_cs.phase_record.phase_name != cs.phase_record.phase_name:
            continue

        if np.allclose(cs.dof[num_sv:], new_cs.dof[num_sv:], atol=NEAR_STATE_TOL):
            return False
    return True
    
def _keep_nearer_cs_on_line(added_cs: CompositionSet, line_cs: list[CompositionSet], last_point: Point):
    """
    At a node that adds a CS of a phase of the zpf line, a CS of the line of that phase takes the state of the added CS
    if that state is nearer to its own state at the last point of the line, and the added CS takes the other state. A
    solve from a point inside a miscibility gap can end with the two CS at either end of the gap

    Parameters
    ----------
    added_cs : CompositionSet
        CS that the node adds
    line_cs : [CompositionSet]
        CS of the zpf line at the node, in the order of last_point.stable_composition_sets
    last_point : Point
        Last point of the zpf line, or None (then nothing changes)
    """
    last_cs = [] if last_point is None else last_point.stable_composition_sets
    same_phase = [(cs, last) for cs, last in zip(line_cs, last_cs) if cs.phase_record is added_cs.phase_record]
    if len(line_cs) != len(last_cs):
        return
    for own_cs, last in same_phase:
        before = np.asarray(last.X)
        if np.max(np.abs(np.asarray(added_cs.X) - before)) < np.max(np.abs(np.asarray(own_cs.X) - before)):
            num_sv = own_cs.phase_record.num_statevars
            own_dof = np.array(own_cs.dof)
            own_cs.update(added_cs.dof[num_sv:], own_cs.NP, own_dof[:num_sv])
            added_cs.update(own_dof[num_sv:], 0.0, own_dof[:num_sv])
            return

def create_node_from_different_points(new_point: Point, orig_cs: list[CompositionSet], axis_vars : list[v.StateVariable], last_point: Point = None):
    """
    Between two points with different composition sets (only 1 different CS)
    Compute the node, freeing up the axis var and solving for it
    The unique CS will be fixed to 0 for the node

    Parameters
    ----------
    new_point : Point
        Point to add CS to
    orig_cs : [CompositionSet]
        List of CS in the previous point
        This allows us to compare what composition set was added or removed
    axis_vars : [v.StateVariable]
        Variables to free when node finding
        One variable per fixed composition set
    last_point : Point
        Point that the step to new_point came from, with the composition sets of orig_cs in the same order
        If a CS was removed, the node is solved from the composition sets of last_point, which were all in equilibrium.
        The step leaves a CS that is no longer stable in an arbitrary state, which can be the state of another CS
        If a CS was added to a CS of the same phase, the CS of the two that is nearer to the CS of last_point stays the
        CS of the zpf line (_keep_nearer_cs_on_line)

    Returns
    -------
    new_node : Node
        Node solved with the fixed composition set (either added or removed from previous point)
    
    or

    None - if node could not be found or CS change 
           is invalid for finding new node (either 0 change in CS or more than 1)
    """
    prev_cs = [cs for cs in orig_cs]
    new_cs = [cs for cs in new_point.stable_composition_sets]

    # Find the unique CS between the prev and new point
    phases_added = list(set(new_cs) - set(prev_cs))
    phases_removed = list(set(prev_cs) - set(new_cs))

    if len(phases_added) + len(phases_removed) != 1:
        return None

    # Fix the unique CS
    if len(phases_added) == 1:
        fixed_cs = phases_added[0]
    elif last_point is not None:
        orig_cs = new_cs = copy.deepcopy(last_point.stable_composition_sets)
        fixed_cs = new_cs[prev_cs.index(phases_removed[0])]
    else:
        fixed_cs = phases_removed[0]
        new_cs.append(fixed_cs)

    fixed_cs.fixed = True
    map_utils.update_cs_phase_frac(fixed_cs, 0.0)

    # Setup conditions and remove axis variable to free it
    solution_cs = [cs for cs in new_cs]
    new_conditions = copy.deepcopy(new_point.global_conditions)
    for av in axis_vars:
        del new_conditions[av]

    # Solve equilibrium with fixed CS
    results = local_equilibrium(solution_cs, equilibrium_problem(new_conditions, solution_cs[0].phase_record))
    solution_cs = results.composition_sets
    if not results.converged:
        return None

    # Where the fixed CS has the configuration of another CS of its phase, the two are one state at the critical point of
    # a continuous change, and there is no node
    if not _detect_degenerate_phase([cs for cs in solution_cs if cs is not fixed_cs], fixed_cs):
        return None

    _keep_nearer_cs_on_line(fixed_cs, prev_cs if phases_added else [], last_point)

    # Add axis var back
    for av in axis_vars:
        new_conditions[av] = av.compute_property(solution_cs, new_conditions, results.chemical_potentials)

    # Create node with parent between the previous point
    # The parent is on the zpf line, where a CS that the node removes is free
    if phases_removed:
        free_cs = copy.deepcopy(fixed_cs)
        free_cs.fixed = False
        orig_cs = [free_cs if cs is fixed_cs else cs for cs in orig_cs]
    parent = Point(new_conditions, np.array(results.chemical_potentials), [cs for cs in orig_cs if cs.fixed], [cs for cs in orig_cs if not cs.fixed])
    new_node = Node(new_conditions, np.array(results.chemical_potentials), [cs for cs in solution_cs if cs.fixed], [cs for cs in solution_cs if not cs.fixed], parent)
    return new_node

def compute_derivative(point: Point, v_num: v.StateVariable, v_den: v.StateVariable, free_den = True):
    """
    Computes dot derivative of d v_num / d v_den, which handles removing the numerator variable
        free_den is an unintuitive name, but it refers to the mapping code to state that the denominator variable
        is the free variable that we plan on stepping in, with the numerator being the dependent variable

    Parameters
    ----------
    point : Point
        Point to compure derivative on
    v_num : v.StateVariable
        Variable in numerator of derivative
    v_den : v.StateVariable
        Variable in denominator
    free_den : bool
        Whether to free the numerator variable
        Name refers to the denominator being the variable we're stepping in

    Returns
    -------
    derivative : float
        Note: can be nan if the phase boundary is vertical and the denominator is composition
    """
    # Should be able to use point.stable_composition_sets, which puts the fixed composition sets first
    # This was originally here to account for an indexing issue, which is fixed now
    comp_sets = point.free_composition_sets + point.fixed_composition_sets
    chem_pots = point.chemical_potentials
    conds = copy.deepcopy(point.global_conditions)

    if free_den:
        del conds[v_num]

    derivative_property = JanssonDerivative(v_num, v_den)
    derivative = derivative_property.compute_property(comp_sets, conds, chem_pots)
    return derivative
