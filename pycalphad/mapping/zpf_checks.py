from typing import Mapping
import logging

import numpy as np

from pycalphad import variables as v
from pycalphad.core.constants import COMP_DIFFERENCE_TOL
from pycalphad.core.composition_set import CompositionSet

from pycalphad.mapping.primitives import ZPFLine, Point, ZPFState
import pycalphad.mapping.utils as map_utils
import pycalphad.mapping.zpf_equilibrium as zeq

_log = logging.getLogger(__name__)

"""
Two types of checking functions in this module

Simple checks
    simple_check_valid_point
    simple_check_change_in_phases
    simple_check_global_min

    These quickly check a step result and returns
    a bool whether the step result is valid or not

    These are intended for exit/direction finding, where we just need to know if
    an exit/direction is valid

Normal checks
    check_valid_point
    check_on_the_line
    check_change_in_phases
    check_global_min
    check_axis_values
    check_similar_phase_composition
    check_degenerate_tieline

    These will check whether the step result is valid or
    if not valid, then will modify the zpf line or create
    a new node
"""

def _tieline_width(comp_sets: list[CompositionSet]):
    """
    Largest difference in a mole fraction between the composition sets

    Unary systems have no width, since phases coexist along univariant lines
    """
    if len(comp_sets) < 2 or len(comp_sets[0].X) < 2:
        return np.inf
    comps = np.array([np.asarray(cs.X) for cs in comp_sets])
    return np.amax(np.amax(comps, axis=0) - np.amin(comps, axis=0))

def _degenerate_zero_width_tieline(comp_sets: list[CompositionSet], tol: float = 1e-7):
    """
    Returns True if multiple composition sets all have (nearly) the same composition, within tol in mole fraction
    """
    return _tieline_width(comp_sets) < tol

def _tieline_closes_within(zpf_line: ZPFLine, step: float):
    """
    Returns True if the tie-line of the zpf line would close within the next step, if the tie-line narrows in the next
    step as much as in the last step

    Where the tie-line closes, the region of the zpf line ends, at a pure component or where two phases reach one
    composition. No equilibrium of the region exists beyond that end.
    """
    if len(zpf_line.points) < 2:
        return False
    width, prev_width = [_tieline_width(point.stable_composition_sets) for point in zpf_line.points[-1:-3:-1]]
    last_step = abs(zpf_line.points[-1].get_property(zpf_line.axis_var) - zpf_line.points[-2].get_property(zpf_line.axis_var))
    return prev_width > width and width * last_step < (prev_width - width) * step

def simple_check_valid_point(step_results: tuple[Point, list[CompositionSet]], **kwargs):
    """
    Returns True or False for whether step result was successful equilibria

    Parameters
    ----------
    step_results : [Point, [CompositionSet]]
        Results from zpf_equilibrium.update_equilibrium_with_new_conditions

    Returns
    -------
    bool whether step result is valid or not (None)
    """
    if step_results is None:
        _log.info("Invalid equilibrium results")

    return step_results is not None

def simple_check_change_in_phases(step_results: tuple[Point, list[CompositionSet]], **kwargs):
    """
    Returns True or False for whether step result resulted in same number of phases

    Parameters
    ----------
    step_results : [Point, [CompositionSet]]
        Results from zpf_equilibrium.update_equilibrium_with_new_conditions

    Returns
    -------
    bool whether step result resulted in a phase change
    """
    if step_results is None:
        return False
    new_point, orig_cs = step_results
    num_different_phases = len(set(orig_cs).symmetric_difference(set(new_point.stable_composition_sets)))

    if num_different_phases != 0:
        _log.info(f"Number of stable phases changed from {[cs.phase_record.phase_name for cs in orig_cs]} to {new_point.stable_phases}")

    return num_different_phases == 0

def simple_check_global_min(step_results: tuple[Point, list[CompositionSet]], **kwargs):
    """
    Returns True or False for whether step result is still global min

    Parameters
    ----------
    step_results : [Point, [CompositionSet]]
        Results from zpf_equilibrium.update_equilibrium_with_new_conditions

    Returns
    -------
    bool whether step result is global min or not
    """
    if step_results is None:
        return False

    pdens = kwargs.get("pdens", None)
    tol = kwargs.get("tol", 1e-4)
    system_info = kwargs.get("system_info", None)
    new_point, orig_cs = step_results
    global_test_point = zeq.find_global_min_point(new_point, system_info, pdens, tol, kwargs.get("known", ()))

    if global_test_point is not None:
        _log.info(f"Point is not global minimum. Current CS: {new_point.stable_phases}, new CS: {global_test_point.stable_phases}")

    return global_test_point is None

def check_valid_point(zpf_line: ZPFLine, step_results: tuple[Point, list[CompositionSet]], axis_data: Mapping, **kwargs):
    """
    3 possible outcomes
        a) Converged equilibrium -> pass
        b) Failed equilibrium, reduce axis delta -> don"t add point and attempt stepping again
        c) Failed equilibrium and axis delta reached minimum -> end zpf line with unexpected ending

    Parameters
    ----------
    zpf_line : ZPFLine
        ZPFLine that the point is stepping in
    step_results : [Point, [CompositionSet]]
        Results from zpf_equilibrium.update_equilibrium_with_new_conditions
    axis_data : dict
        Axis variable data from a map strategy class

    Returns
    -------
    None - this check does not produce any new nodes
    However, this will end zpf_line if step_result is invalid
    """
    axis_vars, axis_delta, axis_lims = axis_data["axis_vars"], axis_data["axis_delta"], axis_data["axis_lims"]
    delta_scale = kwargs.get("delta_scale", 0.5)
    min_delta_ratio = kwargs.get("min_delta_ratio", 0.1)
    if step_results is None:
        _log.info(f"Invalid equilibrium result, reducing step size from {zpf_line.current_delta} -> {zpf_line.current_delta*delta_scale}")

        # The end of a region, beyond which there is no equilibrium, is approached with smaller steps
        closing = _tieline_closes_within(zpf_line, zpf_line.current_delta)
        zpf_line.current_delta *= delta_scale
        delta_ratio = zpf_line.current_delta / axis_delta[zpf_line.axis_var]
        if delta_ratio < (min_delta_ratio**2 if closing else min_delta_ratio):
            _log.info(f"Step size has reached minimum {zpf_line.current_delta}/{axis_delta[zpf_line.axis_var]} = {min_delta_ratio}. Ending ZPF line (tie-line closing: {closing})")

            zpf_line.status = ZPFState.REACHED_LIMIT if closing else ZPFState.FAILED
            return None
        zpf_line.status = ZPFState.ATTEMPT_NEW_STEP
    return None

def _check_axis_values_within_limit(new_point_vars: dict[v.StateVariable, float], axis_data: Mapping):
    """
    Checks that axis values are within the axis limits

    NOTE: I think prev_point_vars (unused) and new_point_vars are called this rather
          than conditions since they are taken from v.StateVariable.compute_property
          rather than from the global conditions

    NOTE: There were some issues before with X-C systems where a zpf line containing
          graphite and another stoichiometric phase would stop midway due to the
          composition of graphite being at X(C)=1

          Adding an offset to slightly extend the axis limits seems to help this issue.
          Local tests with the Bengt mpea-05 database on all X-C systems (X = Al, Co, Cr, Fe, Ni, Mn)
          appears to have to have all zpf lines correctly present

          I will also justify this offset with the following:
            1) Stepping will automatically step the stepping variable to be within axis limits
            2) For stoichiometric phases at an endmember, finite precision may cause the composition to be slightly above/below 1 (within numerical precision)
            3) For non-stoichiometric phases, composition will be limited between 0 and 1 due to the constraints in the minimizer

    Parameters
    ----------
    prev_point_vars : dict[v.StateVariable, float]
        Conditions of last point in zpf line
    new_point_vars : dict[v.StateVariable, float]
        Conditions of new point
    axis_data : dict
        Axis variable information from map strategy

    Returns
    -------
    bool for whether new point is within axis limits
    """
    axis_vars, _, axis_lims = axis_data["axis_vars"], axis_data["axis_delta"], axis_data["axis_lims"]

    for av in axis_vars:
        # Allow some leeway below and above the axis limits. See note in docstring for details
        offset = 1e-6

        if new_point_vars[av] < min(axis_lims[av]) - offset or new_point_vars[av] > max(axis_lims[av]) + offset:
            _log.info(f"New point outside axis limits. {av} = {new_point_vars[av]}. Limits = {axis_lims[av]}")
            return False
    return True

def _check_axis_values_by_distance(prev_point_vars: dict[v.StateVariable, float], new_point_vars: dict[v.StateVariable, float], axis_data: Mapping, **kwargs):
    """
    Checks that the normalized distance between the previous point and the new point is within reasonable values

    NOTE: a threshold of 3 is quite large since the axis swapping should limit this to 1 (give/take some leeway if the swapping hadn't occured yet)
    NOTE: this should scale with the global_check_interval defined in the map strategy

    Parameters
    ----------
    prev_point_vars : dict[v.StateVariable, float]
        Conditions of last point in zpf line
    new_point_vars : dict[v.StateVariable, float]
        Conditions of new point
    axis_data : dict
        Axis variable information from map strategy

    Returns
    -------
    bool for whether new point is within distance threshold of previous point
    """
    axis_vars, _, _ = axis_data["axis_vars"], axis_data["axis_delta"], axis_data["axis_lims"]
    normalize_factor = kwargs.get("normalize_factor", {av: 1 for av in axis_vars})

    dist_threshold = kwargs.get("distance_threshold", 3)
    # Squeezing here since v.MoleFraction.compute_property will return an array instead of a scalar
    distances = [np.squeeze(np.abs((new_point_vars[av] - prev_point_vars[av])/normalize_factor[av])) for av in axis_vars]
    dist = np.amax(distances)
    if dist > dist_threshold:
        av = axis_vars[np.argmax(distances)]
        _log.info(f"Axis variable moved more than threshold distance. {av} = {prev_point_vars[av]} -> {new_point_vars[av]}. Distance = {dist*normalize_factor[av]} > {dist_threshold}*{normalize_factor[av]}")

    return dist < dist_threshold

def _leaves_the_line(zpf_line: ZPFLine, new_point: Point, axis_data: Mapping, **kwargs):
    """
    Returns True if the new point is more than a step away from the point that the line through the last two points
    leads to, in the potentials of the axes or in the composition of one of the composition sets

    A larger distance shows a change between the points, for example a phase of the zpf line that crosses its
    miscibility gap. A map along one axis has no line to leave, because its composition sets move from one phase field
    into the next.
    """
    axis_vars = axis_data["axis_vars"]
    normalize_factor = kwargs.get("normalize_factor", {av: 1 for av in axis_vars})
    composition_steps = [normalize_factor[av] for av in axis_vars if isinstance(av, v.MoleFraction) and len(axis_vars) > 1]

    def coordinates(point):
        coords = [np.squeeze(point.get_property(av)) / normalize_factor[av] for av in axis_vars if not isinstance(av, v.MoleFraction)]
        for cs in point.stable_composition_sets if len(composition_steps) > 0 else []:
            coords.extend(np.asarray(cs.X) / min(composition_steps))
        return np.array(coords, dtype=float)

    if len(zpf_line.points) < 2:
        return False
    before, prev, new = coordinates(zpf_line.points[-2]), coordinates(zpf_line.points[-1]), coordinates(new_point)
    if not (len(before) == len(prev) == len(new)) or np.linalg.norm(prev - before) == 0:
        return False
    deviation = np.linalg.norm((new - prev) - (prev - before) * np.linalg.norm(new - prev) / np.linalg.norm(prev - before))
    if deviation > 1:
        _log.info(f"New point is {deviation} steps from where the zpf line leads")
    return deviation > 1

def _take_smaller_step(zpf_line: ZPFLine, axis_delta: Mapping, **kwargs):
    """
    Sets the zpf line to take its step again with a smaller size and returns True, or returns False at the smallest step
    """
    delta_scale = kwargs.get("delta_scale", 0.5)
    if zpf_line.current_delta * delta_scale < kwargs.get("min_delta_ratio", 0.1) * axis_delta[zpf_line.axis_var]:
        return False
    zpf_line.current_delta *= delta_scale
    zpf_line.status = ZPFState.ATTEMPT_NEW_STEP
    return True

def _node_where_composition_set_jumped(zpf_line: ZPFLine, new_point: Point, axis_vars: list[v.StateVariable], index: int | None = None):
    """
    The node with both states, before and after, of the composition set at `index`, or None if there is no such node.
    By default the composition set is the one that changed the most since the last point of the zpf line. Such a
    composition set is a phase that crossed its miscibility gap.
    """
    prev_comp_sets = zpf_line.points[-1].stable_composition_sets
    new_comp_sets = new_point.stable_composition_sets
    if len(prev_comp_sets) != len(new_comp_sets):
        return None
    if index is None:
        index = np.argmax([np.amax(np.abs(np.asarray(new_cs.X) - np.asarray(prev_cs.X))) for prev_cs, new_cs in zip(prev_comp_sets, new_comp_sets)])
    before = prev_comp_sets[index]
    cs = CompositionSet(before.phase_record)
    num_sv = cs.phase_record.num_statevars
    cs.update(before.dof[num_sv:], 1e-6, new_comp_sets[0].dof[:num_sv])
    # The node is solved from copies, so that the composition sets of the new point keep their state if there is no node
    test_point = Point.with_copy(new_point.global_conditions, new_point.chemical_potentials, new_point.fixed_composition_sets,
                                 new_point.free_composition_sets + [cs])
    return zeq.create_node_from_different_points(test_point, test_point.stable_composition_sets[:-1], axis_vars, zpf_line.points[-1])

def check_on_the_line(zpf_line: ZPFLine, step_results: tuple[Point, list[CompositionSet]], axis_data: Mapping, **kwargs):
    """
    Checks that the new point is where the zpf line leads (_leaves_the_line), and that each composition set of the
    point stays in its state (zpf_equilibrium.changed_state)

    A point that left the line is not the state of the line beyond a node, so the phases that are stable at that point
    do not identify the node. This check comes before the checks that make a node from the new point.

    4 possible outcomes
        a) The point is on the line -> pass
        b) The point left the line -> take the step again with a smaller size. A smaller step stays on the line, and the
           global minimum check finds the change.
        c) The point left the line at the smallest step. A composition set went to another composition or state, and
           the node has both -> process new node and end zpf line with graceful ending
        d) A composition set changed its state at the smallest step, and there is no such node. The change is
           continuous -> pass
        e) The point left the line at the smallest step, and there is no such node -> end zpf line with unexpected ending

    Parameters
    ----------
    zpf_line : ZPFLine
        ZPFLine that the point is stepping in
    step_results : [Point, [CompositionSet]]
        Results from zpf_equilibrium.update_equilibrium_with_new_conditions
    axis_data : dict
        Axis variable data from a map strategy class

    Returns
    -------
    new_node : Node
        Node where a composition set jumped

    or

    None : if the point is on the line, the step is taken again, or the zpf line ends
    """
    if step_results is None:
        return None

    axis_vars, axis_delta = axis_data["axis_vars"], axis_data["axis_delta"]
    new_point, orig_cs = step_results
    leaves = _leaves_the_line(zpf_line, new_point, axis_data, **kwargs)
    changed = None
    if not leaves and len(orig_cs) == len(new_point.stable_composition_sets):
        changed = zeq.changed_state(zpf_line.points[-1], new_point, kwargs.get("system_info", {}).get("problem"))
    if leaves or changed is not None:
        if _take_smaller_step(zpf_line, axis_delta, **kwargs):
            return None
        new_node = _node_where_composition_set_jumped(zpf_line, new_point, axis_vars, changed)
        if new_node is not None:
            # The new point left the line, so the node is compared with the last point of the line
            prev_point_vars = {av: zpf_line.points[-1].get_property(av) for av in axis_vars}
            new_node_vars = {av: new_node.get_property(av) for av in axis_vars}
            if _check_axis_values_within_limit(new_node_vars, axis_data) and _check_axis_values_by_distance(prev_point_vars, new_node_vars, axis_data, **kwargs):
                _log.info(f"New node found where a composition set jumped. {new_node.global_conditions}, {new_node.fixed_phases}, {new_node.free_phases}")
                zpf_line.status = ZPFState.NEW_NODE_FOUND
                return new_node
        if not leaves:
            # A state that ends at the smallest step with no node between the two states changes continuously, as an
            # ordering that starts at a second-order transition
            _log.info("A composition set changed its state continuously")
            return None
        _log.info("New point is not on the zpf line. Failing ZPF line")
        zpf_line.status = ZPFState.FAILED
    return None

def check_axis_values(zpf_line: ZPFLine, step_results: tuple[Point, list[CompositionSet]], axis_data: Mapping, **kwargs):
    """
    Checks both if axis values are within axis limits and if the axis values hadn"t moved to far from previous point

    The two checks are separated from here so that we can use them in _check_global_min and _check_change_in_phases

    3 possible outcomes
        a) Axes are within limits and minimal distance change -> pass
        b) The step went to a limit of its axis, or another axis is outside its limits -> end zpf line with graceful ending
        c) Distance changed too much -> end zpf line with unexpected ending

    Parameters
    ----------
    zpf_line : ZPFLine
        ZPFLine that the point is stepping in
    step_results : [Point, [CompositionSet]]
        Results from zpf_equilibrium.update_equilibrium_with_new_conditions
    axis_data : dict
        Axis variable data from a map strategy class

    Returns
    -------
    None - this check does not produce any new nodes
    This will end zpf_line with FAILED or REACHED_LIMIT depending on test that failed
    """
    if step_results is None:
        return None

    axis_vars, axis_delta, axis_lims = axis_data["axis_vars"], axis_data["axis_delta"], axis_data["axis_lims"]

    new_point, orig_cs = step_results
    prev_point = zpf_line.points[-1]
    new_point_vars = {av: new_point.get_property(av) for av in axis_vars}
    prev_point_vars = {av: prev_point.get_property(av) for av in axis_vars}

    if not _check_axis_values_by_distance(prev_point_vars, new_point_vars, axis_data, **kwargs):
        _log.info("Variable more than distance threshold. Failing ZPF line")
        zpf_line.status = ZPFState.FAILED
        return None

    lower, upper = map_utils.step_limits(zpf_line.axis_var, axis_lims[zpf_line.axis_var])
    at_step_limit = not lower < new_point.global_conditions[zpf_line.axis_var] < upper
    if at_step_limit or not _check_axis_values_within_limit(new_point_vars, axis_data):
        _log.info("Variable reach axis limit. Ending ZPF line")
        zpf_line.status = ZPFState.REACHED_LIMIT
        return None

def check_change_in_phases(zpf_line: ZPFLine, step_results: tuple[Point, list[CompositionSet]], axis_data: Mapping, **kwargs):
    """
    If the number of phases changed upon stepping, then attempt to create a new node
        If making the new node was unsuccessful, then we end the zpf line anyways

    3 possible outcomes
        a) No change in phases -> pass
        b) Change in phases, node successfully found -> process new node and end zpf line with graceful ending
        c) Change in phases, node not found -> end zpf line with unexpected ending

    Parameters
    ----------
    zpf_line : ZPFLine
        ZPFLine that the point is stepping in
    step_results : [Point, [CompositionSet]]
        Results from zpf_equilibrium.update_equilibrium_with_new_conditions
    axis_data : dict
        Axis variable data from a map strategy class

    Returns
    -------
    new_node : Node
        Node from step_results if there is a change in phases

    or

    None : if step_results does not result in a change in phase
           or new node cannot be found (zpf_line will be ended)
    """
    if step_results is None:
        return None

    axis_vars, axis_delta, axis_lims = axis_data["axis_vars"], axis_data["axis_delta"], axis_data["axis_lims"]
    do_not_create_node = kwargs.get("do_not_create_node", False)    #For testing/debugging purposes

    new_point, orig_cs = step_results
    new_point_vars = {av: new_point.get_property(av) for av in axis_vars}
    num_different_phases = len(set(orig_cs).symmetric_difference(set(new_point.stable_composition_sets)))
    if num_different_phases != 0:
        _log.info("Number of phases changed")
        # By default, assumed the zpf failed. When we successfully find a new node, then we change this
        zpf_line.status = ZPFState.FAILED

        # Make sure the set of phases only change by one
        # Since we step along a single axis variable, we can only fix one additional phase to satisfy Gibbs phase rule
        if num_different_phases > 1:
            _log.info("Number of phases changes by more than one. Failing ZPF line")
            return None

        if do_not_create_node:
            new_node = None
        else:
            new_node = zeq.create_node_from_different_points(new_point, orig_cs, axis_vars, zpf_line.points[-1])

        # If the new node was successfully created, then process the node, otherwise, we unexpectedly ended
        if new_node is not None:
            new_node_vars = {av: new_node.get_property(av) for av in axis_vars}
            # Check that new node satisfy axis limits and distance between nodes
            # If not, then the zpf line ends unexpectedly
            check_axis = _check_axis_values_within_limit(new_node_vars, axis_data)
            check_dist =_check_axis_values_by_distance(new_point_vars, new_node_vars, axis_data, **kwargs)
            if check_axis and check_dist:
                _log.info(f"New node found successfully. {new_node.global_conditions}, {new_node.fixed_phases}, {new_node.free_phases}")
                zpf_line.status = ZPFState.NEW_NODE_FOUND
                return new_node

        _log.info("New node could not be found. Failing ZPF line")

    return None

def check_global_min(zpf_line: ZPFLine, step_results: tuple[Point, list[CompositionSet]], axis_data: Mapping, **kwargs):
    """
    Check if the point is global minimum
    1. Check if a new composition set can be added that can lower free energy
    2. Create a new node with the additional composition set
    3. Check that the new node is valid

    4 possible outcomes
        a) No change in phases -> pass
        b) Change in phases, node successfully found -> process new node and end zpf line with graceful ending
        c) Change in phases, node not found -> take the step again with a smaller size. A node can be nearer than the
           point.
        d) Change in phases, node not found at the smallest step -> end zpf line with unexpected ending

    Parameters
    ----------
    zpf_line : ZPFLine
        ZPFLine that the point is stepping in
    step_results : [Point, [CompositionSet]]
        Results from zpf_equilibrium.update_equilibrium_with_new_conditions
    axis_data : dict
        Axis variable data from a map strategy class

    Returns
    -------
    new_node : Node
        Node from step_results if global min is found

    or

    None : if step_results is still global min, the step is taken again, or the zpf line ends
    """
    if step_results is None:
        return None

    axis_vars, axis_delta, axis_lims = axis_data["axis_vars"], axis_data["axis_delta"], axis_data["axis_lims"]
    global_check_interval = kwargs.get("global_check_interval", 1)
    pdens = kwargs.get("pdens", None)
    tol = kwargs.get("tol", 1e-4)
    system_info = kwargs.get("system_info", None)
    do_not_create_node = kwargs.get("do_not_create_node", False)    #For testing/debugging purposes

    new_point, orig_cs = step_results
    new_point_vars = {av: new_point.get_property(av) for av in axis_vars}
    if len(zpf_line.points) % global_check_interval == 0:
        global_test_point = zeq.find_global_min_point(new_point, system_info, pdens, tol)
        if global_test_point is not None:
            _log.info(f"Global min detected. {new_point.stable_phases} -> {global_test_point.stable_phases}")
            # By default, assumed the zpf failed. When we successfully find a new node, then we change this
            zpf_line.status = ZPFState.FAILED

            if do_not_create_node:
                new_node = None
            else:
                new_node = zeq.create_node_from_different_points(global_test_point, new_point.stable_composition_sets, axis_vars, zpf_line.points[-1])

            if new_node is not None:
                new_node_vars = {av: new_node.get_property(av) for av in axis_vars}
                # Check that new node satisfy axis limits and distance between nodes
                # If not, then the zpf line ends unexpectedly
                check_axis = _check_axis_values_within_limit(new_node_vars, axis_data)
                check_dist =_check_axis_values_by_distance(new_point_vars, new_node_vars, axis_data, **kwargs)
                # check_dist = True
                if check_axis and check_dist:
                    zpf_line.status = ZPFState.NEW_NODE_FOUND
                    _log.info(f"New node found successfully. {new_node.global_conditions}, {new_node.fixed_phases}, {new_node.free_phases}")
                    return new_node

            if not _take_smaller_step(zpf_line, axis_delta, **kwargs):
                _log.info("New node could not be found. Failing ZPF line")

def check_similar_phase_composition(zpf_line: ZPFLine, step_results: tuple[Point, list[CompositionSet]], axis_data: Mapping, **kwargs):
    """
    If two composition sets of the same phase are close in composition, or swapped sides since the previous point
    (the zpf line passed a critical point), then the zpf line ends, so that the two composition sets do not merge

    Past a critical point, the zpf line goes over points of the map again with the two composition sets exchanged, if
    both composition sets are free, or if the tie-lines are in the plane of the axes, where the map has the fixed
    composition set too. On other zpf lines, such as the zpf lines of an isopleth, the zpf line continues past the point
    where a fixed composition set passes a free composition set

    If the composition are the same, it can result in ill-defined matrices in the solver

    2 possible outcomes
        a) Composition sets are separate -> pass
        b) Composition sets are similar -> end zpf line with unexpected ending

    Parameters
    ----------
    zpf_line : ZPFLine
        ZPFLine that the point is stepping in
    step_results : [Point, [CompositionSet]]
        Results from zpf_equilibrium.update_equilibrium_with_new_conditions
    axis_data : dict
        Axis variable data from a map strategy class

    Returns
    -------
    None : this check does not attempt to make a new node
    However, the zpf line will end if this check fails
    """
    if step_results is None:
        return None

    new_point, orig_cs = step_results
    comp_sets = new_point.stable_composition_sets
    prev_comp_sets = zpf_line.points[-1].stable_composition_sets
    for i in range(len(comp_sets)):
        for j in range(i+1, len(comp_sets)):
            if comp_sets[i].phase_record.phase_name != comp_sets[j].phase_record.phase_name:
                continue
            diff = np.asarray(comp_sets[i].X) - np.asarray(comp_sets[j].X)
            same_comp = np.allclose(diff, 0, atol=10*COMP_DIFFERENCE_TOL)
            crossed = len(prev_comp_sets) == len(comp_sets) and np.dot(diff, np.asarray(prev_comp_sets[i].X) - np.asarray(prev_comp_sets[j].X)) < 0
            retraces = kwargs["tielines_in_plane"] or not (comp_sets[i].fixed or comp_sets[j].fixed)
            if (same_comp or crossed) and retraces:
                zpf_line.status = ZPFState.REACHED_LIMIT
                _log.info(f"Two composition sets have the same composition or passed a critical point. Ending ZPF line. {comp_sets[i]}, {comp_sets[j]}")
                return None
    return None

def check_degenerate_tieline(zpf_line: ZPFLine, step_results: tuple[Point, list[CompositionSet]], axis_data: Mapping, **kwargs):
    """
    Ends the zpf line if its tie-line has collapsed to zero width at a fixed composition
    (e.g. along a pure-element edge above the melting point)

    2 possible outcomes
        a) Distinct compositions, or composition still advancing -> pass
        b) Zero-width tie-line pinned in composition -> end zpf line gracefully
    """
    if step_results is None:
        return None

    new_point, orig_cs = step_results
    if _degenerate_zero_width_tieline(new_point.stable_composition_sets):
        # A real boundary crossing a congruent extremum keeps advancing in composition
        axis_vars = axis_data["axis_vars"]
        normalize_factor = kwargs.get("normalize_factor", {av: 1 for av in axis_vars})
        composition_axes = [av for av in axis_vars if isinstance(av, v.MoleFraction)]
        prev_point = zpf_line.points[-1]
        movement = [np.squeeze(np.abs(new_point.get_property(av) - prev_point.get_property(av)) / normalize_factor[av]) for av in composition_axes]
        step = zpf_line.current_delta / axis_data["axis_delta"][zpf_line.axis_var]
        pinned = len(movement) == 0 or np.amax(movement) < 0.25 * step
        if pinned:
            zpf_line.status = ZPFState.REACHED_LIMIT
            _log.info(f"All composition sets of {new_point.stable_phases} have the same composition (zero-width tie-line). Ending ZPF line.")
        else:
            _log.info(f"Zero-width tie-line at {new_point.stable_phases} but composition is still advancing (crossing a congruent extremum). Continuing ZPF line.")
    return None

def check_circular_loop(zpf_line: ZPFLine, step_results: tuple[Point, list[CompositionSet]], axis_data: Mapping, **kwargs):
    """
    If the composition of the new result loops back to beginning of ZPF line, then
    we are likely in a loop. One case where this may occur is in ternary systems
    with a two-phase equilibria between a high melting point phase and liquid

    This stops the zpf line if the distance from the step result to the first point
    is smaller than the distance to the previous point. The only times this should
    occur is if the zpf line rapidly switched directions or if it loops in on itself

    Distances are normalized by each axis step so that one axis does not dominate

    Parameters
    ----------
    zpf_line : ZPFLine
        ZPFLine that the point is stepping in
    step_results : [Point, [CompositionSet]]
        Results from zpf_equilibrium.update_equilibrium_with_new_conditions
    axis_data : dict
        Axis variable data from a map strategy class

    Returns
    -------
    None : this check does not attempt to make a new node
    However, the zpf line will end if this check fails
    """
    if len(zpf_line.points) < 2:
        return None

    axis_vars = axis_data["axis_vars"]
    normalize_factor = kwargs.get("normalize_factor", {av: 1 for av in axis_vars})
    x_curr = np.array([step_results[0].get_property(var) / normalize_factor[var] for var in axis_vars])
    x_first = np.array([zpf_line.points[0].get_property(var) / normalize_factor[var] for var in axis_vars])
    x_prev = np.array([zpf_line.points[-1].get_property(var) / normalize_factor[var] for var in axis_vars])
    vfirst = x_first - x_curr
    vprev = x_curr - x_prev
    dist_first = np.sqrt(np.sum(vfirst**2))
    dist_prev = np.sqrt(np.sum(vprev**2))
    # if distance to first point is smaller than to previous point, then stop zpf line
    if dist_first < dist_prev:
        _log.info(f"ZPF line looped back near its first point (normalized distance to first {dist_first:.3g} < distance to previous {dist_prev:.3g}). Ending ZPF line.")
        zpf_line.status = ZPFState.REACHED_LIMIT

    return None
