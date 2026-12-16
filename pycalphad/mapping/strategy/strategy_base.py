from typing import Union
import logging
import copy

import numpy as np

from pycalphad import Database, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.utils import instantiate_models, filter_phases, unpack_species, get_pure_elements, get_state_variables
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.condition_rows import equilibrium_problem


from pycalphad.property_framework.units import to_display_units

from pycalphad.mapping.primitives import ZPFLine, NodeQueue, Node, Point, ExitHint, Direction, ZPFState, _get_phase_specific_variable
from pycalphad.mapping.starting_points import point_from_equilibrium
import pycalphad.mapping.zpf_equilibrium as zeq
import pycalphad.mapping.zpf_checks as zchk
import pycalphad.mapping.utils as map_utils
from pycalphad.mapping.strategy.strategy_data import SinglePhaseData, StrategyData, PhaseRegionData

_log = logging.getLogger(__name__)

def _tieline_compositions(point: Point):
    """
    Phase compositions of the point, ordered by phase name
    """
    rows = sorted((cs.phase_record.phase_name, tuple(np.asarray(cs.X, dtype=float))) for cs in point.stable_composition_sets)
    return np.array([comps for _, comps in rows])

def _same_tieline(key, other_key, potential_tol: float = 0.75, composition_tol: float = 0.01):
    """
    Whether two tie-line keys of MapStrategy._tieline_key are one tie-line, with potential_tol in axis steps and composition_tol in mole fraction
    """
    phases, potentials, comps = key
    other_phases, other_potentials, other_comps = other_key
    if phases != other_phases or comps.shape != other_comps.shape:
        return False
    if len(potentials) > 0 and np.amax(np.abs(potentials - other_potentials)) >= potential_tol:
        return False
    return np.amax(np.abs(comps - other_comps)) < composition_tol

def _phase_wildcard(var: v.StateVariable, is_global: bool):
    """
    The variable for each phase (phase name '*') if it has no phase and does not apply to the global system, else the
    variable
    """
    if is_global or getattr(var, 'phase_name', '') is not None:
        return var
    var = copy.copy(var)
    var.phase_name = '*'
    return var

def _get_phase_local_property(point: Point, comp_set: CompositionSet, var: v.StateVariable):
    """
    Local property of the composition set of the point that has the phase of comp_set and the composition nearest to comp_set
    """
    phase_name = comp_set.phase_record.phase_name
    candidates = [cs for cs in point.stable_composition_sets if cs.phase_record.phase_name == phase_name]
    closest = min(candidates, key=lambda cs: np.amax(np.abs(np.asarray(cs.X) - np.asarray(comp_set.X))))
    return point.get_local_property(closest, var)

class MapStrategy:
    """
    Base strategy class for phase diagram construction.

    Derived Classes
    ---------------
    - SteppingStrategy: For single-axis diagrams.
    - TielineStrategy: For phase diagrams with tie-lines in the plane of the axis variables
      (binary phase diagrams and ternary isothermal sections).
    - IsoplethStrategy: For isopleths (tested only for 1 composition, 1 potential axis so far).

    Constants
    ---------
    DELTA_SCALE : float
        Factor to scale down step size if a single step iteration was unsuccessful (default: 0.5).
    MIN_DELTA_RATIO : float
        Minimum step size (as ratio of default) before stopping ZPF line iteration (default: 0.1).
    GLOBAL_CHECK_INTERVAL : int
        Number of iterations before global minimum check. Proceed with caution for any interval >1 (default: 1).
    GLOBAL_MIN_PDENS : int
        Sampling density for global minimum check (default: the sampling density of the starting grid of an equilibrium calculation).
    GLOBAL_MIN_TOL : float
        Minimum driving force for a composition set to pass the global minimum check (default: 1e-4).
    """

    def __init__(self, dbf: Database, components: list[str], phases: list[str], conditions: dict[v.StateVariable, Union[float, tuple[float]]], **kwargs):
        if isinstance(dbf, str):
            dbf = Database(dbf)
        self.dbf = dbf

        # Don't add vacancies to components in case user needs to restrict non-stoichiometric phases
        self.components = sorted(v.unpack_components(components, self.dbf))
        self.elements = get_pure_elements(self.dbf, self.components)
        self.phases = filter_phases(self.dbf, unpack_species(self.dbf, self.components), phases)
        self.conditions = copy.deepcopy(conditions)

        self.axis_vars = [key for key, val in self.conditions.items() if len(np.atleast_1d(val)) > 1]
        self.axis_delta = {var: self.conditions[var][-1] for var in self.axis_vars}

        self.models = kwargs.get('models') or instantiate_models(self.dbf, self.components, self.phases)

        state_vars = get_state_variables(self.models, self.conditions)
        self.num_potential_condition = len([av for av in self.axis_vars if av in state_vars])
        self.num_fixed_potentials = len([key for key in self.conditions if isinstance(key, (v.IndependentPotential, v.ChemicalPotential)) and key not in self.axis_vars])
        self.phase_records = kwargs.get('phase_record_factory') or PhaseRecordFactory(self.dbf, self.components, state_vars, self.models)

        fixed_conditions = {key: value for key, value in self.conditions.items() if key not in self.axis_vars}
        fixed_rows = equilibrium_problem(fixed_conditions, self.phase_records)
        self.axis_lims = {var: self._axis_limits(var, fixed_rows) for var in self.axis_vars}
        self.num_components = len(self.phase_records.nonvacant_elements) - len(fixed_rows.absent_element_indices)
        # Prescribed fractions take the tie-lines out of the plane of the axes
        self.fixed_fractions = fixed_rows.condition_names[:len(fixed_rows.fraction_rhs)]

        # In case we need to call pycalphad functions outside this class
        self.system_info = {
            "dbf": self.dbf,
            "comps": self.components,
            "phases": self.phases,
            "models": self.models,
            "phase_records": self.phase_records,
            "problem": fixed_rows,
        }

        self.zpf_lines: list[ZPFLine] = []
        self.node_queue = NodeQueue()

        # Set when do_map finishes, reset when starting points are added
        self._mapping_complete = False

        self._current_node = None
        self._exits = []
        self._exit_dirs = []
        self._exit_index = 0

        # Some default constants
        self.DELTA_SCALE = kwargs.get("DELTA_SCALE", 0.5)
        self.MIN_DELTA_RATIO = kwargs.get("MIN_DELTA_RATIO", 0.1)
        self.GLOBAL_CHECK_INTERVAL = kwargs.get("GLOBAL_CHECK_INTERVAL", 1)
        self.GLOBAL_MIN_PDENS = kwargs.get("GLOBAL_MIN_PDENS", None)
        self.GLOBAL_MIN_TOL = kwargs.get("GLOBAL_MIN_TOL", 1e-4)

    def _constant_kwargs(self):
        """
        Creates list of global constants to pass to zpf checks
        """
        const_kwargs = {
            "DELTA_SCALE": self.DELTA_SCALE,
            "MIN_DELTA_RATIO": self.MIN_DELTA_RATIO,
            "GLOBAL_CHECK_INTERVAL": self.GLOBAL_CHECK_INTERVAL,
            "GLOBAL_MIN_PDENS": self.GLOBAL_MIN_PDENS,
            "GLOBAL_MIN_TOL": self.GLOBAL_MIN_TOL,
            }
        return const_kwargs

    def _ensure_mapped(self):
        """
        Runs do_map before data retrieval if mapping has not finished
        """
        if not self._mapping_complete:
            self.do_map()

    def get_all_phases(self):
        """
        Goes through ZPF lines to get all unique phases. For miscibility gaps, phases will have #n added to it

        In some cases, there might be no ZPF lines (e.g. ternaries with all line compounds), in which case, we return an empty set.
        There should always be nodes in the node_queue since it includes starting points (even if they're not nodes in the mapping sense)
        """
        self._ensure_mapped()
        if len(self.zpf_lines) > 0:
            zpf_phases = set.union(*[set(zpf_line.stable_phases_with_multiplicity) for zpf_line in self.zpf_lines])
        else:
            zpf_phases = set()
        if len(self.node_queue.nodes) > 0:
            node_phases = set.union(*[set(node.stable_phases_with_multiplicity) for node in self.node_queue.nodes])
        else:
            node_phases = set()

        return list(set.union(zpf_phases, node_phases))

    def normalize_factor(self, av):
        """
        Since potential and composition variables are on different scales, we normalize by the delta value
        """
        return self.axis_delta[av]

    def _axis_limits(self, var, fixed_rows):
        """
        The limits of an axis variable: those of the conditions, within the values of a bulk fraction that the other
        conditions and the limits of the other fraction axes allow (EquilibriumProblem.attainable_range). A map thus
        calculates no equilibrium where no composition of the elements meets the conditions.
        """
        lower, upper = self.conditions[var][0], self.conditions[var][1]
        if not self._is_bulk_fraction(var):
            return lower, upper
        bounds = []
        for other in self.axis_vars:
            if other != var and self._is_bulk_fraction(other):
                numerator, denominator = other.coefficients(self.phase_records)
                smallest, largest = sorted(self.conditions[other][:2])
                bounds += [(numerator - smallest * denominator, 0.0), (largest * denominator - numerator, 0.0)]
        smallest, largest = fixed_rows.attainable_range(*var.coefficients(self.phase_records), bounds)
        return max(lower, smallest), min(upper, largest)

    def _is_bulk_fraction(self, var):
        return isinstance(var, v.MolesRatio) and var.phase_name is None and \
            var.coefficients(self.phase_records)[1] is not None

    def _components_without_condition(self):
        """
        Components without a condition on their bulk fraction or their chemical potential
        """
        listed = {str(key.species) for key in self.conditions
                  if isinstance(key, (v.MoleFraction, v.MassFraction, v.ChemicalPotential))
                  and getattr(key, 'phase_name', None) is None}
        return [c for c in self.components if str(c) not in {'VA'} | listed]

    def _other_avs(self, av):
        """
        Returns the axis variables other than av. A step along av frees these axis variables.
        """
        return [other for other in self.axis_vars if other != av]

    def add_nodes_from_conditions(self, conditions: dict[v.StateVariable, float], direction: Direction = None, force_add: bool = True):
        """
        Computes equilibrium and creates a point from input conditions

        If a direction is supplied, then we can just add the new point with the direction
        If not, then we add two points, for each direction

        Since this is a starting point, we set the ExitHint to POINT_IS_EXIT since we assume the starting point is not a true node

        Also by default, we force add the node to skip checking if the node is already in the node queue
        """
        point = point_from_equilibrium(self.dbf, self.components, self.phases, conditions, models=self.models, phase_record_factory=self.phase_records)
        if point is None:
            _log.info('Point could not be found from %s', conditions)
            return False
        return self._add_starting_point(point, direction, force_add)

    def _add_starting_point(self, point: Point, direction: Direction = None, force_add: bool = True):
        """
        Adds point as a starting node (see add_nodes_from_conditions)
        """
        _log.info('Adding point %s, %s, %s', point.fixed_phases, point.free_phases, point.global_conditions)
        exit_hint, direction, err_reason = self._validate_custom_starting_point(point, direction)
        if err_reason is not None:
            _log.info('Point could not be added at %s. %s', point.global_conditions, err_reason)
            return False

        if exit_hint == ExitHint.NORMAL:
            self.node_queue.add_node(self._create_node_from_point(point, None, None, None, exit_hint), force_add)
        else:
            if direction is None:
                _log.info('No direction is given, adding point from %s with both directions', point.global_conditions)
                self.node_queue.add_node(self._create_node_from_point(point, None, None, Direction.POSITIVE, ExitHint.POINT_IS_EXIT), force_add)
                self.node_queue.add_node(self._create_node_from_point(point, None, None, Direction.NEGATIVE, ExitHint.POINT_IS_EXIT), force_add)
            else:
                self.node_queue.add_node(self._create_node_from_point(point, None, None, direction, ExitHint.POINT_IS_EXIT), force_add)
        self._mapping_complete = False
        return True

    def _validate_custom_starting_point(self, point: Point, direction: Direction):
        """
        For some strategy, we may need to modify the exit hint or direction based off the point conditions
        """
        return ExitHint.POINT_IS_EXIT, direction, None

    def _create_node_from_point(self, point: Point, parent: Point, start_ax: v.StateVariable, start_dir: Direction, exit_hint: ExitHint = ExitHint.NORMAL):
        """
        Given a point and a parent, create a node with a starting axis/direction

        Note: parent can be None, which allows for distinguishing if a node came from a starting point or from mapping
        """
        new_node = Node(point.global_conditions, point.chemical_potentials, point.fixed_composition_sets, point.free_composition_sets, parent)
        new_node.axis_var = start_ax
        new_node.axis_direction = start_dir
        new_node.exit_hint = exit_hint
        return new_node

    def generate_automatic_starting_points(self):
        """
        Automatically finds starting points based off input conditions
        Map strategies should be able to still run even without automatic starting
        point finding as long as there is another method to add starting points (which could
        be add_nodes_from_conditions)
        """
        pass

    def iterate(self):
        """
        Hierarchy of mapping iterations
            1. Node queue
                If not empty, then create exits from next node
            2. Node exits
                If exits remain, then create new zpf line from next exit
            3. ZPF line
                If not finished, continue ZPF line
        """
        if len(self.zpf_lines) > 0 and self.zpf_lines[-1].status == ZPFState.NOT_FINISHED:
            self._continue_zpf_line()
        elif len(self._exits) > self._exit_index:
            _log.info("No zpf line or last zpf line has finished. Attempting to start zpf line from next exit")
            # This will start a new zpf line that is not finished
            self._start_zpf_line()
            self._exit_index += 1
        elif self.node_queue.size() > 0:
            _log.info("No more exits from current node. Attempting to get next node")
            # This will reset the _exits list and _exitIndex to 0
            self._find_node_exits()
        else:
            # Mapping is finished once the last zpf line is finished,
            # the last node has no more exits and the node queue has no more nodes
            _log.info("No more nodes in queue. Ending mapping.")
            return True
        return False

    def do_map(self, max_iter: int = -1):
        """
        Wrapper over iterate to run until finished
        """
        # If no there are nodes to start the mapping from, then run
        # generate_automatic_starting points to get a set of starting points
        # (the methods to find the starting points are strategy specific)
        # If the user adds a node manually (which may be done through
        # add_nodes_from_conditions or add_starting_points_from_step (binary,
        # ternary or isopleth specific)), then we use those as the starting
        # points instead
        # And if we already have zpf lines, then assume we do not need to
        # generate starting points (this assumes that the user has ran
        # do_map once and intends to add a starting point to run do_map again)
        if len(self.node_queue.nodes) == 0 and len(self.zpf_lines) == 0:
            self.generate_automatic_starting_points()
        finished = False
        n = 0
        while (not finished) and (max_iter == -1 or n < max_iter):
            finished = self.iterate()
            n += 1
        self._mapping_complete = finished

    def _continue_zpf_line(self):
        """
        1. Take step along current axis and direction
        2. Check if the new point generated from step can be added to the zpf line
              _attempt_to_add_point will account for invalid points and detecting new nodes, and swaps the axis
              variable where needed (_test_swap_axis, _swap_axis_by_tangent)
        """
        # Take step
        step_results = self._step_zpf_line(self.zpf_lines[-1])

        # Check new point and try to add it to zpf line
        self._attempt_to_add_point(self.zpf_lines[-1], step_results)

    def _test_swap_axis(self, zpf_line: ZPFLine):
        """
        If there is only one axis variable, then we don't need to test for swapping the axis

        For more than 2 axis, we do a comparison of how much each axis variable changed in the last two steps,
        then change to step in the axis variable that changed the most
        """
        if len(self.axis_vars) == 1:
            return
        else:
            if len(zpf_line.points) > 1:
                # Get change in axis variable for both variables
                curr_point = zpf_line.points[-1]
                prev_point = zpf_line.points[-2]
                dv = [(curr_point.get_property(av) - prev_point.get_property(av))/self.normalize_factor(av) for av in self.axis_vars]

                # We want to step in the axis variable that changes the most (that way the change in the other variable will be minimal)
                # We also can get the direction from the change in variable
                index = np.argmax(np.abs(dv))
                direction = Direction.POSITIVE if dv[index] > 0 else Direction.NEGATIVE
                if zpf_line.axis_var != self.axis_vars[index]:
                    _log.info('Swapping axis to %s. ZPF vector %s %s', self.axis_vars[index], dv, self.axis_vars)

                    # Since we check the change in axis variable at the current delta, we'll retain the same delta
                    # when switching axis variable (same delta as a ratio of the initial delta)
                    delta_scale = zpf_line.current_delta / self.axis_delta[zpf_line.axis_var]
                    zpf_line.axis_var = self.axis_vars[index]
                    zpf_line.axis_direction = direction
                    zpf_line.current_delta = self.axis_delta[zpf_line.axis_var] * delta_scale

    def _swap_axis_by_tangent(self, zpf_line: ZPFLine):
        """
        After a step that found no equilibrium, step in the other axis variable if it changes more than the current one
        along the line at its last point. Near a turning point of the current axis variable, for example at the lowest
        temperature of a two-phase region, the tangent of the line shows this before the change between its last points
        (_test_swap_axis) does.
        """
        if len(self.axis_vars) != 2:
            return
        other = next(av for av in self.axis_vars if av != zpf_line.axis_var)
        slope = zeq.compute_derivative(zpf_line.points[-1], other, zpf_line.axis_var) * \
            self.normalize_factor(zpf_line.axis_var) / self.normalize_factor(other)
        if abs(slope) > 1:
            _log.info('Swapping axis to %s at the tangent %s of the line', other, slope)
            delta_scale = zpf_line.current_delta / self.axis_delta[zpf_line.axis_var]
            zpf_line.axis_direction = zpf_line.axis_direction if slope > 0 else \
                Direction(-zpf_line.axis_direction.value)
            zpf_line.axis_var = other
            zpf_line.current_delta = self.axis_delta[other] * delta_scale

    def _step_conditions(self, point: Point, axis_var: v.StateVariable, axis_delta: float, axis_lims: tuple[float], direction: Direction):
        """
        Creates a copy of condition and steps in proposed direction

        A step that would cross a limit of the axis (map_utils.step_limits) goes to that limit
        """
        new_conds = copy.deepcopy(point.global_conditions)
        lower, upper = map_utils.step_limits(axis_var, axis_lims)
        new_conds[axis_var] = np.clip(new_conds[axis_var] + axis_delta*direction.value, lower, upper)
        hit_axis_limit = not lower < new_conds[axis_var] < upper
        return new_conds, hit_axis_limit

    def _take_step(self, point: Point, axis_var: v.StateVariable, axis_delta: float, axis_lims: tuple[float], direction: Direction):
        """
        Adjust conditions and compute equilibrium, this will return a new point (or None if equilibrium fails)

        A step to an axis limit is the last step of its zpf line (zpf_checks.check_axis_values), so a point at the axis limit has no next step.
        """
        new_conds, hit_axis_limit = self._step_conditions(point, axis_var, axis_delta, axis_lims, direction)
        if hit_axis_limit and new_conds[axis_var] == point.global_conditions[axis_var]:
            return None
        _log.info('Stepping point %s, %s, %s along %s, %s', point.fixed_phases, point.free_phases, point.global_conditions, axis_var, axis_delta*direction.value)
        return zeq.update_equilibrium_with_new_conditions(point, new_conds, self._other_avs(axis_var), self.system_info["problem"])

    def _step_zpf_line(self, zpf_line: ZPFLine):
        """
        This is the same as _take_step except we use the conditions from the current zpf line
        """
        return self._take_step(zpf_line.points[-1], zpf_line.axis_var, zpf_line.current_delta, self.axis_lims[zpf_line.axis_var], zpf_line.axis_direction)

    def _attempt_to_add_point(self, zpf_line: ZPFLine, step_results: tuple[Point, list[CompositionSet]]):
        """
        Go through list of check functions to see if the new point can be added
        Rules
         1. All check functions will take in the current zpf line and a tuple(new_point, [orig_cs])
         2. If the check function returns True, it means the check has passed and we move onto the next check
         3. If the check function returns False, we stop checking and end this function
               a. Fails because equilibrium did not converge or invalid condition -> adjust axis delta and try again
               b. Fails because we found a node -> backtrack zpf line to remove offending points and add node parent to zpf line
         4. If all check functions pass, then we add the point

        Not a fan of how this is implemented, but I want the API for each check function to be the same, with extra args having default values if not supplied
        """
        check_functions = [
            zchk.check_valid_point,
            zchk.check_on_the_line,
            zchk.check_change_in_phases,
            zchk.check_global_min,
            zchk.check_axis_values,
            zchk.check_similar_phase_composition,
            zchk.check_degenerate_tieline,
            zchk.check_circular_loop,
            ]
        axis_data = {
            "axis_vars": self.axis_vars,
            "axis_delta": self.axis_delta,
            "axis_lims": self.axis_lims
        }
        extra_args = {
            "delta_scale": self.DELTA_SCALE,
            "min_delta_ratio": self.MIN_DELTA_RATIO,
            "global_check_interval": self.GLOBAL_CHECK_INTERVAL,
            "normalize_factor": {av: self.normalize_factor(av) for av in self.axis_vars},
            "system_info": self.system_info,
            "tielines_in_plane": len(self.fixed_fractions) == 0,
            "pdens": self.GLOBAL_MIN_PDENS,
            "tol": self.GLOBAL_MIN_TOL
        }
        for check in check_functions:
            new_node = check(zpf_line, step_results, axis_data, **extra_args)

            # If we found a new node, then process it and end zpf line
            if zpf_line.status == ZPFState.NEW_NODE_FOUND:
                self._process_new_node(zpf_line, new_node)
                return
            # If equilibrium failed, then reset zpf line so it can step from previous point
            elif zpf_line.status == ZPFState.ATTEMPT_NEW_STEP:
                zpf_line.status = ZPFState.NOT_FINISHED
                if step_results is None:
                    self._swap_axis_by_tangent(zpf_line)
                return
            # If anything occurs that interrupts zpf line, break out of the loop
            # Whether we add or don't add point will be decided later
            elif zpf_line.status != ZPFState.NOT_FINISHED:
                _log.info('ZPF line %s, %s ended with %s', zpf_line.fixed_phases, zpf_line.free_phases, zpf_line.status)
                break

        # If the zpf line reached a limit, for example an axis limit or a similar phase composition, the point can still
        # be added. If the zpf line ended because its region ended, no equilibrium of the region exists at the step, and
        # step_results is None.
        valid_statuses = [ZPFState.NOT_FINISHED, ZPFState.REACHED_LIMIT]
        if zpf_line.status in valid_statuses and step_results is not None:
            new_point, _ = step_results
            zpf_line.append(new_point)

            # If we successfully added a new point, attempt to increase the axis delta if is smaller than the default
            if zpf_line.current_delta < self.axis_delta[zpf_line.axis_var]:
                zpf_line.current_delta = np.amin([self.axis_delta[zpf_line.axis_var], zpf_line.current_delta / self.DELTA_SCALE])
            if zpf_line.status == ZPFState.NOT_FINISHED:
                self._test_swap_axis(zpf_line)

    def _process_new_node(self, zpf_line: ZPFLine, new_node: Node):
        """
        If another phase is stable at the new node, the step went past an earlier node, so the zpf line steps again with a smaller step

        Otherwise, back tracks zpf line until the angle between the last edge on the zpf line and the edge connect to the node is greater than 90 (dot product > 0)

        TODO: while this should allow for performing global min check every couple iterations, this is very iffy. It's fine for now since the global check interval defaults to 1
        """
        if zeq.find_global_min_point(new_node, self.system_info, self.GLOBAL_MIN_PDENS, self.GLOBAL_MIN_TOL) is not None:
            _log.info('Node %s, %s is metastable. Stepping again with a smaller step.', new_node.stable_phases, new_node.global_conditions)
            zpf_line.current_delta *= self.DELTA_SCALE
            if zpf_line.current_delta / self.axis_delta[zpf_line.axis_var] < self.MIN_DELTA_RATIO:
                zpf_line.status = ZPFState.FAILED
            else:
                zpf_line.status = ZPFState.NOT_FINISHED
            return

        _log.info("Back tracking zpf line to add node")
        node_pos = np.array([new_node.get_property(av) for av in self.axis_vars])
        orig_len = len(zpf_line.points)
        for i in range(len(zpf_line.points)-1, 0, -1):
            p1 = zpf_line.points[i]
            p2 = zpf_line.points[i-1]
            p1_pos = np.array([p1.get_property(av) for av in self.axis_vars])
            p2_pos = np.array([p2.get_property(av) for av in self.axis_vars])
            v21 = p1_pos - p2_pos
            vnode1 = node_pos - p1_pos
            _log.info('Backtrack: %s, %s, %s, %s, %s', i, p1_pos, p2_pos, node_pos, np.dot(v21, vnode1))
            if np.dot(v21, vnode1) < 0:
                del zpf_line.points[i]
            else:
                break

        final_len = len(zpf_line.points)
        _log.info('Removed zpf points from %s to %s', orig_len, final_len)

        zpf_line.append(new_node.parent)

        # Set axis variable and direction from the previous zpf line
        # So we know where the node came from (this can give some hints for exit finding)
        new_node.axis_var = zpf_line.axis_var
        new_node.axis_direction = zpf_line.axis_direction

        # Add to node queue
        # For stepping, we will check whether the node parent is also the same before adding
        #    This is for cases where stepping in compostion along a binary, then the two ends of
        #    a two phase region will be the same node. In this case, we check that the parent
        #    is also the same and that it came from the same direction (this second part is for
        #    an edge case a starting point is in a thin two-phase region and a step in both directions
        #    will lead to a node)
        # in a binary, then the nodes won't be unique
        if len(self.axis_vars) == 1:
            if not self.node_queue.add_node(new_node, check_parent=True):
                _log.info('Node %s, %s has already been added', new_node.fixed_phases, new_node.free_phases)
        else:
            if not self.node_queue.add_node(new_node):
                _log.info('Node %s, %s has already been added', new_node.fixed_phases, new_node.free_phases)

    def _start_zpf_line(self):
        """
        1. Gets current exit from the node
        2. Find start direction
        3. Create new zpf line with exit and direction information
        """
        # Find start direction from current exit
        direction_data = self._determine_start_direction(self._current_node, self._exits[self._exit_index], self._exit_dirs[self._exit_index])

        # If no direction can be found, then move to the next exit
        if direction_data is None:
            return

        # Create node from exit and start direction
        exit_point, start_ax, start_dir, start_delta = direction_data

        # Initialize zpf line
        self.zpf_lines.append(ZPFLine(exit_point.fixed_phases, exit_point.free_phases))
        self.zpf_lines[-1].points.append(exit_point)
        self.zpf_lines[-1].axis_var = start_ax
        self.zpf_lines[-1].axis_direction = start_dir
        self.zpf_lines[-1].current_delta = start_delta

        _log.info('Starting zpf line with %s, %s, %s and %s, %s', self.zpf_lines[-1].points[-1].global_conditions, self.zpf_lines[-1].points[-1].fixed_phases, self.zpf_lines[-1].points[-1].free_phases, self.zpf_lines[-1].axis_var, self.zpf_lines[-1].current_delta*self.zpf_lines[-1].axis_direction.value)
        _log.info('ZPF starting from node %s, %s, %s', self._current_node.fixed_phases, self._current_node.free_phases, self._current_node.global_conditions)

    def _determine_start_direction(self, node: Node, exit_point: Point, proposed_direction: Direction = None):
        """
        From an exit point, this will return an axis variable, direction and delta
        that is suggested to give a good starting direction to a ZPF line

        If proposed_direction is None, this will test both positive and negative,
        otherwise, it will only test the proposed direction
        """
        raise NotImplementedError()

    def _find_node_exits(self):
        """
        1. Get next node in queue
        2. Find exits from node (implemented for each strategy)
        """
        # Get new node from node queue
        self._current_node = self.node_queue.get_next_node()
        _log.info('Finding exits from node %s, %s, %s', self._current_node.fixed_phases, self._current_node.free_phases, self._current_node.global_conditions)

        # Find all exits from node
        self._exits, self._exit_dirs = self._find_exits_from_node(self._current_node)
        _log.info('Found exits %s', [(ex.fixed_phases, ex.free_phases, ex_dir) for ex, ex_dir in zip(self._exits, self._exit_dirs)])
        self._exit_index = 0

    def _find_exits_from_node(self, node: Node):
        """
        Default exit function which uses the node as an exit if the ExitHint says so

        Derived classes will check if the return of this is empty arrays and if they are, then they"ll fill them up their own way
        """
        exits = []
        exit_dirs = []
        if node.exit_hint == ExitHint.POINT_IS_EXIT:
            _log.info('Using node %s, %s, %s as the exit point with directions %s', node.fixed_phases, node.free_phases, node.global_conditions, node.axis_direction)
            if node.axis_direction is None:
                exits.append(node)
                exit_dirs.append(None)
            else:
                exits.append(node)
                exit_dirs.append(node.axis_direction)
        return exits, exit_dirs

    def _test_direction(self, point: Point, axis_var: v.StateVariable, direction: Direction):
        """
        Given an axis variable and direction, test that we can step from the point
            If stepping doesn"t work, we continue to reduce the step size until it can (or until the step size is too small)

        We check whether stepping is possible by checking if equilibrium converged, if it"s still global min and if the number of phases stayed the same
            We"ll skip the other two checks (axis lims/distance and similar compositions) since technically, these are valid points that can be added

        Returns the step size if stepping works, otherwise None
        """
        # Set the starting delta to be the minimum (delta * min_delta_ratio). Then if direction is
        # successful, we can scale the delta after successful zpf line iterations
        curr_delta = self.axis_delta[axis_var] * self.MIN_DELTA_RATIO
        new_conds, hit_axis_limit = self._step_conditions(point, axis_var, curr_delta, self.axis_lims[axis_var], direction)
        if not hit_axis_limit:
            step_results = zeq.update_equilibrium_with_new_conditions(point, new_conds, self._other_avs(axis_var), self.system_info["problem"])

            extra_args = {
                "system_info": self.system_info,
                "pdens": self.GLOBAL_MIN_PDENS,
                "tol": self.GLOBAL_MIN_TOL,
            }

            check_functions = [
                zchk.simple_check_valid_point,
                zchk.simple_check_change_in_phases,
                zchk.simple_check_global_min,
            ]
            valid_point = True
            for checks in check_functions:
                if not checks(step_results, **extra_args):
                    valid_point = False
                    break

            if valid_point:
                return curr_delta

        # If stepping failed, then returned None
        _log.info('Stepping point %s, %s, %s, %s failed with step size %s.', point.fixed_phases, point.free_phases, point.global_conditions, direction, curr_delta)
        return None

    def _tieline_key(self, point: Point):
        """
        Stable phases, potential-axis coordinates (in axis steps) and phase compositions of the tie-line through point
        """
        potential_axes = [av for av in self.axis_vars if map_utils.is_state_variable(av)]
        potentials = np.array([np.squeeze(point.get_property(av)) / self.normalize_factor(av) for av in potential_axes], dtype=float)
        return sorted(point.stable_phases), potentials, _tieline_compositions(point)

    def _exit_already_mapped(self, exit_point: Point, axis_var: v.StateVariable, direction: Direction, distance_tol: float = 0.25):
        """
        Returns True if a zpf line through the same tie-line as exit_point already continues more than distance_tol (in axis steps) past exit_point in direction
        """
        exit_key = self._tieline_key(exit_point)
        free_cs = exit_point.free_composition_sets[0]
        norm = self.normalize_factor(axis_var)
        exit_pos = exit_point.get_local_property(free_cs, axis_var) / norm
        for zpf_line in self.zpf_lines:
            if sorted(zpf_line.stable_phases) != exit_key[0]:
                continue
            points = zpf_line.points
            # Distance past exit_point (in axis steps) of the free phase, since global composition depends on which phase is fixed
            distances = None
            for i, line_point in enumerate(points):
                if not _same_tieline(exit_key, self._tieline_key(line_point)):
                    continue
                if distances is None:
                    distances = [(_get_phase_local_property(p, free_cs, axis_var) / norm - exit_pos) * direction.value for p in points]
                for step in [-1, 1]:
                    j = i
                    while distances[j] <= distance_tol:
                        if not 0 <= j + step < len(points) or distances[j + step] < distances[j]:
                            break
                        j += step
                    if distances[j] > distance_tol:
                        _log.info('Point %s, %s is already mapped by zpf line %s along %s, %s. Skipping.', exit_point.stable_phases, exit_point.global_conditions, zpf_line.stable_phases, axis_var, direction)
                        return True
        return False

    def get_invariant_data(self, x: v.StateVariable, y: v.StateVariable, global_x: bool = False, global_y: bool = False) -> list[PhaseRegionData]:
        """
        Create a dictionary of data for invariant plotting.

        Parameters
        ----------
        x : v.StateVariable
            The state variable to be used for the x-axis.
        y : v.StateVariable
            The state variable to be used for the y-axis.
        global_x : bool
            Whether variable x applies to the global system
        global_y : bool
            Whether variable y applies to the global system

        Returns
        -------
        list of PhaseRegionData, which stores of list of SinglePhaseData with
        x, y coordinates for each phase in the invariant reaction
        """
        self._ensure_mapped()
        x, y = _phase_wildcard(x, global_x), _phase_wildcard(y, global_y)

        invariant_data = []
        for node in self.node_queue.nodes:
            # An invariant node has one more composition set than the zpf lines that meet at the node
            if len(node.stable_composition_sets) == len(self.axis_vars) + 1:
                node_phases = node.stable_phases_with_multiplicity
                data = []
                for p in node_phases:
                    x_var = _get_phase_specific_variable(p, x)
                    y_var = _get_phase_specific_variable(p, y)
                    x_data = to_display_units(node.get_property(x_var), node.stable_composition_sets, x_var)
                    y_data = to_display_units(node.get_property(y_var), node.stable_composition_sets, y_var)
                    data.append(SinglePhaseData(p, x_data, y_data))
                invariant_data.append(StrategyData(data))

        return invariant_data

    def get_tieline_data(self, x: v.StateVariable, y: v.StateVariable, global_x: bool = False, global_y: bool = False) -> list[PhaseRegionData]:
        """
        Create a dictionary of data for plotting ZPF lines.

        Parameters
        ----------
        x : v.StateVariable
            The state variable to be used for the x-axis.
        y : v.StateVariable
            The state variable to be used for the y-axis.
        global_x : bool
            Whether variable x applies to the global system
        global_y : bool
            Whether variable y applies to the global system

        Returns
        -------
        list of PhaseRegionData, which stores of list of SinglePhaseData with
        x, y coordinates of the phase boundary for each phase
        """
        self._ensure_mapped()
        x, y = _phase_wildcard(x, global_x), _phase_wildcard(y, global_y)

        zpf_data = []
        for zpf_line in self.zpf_lines:
            phases = zpf_line.stable_phases_with_multiplicity
            data = []
            for p in phases:
                x_data = zpf_line.get_var_list(_get_phase_specific_variable(p, x))
                y_data = zpf_line.get_var_list(_get_phase_specific_variable(p, y))
                data.append(SinglePhaseData(p, x_data, y_data))
            zpf_data.append(StrategyData(data))

        return zpf_data
