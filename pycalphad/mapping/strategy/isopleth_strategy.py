from typing import Union
import logging
import itertools
import copy

import numpy as np

from pycalphad import Database, variables as v
from pycalphad.core.composition_set import CompositionSet

from pycalphad.mapping.primitives import ZPFLine, Node, Point, ExitHint, Direction, MIN_COMPOSITION
from pycalphad.property_framework.units import to_display_units
import pycalphad.mapping.zpf_equilibrium as zeq
import pycalphad.mapping.utils as map_utils
from pycalphad.mapping.strategy.strategy_base import MapStrategy
from pycalphad.mapping.strategy.step_strategy import StepStrategy
from pycalphad.mapping.strategy.strategy_data import SinglePhaseData, StrategyData, PhaseRegionData

_log = logging.getLogger(__name__)

def _point_slope(point: Point, axis_vars: list[v.StateVariable], norm: dict[v.StateVariable, float]):
    """
    For a point with a fixed phase, get the slope d av_1 / d av_2 to determine the best axis to step along

    Unlike the binary strategy, we know what composition set to fixed since it's defined from the exit
    """
    _log.info('Testing point derivative %s, %s, %s', point.fixed_phases, point.free_phases, point.global_conditions)

    axis_vars = map_utils._sort_axis_by_state_vars(axis_vars)

    av_options = [[axis_vars[0], axis_vars[1]], [axis_vars[1], axis_vars[0]]]
    options_tests = []
    for av_list in av_options:
        der = abs(zeq.compute_derivative(point, av_list[0], av_list[1]))
        der *= norm[av_list[1]] / norm[av_list[0]]
        options_tests.append((der, av_list[0]))

    best_index = -1
    best_der = np.inf
    for i in range(len(options_tests)):
        _log.info('Option: Axis var %s, derivative %s', options_tests[i][1], options_tests[i][0])
        if options_tests[i][0] > 1:
            if options_tests[i][0] < best_der:
                best_index = i
                best_der = options_tests[i][0]

    # Only return axis variable to step against
    if best_index == -1:
        return options_tests[0][1]
    else:
        return options_tests[best_index][1]

def _composition_sets_with_phase_fractions(composition_sets: list[CompositionSet], phase_fractions: list[float]) -> list[CompositionSet]:
    """
    Copy composition sets with updated phase fractions for display-unit conversions.
    """
    new_composition_sets = []
    for comp_set, phase_fraction in zip(composition_sets, phase_fractions):
        new_comp_set = copy.deepcopy(comp_set)
        num_statevars = new_comp_set.phase_record.num_statevars
        new_comp_set.update(new_comp_set.dof[num_statevars:], phase_fraction, new_comp_set.dof[:num_statevars])
        new_composition_sets.append(new_comp_set)
    return new_composition_sets

class IsoplethStrategy(MapStrategy):
    def generate_automatic_starting_points(self):
        """
        Searches axis limits to find starting points

        Here, we do a step mapping along the axis bounds and grab all the nodes
        The nodes of a step map is distinguished from starting points in that they have a parent
        """
        # Iterate through axis variables, and set conditions to fix axis variable at min or max
        for av in self.axis_vars:
            for av_val in self.axis_lims[av]:
                conds = copy.deepcopy(self.conditions)
                conds[av] = av_val

                # Adjust composition conditions to be slightly above 0 or below 1 for numerical stability
                if isinstance(av, v.X):
                    if conds[av] == 0:
                        conds[av] = MIN_COMPOSITION
                    elif conds[av] == 1:
                        conds[av] = 1 - MIN_COMPOSITION

                # Step map
                map_kwargs = self._constant_kwargs()
                step = StepStrategy(self.dbf, self.components, self.phases, conds, models=self.models, phase_record_factory=self.phase_records, **map_kwargs)
                step.do_map()
                self.add_starting_points_from_step(step)

    def add_starting_points_from_step(self, step: StepStrategy):
        # Get all nodes that have a parent. We set axis variable to None so that the node will find a good starting direction
        # NOTE: if a stepping has a lot of failed equilibrium calculations, it's possible that the all nodes are generated
        #      as starting points (which has no parents), so no starting points for isopleth mapping would be added
        self._mapping_complete = False
        for node in step.node_queue.nodes:
            if node.parent is not None:
                # Add node with both positive and negative step direction
                _log.info('Adding node %s, %s, %s', node.fixed_phases, node.free_phases, node.global_conditions)
                node.axis_var = None
                node.axis_direction = Direction.POSITIVE
                node.exit_hint = ExitHint.POINT_IS_EXIT
                self.node_queue.add_node(node, True)

                alt_node = Node(node.global_conditions, node.chemical_potentials, node.fixed_composition_sets, node.free_composition_sets, node.parent)
                alt_node.axis_var = None
                alt_node.axis_direction = Direction.NEGATIVE
                alt_node.exit_hint = ExitHint.POINT_IS_EXIT
                self.node_queue.add_node(alt_node, True)

    def _validate_custom_starting_point(self, point: Point, direction: Direction):
        """
        Isopleth strategies will use a different API for custom starting points
        since they require a point with a fixed composition set at 0
        """
        return None, None, "Isopleth strategy does not support single point equilibrium as starting points"

    def _find_exits_from_node(self, node: Node):
        """
        Exits will depend on whether node is invariant or not
        For invariant, there's a max of 2*p exits (however, some of them will not be on the isopleth line and can be ignored)
        For non-invariants, a node will always have 4 exits, with one of them being the zpf line that the node was found in
        """
        exits, exit_dirs = super()._find_exits_from_node(node)
        if node.exit_hint == ExitHint.POINT_IS_EXIT:
            return exits, exit_dirs

        node_is_invariant = map_utils.degrees_of_freedom(node, self.num_components, self.num_fixed_potentials) == 0

        # Exits for invariant and non-invariant nodes are a bit long, so splitting them to individual functions
        if node_is_invariant:
            self._invariant_exits(node, exits, exit_dirs)
        else:
            self._non_invariant_exits(node, exits, exit_dirs)

        return exits, exit_dirs

    def _invariant_exits(self, node: Node, exits: list[Point], exit_dirs: list[Direction]):
        """
        Maximum number of exits from a node along an isopleth section is 2*p - a ZPF line entering and exiting the node for each phase
        However, the number of ZPF surfaces leaving a node is 2*comb(p,p-2)
            Note: if a node containing p phases is found by fixing 2 phases, then a ZPF surface coming out of a node
                  has at most p-1 phases and is defined by fixing 1 phase
                  so for any combination of p-2 phases, we can fix 1 of the other phases to construct the ZPF surface
        We test the exits by going through combinations of n-2 phases (assuming a and b are the other two phases)
          Create a matrix of NP*x = X and test if NP is positive for all phases
          If this is true, then we create two exits, one with (n-2) (a) and (n-2) (b) and only add it as
          a candidate exit if the node has not encountered it before or if it has not been calculated (although this should not happen)
        """
        # Make a list of indices for bookkeeping free and fixed composition sets
        indices = np.arange(len(node.stable_composition_sets))
        # Free composition sets will be all combinations of p-2 phases
        for free_indices in itertools.combinations(indices, len(indices)-2):
            # Fixed composition sets will be the remaining 2 phases
            fixed_indices = list(set(indices) - set(free_indices))
            trial_stable_compsets = [node.stable_composition_sets[free_ind] for free_ind in free_indices]
            cs_phase_names = [cs.phase_record.phase_name for cs in trial_stable_compsets]
            _log.info('Testing %s for exit.', cs_phase_names)

            phase_NP = self._invariant_phase_fractions(node, trial_stable_compsets)
            if phase_NP is None:
                continue

            if all(phase_NP > 0):
                for fixed_ind in fixed_indices:
                    # Set fixed phase as the phase in the trial comp set that we didn't test for
                    candidate_point = Point.with_copy(node.global_conditions, node.chemical_potentials, [node.stable_composition_sets[fixed_ind]], list(trial_stable_compsets))

                    # Define the fixed CS as fixed to NP=0
                    for cs in candidate_point._fixed_composition_sets:
                        cs.fixed = True
                        map_utils.update_cs_phase_frac(cs, 0.0)

                    # The free composition sets of an exit have an amount of at least 1e-6. Exits with no amount lose
                    # boundaries, for example of the field of three liquids of Fe-Mn-S at X(S) = 0.05.
                    for cs, ph_amt in zip(candidate_point._free_composition_sets, phase_NP):
                        cs.fixed = False
                        map_utils.update_cs_phase_frac(cs, np.amax([ph_amt, 1e-6]))

                    # Update axis variables with new point
                    for av in self.axis_vars:
                        candidate_point.global_conditions[av] = candidate_point.get_property(av)

                    # Check if a) candidate has already been added as an exit (this shouldn't happen) and b) node has already encountered this exit
                    added = any(candidate_point.compare_consider_fixed_cs(candidate_exits) for candidate_exits in exits)
                    exit_has_been_encountered = node.has_point_been_encountered(candidate_point, True)
                    _log.info('Attempting to add %s, %s for exit.', candidate_point.fixed_phases, candidate_point.free_phases)
                    if not added and not exit_has_been_encountered:
                        _log.info('Found candidate exit: %s, %s, %s', candidate_point.fixed_phases, candidate_point.free_phases, candidate_point.global_conditions)
                        exits.append(candidate_point)
                        exit_dirs.append(None)

    def _invariant_phase_fractions(self, node: Node, trial_stable_compsets: list[CompositionSet]):
        """
        Given a list of composition sets, compute the phase fraction for each phase using the fixed node global conditions

        Global conditions will account for the size of the system (v.N, v.B or an amount of a component) and v.X (or linear combination of v.X)
            The size of the system is also included to make the matrix full rank
            This ignores the axis variables we're mapping against along with v.T and v.P

        Linear system will be composed of equations of sum(condition_alpha * NP_alpha) = condition_global

        Since the exits from an invariant is n-2 free phases + 1 fixed phase, we need C-1 fixed conditions (assuming we're mapping along one potential and one composition variable)
            C is number of components
            For now, this is essentially the size of the system + C-2 composition or linear combination variables

        NOTE: this is its own function since we use this for plotting as well
        """
        # NOTE: The conditions of a map include the size of the system, so fixed_var always contains the size of the
        # system
        fixed_var = [av for av in node.global_conditions if not isinstance(av, (v.IndependentPotential, v.ChemicalPotential)) and av not in self.axis_vars]

        # Phase matrix is all conditions of fixed variable (for v.X, we use the composition set value, rather than global)
        # b is the value of the global condition
        phase_X_matrix = np.zeros((len(fixed_var), len(trial_stable_compsets)))
        b = np.zeros((len(fixed_var), 1))
        for i in range(len(fixed_var)):
            for j in range(len(trial_stable_compsets)):
                phase_X_matrix[i,j] = node.get_local_property(trial_stable_compsets[j], fixed_var[i])
            b[i,0] = np.squeeze(node.global_conditions[fixed_var[i]])

        # If the matrix is not full rank, then ignore it as a potential exit
        if np.linalg.matrix_rank(phase_X_matrix) != phase_X_matrix.shape[0]:
            return None

        # An exit is valid if the phase fractions are positive. No phase fraction is larger than 1, because the row of
        # the size of the system makes the phase fractions sum to 1
        phase_NP = np.matmul(np.linalg.inv(phase_X_matrix), b).flatten()
        return phase_NP

    def _non_invariant_exits(self, node: Node, exits: list[Point], exit_dirs: list[Direction]):
        """
        For non-invariant cases, the node will have two fixed phases
        There will always be three exits
        At any intersections, there are 4 regions, two regions opposite with the same phase and two regions opposite that differ by one
        For phases a and b that are fixed at the intersection and P being any number of phases, the 4 zpf lines will be
           (P, b) (a)     Crosses P+a+b -> P+b
           (P, a) (b)     Crosses P+a+b -> P+a
           (P)    (a)     Crosses P+a -> P
           (P)    (b)     Crosses P+b -> P
        """
        for i in range(2):
            # (P) (a) or (P) (b) exit
            candidate_point = Point.with_copy(node.global_conditions, node.chemical_potentials, [node.fixed_composition_sets[i]], node.free_composition_sets)
            for cs in candidate_point._free_composition_sets:
                map_utils.update_cs_phase_frac(cs, np.amax([cs.NP, 1e-6]))
            if not node.has_point_been_encountered(candidate_point, True):
                _log.info('Found candidate exit: %s, %s, %s', candidate_point.fixed_phases, candidate_point.free_phases, candidate_point.global_conditions)
                exits.append(candidate_point)
                exit_dirs.append(None)

            # (P, b) (a) or (P, a) (b) exit
            candidate_point = Point.with_copy(node.global_conditions, node.chemical_potentials, [node.fixed_composition_sets[i]], node.free_composition_sets + [node.fixed_composition_sets[1-i]])
            for cs in candidate_point._free_composition_sets:
                cs.fixed = False
            for cs in candidate_point._free_composition_sets:
                    map_utils.update_cs_phase_frac(cs, np.amax([cs.NP, 1e-6]))
            if not node.has_point_been_encountered(candidate_point, True):
                _log.info('Found candidate exit: %s, %s, %s', candidate_point.fixed_phases, candidate_point.free_phases, candidate_point.global_conditions)
                exits.append(candidate_point)
                exit_dirs.append(None)

    def _determine_start_direction(self, node: Node, exit_point: Point, proposed_direction: Direction):
        """
        For stepping, only one direction is possible from a node since we either step positive or negative

        If a direction cannot be found, then we force add a starting point just past the exit_point
        """
        if proposed_direction is None:
            directions = [Direction.POSITIVE, Direction.NEGATIVE]
        else:
            directions = [proposed_direction]

        # Sort exit point to fix composition set that varies the least
        norm = {av: self.normalize_factor(av) for av in self.axis_vars}
        # Axis variable is determined by dot derivative at the point (unlike binary, we know which composition set to fix based off the exit)
        axis_var = _point_slope(exit_point, self.axis_vars, norm)
        for d in directions:
            av_delta = self._test_direction(exit_point, axis_var, d)
            if av_delta is not None:
                _log.info('Found direction: %s for point %s, %s, %s', (axis_var, d, av_delta), exit_point.fixed_phases, exit_point.free_phases, exit_point.global_conditions)
                return exit_point, axis_var, d, av_delta

        return None
    
    def get_zpf_data(self, x: v.StateVariable, y: v.StateVariable) -> StrategyData:
        """
        Create a dictionary of data for plotting ZPF lines for isopleths.

        Parameters
        ----------
        x : v.StateVariable
            The state variable to be used for the x-axis.
        y : v.StateVariable
            The state variable to be used for the y-axis.

        Returns
        -------
        StrategyData where the data pertains to each ZPF line
        """
        self._ensure_mapped()
        data = []
        for zpf_line in self.zpf_lines:
            data.append(SinglePhaseData(zpf_line.fixed_phases[0], zpf_line.get_var_list(x), zpf_line.get_var_list(y)))

        return StrategyData(data)

    def get_invariant_data(self, x: v.StateVariable, y: v.StateVariable) -> list[PhaseRegionData]:
        """
        Create a dictionary of data for plotting invariants for isopleths.

        The end points of the node are adjusted to be the intersection of the isopleth polytope on the node in n-composition space.

        Parameters
        ----------
        x : v.StateVariable
            The state variable to be used for the x-axis.
        y : v.StateVariable
            The state variable to be used for the y-axis.

        Returns
        -------
        list of StrategyData each pertaining to an invariant
            NOTE: the data in each StrategyData does not pertain to a single phase
                  but rather the p-2 phases where the p-2 phase region intersects with
                  the fixed isopleth conditions
        """
        self._ensure_mapped()
        node_data = []
        for node in self.node_queue.nodes:
            is_invariant = map_utils.degrees_of_freedom(node, self.num_components, self.num_fixed_potentials) == 0
            if is_invariant:
                x_vals = []
                y_vals = []
                phase_set = []
                
                for trial_stable_compsets in itertools.permutations(node.stable_composition_sets, len(node.stable_composition_sets)-2):
                    # Get phase fraction for combination of phases and node conditions
                    phase_NP = self._invariant_phase_fractions(node, trial_stable_compsets)
                    if phase_NP is None:
                        continue

                    # If phase combination is valid, then extract x and y values
                    if all(phase_NP > 0):
                        if map_utils.is_state_variable(x):
                            x_vals.append(to_display_units(node.get_property(x), node.stable_composition_sets, x))
                        else:
                            x_val = sum(node.get_local_property(cs, x)*cs_NP for cs, cs_NP in zip(trial_stable_compsets, phase_NP))
                            x_vals.append(to_display_units(x_val, _composition_sets_with_phase_fractions(trial_stable_compsets, phase_NP), x))
                        if map_utils.is_state_variable(y):
                            y_vals.append(to_display_units(node.get_property(y), node.stable_composition_sets, y))
                        else:
                            y_val = sum(node.get_local_property(cs, y)*cs_NP for cs, cs_NP in zip(trial_stable_compsets, phase_NP))
                            y_vals.append(to_display_units(y_val, _composition_sets_with_phase_fractions(trial_stable_compsets, phase_NP), y))
                        phase_set.append(sorted([cs.phase_record.phase_name for cs in trial_stable_compsets]))

                data = []
                # We break the rules here since a point on an isopleth node corresponds to
                # where the p-2 phase region intersects the fixed isopleth conditions rather
                # than a single phase
                for x_data, y_data, ph_data in zip(x_vals, y_vals, phase_set):
                    data.append(SinglePhaseData(set(ph_data), x_data, y_data))
                node_data.append(PhaseRegionData(data))

        return node_data
