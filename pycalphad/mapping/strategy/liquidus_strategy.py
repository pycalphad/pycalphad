from typing import Union
import logging
import itertools
import copy

import numpy as np

from pycalphad import Database, variables as v
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.constants import COMPOSITION_RESOLUTION
from pycalphad.property_framework.computed_property import JanssonDerivative

from pycalphad.mapping.primitives import Node, Point, ExitHint, Direction, MIN_COMPOSITION
import pycalphad.mapping.zpf_equilibrium as zeq
import pycalphad.mapping.zpf_checks as zchk
import pycalphad.mapping.utils as map_utils
from pycalphad.mapping.strategy.strategy_base import MapStrategy
from pycalphad.mapping.strategy.step_strategy import StepStrategy
from pycalphad.mapping.strategy.strategy_data import PhaseRegionData

_log = logging.getLogger(__name__)

class LiquidusStrategy(MapStrategy):
    """
    Map strategy for liquidus projections and liquidus isotherms

    For N axis variables, maps the lines where the liquid is in equilibrium with N-1 other phases at zero amount, so
    the global composition equals the composition of the liquid. In a system of C components, the lines depend on the
    axis variables.

    - With temperature and C-1 compositions as axis variables, the lines are the monovariant lines (liquid + C-1
      solids) of the liquidus projection, and the nodes are its invariant points (liquid + C solids).
    - With C-1 compositions as axis variables at a fixed temperature, the lines are the lines of the liquidus isotherm
      where the liquid is in equilibrium with C-2 solids (in a ternary system, the liquidus isotherm itself).

    Parameters
    ----------
    liquid_phase_name : str
        Name of the liquid phase (default: LIQUID). Any phase can be used to map the boundaries of its single phase region.

    Attributes
    ----------
    dependent_component : v.Species or None
        The one component that has no condition on its mole fraction or its chemical potential. None if no component or
        more than one component has no such condition.
    """
    def __init__(self, dbf: Database, components: list[str], phases: list[str], conditions: dict[v.StateVariable, Union[float, tuple[float]]], liquid_phase_name: str = 'LIQUID', **kwargs):
        super().__init__(dbf, components, phases, conditions, **kwargs)
        if liquid_phase_name not in self.phases:
            raise ValueError(f"Liquid phase {liquid_phase_name} is not in the phases {self.phases}")
        self.liquid_phase_name = liquid_phase_name
        without_condition = self._components_without_condition()
        self.dependent_component = without_condition[0] if len(without_condition) == 1 else None
        self._face_maps = []
        # Shared with the face maps, so that a face that two faces share, for example a corner of the composition
        # triangle, is mapped once
        self._face_map_cache = {}

    @property
    def face_maps(self):
        """
        The maps that give the automatic starting points, on the faces of the axis limits and on the faces of those
        faces. Each face is mapped once. For a ternary liquidus projection, the face maps are the maps of the binary and
        unary subsystems. Reading face_maps maps this strategy first if this strategy is not mapped, as reading its data
        does.
        """
        self._ensure_mapped()
        return self._face_maps

    def _liquid_point(self, point: Point, comp_sets: list[CompositionSet]):
        """
        Copy of point with only comp_sets, where the first liquid is free with an amount of one and the others are fixed at zero

        Returns None if comp_sets has no liquid
        """
        liquids = [cs for cs in comp_sets if cs.phase_record.phase_name == self.liquid_phase_name]
        if len(liquids) == 0:
            return None
        new_point = Point.with_copy(point.global_conditions, point.chemical_potentials, [cs for cs in comp_sets if cs is not liquids[0]], [liquids[0]])
        for cs in new_point._fixed_composition_sets:
            cs.fixed = True
            map_utils.update_cs_phase_frac(cs, 0.0)
        new_point._free_composition_sets[0].fixed = False
        map_utils.update_cs_phase_frac(new_point._free_composition_sets[0], 1.0)
        # A point of another map can have other conditions, for example the fraction of the dependent component of a face
        new_point.global_conditions = {key: val for key, val in new_point.global_conditions.items() if key in self.conditions}
        for av in self.axis_vars:
            new_point.global_conditions[av] = new_point.get_property(av)
        map_utils._update_global_conditions(new_point)
        return new_point

    def _face_conditions(self):
        """
        Conditions on the composition faces of the axis limits. Each composition axis is at its minimum, and the
        dependent component is at zero if the axis limits reach compositions where the mole fraction of the dependent
        component is zero. A component at zero is absent, so the face of a component is the subsystem without that
        component.
        """
        composition_axes = [av for av in self.axis_vars if isinstance(av, v.MoleFraction)]
        faces = [{**self.conditions, av: min(self.axis_lims[av])} for av in composition_axes]
        fixed_composition = sum(val for key, val in self.conditions.items() if isinstance(key, v.MoleFraction) and key not in self.axis_vars)
        reaches_dependent = fixed_composition + sum(max(self.axis_lims[av]) for av in composition_axes) > 1 - COMPOSITION_RESOLUTION
        if len(composition_axes) > 0 and self.dependent_component is not None and reaches_dependent:
            conds = {key: val for key, val in self.conditions.items() if key != composition_axes[0]}
            conds[v.X(self.dependent_component)] = 0
            faces.append(conds)
        return faces

    def generate_automatic_starting_points(self):
        """
        Maps each composition face of the axis limits (with one fewer axis variable) and uses the nodes of each face map
        as starting points. For a ternary liquidus projection, the starting points are the binary invariant points.
        For a liquidus isotherm, the starting points are the points of the binary liquidus at the temperature of the
        isotherm.
        """
        for conds in self._face_conditions():
            axes = [key for key, val in conds.items() if len(np.atleast_1d(val)) > 1]
            if len(axes) == 0:
                continue
            key = frozenset((str(var), val) for var, val in conds.items() if var not in axes)
            face_map = self._face_map_cache.get(key)
            if face_map is None:
                if len(axes) == 1:
                    face_map = StepStrategy(self.dbf, self.components, self.phases, conds, **self._submap_kwargs())
                else:
                    face_map = LiquidusStrategy(self.dbf, self.components, self.phases, conds, liquid_phase_name=self.liquid_phase_name, **self._submap_kwargs())
                    face_map._face_map_cache = self._face_map_cache
                face_map.do_map()
                self._face_map_cache[key] = face_map
            self._face_maps += [m for m in [face_map] + getattr(face_map, 'face_maps', []) if m not in self._face_maps]
            self.add_starting_points_from_map(face_map)

    def add_starting_points_from_map(self, other: MapStrategy):
        """
        Adds starting points from another map of the same system. If the other map has one fewer axis variable, its
        nodes are points on the lines of this map, for example the binary invariants for a ternary liquidus projection.
        If it has one more axis variable, the points where its lines cross the conditions of this map are nodes of this
        map, for example the points of the lines of a liquidus projection at the temperature of an isotherm. If the
        other map is not mapped, it is mapped first.
        """
        other._ensure_mapped()
        nodes = [node for node in other.node_queue.nodes if node.exit_hint == ExitHint.NORMAL]
        points = nodes if len(other.axis_vars) < len(self.axis_vars) else self._crossings(other)
        for point in points:
            self._add_starting_point(point)

    def _crossings(self, other: MapStrategy):
        """
        Points of the lines of other, and of the face maps of other, next to where the lines cross the condition of this
        map that is an axis variable of other
        """
        crossing_vars = [av for av in other.axis_vars if av not in self.axis_vars and av in self.conditions]
        if len(crossing_vars) != 1:
            return
        var = crossing_vars[0]
        value = self.conditions[var]
        lines = [zpf_line for m in [other] + getattr(other, 'face_maps', []) if var in m.axis_vars for zpf_line in m.zpf_lines]
        for zpf_line in lines:
            offsets = np.array([p.get_property(var) for p in zpf_line.points], dtype=float) - value
            for i in np.flatnonzero(offsets[:-1] * offsets[1:] <= 0):
                yield zpf_line.points[i] if abs(offsets[i]) < abs(offsets[i+1]) else zpf_line.points[i+1]

    def _add_starting_point(self, point: Point, direction: Direction = None, force_add: bool = True):
        """
        Adds the point of this map where the liquid of point is in equilibrium with zero amounts of the other phases of
        point

        A point of another map, or of an equilibrium where other phases have an amount, need not meet the conditions of
        this map, so the point is solved at the conditions of this map. For a node, all axis variables are free. For a
        point on a line, the first axis variable keeps its value. A point on a face of the composition domain is first
        moved into the composition domain (_off_the_face), and the mole fraction of the component of the face stays at
        MIN_COMPOSITION. A solve with all axis variables free can end far from point, for example on a metastable part
        of a monovariant line outside the axis limits, so a solved point outside the axis limits is rejected. The
        direction test of the exit detects a solved point that is metastable.
        """
        num_comp_sets = len(point.stable_composition_sets)
        if self.liquid_phase_name not in point.stable_phases or num_comp_sets not in (len(self.axis_vars), len(self.axis_vars) + 1):
            _log.info('Point %s, %s needs %s and %s or %s phases', point.stable_phases, point.global_conditions, self.liquid_phase_name, len(self.axis_vars), len(self.axis_vars) + 1)
            return False
        liquid_point = self._liquid_point(point, point.stable_composition_sets)
        conds = {key: val for key, val in self.conditions.items() if key not in self.axis_vars}
        conds.update({av: liquid_point.global_conditions[av] for av in self.axis_vars})
        face = self._face(liquid_point)
        if num_comp_sets > len(self.axis_vars):
            free_vars = self.axis_vars
        elif face is None:
            free_vars = self._other_avs(map_utils._sort_axis_by_state_vars(self.axis_vars)[0])
        else:
            liquid_point = self._off_the_face(liquid_point, conds, face)
            free_vars = [av for av in self.axis_vars if av != face]
        step_results = None if liquid_point is None else zeq.update_equilibrium_with_new_conditions(liquid_point, conds, free_vars, self.system_info["problem"])
        if step_results is None or len(step_results[0].stable_composition_sets) != num_comp_sets:
            _log.info('Point %s, %s has no equilibrium at the conditions of this map', point.stable_phases, point.global_conditions)
            return False
        new_point = step_results[0]
        new_point.global_conditions = {key: val for key, val in new_point.global_conditions.items() if key in self.conditions}
        axis_data = {"axis_vars": self.axis_vars, "axis_delta": self.axis_delta, "axis_lims": self.axis_lims}
        if not zchk._check_axis_values_within_limit({av: new_point.get_property(av) for av in self.axis_vars}, axis_data):
            _log.info('Point %s, %s is outside the axis limits of this map', point.stable_phases, point.global_conditions)
            return False
        return super()._add_starting_point(new_point, direction, force_add)

    def _face(self, point: Point):
        """
        Mole fraction of the component of the face of the composition domain that point is on, or None. On a face, the
        liquid has none of the component of a composition axis or none of the dependent component.
        """
        faces = [av for av in self.axis_vars if isinstance(av, v.MoleFraction) and point.global_conditions[av] == 0]
        if self.dependent_component is not None and point.get_property(v.X(self.dependent_component)) < COMPOSITION_RESOLUTION:
            faces.append(v.X(self.dependent_component))
        return faces[0] if len(faces) > 0 else None

    def _off_the_face(self, point: Point, conds: dict, face: v.MoleFraction):
        """
        Moves the liquid of point and the conditions conds by MIN_COMPOSITION toward the component of face, into the
        composition domain where the lines step (map_utils.step_limits). Returns None if the liquid has no equilibrium
        there.

        WORKAROUND: The solver does not always converge on a step where a component changes from absent to present and
        other phases are fixed at zero amount. The solver converges if the step is solved for the liquid alone first,
        and then for all phases.
        """
        for av in self.axis_vars:
            if isinstance(av, v.MoleFraction):
                conds[av] *= 1 - MIN_COMPOSITION
        conds[face] = MIN_COMPOSITION
        liquid = Point.with_copy(point.global_conditions, point.chemical_potentials, [], point.free_composition_sets)
        step_results = zeq.update_equilibrium_with_new_conditions(liquid, {key: val for key, val in conds.items() if key in self.conditions}, (), self.system_info["problem"])
        if step_results is None:
            return None
        return Point(point.global_conditions, step_results[0].chemical_potentials, point.fixed_composition_sets, step_results[0].free_composition_sets)

    def _validate_custom_starting_point(self, point: Point, direction: Direction):
        """
        A point with one phase per axis variable is on a line, and a point with one more is a node
        """
        if len(point.stable_composition_sets) == len(self.axis_vars):
            return ExitHint.POINT_IS_EXIT, direction, None
        return ExitHint.NORMAL, None, None

    def _find_exits_from_node(self, node: Node):
        """
        Exits are the combinations of len(axis_vars) phases of the node that include the liquid
        """
        exits, exit_dirs = super()._find_exits_from_node(node)
        if node.exit_hint == ExitHint.POINT_IS_EXIT:
            return exits, exit_dirs
        for comp_sets in itertools.combinations(node.stable_composition_sets, len(self.axis_vars)):
            candidate = self._liquid_point(node, comp_sets)
            if candidate is not None and not node.has_point_been_encountered(candidate):
                _log.info('Found candidate exit: %s, %s, %s', candidate.fixed_phases, candidate.free_phases, candidate.global_conditions)
                exits.append(candidate)
                exit_dirs.append(None)
        return exits, exit_dirs

    def _step_axis(self, point: Point):
        """
        Axis variable that changes the most (in axis steps) along the line through point
        """
        norm = np.array([self.normalize_factor(av) for av in self.axis_vars])
        comp_sets = point.free_composition_sets + point.fixed_composition_sets
        for ref in map_utils._sort_axis_by_state_vars(self.axis_vars):
            conds = copy.deepcopy(point.global_conditions)
            for av in self._other_avs(ref):
                del conds[av]
            tangent = np.array([1.0 if av == ref else JanssonDerivative(av, ref).compute_property(comp_sets, conds, point.chemical_potentials) for av in self.axis_vars], dtype=float)
            if np.all(np.isfinite(tangent)):
                return self.axis_vars[np.argmax(np.abs(tangent / norm))]
        return self.axis_vars[0]

    def _determine_start_direction(self, node: Node, exit_point: Point, proposed_direction: Direction):
        """
        Steps along the axis variable that changes the most along the line, in the direction where the line continues
        and the phases of the node that are not in the exit are not stable
        """
        axis_var = self._step_axis(exit_point)
        directions = [Direction.POSITIVE, Direction.NEGATIVE] if proposed_direction is None else [proposed_direction]
        for d in directions:
            if self._exit_already_mapped(exit_point, axis_var, d):
                continue
            delta = self._test_direction(exit_point, axis_var, d)
            if delta is not None:
                _log.info('Found direction: %s for point %s, %s, %s', (axis_var, d, delta), exit_point.fixed_phases, exit_point.free_phases, exit_point.global_conditions)
                return exit_point, axis_var, d, delta
        _log.info('No direction found for %s, %s, %s', exit_point.fixed_phases, exit_point.free_phases, exit_point.global_conditions)
        return None

    def get_invariant_data(self, x: v.StateVariable, y: v.StateVariable, global_x: bool = False, global_y: bool = False, include_faces: bool = False) -> list[PhaseRegionData]:
        """
        Data of the invariant points (see MapStrategy.get_invariant_data)

        If include_faces, the invariant points of the face maps are included, for example the binary invariants of a
        ternary liquidus projection
        """
        maps = [self] + [m for m in self.face_maps if isinstance(m, LiquidusStrategy)] if include_faces else [self]
        return [data for m in maps for data in MapStrategy.get_invariant_data(m, x, y, global_x, global_y)]
