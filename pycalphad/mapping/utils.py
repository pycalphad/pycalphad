from typing import Union

import numpy as np

from pycalphad import variables as v
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.constants import COMPOSITION_RESOLUTION
from pycalphad.core.errors import ConditionError

from pycalphad.mapping.primitives import Point, Node, MIN_COMPOSITION

def is_composition(conditions: dict, phase_records) -> bool:
    """
    Whether a composition of the elements meets the conditions on the fractions and amounts. Conditions that fix every
    fraction of the elements must fix no negative one, for example X(A) + X(B) > 1 in A-B-C. A negative fraction of a
    component of several elements can leave positive fractions of the elements, for example X(O2) = -0.1 in the basis
    AO2, B2O3, O2.
    """
    try:
        coefficients, rhs = equilibrium_problem(conditions, phase_records).of_mole_fractions()
    except ConditionError:
        return False
    return coefficients.shape[0] != coefficients.shape[1] or \
        not np.any(np.linalg.solve(coefficients, rhs) < -COMPOSITION_RESOLUTION)

def degrees_of_freedom(point: Union[Point, Node], num_components: int, num_fixed_potentials: int):
    """
    Degrees of freedom of point defined by Gibbs phase rule

    Components + 2 = Phases + DOF
        DOF is offsetted by the number of fixed potential conditions (T, P and chemical potentials)

    Parameters
    ----------
    point : Point or Node
    num_components : number of elements that are not absent
    num_fixed_potentials : number of fixed potential conditions

    Returns
    -------
    int - degrees of freedom, 0 represents an invariant point/node
    """
    return num_components + 2 - len(point.stable_composition_sets) - num_fixed_potentials

def step_limits(axis_var: v.StateVariable, axis_lims: tuple[float]):
    """
    Lowest and highest value that a step along the axis goes to. Compositions stay MIN_COMPOSITION inside their axis
    limits, so that no step goes to a pure component.
    """
    offset = 0 if is_state_variable(axis_var) else MIN_COMPOSITION
    return min(axis_lims) + offset, max(axis_lims) - offset

def is_state_variable(var: v.StateVariable):
    """
    Returns whether var is a state variable or not
    """
    return isinstance(var, (v.IndependentPotential, v.SystemMolesType))

def update_cs_phase_frac(comp_set: CompositionSet, phase_frac: float):
    """
    Wrapper to update the phase fraction of a composition set
    This just helps with splitting the cs.dof to state variables and constituents when updating

    Parameters
    ----------
    comp_set : CompositionSet
    phase_frac : float
    """
    num_sv = comp_set.phase_record.num_statevars
    comp_set.update(comp_set.dof[num_sv:], phase_frac, comp_set.dof[:num_sv])

def get_statevars_array(conditions: dict[v.StateVariable, float], state_variables: list[v.StateVariable] = None):
    """
    Creates numpy array of state variables in conditions

    Parameters
    ----------
    conditions : dict[v.StateVariable, float]

    Returns
    -------
    numpy array of len(state variables)
    """
    # If no state variables is given, then grab them from conditions
    if state_variables is None:
        state_variables = sorted([key for key in conditions if is_state_variable(key)], key=str)
    return np.asarray([conditions[sv] for sv in state_variables], dtype=np.float64)

def _sort_axis_by_state_vars(axis_vars: list[v.StateVariable]):
    """
    Sorts list of axis variables by [state variables (N, P, T)] + [non-state variables]

    Parameters
    ----------
    axis_vars : [v.StateVariable]

    Returns
    -------
    sorted axis vars : [v.StateVariable]
    """
    state_vars = [av for av in axis_vars if is_state_variable(av)]
    non_state_vars = [av for av in axis_vars if not is_state_variable(av)]
    return state_vars + non_state_vars

def _update_global_conditions(point: Point):
    """
    Recomputes the global conditions of point from its composition sets

    A fraction of the system within COMPOSITION_RESOLUTION of zero or one is zero or one, as in Conditions. The lower
    limit of the site fractions gives a component with no amount a mole fraction smaller than COMPOSITION_RESOLUTION, so
    the component stays absent.
    """
    for key in point.global_conditions:
        if not isinstance(key, v.ChemicalPotential):
            # copying chemical potentials that were conditions from the solver can cause error accumulation.
            value = point.get_property(key)
            if isinstance(key, (v.MoleFraction, v.MassFraction)) and key.phase_name is None:
                value = np.where(np.abs(value) < COMPOSITION_RESOLUTION, 0.0, value)
                value = np.where(np.abs(1 - value) < COMPOSITION_RESOLUTION, 1.0, value)
            point.global_conditions[key] = value

def _generate_point_with_fixed_cs(point: Point, cs_to_fix: CompositionSet, cs_to_free: CompositionSet):
    """
    Generates point with two cs, one fixed and one free

    Parameters
    ----------
    point : Point
        Point to generate new point from
    cs_to_fix : CompositionSet
    cs_to_free : CompositionSet

    Returns
    -------
    new_point : Point
        Retains same equilibria as previous point
        Conditions will be updated with the updated phase fractions of the composition sets
    """
    new_point = Point.with_copy(point.global_conditions, point.chemical_potentials, [cs_to_fix], [cs_to_free])

    new_point._fixed_composition_sets[0].fixed = True
    update_cs_phase_frac(new_point._fixed_composition_sets[0], 0.0)
    new_point._free_composition_sets[0].fixed = False
    update_cs_phase_frac(new_point._free_composition_sets[0], 1.0)

    _update_global_conditions(new_point)
    return new_point

def _generate_point_with_free_cs(point: Point, bias_towards_free : bool = False):
    """
    Frees all composition sets in point and sets NP to 1/n for all CS
        If bias_towards_free, then all free cs in point will have a weight of 2 when normalizing phase fractions

    Parameters
    ----------
    point : Point
        Point to generate new point from
    bias_towards_free : bool
        Whether to bias composition towards free phases of previous point

    Returns
    -------
    new_point : Point
        Point will all composition sets free
    """
    phase_sum = 0
    for cs in point.stable_composition_sets:
        if bias_towards_free:
            phase_sum += 1 if cs.fixed else 2
        else:
            phase_sum += 1

    new_point = Point.with_copy(point.global_conditions, point.chemical_potentials, [], point.stable_composition_sets)
    for cs in new_point._free_composition_sets:
        if bias_towards_free:
            new_amt = 1 if cs.fixed else 2
            update_cs_phase_frac(cs, new_amt/phase_sum)
        else:
            update_cs_phase_frac(cs, 1/phase_sum)
        cs.fixed = False

    _update_global_conditions(new_point)
    return new_point