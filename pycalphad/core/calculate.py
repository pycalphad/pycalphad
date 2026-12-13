"""
The calculate module contains a routine for calculating the
property surface of a system.
"""

import itertools
import warnings
from collections import OrderedDict
from collections.abc import Mapping
import numpy as np
from numpy import broadcast_to
import pycalphad.variables as v
from pycalphad import ConditionError
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.cache import lru_cache
from pycalphad.core.light_dataset import LightDataset
from pycalphad.core.constraints import phase_local_constraints
from pycalphad.core.polytope import sample
from pycalphad.model import Model
from pycalphad.core.utils import endmember_matrix, extract_parameters, \
    get_pure_elements, filter_phases, instantiate_models, point_sample, \
    unpack_species, unpack_condition, unpack_kwarg
from pycalphad.core.constants import MIN_SITE_FRACTION, MAX_ENDMEMBER_PAIRS, MAX_EXTRA_POINTS, ALLOWED_NET_CHARGE, \
    FICTITIOUS_ENERGY, STARTING_GRID_DENSITY, STARTING_GRID_LINE_POINTS
from pycalphad.core.grid import Grid


def _jacobian_from_constraints(constraints, variables):
    """
    Generate the Jacobian matrix and right-hand side vector from
    a list of constraint equations.

    Parameters
    ----------
    constraints : Iterable[Basic]
        Constraint equations (implicitly equal to zero)
    variables : Iterable[Basic]
    """
    constraint_jac = np.zeros((len(constraints), len(variables)))
    constraint_rhs = np.zeros(len(constraints))
    for cons_idx, cons_equation in enumerate(constraints):
        residual = cons_equation + 0. # force copy
        for var_idx, variable in enumerate(variables):
            deriv = cons_equation.diff(variable)
            try:
                constraint_jac[cons_idx, var_idx] = float(deriv)
            except (TypeError, RuntimeError):
                raise ValueError('Constraint Jacobian is non-linear')
            residual = residual - deriv * variable
        try:
            constraint_rhs[cons_idx] = -float(residual)
        except (TypeError, RuntimeError):
            raise ValueError('Constraint Jacobian is non-linear')
    return constraint_jac, constraint_rhs

def _line_positions(num_points, with_endmembers):
    if with_endmembers:
        return np.linspace(0, 1, num_points)
    return np.linspace(0, 1, num_points + 2)[1:-1]


@lru_cache(maxsize=1024)
def _sample_phase_constitution(model, sampler, fixed_grid, pdens, phase_local_conditions):
    """
    Sample the internal degrees of freedom of a phase.

    Parameters
    ----------
    model : Model
        Instance of a pycalphad Model
    sampler : Callable
        Callable returning an ArrayLike of points
    fixed_grid : bool or int
        Points between each pair of endmembers: pdens points if True, none if False, or this number of points
    pdens : int
        Number of points to sample in each sampled dimension
    phase_local_conditions : Mapping
        The phase-local conditions of the phase, each to the expression in the site fractions that is zero where the
        condition holds (constraints.phase_local_constraints)

    Returns
    -------
    ndarray of points
    """
    # Eliminate pure vacancy endmembers from the calculation
    vacancy_indices = []
    for sublattice in model.constituents:
        subl_va_indices = [idx for idx, spec in enumerate(sorted(set(sublattice))) if spec.number_of_atoms == 0]
        vacancy_indices.append(subl_va_indices)
    if len(vacancy_indices) != len(model.constituents):
        vacancy_indices = None
    sublattice_dof = [len(subl) for subl in model.constituents]
    # Add all endmembers to guarantee their presence
    points = endmember_matrix(sublattice_dof, vacancy_indices=vacancy_indices)
    site_ratios = model.site_ratios
    constant_site_ratios = True
    # The only implementation with variable site ratios is the two-sublattice ionic liquid.
    # This check is convenient for detecting 2SL ionic liquids without keeping other state.
    for sr in site_ratios:
        try:
            float(sr)
        except (TypeError, RuntimeError):
            constant_site_ratios = False
    species_charge = []
    for sublattice in range(len(model.constituents)):
        for species in sorted(model.constituents[sublattice]):
            species_charge.append(species.charge*site_ratios[sublattice])
    species_charge = np.array(species_charge)
    charge_constrained_space = constant_site_ratios and np.any(species_charge != 0)
    # We differentiate between (specifically) charge balance and general linear constraints for future use
    # This simplifies adding future constraints, such as disordered configuration sampling, or site fraction conditions
    # Note that if a phase only consists of site fraction balance constraints,
    # we do not consider that 'linearly constrained' for the purposes of sampling,
    # since the default sampler handles that case with an efficient method.
    linearly_constrained_space = charge_constrained_space or (len(phase_local_conditions.keys()) > 0)

    if charge_constrained_space:
        endmembers = points
        Q = np.dot(endmembers, species_charge)
        # Sort endmembers by their charge
        charge_neutral_endmember_idxs = []
        charge_positive_endmember_idxs = []
        charge_negative_endmember_idxs = []
        for em_idx in range(endmembers.shape[0]):
            if Q[em_idx] > ALLOWED_NET_CHARGE:
                charge_positive_endmember_idxs.append(em_idx)
            elif Q[em_idx] < -ALLOWED_NET_CHARGE:
                charge_negative_endmember_idxs.append(em_idx)
            else:
                charge_neutral_endmember_idxs.append(em_idx)

        # Find all endmember pairs between the
        em_pts = [endmembers[em_idx] for em_idx in charge_neutral_endmember_idxs]
        for pos_em_idx, neg_em_idx in itertools.product(charge_positive_endmember_idxs, charge_negative_endmember_idxs):
            # Solve equation: Q_{pos}*x + Q_{neg}(1-x) = 0
            x = - Q[neg_em_idx] / (Q[pos_em_idx] - Q[neg_em_idx])
            em_pts.append(endmembers[pos_em_idx] * x + endmembers[neg_em_idx] * (1-x))

        if len(em_pts) == 0:
            # There are no endmembers of linear combination endmembers pairs that can charge balance.
            # This phase cannot form. Return a size zero array of the correct shape
            return np.full((0, sum(sublattice_dof)), np.nan)

        # Charge neutral endmembers and mixed pseudo-endmembers
        points = np.asarray(em_pts)

    line_points = pdens if fixed_grid is True else int(fixed_grid)
    if line_points > 0 and not linearly_constrained_space:
        # Sample along the edges of the endmembers
        # These constitution space edges are often the equilibrium points!
        em_pairs = list(itertools.combinations(points, 2))[:MAX_ENDMEMBER_PAIRS]
        if len(em_pairs) > 0:
            lingrid = _line_positions(int(min(line_points, MAX_EXTRA_POINTS/len(em_pairs))), fixed_grid is True)
            extra_points = [first_em * lingrid[np.newaxis].T +
                            second_em * lingrid[::-1][np.newaxis].T
                            for first_em, second_em in em_pairs]
            points = np.concatenate(list(itertools.chain([points], extra_points)))
    # Sample composition space for more points
    if sum(sublattice_dof) > len(sublattice_dof):
        if linearly_constrained_space:
            model_constraints = model.get_internal_constraints()
            constraint_jac, constraint_rhs = _jacobian_from_constraints(
                model_constraints + list(phase_local_conditions.values()), model.site_fractions)
            num_points = (pdens ** 2) * (constraint_jac.shape[1] - constraint_jac.shape[0])
            num_points = min(num_points, MAX_EXTRA_POINTS)
            try:
                extra_points = sample(num_points, np.full(constraint_jac.shape[1], MIN_SITE_FRACTION),
                                      np.ones(constraint_jac.shape[1]), A2=constraint_jac, b2=constraint_rhs)
            except ValueError:
                return np.full((num_points, constraint_jac.shape[1]), np.nan)
            if (len(phase_local_conditions.keys()) > 0):
                points = extra_points
            else:
                # Avoid adding redundant points for the charge-constrained case
                if charge_constrained_space and extra_points.shape[-2] == 1:
                    # Zero degrees of freedom in the sampler, this is probably a redundant point
                    pass
                else:
                    points = np.concatenate((points, extra_points))
            if points.shape[0] > 0:
                assert np.max(np.abs(constraint_jac.dot(points.T).T - constraint_rhs)) < 1e-6
            else:
                # No feasible points; return array of nan to preserve shape
                return np.full((num_points, constraint_jac.shape[1]), np.nan)
        else:
            points = np.concatenate((points, sampler(sublattice_dof, pdof=pdens)))

    # Filter out nan's that may have slipped in if we sampled too high a vacancy concentration
    # Issues with this appear to be platform-dependent
    points = points[~np.isnan(points).any(axis=-1)]
    # Ensure that points has the correct dimensions and dtype
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    return points


def _phase_points(mod, phase_records, phase_local_conditions, sampler, fixed_grid, pdens):
    """
    Site fractions of the configurations of a phase (_sample_phase_constitution), with leading dimensions for the values
    of the phase-local conditions, a dict of each condition to its values.
    """
    plc_shape = tuple(len(values) for values in phase_local_conditions.values())
    collected_points_arrays = []
    for index in np.ndindex(plc_shape):
        if len(index) == 0:
            break
        # The values of the phase-local conditions of this phase at the index
        cur_phase_local_conditions = {key: values[idx] for idx, (key, values) in zip(index, phase_local_conditions.items())
                                      if key.phase_name == mod.phase_name}
        constraints = phase_local_constraints(mod, cur_phase_local_conditions, phase_records)
        collected_points_arrays.append(_sample_phase_constitution(mod, sampler, fixed_grid, pdens, constraints))
    if len(collected_points_arrays) == 0:
        return _sample_phase_constitution(mod, sampler, fixed_grid, pdens, {})
    # Assumes all points arrays for this phase will be the same shape (no zero-solutions)
    return np.array(collected_points_arrays).reshape(plc_shape + collected_points_arrays[0].shape)


def starting_grids(models, phase_records, conditions, calc_opts=None):
    """
    The grids of the starting points of an equilibrium calculation under the conditions, a dict of each condition to its
    values. The grids are by the index of the values of the phase-local conditions, then of the state variables, each in
    the order of their names. calc_opts are the options 'pdens', 'points', 'sampler' and 'grid_points' of calculate,
    with the defaults of an equilibrium calculation.
    """
    calc_opts = dict(calc_opts or {})
    pdens_dict = unpack_kwarg(calc_opts.pop('pdens', STARTING_GRID_DENSITY), default_arg=STARTING_GRID_DENSITY)
    points_dict = unpack_kwarg(calc_opts.pop('points', None), default_arg=None)
    sampler_dict = unpack_kwarg(calc_opts.pop('sampler', None), default_arg=None)
    fixedgrid_dict = unpack_kwarg(calc_opts.pop('grid_points', STARTING_GRID_LINE_POINTS),
                                  default_arg=STARTING_GRID_LINE_POINTS)
    phase_local_conditions = {key: unpack_condition(value) for key, value in sorted(conditions.items(), key=str)
                              if getattr(key, 'phase_name', None) is not None}
    state_variables = [statevar for statevar in phase_records.state_variables if statevar in conditions]
    if len(state_variables) < len(phase_records.state_variables):
        raise ConditionError(f'The starting grid needs the state variables {phase_records.state_variables} as conditions')
    if len(phase_records.keys()) == 0:
        raise ConditionError('None of the phases of the calculation are active')
    plc_shape = tuple(len(values) for values in phase_local_conditions.values())
    phase_points = {name: points_dict[name] if points_dict[name] is not None else
                    _phase_points(models[name], phase_records, phase_local_conditions,
                                  sampler_dict[name] or point_sample, fixedgrid_dict[name], pdens_dict[name])
                    for name in sorted(phase_records.keys())}
    grids = {}
    for plc_index in np.ndindex(plc_shape):
        configurations = {}
        for name, points in phase_points.items():
            points = np.atleast_2d(points)
            configurations[name] = points[plc_index] if points.ndim > 2 else points
        base = Grid(phase_records, configurations)
        statevar_values = [np.atleast_1d(conditions[statevar]) for statevar in state_variables]
        for statevar_index in np.ndindex(tuple(len(values) for values in statevar_values)):
            grids[plc_index + statevar_index] = base.at([values[idx] for idx, values in zip(statevar_index,
                                                                                            statevar_values)])
    return grids


def _repeated(array, shape):
    "The array broadcast to the shape (a read-only view), or the array itself if it has that shape."
    return array if array.shape == shape else broadcast_to(array, shape)


def _concatenate(arrays, axis):
    "np.concatenate that does not copy along the axes where every array only repeats itself (see _repeated)."
    repeated = [ax for ax in range(arrays[0].ndim) if ax != axis and all(a.strides[ax] == 0 for a in arrays)]
    once = tuple(slice(0, 1) if ax in repeated else slice(None) for ax in range(arrays[0].ndim))
    out = np.concatenate([a[once] for a in arrays], axis=axis)
    return _repeated(out, tuple(arrays[0].shape[ax] if ax in repeated else n for ax, n in enumerate(out.shape)))


def _compute_phase_values(components, statevar_dict, str_phase_local_conditions,
                          points, phase_record, output, maximum_internal_dof, broadcast=True,
                          parameters=None, fake_points=False,
                          largest_energy=None):
    """
    Calculate output values for a particular phase.

    Parameters
    ----------
    components : list
        Names of components to consider in the calculation.
    statevar_dict : OrderedDict {str -> float or sequence}
        Mapping of state variables to desired values. This will broadcast if necessary.
    str_phase_local_conditions : OrderedDict[str, sequence]
        Phase-local conditions array, which are the leading dimensions of `points`, by construction.
    points : ndarray
        Inputs to 'func', except state variables. Columns should be in 'variables' order.
    phase_record : PhaseRecord
        Contains callable for energy and phase metadata.
    output : string
        Desired name of the output result in the Dataset.
    maximum_internal_dof : int
        Largest number of internal degrees of freedom of any phase. This is used
        to guarantee different phase's Datasets can be concatenated.
    broadcast : bool
        If True, broadcast state variables against each other to create a grid.
        If False, assume state variables are given as equal-length lists (or single-valued).
    parameters : OrderedDict {str -> float or sequence}, optional
        Maps SymEngine symbols to a scalar or 1-D array. The arrays must be equal length.
        The corresponding PhaseRecord must have been initialized with the same parameters.
    fake_points : bool, optional (Default: False)
        If True, the first few points of the output surface will be fictitious
        points used to define an equilibrium hyperplane guaranteed to be above
        all the other points. This is used for convex hull computations.

    Returns
    -------
    Dataset of the output attribute as a function of state variables

    Examples
    --------
    None yet.
    """
    if len(statevar_dict) != phase_record.num_statevars:
        raise ValueError(f'The functions of {phase_record.phase_name} take the state variables '
                         f'{phase_record.state_variables}, got {list(statevar_dict)}')
    plc_shape = tuple(len(x) for x in str_phase_local_conditions.values())
    if points.size == 0:
        # np.atleast_2d makes a (1, N) array even if its size is zero, so an array of no points gets the shape (0, N)
        points = points.reshape(points.shape[:-2] + (0, points.shape[-1],))
    if broadcast:
        # Each point at each combination of the state variables. Only the output depends on the state variables. The
        # compositions, site fractions and phase names are computed once and repeat along the axes of the state
        # variables.
        statevar_shape = tuple(len(np.atleast_1d(x)) for x in statevar_dict.values())
        leading = np.array(list(itertools.product(*map(np.atleast_1d, statevar_dict.values()))), dtype=np.float64)
        points = np.expand_dims(points, axis=tuple(range(len(plc_shape), len(plc_shape) + len(statevar_shape))))
        statevars = [np.full(points[..., 0].size, x) for x in leading[0]]
    else:
        statevar_shape = ()
        leading = np.empty((1, 0))
        statevars = list(np.atleast_1d(x) for x in statevar_dict.values())
        statevars_ = []
        for statevar in statevars:
            if (len(statevar) != len(points)) and (len(statevar) == 1):
                statevar = np.repeat(statevar, len(points))
            if (len(statevar) != len(points)) and (len(statevar) != 1):
                raise ValueError('Length of state variable list and number of given points must be equal when '
                                 'broadcast=False.')
            statevars_.append(statevar)
        statevars = statevars_
    pure_elements = [list(x.constituents.keys()) for x in components]
    pure_elements = sorted(set([el.upper() for constituents in pure_elements for el in constituents]))
    pure_elements = [x for x in pure_elements if x != 'VA']
    param_symbols, parameter_array = extract_parameters(parameters)
    parameter_array_length = parameter_array.shape[0]
    max_tieline_vertices = len(pure_elements)
    # One row of degrees of freedom for each point, at the first of the state variables if they are broadcast
    pts = points.reshape(-1, points.shape[-1])
    dof = np.ascontiguousarray(np.concatenate((np.array(statevars, dtype=np.float64).T, pts), axis=1))
    phase_compositions = np.zeros((dof.shape[0], len(pure_elements)))
    phase_record.mole_fractions_2d(phase_compositions, dof)
    phase_compositions = phase_compositions.reshape(points.shape[:-1] + (len(pure_elements),))

    parameter_rows = parameter_array if parameter_array_length > 0 else np.atleast_2d(phase_record.parameters)
    phase_output = np.zeros((leading.shape[0], dof.shape[0], parameter_rows.shape[0]))
    phase_record.prop_grid(phase_output, leading, np.ascontiguousarray(pts) if broadcast else dof, parameter_rows,
                           output.encode('utf-8'))
    # From (state variables, phase-local conditions, points) to the order of the dimensions of the result
    phase_output = phase_output.reshape(statevar_shape + plc_shape + (-1, parameter_rows.shape[0]))
    phase_output = np.ascontiguousarray(np.moveaxis(phase_output, range(len(statevar_shape), len(statevar_shape) + len(plc_shape)),
                                                    range(len(plc_shape))))
    if parameter_array_length <= 1:
        phase_output = phase_output[..., 0]

    phase_names = np.full(points.shape[:-1], phase_record.phase_name, dtype='U' + str(len(phase_record.phase_name)))
    # Site fractions with as many columns as the phase with the most, so that the phases can be concatenated
    num_fake_points = max_tieline_vertices if fake_points else 0
    expanded_points = np.full(points.shape[:-2] + (num_fake_points + points.shape[-2], maximum_internal_dof), np.nan)
    expanded_points[..., num_fake_points:, :points.shape[-1]] = points
    if fake_points:
        output_shape = plc_shape + statevar_shape + (max_tieline_vertices,)
        if parameter_array_length > 1:
            output_shape = output_shape + (parameter_array_length,)
            concat_axis = -2
        else:
            concat_axis = -1
        phase_output = np.concatenate((broadcast_to(largest_energy, output_shape), phase_output), axis=concat_axis)
        phase_names = np.concatenate((broadcast_to('_FAKE_', points.shape[:-2] + (max_tieline_vertices,)), phase_names), axis=-1)
        phase_compositions = np.concatenate((np.broadcast_to(np.eye(len(pure_elements)), points.shape[:-2] + (max_tieline_vertices, len(pure_elements))), phase_compositions), axis=-2)
    phase_compositions, phase_names, expanded_points = (
        _repeated(array, plc_shape + statevar_shape + array.shape[len(plc_shape) + len(statevar_shape):])
        for array in (phase_compositions, phase_names, expanded_points))

    coordinate_dict = {'component': pure_elements}
    if broadcast:
        coordinate_dict.update({key: np.atleast_1d(value) for key, value in statevar_dict.items()})
        output_columns = list(str_phase_local_conditions.keys()) + [str(x) for x in statevar_dict.keys()] + ['points']
    else:
        output_columns = ['points']
    if parameter_array_length > 1:
        parameter_column = ['samples']
        coordinate_dict['param_symbols'] = [str(x) for x in param_symbols]
    else:
        parameter_column = []
    data_arrays = {'X': (output_columns + ['component'], phase_compositions),
                   'Phase': (output_columns, phase_names),
                   'Y': (output_columns + ['internal_dof'], expanded_points),
                   output: (['dim_'+str(i) for i in range(len(phase_output.shape) - (len(output_columns)+len(parameter_column)))] + output_columns + parameter_column, phase_output)
                   }
    if not broadcast:
        # Add state variables as data variables rather than as coordinates
        for sym, vals in zip(statevar_dict.keys(), statevars):
            data_arrays.update({sym: (output_columns, vals)})
    if parameter_array_length > 1:
        data_arrays['param_values'] = (['samples', 'param_symbols'], parameter_array)
    return LightDataset(data_arrays, coords=coordinate_dict)


def calculate(dbf, comps, phases, mode=None, output='GM', fake_points=False, broadcast=True, parameters=None, to_xarray=True, phase_records=None, conditions=None, **kwargs):
    """
    Sample the property surface of 'output' containing the specified
    components and phases. Model parameters are taken from 'dbf' and any
    state variables (T, P, etc.) can be specified as keyword arguments.

    Parameters
    ----------
    dbf : Database
        Thermodynamic database containing the relevant parameters.
    comps : str or sequence
        Names of components to consider in the calculation.
    phases : str or sequence
        Names of phases to consider in the calculation.
    mode : string, optional
        See 'make_callable' docstring for details.
    output : string, optional
        Model attribute to sample.
    fake_points : bool, optional (Default: False)
        If True, the first few points of the output surface will be fictitious
        points used to define an equilibrium hyperplane guaranteed to be above
        all the other points. This is used for convex hull computations.
    broadcast : bool, optional
        If True, broadcast given state variable lists against each other to create a grid.
        If False, assume state variables are given as equal-length lists.
    points : ndarray or a dict of phase names to ndarray, optional
        Columns of ndarrays must be internal degrees of freedom (site fractions), sorted.
        If this is not specified, points will be generated automatically.
    pdens : int, a dict of phase names to int, or a seq of both, optional
        Number of points to sample per degree of freedom.
        Default: 2000; Default when called from equilibrium(): 500
    model : Model, a dict of phase names to Model, or a seq of both, optional
        Model class to use for each phase.
    sampler : callable, a dict of phase names to callable, or a seq of both, optional
        Function to sample phase constitution space.
        Must have same signature as 'pycalphad.core.utils.point_sample'
    grid_points : bool or int, a dict of phase names to bool or int, or a seq of both, optional (Default: True)
        Whether to add evenly spaced points between end-members, or the number of points between two end-members.
        With True, the number of points between two end-members is 'pdens'
    parameters : dict, optional
        Maps SymEngine Symbol to numbers, for overriding the values of parameters in the Database.
    phase_records : Optional[Mapping[str, PhaseRecord]]
        Mapping of phase names to PhaseRecord objects. Must include all active phases.
        The `model` argument must be a mapping of phase names to instances of Model
        objects. Callers must take care that the PhaseRecord objects were created with
        the same `output` as passed to `calculate`.
    conditions : OrderedDict
        Mapping of StateVariables to conditions. Must contain state variables and phase-local conditions only.

    Returns
    -------
    Dataset of the sampled attribute as a function of state variables

    Examples
    --------
    None yet.
    """
    # Here we check for any keyword arguments that are special, i.e.,
    # there may be keyword arguments that aren't state variables
    pdens_dict = unpack_kwarg(kwargs.pop('pdens', 2000), default_arg=2000)
    points_dict = unpack_kwarg(kwargs.pop('points', None), default_arg=None)
    callables = kwargs.pop('callables', {})
    sampler_dict = unpack_kwarg(kwargs.pop('sampler', None), default_arg=None)
    fixedgrid_dict = unpack_kwarg(kwargs.pop('grid_points', True), default_arg=True)
    model = kwargs.pop('model', None)
    conditions = conditions or OrderedDict()
    parameters = parameters or dict()
    if isinstance(parameters, dict):
        parameters = OrderedDict(sorted(parameters.items(), key=str))
    if isinstance(phases, str):
        phases = [phases]
    if isinstance(comps, (str, v.Species, v.Component)):
        comps = [comps]
    components = v.unpack_components(comps, dbf)
    comps = sorted(unpack_species(dbf, comps))
    if points_dict is None and broadcast is False:
        raise ValueError('The \'points\' keyword argument must be specified if broadcast=False is also given.')
    nonvacant_components = [x for x in sorted(comps) if x.number_of_atoms > 0]
    nonvacant_elements = get_pure_elements(dbf, comps)

    all_phase_data = []
    largest_energy = FICTITIOUS_ENERGY

    # Consider only the active phases
    list_of_possible_phases = filter_phases(dbf, comps)
    if len(list_of_possible_phases) == 0:
        raise ConditionError('There are no phases in the Database that can be active with components {0}'.format(comps))
    active_phases = filter_phases(dbf, comps, phases)
    if len(active_phases) == 0:
        raise ConditionError('None of the passed phases ({0}) are active. List of possible phases: {1}.'.format(phases, list_of_possible_phases))

    if isinstance(output, (list, tuple, set)):
        raise NotImplementedError('Only one property can be specified in calculate() at a time')
    output = output if output is not None else 'GM'

    # TODO: conditions dict of StateVariable instances should become part of the calculate API
    statevar_strings = [sv for sv in kwargs.keys() if getattr(v, sv) is not None]
    # If we don't do this, sympy will get confused during substitution
    statevar_dict = dict((getattr(v, key), unpack_condition(value)) for key, value in kwargs.items() if key in statevar_strings)
    # Sort after default state variable check to fix gh-116
    statevar_dict = OrderedDict(sorted(statevar_dict.items(), key=lambda x: str(x[0])))
    str_statevar_dict = OrderedDict((str(key), unpack_condition(value)) for (key, value) in statevar_dict.items())

    # Build phase records if they weren't passed
    if phase_records is None:
        models = instantiate_models(dbf, comps, active_phases, model=model, parameters=parameters)
        phase_records = PhaseRecordFactory(dbf, components, statevar_dict, models, parameters=parameters)
    else:
        # phase_records were provided, instantiated models must also be provided by the caller
        models = model
        if not isinstance(models, Mapping):
            raise ValueError("A dictionary of instantiated models must be passed to `equilibrium` with the `model` argument if the `phase_records` argument is used.")
        active_phases_without_models = [name for name in active_phases if not isinstance(models.get(name), Model)]
        if len(active_phases_without_models) > 0:
            raise ValueError(f"model must contain a Model instance for every active phase. Missing Model objects for {sorted(active_phases_without_models)}")

    # Restrict the state-variable columns to exactly the potentials the callables were compiled against (P, T)
    required_statevars = {str(sv) for sv in phase_records.state_variables}
    statevar_dict = OrderedDict((k, val) for k, val in statevar_dict.items()
                                if str(k) in required_statevars)
    str_statevar_dict = OrderedDict((str(k), val) for k, val in statevar_dict.items())

    # Every state variable the phase records were compiled against must have a
    # value. The compiled property functions take `phase_records.state_variables + site_fractions`
    # as input, but `calculate()` builds the dof's state-variable columns from
    # `statevar_dict`. If a Model requires a potential (e.g. T or P) that the
    # caller of `calcuate()` did not provide, the dof would be have a different
    # shape than the compiled function expects and the function would read past
    # the end of the dof buffer. We fail loudly in that case.
    supplied_statevars = {str(sv) for sv in statevar_dict.keys()}
    missing_statevars = sorted(required_statevars - supplied_statevars)
    if missing_statevars:
        raise ConditionError(
            f"The following state variable(s) are required by the Model(s) for the active "
            f"phases but were not specified: {missing_statevars}. Specify them as keyword "
            f"arguments to calculate(), e.g. calculate(..., T=300)."
        )

    maximum_internal_dof = max(len(models[phase_name].site_fractions) for phase_name in active_phases)

    phase_local_conditions = {key: unpack_condition(value)
                                  for key, value in sorted(conditions.items(), key=lambda x: str(x[0]))
                                  if isinstance(key, v.StateVariable) and hasattr(key, 'phase_name')}
    str_phase_local_conditions = {str(k): v for k, v in phase_local_conditions.items()}

    for phase_name in sorted(active_phases):
        mod = models[phase_name]
        phase_record = phase_records[phase_name]
        points = points_dict[phase_name]
        if points is None:
            points = _phase_points(mod, phase_records, phase_local_conditions, sampler_dict[phase_name] or point_sample,
                                   fixedgrid_dict[phase_name], pdens_dict[phase_name])
        points = np.atleast_2d(points)

        fp = fake_points and (phase_name == sorted(active_phases)[0])
        phase_ds = _compute_phase_values(nonvacant_components, str_statevar_dict, str_phase_local_conditions,
                                         points, phase_record, output,
                                         maximum_internal_dof, broadcast=broadcast, parameters=parameters,
                                         largest_energy=float(largest_energy), fake_points=fp)
        if phase_ds[output].size == 0:
            warnings.warn(f"No valid points found for phase {phase_name}. This can be caused by the point samplers failing to produce feasible points with the given conditions ({conditions}) and state variables ({statevar_dict}).")
        all_phase_data.append(phase_ds)

    fp_offset = len(nonvacant_elements) if fake_points else 0
    running_total = [fp_offset] + list(np.cumsum([phase_ds['X'].shape[-2] for phase_ds in all_phase_data]))
    islice_by_phase = {phase_name: slice(running_total[phase_idx], running_total[phase_idx+1], None)
                       for phase_idx, phase_name in enumerate(sorted(active_phases))}
    # speedup for single-phase case (found by profiling)
    if len(all_phase_data) > 1:
        concatenated_coords = all_phase_data[0].coords

        data_vars = all_phase_data[0].data_vars
        concatenated_data_vars = {}
        for var in data_vars.keys():
            data_coords = data_vars[var][0]
            points_idx = data_coords.index('points')  # concatenation axis
            arrs = []
            for phase_data in all_phase_data:
                arrs.append(getattr(phase_data, var))
            concat_data = _concatenate(arrs, points_idx)
            concatenated_data_vars[var] = (data_coords, concat_data)
        final_ds = LightDataset(data_vars=concatenated_data_vars, coords=concatenated_coords)
    else:
        final_ds = all_phase_data[0]
    final_ds.attrs['phase_indices'] = islice_by_phase
    if final_ds[output].size == 0:
        raise ConditionError(f"No valid points found in any of the active phases ({active_phases}). This can be caused by the point samplers failing to produce feasible points with the given conditions ({conditions}) and state variables ({statevar_dict}).")
    if to_xarray:
        # The Dataset gets arrays of its own, not read-only views that repeat along the state variables
        for var, (dims, values) in final_ds.data_vars.items():
            final_ds.data_vars[var] = (dims, np.require(values, requirements='W'))
        return final_ds.get_dataset()
    else:
        return final_ds
