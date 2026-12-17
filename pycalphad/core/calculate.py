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
from pycalphad.core.light_dataset import LightDataset
from pycalphad.core.condition_rows import phase_conditions
from pycalphad.core.sampling import sample_phase_record
from pycalphad.model import Model
from pycalphad.core.utils import extract_parameters, filter_phases, instantiate_models, point_sample, \
    unpack_species, unpack_condition, unpack_kwarg
from pycalphad.core.constants import STARTING_GRID_DENSITY, STARTING_GRID_LINE_POINTS
from pycalphad.core.grid import Grid


def _phase_points(phase_records, phase_name, phase_local_conditions, sampler, fixed_grid, pdens):
    """
    Site fractions of the configurations of a phase (sampling.sample_phase_record), with leading dimensions for the
    values of the phase-local conditions, a dict of each condition to its values.
    """
    plc_shape = tuple(len(values) for values in phase_local_conditions.values())
    collected_points_arrays = []
    for index in np.ndindex(plc_shape):
        local = {key: values[idx] for idx, (key, values) in zip(index, phase_local_conditions.items())
                 if key.phase_name == phase_name}
        phase = phase_conditions(local, phase_records).get(phase_name)
        collected_points_arrays.append(sample_phase_record(phase_records[phase_name], phase, sampler, fixed_grid,
                                                           pdens))
    if len(plc_shape) == 0:
        return collected_points_arrays[0]
    # Assumes all points arrays for this phase will be the same shape (no zero-solutions)
    return np.array(collected_points_arrays).reshape(plc_shape + collected_points_arrays[0].shape)


def _read_only_copy(points):
    points = np.array(points, dtype=np.float64)
    points.flags.writeable = False
    return points


def _phase_samples(phase_records, phase_names, conditions, options, pdens, grid_points):
    """
    The phase-local conditions of the conditions, a dict of each condition to its values, and the site fractions of the
    configurations of each phase: a read-only copy of the 'points' of the options, so that a later change of the array
    of the caller does not reach a grid, else a sample (_phase_points) with the options 'pdens', 'sampler' and
    'grid_points' of calculate, whose defaults are pdens and grid_points.
    """
    pdens_dict = unpack_kwarg(options.get('pdens', pdens), default_arg=pdens)
    points_dict = unpack_kwarg(options.get('points', None), default_arg=None)
    sampler_dict = unpack_kwarg(options.get('sampler', None), default_arg=None)
    fixedgrid_dict = unpack_kwarg(options.get('grid_points', grid_points), default_arg=grid_points)
    phase_local_conditions = {key: unpack_condition(value)
                              for key, value in sorted(conditions.items(), key=lambda item: str(item[0]))
                              if getattr(key, 'phase_name', None) is not None}
    return phase_local_conditions, {name: _read_only_copy(points_dict[name]) if points_dict[name] is not None else
                                    _phase_points(phase_records, name, phase_local_conditions,
                                                  sampler_dict[name] or point_sample, fixedgrid_dict[name],
                                                  pdens_dict[name])
                                    for name in sorted(phase_names)}


def _configurations_at(phase_points, plc_index):
    "The site fractions of the configurations of each phase at the index of the values of the phase-local conditions."
    return {name: np.asarray(points)[plc_index] if np.ndim(points) > 2 else points
            for name, points in phase_points.items()}


def starting_grids(phase_records, phase_names, conditions, calc_opts):
    """
    The grids of the starting points of an equilibrium calculation of the phases under the conditions, a dict of each
    condition to its values. The grids are by the index of the values of the phase-local conditions, then of the state
    variables, each in the order of their names. calc_opts are the options 'pdens', 'points', 'sampler' and
    'grid_points' of calculate, with the defaults of an equilibrium calculation. The phase record factory, not only the
    records of the phases, keeps the grids of the last call (PhaseRecordFactory._grids), by the identities of their
    configuration arrays, with their energies by the state variables and the parameters. The samples of
    sampling.sample_phase_record are kept arrays, so a calculation under other conditions arranges and evaluates the grid
    again only where its configurations, state variables or parameters differ.
    """
    state_variables = [statevar for statevar in phase_records.state_variables if statevar in conditions]
    if len(state_variables) < len(phase_records.state_variables):
        raise ConditionError(f'The starting grid needs the state variables {phase_records.state_variables} as '
                             f'conditions')
    if len(phase_names) == 0:
        raise ConditionError('None of the phases of the calculation are active')
    phase_local_conditions, phase_points = _phase_samples(phase_records, phase_names, conditions,
                                                          calc_opts, STARTING_GRID_DENSITY,
                                                          STARTING_GRID_LINE_POINTS)
    plc_shape = tuple(len(values) for values in phase_local_conditions.values())
    grids = {}
    kept = phase_records._grids
    arranged = {}
    parameters = np.asarray(phase_records.param_values).tobytes()
    statevar_values = [np.atleast_1d(conditions[statevar]) for statevar in state_variables]
    for plc_index in np.ndindex(plc_shape):
        configurations = _configurations_at(phase_points, plc_index)
        key = tuple((name, id(points)) for name, points in configurations.items())
        base, kept_at = kept.get(key, (None, {}))
        if base is None or any(base.configurations[name] is not points for name, points in configurations.items()):
            base, kept_at = Grid(phase_records, configurations), {}
        evaluated = {}
        for statevar_index in np.ndindex(tuple(len(values) for values in statevar_values)):
            values = tuple(float(values[idx]) for idx, values in zip(statevar_index, statevar_values))
            grid = kept_at.get((values, parameters))
            grid = base.at(values) if grid is None else grid
            evaluated[(values, parameters)] = grids[plc_index + statevar_index] = grid
        arranged[key] = (base, evaluated)
    phase_records._grids = arranged
    return grids


def _repeated(array, shape):
    "The array broadcast to the shape (a read-only view), or the array itself if it has that shape."
    return array if array.shape == shape else broadcast_to(array, shape)


def _stacked(arrays):
    "The arrays along a new first axis, or the array itself if it is the only one, so that it is not copied."
    return arrays[0] if len(arrays) == 1 else np.stack(arrays)


def _sampled_dataset(phase_records, phase_points, phase_local_conditions, statevar_dict, output, broadcast, parameters):
    """
    The mole fractions (X), site fractions (Y), phase names (Phase) and output of the configurations of each phase,
    phase_points, whose leading dimensions are of the values of the phase-local conditions, one Grid for each value.
    statevar_dict and phase_local_conditions are dicts of the name of each condition to its values. With broadcast, each
    configuration is at each combination of the state variables. Without broadcast, configuration i of each phase is at
    the values i of the state variables, which can also be one value for all configurations.
    """
    plc_shape = tuple(len(values) for values in phase_local_conditions.values())
    grids = [Grid(phase_records, _configurations_at(phase_points, index)) for index in np.ndindex(plc_shape)]
    first = grids[0]
    num_elements = first.compositions.shape[1]
    param_symbols, parameter_array = extract_parameters(parameters)
    parameter_rows = parameter_array if parameter_array.shape[0] > 0 else \
        np.atleast_2d(next(iter(first.phase_records.values())).parameters)
    statevars = [np.atleast_1d(values) for values in statevar_dict.values()]
    statevar_shape = tuple(len(values) for values in statevars) if broadcast else ()
    leading = np.array(list(itertools.product(*statevars)), dtype=np.float64) if broadcast else np.empty((1, 0))
    outputs, statevar_columns = [], []
    for grid in grids:
        phase_outputs = []
        for name in grid.phase_names:
            phase_record = grid.phase_records[name]
            dof = grid.configurations[name].reshape(-1, phase_record.phase_dof)
            if not broadcast:
                if any(len(values) not in (1, len(dof)) for values in statevars):
                    raise ValueError('Length of state variable list and number of given points must be equal when '
                                     'broadcast=False.')
                columns = [np.broadcast_to(values, len(dof)) for values in statevars]
                statevar_columns.append(columns)
                dof = np.column_stack(columns + [dof])
            values = np.zeros((leading.shape[0], dof.shape[0], parameter_rows.shape[0]))
            phase_record.prop_grid(values, leading, np.ascontiguousarray(dof, dtype=np.float64), parameter_rows,
                                   output.encode('utf-8'))
            if values.size == 0:
                warnings.warn(f"No valid points found for phase {name}. This can be caused by the point samplers "
                              f"failing to produce feasible points with the given conditions and state variables.")
            phase_outputs.append(values)
        outputs.append(np.concatenate(phase_outputs, axis=1))
    num_points = first.compositions.shape[0] - num_elements
    output_values = _stacked(outputs).reshape(plc_shape + statevar_shape + (num_points, parameter_rows.shape[0]))
    if parameter_array.shape[0] <= 1:
        output_values = output_values[..., 0]
    # The configurations, their mole fractions and phases repeat along the axes of the state variables
    once = plc_shape + (1,) * len(statevar_shape)
    full = plc_shape + statevar_shape
    compositions = _stacked([grid.compositions[num_elements:] for grid in grids]).reshape(once + (num_points, -1))
    site_fractions = _stacked([grid.site_fractions[num_elements:] for grid in grids])
    phase_names = np.repeat(np.array(first.phase_names),
                            [rows.stop - rows.start for rows in first.phase_slices.values()])
    columns = ['points']
    if broadcast:
        columns = [str(key) for key in phase_local_conditions] + list(statevar_dict) + columns
    coords = {'component': list(next(iter(first.phase_records.values())).nonvacant_elements)}
    if broadcast:
        coords.update({key: np.atleast_1d(value) for key, value in statevar_dict.items()})
    data_vars = {'X': (columns + ['component'], _repeated(compositions, full + compositions.shape[-2:])),
                 'Phase': (columns, _repeated(phase_names.reshape((1,) * len(full) + (-1,)), full + (num_points,))),
                 'Y': (columns + ['internal_dof'], _repeated(site_fractions.reshape(once + site_fractions.shape[-2:]),
                                                             full + site_fractions.shape[-2:])),
                 output: (columns + (['samples'] if parameter_array.shape[0] > 1 else []), output_values)}
    if not broadcast:
        for idx, key in enumerate(statevar_dict):
            data_vars[key] = (columns, np.concatenate([columns_of_phase[idx] for columns_of_phase in statevar_columns]))
    if parameter_array.shape[0] > 1:
        coords['param_symbols'] = [str(x) for x in param_symbols]
        data_vars['param_values'] = (['samples', 'param_symbols'], parameter_array)
    dataset = LightDataset(data_vars, coords=coords)
    dataset.attrs['phase_indices'] = {name: slice(rows.start - num_elements, rows.stop - num_elements)
                                      for name, rows in first.phase_slices.items()}
    return dataset


def calculate(dbf, comps, phases, mode=None, output='GM', broadcast=True, parameters=None, to_xarray=True,
              phase_records=None, conditions=None, **kwargs):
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
    phase_records : Optional[Mapping[PhaseName, PhaseRecord]]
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
    sampling = {key: kwargs.pop(key) for key in ('pdens', 'points', 'sampler', 'grid_points') if key in kwargs}
    kwargs.pop('callables', None)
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
    species = sorted(unpack_species(dbf, comps))
    if sampling.get('points') is None and broadcast is False:
        raise ValueError('The \'points\' keyword argument must be specified if broadcast=False is also given.')

    # Consider only the active phases
    list_of_possible_phases = filter_phases(dbf, species)
    if len(list_of_possible_phases) == 0:
        raise ConditionError('There are no phases in the Database that can be active with components {0}'.format(components))
    active_phases = filter_phases(dbf, species, phases)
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
        models = instantiate_models(dbf, species, active_phases, model=model, parameters=parameters)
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

    phase_local_conditions, phase_points = _phase_samples(phase_records, active_phases, conditions, sampling, 2000,
                                                          True)
    final_ds = _sampled_dataset(phase_records, phase_points, phase_local_conditions, str_statevar_dict, output,
                                broadcast, parameters)
    if final_ds[output].size == 0:
        raise ConditionError(f"No valid points found in any of the active phases ({active_phases}). This can be caused by the point samplers failing to produce feasible points with the given conditions ({conditions}) and state variables ({statevar_dict}).")
    if to_xarray:
        # The Dataset gets arrays of its own, not read-only views that repeat along the state variables
        for var, (dims, values) in final_ds.data_vars.items():
            final_ds.data_vars[var] = (dims, np.require(values, requirements='W'))
        return final_ds.get_dataset()
    else:
        return final_ds
