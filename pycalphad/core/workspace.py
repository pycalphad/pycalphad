import warnings
import weakref
from collections import OrderedDict, Counter, defaultdict
from copy import copy
from typing import Optional, TypeVar, Union

import numpy as np
from symengine import Basic
from runtype import isa
from runtype.pytypes import Dict, List, Sequence, SumType, Mapping, NoneType

from pycalphad.property_framework.computed_property import JanssonDerivative, LinearCombination
import pycalphad.variables as v
from pycalphad.core.utils import unpack_species, unpack_condition, unpack_phases, filter_phases, instantiate_models
from pycalphad.core.calculate import starting_grids
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.constants import MIN_FRACTION_CONDITION, MIN_PHASE_AMOUNT
from pycalphad.core.global_minimization import global_equilibria
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.light_dataset import LightDataset
from pycalphad.model import Model
from pycalphad.io.database import Database
from pycalphad.variables import Species, StateVariable
from pycalphad.core.conditions import Conditions, ConditionError
from pycalphad.property_framework import ComputableProperty, as_property
from pycalphad.property_framework.units import as_quantity, Q_, to_display_units



def _adjust_conditions(conds) -> OrderedDict[StateVariable, List[float]]:
    "Adjust conditions values to be in the implementation units of the quantity, and within the numerical limit of the solver."
    new_conds = OrderedDict()
    minimum_composition = MIN_FRACTION_CONDITION
    for key, value in sorted(conds.items(), key=str):
        key = as_property(key)
        # If conditions have units, convert to impl units and strip them
        if isinstance(value, Q_):
            value = value.to(key.implementation_units).magnitude
        if isinstance(key, v.MoleFraction):
            vals = unpack_condition(value)
            # "Zero" composition is a common pattern. Do not warn for that case.
            if np.any(np.logical_and(np.asarray(vals) < minimum_composition, np.asarray(vals) > 0)):
                warnings.warn(
                    f"Some specified compositions are below the minimum allowed composition of {minimum_composition}.")
            new_conds[key] = [min(max(val, minimum_composition), 1-minimum_composition) for val in vals]
        else:
            new_conds[key] = unpack_condition(value)
        if getattr(key, 'display_units', '') != '':
            new_conds[key] = Q_(new_conds[key], units=key.display_units).to(key.implementation_units)
    return new_conds

def _equilibrium_dataset(conditions, phase_record_factory) -> LightDataset:
    """
    The dataset of the equilibria at each point of the conditions, a dict of each condition to its values, with room for
    the composition sets of the Gibbs phase rule at each point. Every condition on the system together fixes the amount
    of each element, and one of them is on an amount, because fractions and chemical potentials do not set the size of
    the system.
    """
    from pycalphad import __version__ as pycalphad_version
    phase_names = sorted(phase_record_factory.keys())
    nonvacant_elements = list(phase_record_factory.nonvacant_elements)
    of_system = [cond for cond in conditions if getattr(cond, 'phase_name', None) is None
                 and isinstance(cond, (v.MolesRatio, v.ChemicalPotential, LinearCombination))]
    if not any(isinstance(cond, v.Moles) for cond in of_system):
        raise ConditionError(
            'At least one extensive condition fixing the system size must be specified '
            '(e.g. v.N or v.Moles(component)); only intensive conditions were given.')
    if len(of_system) != len(nonvacant_elements):
        raise ValueError('Number of degrees of freedom is not zero')
    if any(cond not in phase_record_factory.state_variables and
           not isinstance(cond, (v.MolesRatio, v.SiteFraction, LinearCombination, v.ChemicalPotential))
           for cond in conditions):
        raise NotImplementedError('Conditions not yet supported')
    coords = OrderedDict((str(key), value) for key, value in conditions.items())
    shape = tuple(len(value) for value in coords.values())
    dims = list(coords.keys())
    # One more vertex than elements for the composition sets of an invariant reaction
    num_vertices = len(nonvacant_elements) + 1
    max_dof = max(phase_record_factory[name].phase_dof for name in phase_names)
    coords['vertex'] = np.arange(num_vertices)
    coords['component'] = nonvacant_elements
    data_vars = {'NP': (dims + ['vertex'], np.empty(shape + (num_vertices,))),
                 'GM': (dims, np.empty(shape)),
                 'MU': (dims + ['component'], np.empty(shape + (len(nonvacant_elements),))),
                 'X': (dims + ['vertex', 'component'], np.empty(shape + (num_vertices, len(nonvacant_elements)))),
                 'Y': (dims + ['vertex', 'internal_dof'], np.empty(shape + (num_vertices, max_dof))),
                 'Phase': (dims + ['vertex'], np.full(shape + (num_vertices,), '',
                                                      dtype='U%s' % max(max(len(name) for name in phase_names), 6)))}
    return LightDataset(data_vars, coords=coords, attrs={'engine': 'pycalphad %s' % pycalphad_version})


def _write_equilibrium(properties: LightDataset, index: tuple, equilibrium, verbose: bool) -> None:
    """
    Write the composition sets of an equilibrium that have an amount, and its chemical potentials, at `index`, or NaN
    if the equilibrium did not converge.
    """
    properties.Phase[index] = ''
    for values in (properties.MU, properties.NP, properties.X, properties.Y, properties.GM):
        values[index] = np.nan
    if not equilibrium.converged:
        return
    composition_sets = equilibrium.composition_sets
    system_amount = sum(compset.NP for compset in composition_sets)
    composition_sets = [compset for compset in composition_sets if compset.NP > MIN_PHASE_AMOUNT * system_amount]
    if verbose:
        print('Composition Sets', composition_sets)
    properties.MU[index] = equilibrium.chemical_potentials
    properties.GM[index] = 0
    for phase_idx, compset in enumerate(composition_sets):
        num_statevars = compset.phase_record.num_statevars
        properties.Phase[index + np.index_exp[phase_idx]] = compset.phase_record.phase_name
        properties.NP[index + np.index_exp[phase_idx]] = compset.NP
        properties.Y[index + np.index_exp[phase_idx, :compset.phase_record.phase_dof]] = compset.dof[num_statevars:]
        properties.X[index + np.index_exp[phase_idx, :]] = compset.X
        properties.GM[index] += compset.NP * compset.energy / system_amount


class ComponentList:
    @classmethod
    def cast_from(cls, s: Sequence[SumType([str, v.Component])]) -> "ComponentList":
        # no Database, so we don't get Species lookup support here, it's implemented in ComponentsField
        return v.unpack_components(s)

class ConstituentsList:
    @classmethod
    def cast_from(cls, s: Sequence) -> "ConstituentsList":
        return sorted(Species.cast_from(x) for x in s)

class PhaseList:
    @classmethod
    def cast_from(cls, s: SumType([str, Sequence[str]])) -> "PhaseList":
        if isinstance(s, str):
            s = [s]
        return sorted(PhaseName.cast_from(x) for x in s)

class PhaseName:
    @classmethod
    def cast_from(cls, s: str) -> "PhaseName":
        return s.upper()

class ConditionValue:
    @classmethod
    def cast_from(cls, value: SumType([float, Sequence[float]])) -> "ConditionValue":
        return unpack_condition(value)

class ConditionKey:
    @classmethod
    def cast_from(cls, key: SumType([str, StateVariable])) -> "ConditionKey":
        return as_property(key)

class TypedField:
    """
    A descriptor for managing attributes with specific types in a class, supporting automatic type coercion and default values.
    This class is designed to be used in scenarios (like `Workspace`) where one needs to implement an observer pattern. It enables the tracking of changes in attribute values and notifies dependent attributes of any updates.
    """

    def __init__(self, default_factory=None, depends_on=None):
        """
        Attributes
        ----------
        default_factory : callable, optional
            A callable that returns the default value of the attribute when no initial value is provided.
        depends_on : list of str, optional
            A list of attribute names, from the parent object, that the current attribute depends on. Changes to these attributes will trigger updates to the current attribute.
        """
        self.default_factory = default_factory
        self.depends_on = depends_on

    def __set_name__(self, owner, name):
        "Initializes the attribute, determining its private and public names and registering dependency callbacks if necessary."
        self.type = owner.__annotations__.get(name, None)
        self.public_name = name
        self.private_name = '_' + name
        if self.depends_on is not None:
            for dependency in self.depends_on:
                owner._callbacks[dependency].append(self.on_dependency_update)

    def __set__(self, obj, value):
        "Sets the value of the attribute in an object, handling type coercion via the `cast_from` method if the direct assignment isn't possible. It raises `TypeError` if coercion fails."
        if (self.type != NoneType) and not isa(value, self.type) and value is not None:
            value = self.type.cast_from(value)
        elif value is None and self.default_factory is not None:
            value = self.default_factory(obj)
        oldval = getattr(obj, self.private_name, None)
        setattr(obj, self.private_name, value)
        for cb in obj._callbacks[self.public_name]:
            cb(obj, self.public_name, oldval, value)

    def __get__(self, obj, objtype=None):
        "Retrieves the value of the attribute, initializing it with default_factory if it hasn't been set before."
        if not hasattr(obj, self.private_name):
            if self.default_factory is not None:
                default_value = self.default_factory(obj)
                setattr(obj, self.private_name, default_value)
        return getattr(obj, self.private_name)

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        "A callback method that can be overridden to define custom behavior when a dependent attribute is updated."
        if obj._suspend_dependency_updates:
            return

class ComponentsField(TypedField):
    def __init__(self, depends_on=None):
        get_pure_element_components = lambda obj: v.unpack_components(sorted(x for x in obj.database.elements if x != '/-'), obj.database)
        super().__init__(default_factory=get_pure_element_components, depends_on=depends_on)

    def __set__(self, obj, value):
        comps = sorted(v.unpack_components(value, obj.database))
        super().__set__(obj, comps)

    def __get__(self, obj, objtype=None):
        getobj = super().__get__(obj, objtype=objtype)
        return sorted(v.unpack_components(getobj, obj.database))

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        self.__set__(obj, self.default_factory(obj))

class ConstituentsField(TypedField):
    def __init__(self, depends_on=None):
        super().__init__(default_factory=lambda obj: unpack_species(obj.database, sorted(x.name for x in obj.database.species if x.name != '/-')),
                         depends_on=depends_on)
    def __set__(self, obj, value):
        constituents = sorted(unpack_species(obj.database, value))
        super().__set__(obj, constituents)

    def __get__(self, obj, objtype=None):
        getobj = super().__get__(obj, objtype=objtype)
        return sorted(unpack_species(obj.database, getobj))

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        self.__set__(obj, unpack_species(obj.database, obj.components))

class PhasesField(TypedField):
    def __init__(self, depends_on=None):
        super().__init__(default_factory=lambda obj: filter_phases(obj.database, obj.components),
                         depends_on=depends_on)
        # The phases that are valid for the database and the components of each object, until one of them changes
        self.valid_phases = weakref.WeakKeyDictionary()

    def __set__(self, obj, value):
        phases = sorted(unpack_phases(value))
        self.valid_phases.pop(obj, None)
        super().__set__(obj, phases)

    def __get__(self, obj, objtype=None):
        getobj = super().__get__(obj, objtype=objtype)
        if obj not in self.valid_phases:
            self.valid_phases[obj] = filter_phases(obj.database, obj.components, getobj)
        return list(self.valid_phases[obj])

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        self.valid_phases.pop(obj, None)

class DictField(TypedField):
    def get_proxy(self, obj):
        class DictProxy:
            @staticmethod
            def unwrap():
                return TypedField.__get__(self, obj)
            def __getattr__(pxy, name):
                getobj = TypedField.__get__(self, obj)
                if getobj == pxy:
                    raise ValueError('Proxy object points to itself')
                return getattr(getobj, name)
            def __getitem__(pxy, item):
                return TypedField.__get__(self, obj).get(item)
            def __iter__(pxy):
                return TypedField.__get__(self, obj).__iter__()
            def __setitem__(pxy, item, value):
                # we are careful not to mutate the original, by making a copy; if we don't, it will break cache invalidation
                conds = copy(TypedField.__get__(self, obj))
                conds[item] = value
                self.__set__(obj, conds)
            def update(pxy, new_conds):
                # we are careful not to mutate the original, by making a copy; if we don't, it will break cache invalidation
                conds = copy(TypedField.__get__(self, obj))
                conds.update(new_conds)
                self.__set__(obj, conds)
            def __delitem__(pxy, item):
                # we are careful not to mutate the original, by making a copy; if we don't, it will break cache invalidation
                conds = copy(TypedField.__get__(self, obj))
                del conds[item]
                self.__set__(obj, conds)
            def __len__(pxy):
                return len(TypedField.__get__(self, obj))
            def __str__(pxy):
                return str(TypedField.__get__(self, obj))
            def __repr__(pxy):
                return repr(TypedField.__get__(self, obj))
        return DictProxy()

    def __get__(self, obj, objtype=None):
        return self.get_proxy(obj)

class ConditionsField(DictField):
    def __set__(self, obj, value):
        conds = Conditions(obj)
        for k, v in value.items():
            conds[k] = v
        super().__set__(obj, conds)

class ModelsField(DictField):
    def __init__(self, depends_on=None):
        super().__init__(default_factory=lambda obj: instantiate_models(obj.database, obj.components, obj.phases,
                                                                        model=None, parameters=obj.parameters),
                         depends_on=depends_on)
    def __set__(self, obj, value):
        # Unwrap proxy objects before being stored
        if hasattr(value, 'unwrap'):
            value = value.unwrap()
        try:
            # Expand specified Model type into a dict of instances
            value = instantiate_models(obj.database, obj.components, obj.phases, model=value, parameters=obj.parameters)
            super().__set__(obj, value)
        except AttributeError:
            super().__set__(obj, None)

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        self.__set__(obj, self.default_factory(obj))

class PRFField(TypedField):
    def __init__(self, depends_on=None):
        def make_prf(obj):
            try:
                prf = PhaseRecordFactory(obj.database, obj.components, obj.conditions,
                                         obj.models.unwrap() if hasattr(obj.models, 'unwrap') else obj.models,
                                         parameters=obj.parameters)
                return prf
            except AttributeError:
                return None
        super().__init__(default_factory=make_prf, depends_on=depends_on)

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        # changes in conditions values (as opposed to keys) do not affect the PhaseRecordFactory
        if updated_attribute == 'conditions' and (old_val is not None) and \
            (list(old_val.keys()) == list(new_val.keys())):
            return
        self.__set__(obj, self.default_factory(obj))

class EquilibriumCalculationField(TypedField):
    def __get__(self, obj, objtype=None):
        if (not hasattr(obj, self.private_name)) or (getattr(obj, self.private_name) is None):
            try:
                default_value = obj.recompute()
            except AttributeError:
                default_value = None
            setattr(obj, self.private_name, default_value)
        return getattr(obj, self.private_name)

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        self.__set__(obj, None)


# Defined to allow type checking for Model or its subclasses
ModelType = TypeVar('ModelType', bound=Model)

class Workspace:
    """
    Reactive equilibrium calculator.

    Workspace ties together a database, components, phases, and conditions
    into a single object that computes phase equilibria. It is reactive in the
    sense that modifying any input (e.g., changing components, phases, or
    conditions) automatically updates internal state enabling performant,
    interactive use.
    """
    _callbacks = defaultdict(lambda: [])
    database: Database = TypedField(lambda _: Database())
    components: ComponentList = ComponentsField(depends_on=['database'])
    constituents: ConstituentsList = ConstituentsField(depends_on=['database', 'components'])
    phases: PhaseList = PhasesField(depends_on=['database', 'components'])
    conditions: Conditions = ConditionsField(lambda wks: Conditions(wks), depends_on=['components', 'models'])
    verbose: bool = TypedField(lambda _: False)
    models: Mapping[PhaseName, ModelType] = ModelsField(depends_on=['phases', 'parameters'])
    parameters: SumType([NoneType, Dict]) = DictField(lambda _: OrderedDict())
    phase_record_factory: Optional[PhaseRecordFactory] = PRFField(depends_on=['phases', 'conditions', 'models', 'parameters'])
    calc_opts: SumType([NoneType, Dict]) = DictField(lambda _: OrderedDict())
    # eq is set by a callback in the EquilibriumCalculationField (TypedField)
    eq: Optional[LightDataset] = EquilibriumCalculationField(depends_on=['phase_record_factory', 'conditions', 'calc_opts'])

    def __init__(self, *args, **kwargs):
        self._suspend_dependency_updates = True
        self._eq = None # manually initialized since we don't initialize the public name 'eq' (see below)
        # Assume positional arguments are specified in class typed-attribute definition order
        for arg, attrname in zip(args, ['database', 'components', 'phases', 'conditions']):
            kwargs[attrname] = arg
        attributes = list(Workspace.__annotations__.keys())
        # avoid unnecessary work by initializing in a graph-optimal order (least-dependent first)
        # don't include 'eq' in the init order to avoid an expensive code path in the partially initialized case
        init_order = ['database', 'verbose', 'parameters', 'calc_opts',
                      'components', 'constituents', 'phases', 'models', 'conditions', 'phase_record_factory']
        for kwarg_name in init_order:
            if kwarg_name in kwargs.keys():
                setattr(self, kwarg_name, kwargs[kwarg_name])
            else:
                # trigger default constructor (which is allowed to fail)
                getattr(self, kwarg_name)
        for kwarg_name, kwarg_val in kwargs.items():
            if kwarg_name in init_order:
                continue
            if kwarg_name not in attributes:
                raise ValueError(f'{kwarg_name} is not a Workspace attribute')
            setattr(self, kwarg_name, kwarg_val)
        self._suspend_dependency_updates = False

    def recompute(self):
        """
        The equilibrium at each point of the conditions. The points that share a grid, by the values of their
        phase-local conditions and state variables, are calculated together (global_equilibria).
        """
        # Assumes implementation units from this point
        unitless_conds = OrderedDict((key, as_quantity(key, value).to(key.implementation_units).magnitude) for key, value in self.conditions.items())
        self.phase_record_factory.update_parameters(self.parameters.unwrap())
        grids = starting_grids(self.phase_record_factory, self.phases, unitless_conds, self.calc_opts.unwrap())
        properties = _equilibrium_dataset(unitless_conds, self.phase_record_factory)
        conds_keys = list(unitless_conds.keys())
        # The grids are by the values of the phase-local conditions, then of the state variables
        grid_axes = [i for i, key in enumerate(conds_keys) if getattr(key, 'phase_name', None) is not None] + \
            [i for i, key in enumerate(conds_keys) if key in self.phase_record_factory.state_variables]
        groups = defaultdict(list)
        for index in np.ndindex(properties.GM.shape):
            cur_conds = OrderedDict((key, np.asarray(values[idx], dtype=np.float64))
                                    for key, values, idx in zip(conds_keys, unitless_conds.values(), index))
            groups[tuple(index[i] for i in grid_axes)].append((index, equilibrium_problem(cur_conds,
                                                                                          self.phase_record_factory)))
        for grid_index, points in groups.items():
            equilibria = global_equilibria([problem for _, problem in points], grids[grid_index])
            for (index, _), equilibrium in zip(points, equilibria):
                _write_equilibrium(properties, index, equilibrium, self.verbose)
        return properties

    def _detect_phase_multiplicity(self):
        multiplicity = {k: 0 for k in sorted(self.phase_record_factory.keys())}
        prop_GM_values = self.eq.GM
        prop_Phase_values = self.eq.Phase
        for index in np.ndindex(prop_GM_values.shape):
            cur_multiplicity = Counter()
            for phase_name in prop_Phase_values[index]:
                if phase_name == '':
                    continue
                cur_multiplicity[phase_name] += 1
            for key, value in cur_multiplicity.items():
                multiplicity[key] = max(multiplicity[key], value)
        return multiplicity

    def _expand_property_arguments(self, args: Sequence[ComputableProperty]):
        "Mutates args"
        multiplicity = self._detect_phase_multiplicity()
        indices_to_delete = []
        i = 0
        while i < len(args):
            if hasattr(args[i], 'phase_name') and args[i].phase_name == '*':
                indices_to_delete.append(i)
                phase_names = sorted(self.phase_record_factory.keys())
                additional_args = args[i].expand_wildcard(phase_names=phase_names)
                args.extend(additional_args)
            elif hasattr(args[i], 'sublattice_index') and args[i].sublattice_index == '*':
                # We need to resolve sublattice_index before species to ensure we
                # get the correct set of phase constituents for each sublattice
                indices_to_delete.append(i)
                sublattice_indices = sorted(set([x.sublattice_index for x in self.phase_record_factory[args[i].phase_name].variables]))
                additional_args = args[i].expand_wildcard(sublattice_indices=sublattice_indices)
                args.extend(additional_args)
            elif hasattr(args[i], 'species') and args[i].species.name == '*':
                indices_to_delete.append(i)
                internal_to_phase = hasattr(args[i], 'sublattice_index')
                if internal_to_phase:
                    components = [x.species for x in self.phase_record_factory[args[i].phase_name].variables
                                  if x.sublattice_index == args[i].sublattice_index]
                else:
                    components = [comp for comp in self.components if comp != v.Component('VA')]  # TODO: Special case for vacancy
                additional_args = args[i].expand_wildcard(components=components)
                args.extend(additional_args)
            elif isinstance(args[i], JanssonDerivative):
                numerator_args = [args[i].numerator]
                self._expand_property_arguments(numerator_args)
                denominator_args = [args[i].denominator]
                self._expand_property_arguments(denominator_args)
                if (len(numerator_args) > 1) or (len(denominator_args) > 1):
                    for n_arg in numerator_args:
                        for d_arg in denominator_args:
                            args.append(JanssonDerivative(n_arg, d_arg))
                    indices_to_delete.append(i)
            else:
                # This is a concrete ComputableProperty
                if hasattr(args[i], 'phase_name') and (args[i].phase_name is not None) \
                    and not ('#' in args[i].phase_name) and multiplicity[args[i].phase_name] > 1:
                    # Miscibility gap detected; expand property into multiple composition sets
                    additional_phase_names = [args[i].phase_name+'#'+str(multi_idx+1)
                                              for multi_idx in range(multiplicity[args[i].phase_name])]
                    indices_to_delete.append(i)
                    additional_args = args[i].expand_wildcard(phase_names=additional_phase_names)
                    args.extend(additional_args)
            i += 1

        # Watch deletion order! Indices will change as items are deleted
        for deletion_index in reversed(indices_to_delete):
            del args[deletion_index]

    @property
    def ndim(self) -> int:
        _ndim = 0
        for cond_val in self.conditions.values():
            if len(cond_val) > 1:
                _ndim += 1
        return _ndim

    def enumerate_composition_sets(self):
        if self.eq is None:
            return
        # The composition sets evaluate with the parameters of the factory, which other Workspaces can share
        self.phase_record_factory.update_parameters(self.parameters.unwrap())
        prop_GM_values = self.eq.GM
        prop_Y_values = self.eq.Y
        prop_NP_values = self.eq.NP
        prop_Phase_values = self.eq.Phase
        conds_keys = [str(k) for k in self.eq.coords.keys() if k not in ('vertex', 'component', 'internal_dof')]
        state_variables = list(self.phase_record_factory.values())[0].state_variables
        str_state_variables = [str(k) for k in state_variables]

        for index in np.ndindex(prop_GM_values.shape):
            cur_conds = OrderedDict(zip(conds_keys,
                                        [np.asarray(self.eq.coords[b][a], dtype=np.float64)
                                        for a, b in zip(index, conds_keys)]))
            state_variable_values = [cur_conds[key] for key in str_state_variables]
            state_variable_values = np.array(state_variable_values)
            composition_sets = []
            for phase_idx, phase_name in enumerate(prop_Phase_values[index]):
                if phase_name == '':
                    continue
                # phase_name can be a numpy.str_, which is different from the builtin str
                phase_record = self.phase_record_factory[str(phase_name)]
                sfx = prop_Y_values[index + np.index_exp[phase_idx, :phase_record.phase_dof]]
                phase_amt = prop_NP_values[index + np.index_exp[phase_idx]]
                compset = CompositionSet(phase_record)
                compset.update(sfx, phase_amt, state_variable_values)
                composition_sets.append(compset)
            yield index, composition_sets

    def get_composition_sets(self):
        if self.ndim != 0:
            raise ConditionError('get_composition_sets() can only be used for point (0-D) calculations. Use enumerate_composition_sets() instead.')
        return next(self.enumerate_composition_sets())[1]

    @property
    def condition_axis_order(self):
        str_conds_keys = [str(k) for k in self.eq.coords.keys() if k not in ('vertex', 'component', 'internal_dof')]
        conds_keys = [None] * len(str_conds_keys)
        for k in self.conditions.keys():
            cond_idx = str_conds_keys.index(str(k))
            # unit-length dimensions will be 'squeezed' out
            if len(self.eq.coords[str(k)]) > 1:
                conds_keys[cond_idx] = k
        return [c for c in conds_keys if c is not None]

    def get_dict(self, *args: Union[str, Basic, ComputableProperty]):
        args = list(map(as_property, args))
        self._expand_property_arguments(args)

        arr_size = self.eq.GM.size
        results = dict()

        prop_MU_values = self.eq.MU
        str_conds_keys = [str(k) for k in self.eq.coords.keys() if k not in ('vertex', 'component', 'internal_dof')]
        conds_keys = [None] * len(str_conds_keys)
        for k in self.conditions.keys():
            cond_idx = str_conds_keys.index(str(k))
            conds_keys[cond_idx] = k
        local_index = 0

        for index, composition_sets in self.enumerate_composition_sets():
            cur_conds = OrderedDict(zip(conds_keys,
                                        [np.asarray(self.eq.coords[b][a], dtype=np.float64)
                                        for a, b in zip(index, str_conds_keys)]))
            chemical_potentials = prop_MU_values[index]

            for arg in args:
                if results.get(arg, None) is None:
                    results[arg] = np.zeros((arr_size,) + arg.shape)
                values = arg.compute_property(composition_sets, cur_conds, chemical_potentials)
                results[arg][local_index, ...] = to_display_units(values, composition_sets, arg)
            local_index += 1

        # roll the dimensions of the property arrays back up
        conds_shape = tuple(len(self.eq.coords[str(b)]) for b in self.condition_axis_order)
        for arg in results.keys():
            results[arg] = results[arg].reshape(conds_shape + arg.shape)

        return results

    def get(self, *args: Union[str, Basic, ComputableProperty]):
        result = list(self.get_dict(*args).values())
        if len(result) != 1:
            return result
        else:
            # For single properties, just return the result without wrapping in a list
            return result[0]

    def copy(self):
        return copy(self)
