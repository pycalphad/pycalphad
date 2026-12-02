import pycalphad.variables as v
from pycalphad.codegen.sympydiff_utils import build_functions
from pycalphad.core.utils import get_pure_elements, unpack_species, \
    extract_parameters, get_state_variables
from pycalphad.core.phase_rec import PhaseRecord
from pycalphad.core.constraints import build_constraints
from itertools import repeat
from functools import wraps
import numpy as np


def _cached(method):
    "Cache a method's results on its instance: they are never evicted and are freed with the instance."
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        key = (method.__name__, args, tuple(kwargs.items()))
        if key not in self._cache:
            self._cache[key] = method(self, *args, **kwargs)
        return self._cache[key]
    return wrapper


class PhaseRecordFactory(object):
    def __init__(self, dbf, comps, state_variables, models, parameters=None):
        self.comps = sorted(unpack_species(dbf, comps))
        self.pure_elements = get_pure_elements(dbf, comps)
        self.nonvacant_elements = sorted([x for x in self.pure_elements if x != 'VA'])
        self.molar_masses = np.array([dbf.refstates[x]['mass'] for x in self.nonvacant_elements], dtype='float')
        parameters = parameters if parameters is not None else {}
        self.models = models
        self.state_variables = sorted(get_state_variables(models=models, conds=state_variables), key=str)
        self.param_symbols, self.param_values = extract_parameters(parameters)
        self._cache = {}

        if len(self.param_values.shape) > 1:
            self.param_values = self.param_values[0]

    def __getstate__(self):
        # Cached phase records refer back to the factory and are rebuilt on demand
        return {**self.__dict__, '_cache': {}}

    def update_parameters(self, parameters):
        new_param_symbols, new_param_values = extract_parameters(parameters)
        if len(new_param_values.shape) > 1:
            new_param_values = new_param_values[0]
        if new_param_symbols != self.param_symbols:
            raise ValueError('Parameter symbol mismatch')
        self.param_values[:] = new_param_values

    @_cached
    def get_phase_constraints(self, phase_name):
        mod = self.models[phase_name]
        cfuncs = build_constraints(mod, self.state_variables + mod.site_fractions, parameters=self.param_symbols)
        return cfuncs

    @_cached
    def get_phase_formula_moles_element(self, phase_name, element_name, per_formula_unit=True):
        mod = self.models[phase_name]
        # TODO: In principle, we should also check for undefs in mod.moles()
        # The solver balances the moles per formula unit, with their derivatives. Mole fractions are only evaluated.
        return build_functions(mod.moles(element_name, per_formula_unit=per_formula_unit),
                               self.state_variables + mod.site_fractions,
                               include_obj=True, include_grad=per_formula_unit, include_hess=per_formula_unit,
                               parameters=self.param_symbols)

    @_cached
    def get_phase_property(self, phase_name, property_name, include_grad=True, include_hess=True):
        mod = self.models[phase_name]
        out = getattr(mod, property_name)
        if out is None:
            raise AttributeError(f'Model property {property_name} is not defined')
        # Only force undefineds to zero if we're not overriding them
        undefs = {x for x in out.free_symbols if not isinstance(x, v.StateVariable)} - set(self.param_symbols)
        undef_vals = repeat(0., len(undefs))
        out = out.xreplace(dict(zip(undefs, undef_vals)))
        build_output = build_functions(out, tuple(self.state_variables + mod.site_fractions), parameters=self.param_symbols,
                                       include_grad=include_grad, include_hess=include_hess)
        return build_output

    def get_phase_formula_energy(self, phase_name):
        return self.get_phase_property(phase_name, 'G', include_grad=True, include_hess=True)

    @_cached
    def get(self, phase_name):
        return PhaseRecord(self, str(phase_name))

    def keys(self):
        return self.models.keys()

    def values(self):
        return iter(self.get(k) for k in self.keys())

    def items(self):
        return zip(self.models.keys(), iter(self.get(k) for k in self.keys()))

    __getitem__ = get
