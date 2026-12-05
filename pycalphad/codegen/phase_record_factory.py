import pycalphad.variables as v
from pycalphad.codegen.sympydiff_utils import build_functions, build_constraint_functions
from pycalphad.core.utils import get_pure_elements, unpack_species, \
    extract_parameters, get_state_variables
from pycalphad.core.phase_rec import PhaseRecord
from pycalphad.core.constraints import build_constraints
from pycalphad.core.errors import ConditionError
from itertools import repeat
from functools import wraps
from symengine import sympify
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
        self._build_component_basis(dbf, comps)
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

    def _build_component_basis(self, dbf, comps):
        """Build the change-of-basis matrix S (components x non-vacant elements).

        ``S[c, e]`` is the number of atoms of non-vacant element ``e`` per formula unit
        of component ``c``. A *redefined* (non-trivial) component basis must be exactly
        square and invertible: one component per non-vacant element, spanning the element
        space independently (e.g. AL2O3, ND2O3, ZRO2, O2 over {AL, ND, O, ZR}).

        For ordinary calculations the components reduce to the pure elements, giving the
        identity basis ("trivial"), in which case all downstream code uses the original
        element-basis paths unchanged. Normal component/species lists are frequently
        over-determined relative to the elements (charged species, or species lists
        expanded by ``unpack_species`` in ``calculate``); those are not redefined bases
        and fall back to the trivial element basis without error.
        """
        elements = self.nonvacant_elements
        # Charged species (e.g. F and F-1.0) share the same neutral elemental composition and are redundant for a
        # basis over neutral elements; collapse them. Vacancies are not components of the basis.
        by_composition = {}
        for c in v.unpack_components(comps, dbf):
            if c.number_of_atoms > 0:
                by_composition.setdefault(frozenset((el, amt) for el, amt in c.constituents.items() if el != 'VA'), c)
        components = sorted(by_composition.values(), key=str)
        S = np.array([[c.constituents.get(el, 0.0) for el in elements] for c in components], dtype=float)
        if 0 < len(components) < len(elements):
            raise ConditionError(
                f"Component basis is incomplete: {len(components)} component(s) "
                f"{[str(c) for c in components]} cannot span {len(elements)} non-vacant "
                f"element(s) {elements}. Provide exactly one component per non-vacant "
                f"element to redefine the basis.")
        # An empty system, or more components than elements (an ordinary list of species, charged or expanded by
        # unpack_species), is not a redefined basis: the components are the elements
        self.basis_is_trivial = len(components) != len(elements) or np.allclose(S, np.eye(len(elements)))
        if self.basis_is_trivial:
            components, S = [v.Component(el, {el: 1.0}) for el in elements], np.eye(len(elements))
        elif np.linalg.matrix_rank(S) < len(components):
            raise ConditionError(
                f"Component basis is linearly dependent (rank {np.linalg.matrix_rank(S)} < "
                f"{len(components)}); components {[str(c) for c in components]} do not "
                f"independently span the non-vacant element space {elements}.")
        self.basis_components = components
        self.basis_component_index = {str(c): i for i, c in enumerate(components)}
        self.component_basis = S
        self.component_basis_inv_T = np.linalg.inv(S.T)
        self.component_molar_masses = S @ self.molar_masses
        # Over the elements: the coefficients of the moles of a component, those of the moles that it is a fraction
        # of, and its molar mass. An element that is not a component is a fraction of the atoms.
        moles_of_all = self.component_basis_inv_T.sum(axis=0)
        self.component_rows = {el: (row, np.ones(len(elements)), mass)
                               for el, row, mass in zip(elements, np.eye(len(elements)), self.molar_masses)}
        self.component_rows.update({str(c): (row, moles_of_all, mass) for c, row, mass in
                                    zip(components, self.component_basis_inv_T, self.component_molar_masses)})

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
    def get_phase_moles(self, phase_name, per_formula_unit=True):
        """
        Functions of the moles of every nonvacant element (ConstraintFunctions). The solver balances the moles per
        formula unit: they come with their Jacobian, and with their Hessians unless they are linear in the site
        fractions (they are not in ionic liquids). Mole fractions are only evaluated.
        """
        mod = self.models[phase_name]
        # TODO: In principle, we should also check for undefs in mod.moles()
        moles = [sympify(mod.moles(element, per_formula_unit=per_formula_unit)) for element in self.nonvacant_elements]
        nonlinear = per_formula_unit and any(mole.diff(y).free_symbols for mole in moles for y in mod.site_fractions)
        return build_constraint_functions(self.state_variables + mod.site_fractions, moles, parameters=self.param_symbols,
                                          include_jac=per_formula_unit, include_hess=nonlinear)

    @_cached
    def get_phase_property(self, phase_name, property_name, include_grad=True, include_hess=True, include_obj=True):
        mod = self.models[phase_name]
        out = getattr(mod, property_name)
        if out is None:
            raise AttributeError(f'Model property {property_name} is not defined')
        # Only force undefineds to zero if we're not overriding them
        undefs = {x for x in out.free_symbols if not isinstance(x, v.StateVariable)} - set(self.param_symbols)
        undef_vals = repeat(0., len(undefs))
        out = out.xreplace(dict(zip(undefs, undef_vals)))
        build_output = build_functions(out, tuple(self.state_variables + mod.site_fractions), parameters=self.param_symbols,
                                       include_obj=include_obj, include_grad=include_grad, include_hess=include_hess)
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
