import pycalphad.variables as v
from pycalphad.codegen.sympydiff_utils import build_functions, build_constraint_functions
from pycalphad.core.utils import get_pure_elements, unpack_species, \
    extract_parameters, get_state_variables
from pycalphad.core.phase_rec import PhaseRecord
from pycalphad.core.constraints import build_constraints
from pycalphad.core.errors import ConditionError
from pycalphad.io.database import Database
from itertools import repeat
from functools import wraps
from symengine import sympify
from collections.abc import Sequence
import numpy as np


def _cached(method):
    """
    Cache the results of a method on its instance. The cache does not evict results, and the cache is freed with the
    instance.
    """
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        key = (method.__name__, args, tuple(kwargs.items()))
        if key not in self._cache:
            self._cache[key] = method(self, *args, **kwargs)
        return self._cache[key]
    return wrapper


class PhaseRecordFactory(object):
    def __init__(self, dbf: Database, comps: Sequence[str | v.Species | v.Component], state_variables, models,
                 parameters=None):
        self.comps = sorted(unpack_species(dbf, comps))
        self.pure_elements = get_pure_elements(dbf, comps)
        self.nonvacant_elements = sorted([x for x in self.pure_elements if x != 'VA'])
        self.molar_masses = np.array([dbf.refstates[x]['mass'] for x in self.nonvacant_elements], dtype='float')
        self._build_component_basis(v.unpack_components(comps, dbf))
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

    def _build_component_basis(self, components: Sequence[v.Component]) -> None:
        """
        Set the basis of the components over the nonvacant elements and the coefficients of each component.
        v.unpack_components makes the components from the names or species that PhaseRecordFactory takes.

        A redefined basis has one component for each nonvacant element, and the components are linearly independent,
        for example AL2O3, ND2O3, ZRO2 and O2 over AL, ND, O and ZR. Otherwise the components are the nonvacant
        elements, and the basis is the identity.

        The function sets these attributes.

        basis_components : list[v.Component]
            The components, sorted by name.
        basis_component_index : dict[str, int]
            The row of each component in the basis.
        component_basis : np.ndarray, shape (components, nonvacant elements)
            S. S[c, e] is the number of atoms of element e in one formula unit of component c.
        component_basis_inv_T : np.ndarray, shape (components, nonvacant elements)
            inv(S.T). Row c has the moles of component c for one mole of each element.
        component_molar_masses : np.ndarray, shape (components,)
            The molar mass of each component.
        component_rows : dict[str, tuple[np.ndarray, np.ndarray, float]]
            For each component and each nonvacant element, the coefficients over the elements of its moles, the
            coefficients of the moles that it is a fraction of, and its molar mass.
        """
        elements = self.nonvacant_elements
        # Charged species, for example F and F-1.0, have the same elements and are one component of a basis over the
        # neutral elements. Vacancies are not components of the basis.
        by_composition = {}
        for c in components:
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
        # An empty system, or more components than elements, is not a redefined basis, and the components are the
        # elements. More components than elements come from an ordinary list of species, with charged species or
        # expanded by unpack_species.
        if len(components) != len(elements) or np.allclose(S, np.eye(len(elements))):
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
        # For each component and each element, the coefficients over the elements of its moles and of the moles that it
        # is a fraction of, and its molar mass. The mole fraction of an element is a fraction of the moles of atoms,
        # also if the element is not a component.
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
        Functions of the moles of each nonvacant element (ConstraintFunctions). The solver balances the moles per
        formula unit, so these functions have their Jacobian, and their Hessians unless the moles are linear in the site
        fractions. The moles are not linear in the site fractions of an ionic liquid. The mole fractions have no
        derivatives.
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
