import pycalphad.variables as v
from pycalphad.codegen.sympydiff_utils import build_functions, build_constraint_functions, build_parameter_derivatives
from pycalphad.core.utils import get_pure_elements, unpack_species, \
    extract_parameters, get_state_variables
from pycalphad.core.phase_rec import PhaseRecord, FastFunction, evaluate_grid, evaluate_rows
from pycalphad.core.constraints import build_constraints
from pycalphad.core.errors import ConditionError
from pycalphad.io.database import Database
from itertools import repeat
from functools import wraps
from symengine import sympify
from collections.abc import Sequence
import numpy as np


def _cached(method):
    "Cache the results of a method on its instance, without eviction."
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        key = (method.__name__, args, tuple(kwargs.items()))
        if key not in self._cache:
            self._cache[key] = method(self, *args, **kwargs)
        return self._cache[key]
    return wrapper


def _elements(species: v.Species, species_by_name: dict[str, v.Species]) -> set[str]:
    """
    The names of the elements of a species. A constituent of a species can be a species too (the ions of an MQMQA
    quadruplet). Then its elements are found in species_by_name.
    """
    elements = set()
    for name in species.constituents:
        constituent = species_by_name.get(name)
        if constituent is None or name in constituent.constituents:
            elements.add(name)
        else:
            elements |= _elements(constituent, species_by_name)
    return elements


# The functions of a phase that the core uses, by key of PhaseRecord, as (name, derivative order) of a source
CORE_FUNCTIONS = {'G': ('G', 0), 'G_gradient': ('G', 1), 'G_hessian': ('G', 2), 'GM': ('GM', 0), 'moles': ('moles', 0),
                  'moles_jacobian': ('moles', 1), 'moles_hessian': ('moles', 2), 'X': ('X', 0),
                  'constraints': ('constraints', 0), 'constraints_jacobian': ('constraints', 1)}


class SourcePhaseRecord(PhaseRecord):
    """
    The phase record of the Python layer: a PhaseRecord made through the protocol of a phase record source, with a
    reference to the source. The source makes the record again after pickling and compiles the functions of other
    properties (prop) on their first use. A phase record source has five members: nonvacant_elements, state_variables,
    parameters, site_fractions(phase_name) and functions(phase_name, name, order). functions gives a compiled function
    with the C ABI f(out, in, user_data), an object with as_ctypes(), and the number of values that it writes, or None
    if the function is zero (the Hessian of moles that are linear in the site fractions). The core uses the functions
    of CORE_FUNCTIONS, which every source must give.
    """
    def __init__(self, source, phase_name: str):
        site_fractions = list(source.site_fractions(phase_name))
        elements = list(source.nonvacant_elements)
        species_by_name = {str(sp): sp for sp in getattr(source, 'comps', ())}
        sublattices = sorted({variable.sublattice_index for variable in site_fractions})
        holds = [[element in _elements(variable.species, species_by_name) for element in elements]
                 for variable in site_fractions]
        is_vacancy = [[variable.sublattice_index == sublattice and variable.species.number_of_atoms == 0
                       for sublattice in sublattices] for variable in site_fractions]
        functions = {key: source.functions(phase_name, name, order) for key, (name, order) in CORE_FUNCTIONS.items()}
        num_internal_cons = functions['constraints'][1]
        super().__init__(phase_name, tuple(elements), tuple(map(str, source.state_variables)),
                         tuple(map(str, site_fractions)),
                         np.array([variable.sublattice_index for variable in site_fractions], dtype=np.int32),
                         np.array(is_vacancy, dtype=np.int32).reshape(len(site_fractions), len(sublattices)),
                         np.array(holds, dtype=np.int32).reshape(len(site_fractions), len(elements)),
                         np.array([variable.species.charge for variable in site_fractions], dtype=np.float64),
                         source.parameters,
                         {key: None if function is None else function[0] for key, function in functions.items()},
                         num_internal_cons)
        self.source = source
        self.variables = site_fractions
        self.state_variables = list(source.state_variables)
        self._properties = {}

    def __reduce__(self):
        return _phase_record_of, (self.source, self.phase_name)

    @property
    def phase_record_factory(self):
        return self.source

    @property
    def components(self):
        return self.source.comps

    @property
    def pure_elements(self):
        return self.source.pure_elements

    @property
    def molar_masses(self):
        return self.source.molar_masses

    def _function(self, property_name, order: int) -> FastFunction:
        "The compiled function of a property and derivative order, compiled through the source on its first use."
        if isinstance(property_name, bytes):
            property_name = property_name.decode('utf-8')
        key = (property_name, order)
        if key not in self._properties:
            function = self.source.functions(self.phase_name, property_name, order)
            self._properties[key] = FastFunction(None if function is None else function[0])
        return self._properties[key]

    @property
    def _num_dof(self):
        return self.num_statevars + self.phase_dof

    def prop(self, out, dof, property_name):
        evaluate_rows(self._function(property_name, 0), np.asarray(out).reshape(1, -1),
                      np.atleast_2d(np.asarray(dof, dtype=np.float64)), self._num_dof, self.parameters)

    def prop_grad(self, out, dof, property_name):
        evaluate_rows(self._function(property_name, 1), np.asarray(out).reshape(1, -1),
                      np.atleast_2d(np.asarray(dof, dtype=np.float64)), self._num_dof, self.parameters)

    def prop_2d(self, out, dof, property_name):
        "The property at each row of dof, whose columns can be more than the degrees of freedom."
        evaluate_rows(self._function(property_name, 0), np.asarray(out).reshape(-1, 1), dof, self._num_dof,
                      self.parameters)

    def prop_grid(self, out, statevars, points, parameters, property_name):
        "out[i, j, k] is the property at statevars[i], points[j] and parameters[k] (phase_rec.evaluate_grid)."
        evaluate_grid(self._function(property_name, 0), out, statevars, points, parameters, self._num_dof)

    def prop_parameters_2d(self, out, dof, parameters, property_name):
        "out[i, j] is the property at dof[i] and parameters[j]."
        out3 = np.asarray(out).reshape(out.shape[0], 1, out.shape[1])
        evaluate_grid(self._function(property_name, 0), out3, np.ascontiguousarray(np.asarray(dof)[:, :self._num_dof]),
                      np.zeros((1, 0)), np.ascontiguousarray(parameters), self._num_dof)

    def obj_parameters_2d(self, out, dof, parameters):
        self.prop_parameters_2d(out, dof, parameters, 'GM')

    def parameter_derivatives(self, dof, property_name='G'):
        """
        The gradient of a property per formula unit with respect to the parameters, and the derivatives of its gradient
        in the site fractions with respect to the parameters (site fractions x parameters), at dof.
        """
        num_parameters = len(self.parameters)
        gradient = np.zeros(num_parameters)
        mixed = np.zeros((self._num_dof, num_parameters))
        dof = np.atleast_2d(np.asarray(dof, dtype=np.float64))
        evaluate_rows(self._function(property_name + '.parameters', 1), gradient.reshape(1, -1), dof, self._num_dof,
                      self.parameters)
        evaluate_rows(self._function(property_name + '.parameters', 2), mixed.reshape(1, -1), dof, self._num_dof,
                      self.parameters)
        return gradient, mixed[self.num_statevars:]


def _phase_record_of(source, phase_name):
    return source[phase_name] if hasattr(source, '__getitem__') else SourcePhaseRecord(source, phase_name)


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
        Set the basis of the components over the nonvacant elements and the coefficients of each component. A redefined
        basis has one linearly independent component for each nonvacant element, for example AL2O3, ND2O3, ZRO2 and O2
        over AL, ND, O and ZR. Otherwise the components are the nonvacant elements.
        """
        elements = self.nonvacant_elements
        # Charged species with the same elements, for example F and F-1.0, are one component. Vacancies are not.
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
        # More components than elements come from an ordinary list of species, for example with charged species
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
        # The coefficients of the moles of each component and element, of the moles that it is a fraction of, and its
        # molar mass. The mole fraction of an element is of all atoms, also if the element is not a component.
        moles_of_all = self.component_basis_inv_T.sum(axis=0)
        self.component_rows = {el: (row, np.ones(len(elements)), mass)
                               for el, row, mass in zip(elements, np.eye(len(elements)), self.molar_masses)}
        self.component_rows.update({str(c): (row, moles_of_all, mass) for c, row, mass in
                                    zip(components, self.component_basis_inv_T, self.component_molar_masses)})

    @property
    def parameters(self):
        "The values of the parameters of the compiled functions, which update_parameters changes in place."
        return self.param_values

    def site_fractions(self, phase_name):
        return self.models[phase_name].site_fractions

    def functions(self, phase_name, name, order):
        """
        The compiled function of a phase by name and derivative order (SourcePhaseRecord), and the number of values that
        it writes. The names are the properties of the Model, 'moles' (per formula unit of each nonvacant element), 'X'
        (the mole fractions), 'constraints' (the internal constraints) and a property followed by '.parameters', whose
        orders 1 and 2 are its gradient with respect to the parameters and the derivatives of its gradient in the
        degrees of freedom with respect to the parameters (degrees of freedom x parameters).
        """
        num_dof = len(self.state_variables) + len(self.models[phase_name].site_fractions)
        num_elements = len(self.nonvacant_elements)
        if name.endswith('.parameters'):
            model = self.models[phase_name]
            expr = getattr(model, name[:-len('.parameters')])
            undefs = {x for x in expr.free_symbols if not isinstance(x, v.StateVariable)} - set(self.param_symbols)
            expr = expr.xreplace(dict(zip(undefs, repeat(0., len(undefs)))))
            functions = build_parameter_derivatives(expr, tuple(self.state_variables + model.site_fractions),
                                                    tuple(self.param_symbols))
            return functions[order - 1], len(self.param_symbols) * num_dof ** (order - 1)
        if name in ('moles', 'X'):
            moles = self.get_phase_moles(phase_name, per_formula_unit=name == 'moles')
            function = (moles.cons_func, moles.cons_jac, moles.cons_hess)[order]
            size = num_elements * num_dof ** order
        elif name == 'constraints':
            constraints = self.get_phase_constraints(phase_name)
            function = (constraints.internal_cons_func, constraints.internal_cons_jac)[order]
            size = constraints.num_internal_cons * num_dof ** order
        else:
            # The solver needs the gradient and the Hessian of the formula energy, so one build gives both
            include = [dict(include_obj=True, include_grad=False, include_hess=False),
                       dict(include_obj=False, include_grad=True, include_hess=name == 'G'),
                       dict(include_obj=False, include_grad=name == 'G', include_hess=True)][order]
            function = self.get_phase_property(phase_name, name, **include)[order]
            size = num_dof ** order
        return None if function is None else (function, size)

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
        Functions of the moles of each nonvacant element (ConstraintFunctions). The moles per formula unit have their
        Jacobian, and their Hessians where they are not linear in the site fractions, as in an ionic liquid.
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
        return SourcePhaseRecord(self, str(phase_name))

    def keys(self):
        return self.models.keys()

    def values(self):
        return iter(self.get(k) for k in self.keys())

    def items(self):
        return zip(self.models.keys(), iter(self.get(k) for k in self.keys()))

    __getitem__ = get
