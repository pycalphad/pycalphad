import numpy.typing as npt
import numpy as np
from typing import Dict, Union, List, Optional
from symengine import Basic, Mul, Pow, S
import pycalphad.variables as v
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.equilibrium_system import Equilibrium
from pycalphad.property_framework.types import ComputableProperty, JanssonDerivativeDeltas, \
    DifferentiableComputableProperty, ConditionableComputableProperty
from pycalphad.property_framework import units
from copy import copy

class ModelComputedProperty(object):
    def __init__(self, model_attr_name: str, phase_name: Optional[str] = None):
        self.implementation_units = getattr(units, model_attr_name + '_implementation_units', '')
        self.display_units = getattr(units, model_attr_name + '_display_units', '')
        self.display_name = getattr(units, model_attr_name + '_display_name', model_attr_name)
        self.model_attr_name = model_attr_name
        self.phase_name = phase_name

    def __getitem__(self, new_units: str) -> "ModelComputedProperty":
        "Get ModelComputedProperty with different display units"
        newobj = copy(self)
        newobj.display_units = new_units
        return newobj

    def expand_wildcard(self, phase_names):
        return [self.__class__(self.model_attr_name, phase_name) for phase_name in phase_names]

    def __str__(self):
        result = self.model_attr_name
        if self.phase_name is not None:
            result += f'({self.phase_name})'
        return result

    def __repr__(self):
        args = (self.model_attr_name,) if self.phase_name is None else (self.model_attr_name, self.phase_name)
        result = f"{self.__class__.__name__}({', '.join(map(repr, args))})"
        if self.display_units != self.__class__(*args).display_units:
            result += f'[{self.display_units!r}]'
        return result

    def __eq__(self, other):
        if self is other:
            return True
        if self.__class__ != other.__class__:
            return False
        if self.__dict__ == other.__dict__:
            return True
        return False

    def __hash__(self):
        return hash(str(self))

    @property
    def shape(self):
        "Shape of return value is a scalar."
        return tuple()

    @property
    def multiplicity(self):
        "Indicates multiplicity of a composition set, i.e., returns `2` for property of `FCC_A1#2` phase."
        if self.phase_name is not None:
            tokens = self.phase_name.split('#')
            if len(tokens) > 1:
                return int(tokens[1])
            else:
                return 1
        else:
            return None

    def _is_molar(self) -> bool:
        "Whether the property is per mole of atoms, by its units (as in units.py). TODO: suffixes that say how a property is normalized."
        return '/ mol' in str(self.implementation_units)

    def compute_property(self, compsets: List[CompositionSet], cur_conds: Dict[str, float], chemical_potentials: npt.ArrayLike) -> npt.ArrayLike:
        if len(compsets) == 0:
            return np.nan
        if self.phase_name is None:
            result = np.sum([compset.NP*self._compute_per_phase_property(compset, cur_conds) for compset in compsets])
            # Per mole of atoms of the system. The system need not have one mole of atoms.
            return result / v.N.compute_property(compsets, cur_conds, chemical_potentials) if self._is_molar() else result
        else:
            tokens = self.phase_name.split('#')
            phase_name = tokens[0]
            if len(tokens) > 1:
                multiplicity = int(tokens[1])
            else:
                multiplicity = 1
            multiplicity_seen = 0
            for compset in compsets:
                if compset.phase_record.phase_name != phase_name:
                    continue
                multiplicity_seen += 1
                if multiplicity == multiplicity_seen:
                    return self._compute_per_phase_property(compset, cur_conds)
            return np.nan


    def jansson_derivative(self, compsets, cur_conds, chemical_potentials, deltas: JanssonDerivativeDeltas) -> npt.ArrayLike:
        "Compute Jansson derivative with self as numerator, with the given deltas"
        state_variables = compsets[0].phase_record.state_variables
        grad_values = self._compute_property_gradient(compsets, cur_conds, chemical_potentials)

        # Sundman et al, 2015, Eq. 73
        jansson_derivative = np.nan
        total = 0.0
        for idx, compset in enumerate(compsets):
            grad_value = grad_values[idx]
            if grad_value is None or (compset.NP == 0 and not (compset.fixed)):
                continue
            func_value = self._compute_per_phase_property(compset, cur_conds)
            if np.isnan(func_value):
                continue
            if np.isnan(jansson_derivative):
                jansson_derivative = 0.0
            delta_sitefracs = deltas.delta_sitefracs[idx]

            if self.phase_name is None:
                total += compset.NP * func_value
                jansson_derivative += deltas.delta_phase_amounts[idx] * func_value
                jansson_derivative += compset.NP * np.dot(deltas.delta_statevars, grad_value[:len(state_variables)])
                jansson_derivative += compset.NP * np.dot(delta_sitefracs, grad_value[len(state_variables):])
            else:
                jansson_derivative += np.dot(deltas.delta_statevars, grad_value[:len(state_variables)])
                jansson_derivative += np.dot(delta_sitefracs, grad_value[len(state_variables):])
        if self.phase_name is None and self._is_molar():
            # Per mole of atoms of the system, by the quotient rule, because the moles of the system can change too
            moles = v.N.compute_property(compsets, cur_conds, chemical_potentials)
            jansson_derivative = (jansson_derivative - total / moles * np.sum(deltas.delta_phase_amounts)) / moles
        return jansson_derivative

    def _compute_per_phase_property(self, compset: CompositionSet, cur_conds: Dict[str, float]) -> float:
        out = np.atleast_1d(np.zeros(1))
        compset.phase_record.prop(out, compset.dof, self.model_attr_name.encode('utf-8'))
        return out[0]

    def _compute_property_gradient(self, compsets, cur_conds, chemical_potentials):
        "Compute partial derivatives of property with respect to degrees of freedom of given CompositionSets; None where it does not apply"
        if self.phase_name is not None:
            tokens = self.phase_name.split('#')
            phase_name = tokens[0]
        result = [None] * len(compsets)
        multiplicity_seen = 0
        for cs_idx, compset in enumerate(compsets):
            if (self.phase_name is not None) and (compset.phase_record.phase_name != phase_name):
                continue
            if self.multiplicity is not None:
                multiplicity_seen += 1
                if self.multiplicity != multiplicity_seen:
                    continue
            grad = np.zeros((compset.dof.shape[0]))
            compset.phase_record.prop_grad(grad, compset.dof, self.model_attr_name.encode('utf-8'))
            result[cs_idx] = grad
        return result

class LinearCombination:
    display_units = ''
    implementation_units = ''
    def __init__(self, expr: Basic):
        symbols = sorted(expr.free_symbols, key=str)
        symbol_classes = {s.__class__ for s in symbols}
        if len(symbol_classes) > 1:
            raise ValueError(f'Property types in a linear combination must match. Got: {expr}')
        if list(symbol_classes)[0] != v.MoleFraction:
            raise ValueError('Only mole fractions are currently supported in linear combination conditions. Please submit feedback for what other conditions you want supported here: https://github.com/pycalphad/pycalphad/discussions')
        # Detect case of molar ratio (x/y = c); convert to (x - c*y = 0)
        denominator = S.One
        for mul_atom in expr.atoms(Mul):
            # Division is stored as a Mul where one argument is a reciprocal
            for mul_arg in mul_atom.args:
                if isinstance(mul_arg, Pow) and isinstance(mul_arg.args[0], v.StateVariable):
                    denominator = mul_arg.args[0]
        expr = (expr*denominator).expand()
        coefs = []
        for s in symbols:
            coef = expr.diff(s)
            if float(coef) == int(coef):
                coef = int(coef)
            else:
                coef = float(coef)
            coefs.append(coef)
        constant_term = expr + 0
        for symbol, coef in zip(symbols, coefs):
            constant_term -= symbol*coef
        constant_term = float(constant_term)
        symbols.append(S.One)
        coefs.append(constant_term)
        self.coefs = coefs
        self.symbols = symbols
        self.denominator = denominator

    def __str__(self):
        return f"LinComb_{'-'.join([str(s) for s in self.symbols])},{'-'.join([str(s) for s in self.coefs])}"

    def __repr__(self):
        result = ""
        for idx, (sym, coef) in enumerate(zip(self.symbols[:-1], self.coefs[:-1])):
            result += str(coef) + '*' + repr(sym)
            if idx + 1 < len(self.symbols):
                # if not the last entry
                result += '+'
        result += '=' + str(self.coefs[-1])
        return result

    @property
    def shape(self):
        return tuple()

    def coefficients(self, phase_record):
        "Coefficients of the numerator and of the denominator over the nonvacant elements (v.MolesRatio.coefficients)."
        numerator = 0.0
        for symbol, coef in zip(self.symbols[:-1], self.coefs[:-1]):
            moles, moles_of_all = symbol.coefficients(phase_record)
            numerator = numerator + coef * moles
        # The constant term multiplies the sum of the mole fractions, which is one
        numerator = numerator + self.coefs[-1] * moles_of_all
        return numerator, moles_of_all if self.denominator == S.One else self.denominator.coefficients(phase_record)[0]

    def compute_property(self, compsets: List[CompositionSet], cur_conds: Dict[str, float], chemical_potentials: npt.ArrayLike) -> npt.ArrayLike:
        result = 0.0
        for symbol, coef in zip(self.symbols, self.coefs):
            if symbol == S.One:
                result += coef
            else:
                sym_val = symbol.compute_property(compsets, cur_conds, chemical_potentials)
                result += coef*sym_val
        if self.denominator != S.One:
            result = result / self.denominator.compute_property(compsets, cur_conds, chemical_potentials)
        return result

def as_property(inp: Union[str, Basic, ComputableProperty]) -> ComputableProperty:
    if isinstance(inp, ComputableProperty):
        return inp
    elif isinstance(inp, Basic):
        # Try to convert mathematical expression to a LinComb condition
        inp = LinearCombination(inp)
        return inp
    elif not isinstance(inp, str):
        raise TypeError(f'{inp} is not a ComputableProperty')
    dot_tokens = inp.split('.')
    if len(dot_tokens) == 2:
        numerator, denominator = dot_tokens
        numerator = as_property(numerator)
        denominator = as_property(denominator)
        return JanssonDerivative(numerator, denominator)
    try:
        begin_parens = inp.index('(')
        end_parens = inp.index(')')
    except ValueError:
        begin_parens = len(inp)
        end_parens = len(inp)

    specified_prop = inp[:begin_parens].strip()

    prop = getattr(v, specified_prop, None)
    if prop is None:
        prop = ModelComputedProperty
    if isinstance(prop, v.Moles) and begin_parens != end_parens:
        # N and B are the moles and the mass of the system. With arguments, they are those of a component.
        prop = v.Mass if isinstance(prop, v.Mass) else v.Moles
    if begin_parens != end_parens:
        specified_args = tuple(x.strip() for x in inp[begin_parens+1:end_parens].split(','))
        if not isinstance(prop, type):
            prop_instance = type(prop)(*((specified_prop,)+specified_args))
        else:
            if issubclass(prop, v.StateVariable):
                prop_instance = prop(*(specified_args))
            else:
                prop_instance = prop(*((specified_prop,)+specified_args))
    elif isinstance(prop, type) and issubclass(prop, v.Moles):
        # Moles and Mass without arguments are those of the system (v.N, v.B)
        prop_instance = prop()
    elif isinstance(prop, type):
        prop_instance = prop(specified_prop)
    else:
        prop_instance = prop
    return prop_instance

def _scaled(deltas, scale):
    delta_chemical_potentials, delta_statevars, delta_phase_amounts, delta_site_fractions = deltas
    return (scale * delta_chemical_potentials, scale * delta_statevars, scale * delta_phase_amounts,
            [scale * delta for delta in delta_site_fractions])


def sensitivities_to(sensitivities, compsets, condition):
    """
    The changes of the chemical potentials, of the state variables, of the amounts of the composition sets (moles of
    atoms) and of the site fractions of each composition set for a unit change of `condition`, one of the conditions of
    the problem of the EquilibriumSensitivities.
    """
    if isinstance(condition, v.ChemicalPotential):
        factory = compsets[0].phase_record.phase_record_factory
        row = factory.component_basis[factory.basis_component_index[str(condition.species)]]
        if np.count_nonzero(row) > 1:
            return sensitivities.of_condition(str(condition))
        # The chemical potential of a component of one element, for example O2, fixes the chemical potential of the
        # element
        el = int(np.flatnonzero(row)[0])
        return _scaled(sensitivities.of_chemical_potential(el), 1 / row[el])
    if isinstance(condition, v.MolesRatio):
        deltas = sensitivities.of_condition(str(condition))
        _, denominator = condition.coefficients(compsets[0].phase_record)
        if denominator is not None:
            # The row of the fraction is (numerator - value * denominator) . x. A unit change of the value changes the
            # row by denominator . x. The row of an amount is numerator . n = value.
            moles = sum(compset.NP * np.asarray(compset.X) for compset in compsets)
            deltas = _scaled(deltas, denominator @ moles / moles.sum())
        return deltas
    state_variables = compsets[0].phase_record.state_variables
    return sensitivities.of_state_variable(sorted(state_variables, key=str).index(condition))


def jansson_deltas(deltas):
    "The JanssonDerivativeDeltas of each column of the changes of the chemical potentials, state variables, amounts and site fractions."
    delta_chemical_potentials, delta_statevars, delta_phase_amounts, delta_site_fractions = deltas
    return [JanssonDerivativeDeltas(delta_chemical_potentials=delta_chemical_potentials[:, k],
                                    delta_statevars=delta_statevars[:, k], delta_phase_amounts=delta_phase_amounts[:, k],
                                    delta_sitefracs=[delta_y[:, k] for delta_y in delta_site_fractions],
                                    delta_parameters=None)
            for k in range(delta_chemical_potentials.shape[1])]


def determined(prop, sensitivities, compsets, cur_conds, chemical_potentials):
    "Whether the equilibrium of the sensitivities determines the differentiable property `prop`."
    if sensitivities.null_space.shape[0] == 0:
        return True
    return sensitivities.determines([prop.jansson_derivative(compsets, cur_conds, chemical_potentials, deltas)
                                     for deltas in jansson_deltas(sensitivities.of_unknowns())])


def parameter_sensitivities(equilibrium):
    """
    The derivatives of the chemical potentials, state variables, amounts and site fractions of a live Equilibrium with
    respect to the parameters of its phase records (EquilibriumSensitivities.of_parameters), with the derivatives of the
    energies from the sources of the phase records.
    """
    gradients, hessians = zip(*(compset.phase_record.parameter_derivatives(compset.dof)
                                for compset in equilibrium.composition_sets))
    return equilibrium.sensitivities().of_parameters(list(gradients), list(hessians))


class JanssonDerivative:
    def __init__(self, numerator: DifferentiableComputableProperty, denominator: ConditionableComputableProperty):
        self.numerator = as_property(numerator)
        if not isinstance(self.numerator, DifferentiableComputableProperty):
            raise TypeError(f'{self.numerator} is not a differentiable property')
        self.denominator = as_property(denominator)
        if not isinstance(self.denominator, v.StateVariable) or getattr(self.denominator, 'phase_name', None) is not None:
            raise TypeError(f'{self.denominator} cannot be used in the denominator of a Jansson derivative')

    @property
    def shape(self):
        return tuple()

    @property
    def implementation_units(self):
        return str(units.ureg.Unit(self.numerator.implementation_units) / units.ureg.Unit(self.denominator.implementation_units))

    _display_units = None
    @property
    def display_units(self):
        if self._display_units is not None:
            return self._display_units
        else:
            return str(units.ureg.Unit(self.numerator.display_units) / units.ureg.Unit(self.denominator.display_units))

    @display_units.setter
    def display_units(self, val):
        self._display_units = val

    def __getitem__(self, new_units: str) -> "JanssonDerivative":
        "Get JanssonDerivative with different display units"
        newobj = copy(self)
        newobj.display_units = new_units
        return newobj

    _display_name = None
    @property
    def display_name(self):
        if self._display_name is not None:
            return self._display_name
        else:
            return str(self)

    @display_name.setter
    def display_name(self, val):
        self._display_name = val

    def compute_property(self, compsets, cur_conds, chemical_potentials):
        if len(compsets) == 0:
            return np.nan
        problem = equilibrium_problem(cur_conds, compsets[0].phase_record)
        sensitivities = Equilibrium(list(compsets), problem, chemical_potentials, True).sensitivities()
        delta_chemical_potentials, delta_statevars, delta_phase_amounts, delta_sitefracs = \
            sensitivities_to(sensitivities, compsets, self.denominator)
        deltas = JanssonDerivativeDeltas(delta_chemical_potentials=delta_chemical_potentials,
                                         delta_statevars=delta_statevars, delta_phase_amounts=delta_phase_amounts,
                                         delta_sitefracs=delta_sitefracs, delta_parameters=None)
        if not determined(self.numerator, sensitivities, compsets, cur_conds, chemical_potentials):
            return np.nan
        return self.numerator.jansson_derivative(compsets, cur_conds, chemical_potentials, deltas)

    def __str__(self):
        return str(self.numerator)+'.'+str(self.denominator)

    def __repr__(self):
        result = f'{self.__class__.__name__}({self.numerator!r}, {self.denominator!r})'
        if self._display_units is not None:
            result += f'[{self._display_units!r}]'
        return result

    def __eq__(self, other):
        if self is other:
            return True
        if self.__class__ != other.__class__:
            return False
        if self.__dict__ == other.__dict__:
            return True
        return False

    def __hash__(self):
        return hash(str(self))