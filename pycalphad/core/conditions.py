import numpy as np
from pycalphad.core.constants import ABSENT_POTENTIAL, MIN_SITE_FRACTION
from pycalphad.core.errors import ConditionError
from pycalphad.property_framework import as_property, as_quantity
from pycalphad.property_framework.computed_property import LinearCombination
from pycalphad.property_framework.units import Q_
import pycalphad.variables as v
from collections.abc import Iterable
from typing import cast, List, NamedTuple, Optional, TYPE_CHECKING
import warnings
import os

if TYPE_CHECKING:
    from pycalphad.core.workspace import Workspace
    from pycalphad.property_framework import ComputableProperty

class ConditionsEntry(NamedTuple):
    prop: "ComputableProperty"
    value: "Q_"

_default = object()

def unpack_condition(tup):
    """
    Convert a condition to a list of values.

    Notes
    -----
    Rules for keys of conditions dicts:
    (1) If it's numeric, treat as a point value
    (2) If it's a tuple with one element, treat as a point value
    (3) If it's a tuple with two elements, treat as lower/upper limits and guess a step size.
    (4) If it's a tuple with three elements, treat as lower/upper/step
    (5) If it's a list, ndarray or other non-tuple ordered iterable, use those values directly.

    """
    if isinstance(tup, tuple):
        if len(tup) == 1:
            return [float(tup[0])]
        elif len(tup) == 2:
            return np.arange(tup[0], tup[1], dtype=np.float64)
        elif len(tup) == 3:
            return np.arange(tup[0], tup[1], tup[2], dtype=np.float64)
        else:
            raise ValueError('Condition tuple is length {}'.format(len(tup)))
    elif isinstance(tup, Q_):
        return tup
    elif isinstance(tup, Iterable) and np.ndim(tup) != 0:
        return [float(x) for x in tup]
    else:
        return [float(tup)]

class ConditionRows(NamedTuple):
    "The conditions on amounts and potentials at one point, as linear combinations over the nonvacant elements."
    fraction_coefficients: np.ndarray  # of the mole fractions x of the elements: coefficients . x = rhs
    fraction_rhs: np.ndarray
    amount_coefficients: np.ndarray  # of the moles n of the elements: coefficients . n = rhs
    amount_rhs: np.ndarray
    fixed_chempot_indices: np.ndarray  # elements with a prescribed chemical potential
    chempot_coefficients: np.ndarray  # of the chemical potentials mu of the elements: coefficients . mu = rhs
    chempot_rhs: np.ndarray

    def of_mole_fractions(self):
        """
        Coefficients and right-hand sides of all that the conditions say about the mole fractions of the elements:
        the prescribed fractions, that they add up to one, and the ratios of the prescribed amounts (their size is
        not a matter of mole fractions).
        """
        num_elements = self.fraction_coefficients.shape[1]
        ratios = [self.amount_rhs[0] * row - rhs * self.amount_coefficients[0]
                  for row, rhs in zip(self.amount_coefficients[1:], self.amount_rhs[1:])]
        coefficients = np.concatenate([self.fraction_coefficients, np.ones((1, num_elements)),
                                       np.array(ratios, dtype=np.float64).reshape(-1, num_elements)])
        return coefficients, np.concatenate([self.fraction_rhs, [1.0], np.zeros(len(ratios))])


def condition_rows(conds, phase_records, chemical_potentials):
    """
    The conditions at one point (property: value) as ConditionRows. The prescribed chemical potentials of elements
    are written to chemical_potentials. State variables and phase-local conditions are not part of them.

    `phase_records` (a PhaseRecordFactory or PhaseRecord) has the components that the conditions are about: the
    elements, or a basis of as many combinations of them (S, with one row of elements per component). The moles of
    the components are inv(S.T) . n, so every condition on them is one on the elements:
    N(c) = k is inv(S.T)[c] . n = k, X(c) = k is (inv(S.T)[c] - k sum(inv(S.T))) . x = 0,
    W(c) = k is (M(c) inv(S.T)[c] - k M) . x = 0 with the molar masses M, B(c) = k is M(c) inv(S.T)[c] . n = k,
    B = k is M . n = k, and MU(c) = k is S[c] . mu = k.
    """
    elements = list(phase_records.nonvacant_elements)
    molar_masses = np.asarray(phase_records.molar_masses)
    moles_of = np.asarray(phase_records.component_basis_inv_T)
    moles_of_all = moles_of.sum(axis=0)
    fractions, amounts, chempots, fixed_chempot_indices = [], [], [], []

    def component(species):
        if str(species) not in phase_records.basis_component_index:
            raise ConditionError(f"{str(species)!r} is not one of the components {list(phase_records.basis_component_index)}")
        return phase_records.basis_component_index[str(species)]

    conds, absent = Conditions.without_absent_components(conds, list(phase_records.basis_component_index))
    # A component with no amount takes with it the elements that only such components have: those are absent, with
    # the chemical potential ABSENT_POTENTIAL. One whose elements the other components have too is not: that it
    # has no amount is a condition like any other (the oxygen beyond the oxides of a join).
    basis = np.asarray(phase_records.component_basis)
    present = [idx for name, idx in phase_records.basis_component_index.items() if name not in absent]
    for idx in (phase_records.basis_component_index[name] for name in absent):
        own = [el for el in np.flatnonzero(basis[idx]) if not np.any(basis[present, el])]
        if len(own) == 0:
            fractions.append((moles_of[idx], 0.0))
        for el in own:
            fixed_chempot_indices.append(int(el))
            chemical_potentials[el] = ABSENT_POTENTIAL
    for key, value in conds.items():
        if isinstance(key, str):
            # A Solver can be given the names of conditions
            key = v.N if key == 'N' else v.Moles(key[2:]) if key.startswith('N_') else v.MU(key[3:]) if key.startswith('MU_') else key
        value = float(np.asarray(value).flat[0])
        if isinstance(key, (str, v.IndependentPotential, v.SiteFraction)) or getattr(key, 'phase_name', None) is not None:
            continue
        elif isinstance(key, v.ChemicalPotential):
            constituents = {el: amount for el, amount in key.species.constituents.items() if el != 'VA'}
            if len(constituents) == 1:
                (el, amount), = constituents.items()
                fixed_chempot_indices.append(elements.index(el))
                chemical_potentials[elements.index(el)] = value / amount
            else:
                chempots.append(([constituents.get(el, 0.0) for el in elements], value))
        elif isinstance(key, v.MassFraction):
            idx = component(key.species)
            fractions.append((phase_records.component_molar_masses[idx] * moles_of[idx] - value * molar_masses, 0.0))
        elif isinstance(key, v.MoleFraction):
            if phase_records.basis_is_trivial:
                fractions.append((moles_of[component(key.species)], value))
            else:
                fractions.append((moles_of[component(key.species)] - value * moles_of_all, 0.0))
        elif isinstance(key, v.Mass):
            species = getattr(key, 'species', None)
            amounts.append((molar_masses if species is None else
                            phase_records.component_molar_masses[component(species)] * moles_of[component(species)], value))
        elif isinstance(key, v.Moles):
            species = getattr(key, 'species', None)
            amounts.append((np.ones(len(elements)) if species is None else moles_of[component(species)], value))
        elif isinstance(key, LinearCombination):
            # sum(a X(c)) + constant = value, or (sum(a X(c)) + constant) / X(d) = value, times the moles of all
            coefficients = np.zeros(len(elements))
            constant = 0.0
            for symbol, coefficient in zip(key.symbols, key.coefs):
                if symbol == 1:
                    constant = float(coefficient)
                else:
                    coefficients = coefficients + float(coefficient) * moles_of[component(symbol.species)]
            if key.denominator == 1:
                fractions.append((coefficients - (value - constant) * moles_of_all, 0.0))
            else:
                fractions.append((coefficients + constant * moles_of_all - value * moles_of[component(key.denominator.species)], 0.0))
        else:
            raise ValueError(f'Unsupported condition {key}')

    def rows(pairs):
        return (np.array([coefficients for coefficients, _ in pairs], dtype=np.float64).reshape(-1, len(elements)),
                np.array([rhs for _, rhs in pairs], dtype=np.float64))
    return ConditionRows(*rows(fractions), *rows(amounts), np.array(fixed_chempot_indices, dtype=np.int32), *rows(chempots))


class Conditions:
    _wks: "Workspace"
    _conds: List[ConditionsEntry]

    minimum_composition: float = 1e-10

    def __init__(self, wks: Optional["Workspace"]):
        self._wks = wks
        self._conds = []

    @staticmethod
    def without_absent_components(conds, components):
        """
        The conditions at one point (property: value) without those of the components that have no amount (in a
        copy, if there are any), and the names of those components. These are the components with a mole or mass
        fraction of zero, and the dependent component when the fractions of the others add up to one (the largest
        of them then depends on the rest).

        A component with no amount is absent, not dilute. At the minimum composition it would still dissolve or
        form trace amounts of other phases, and its mass balance would be the difference of all the others.
        """
        absent = []
        for kind in (v.MoleFraction, v.MassFraction):
            fractions = [(key, float(np.asarray(value).flat[0])) for key, value in conds.items()
                         if isinstance(key, kind) and key.phase_name is None]
            present = [(key, value) for key, value in fractions if value > 0]
            removed = [key for key, value in fractions if not value > 0]
            absent.extend(str(key.species) for key in removed)
            if len(fractions) == len(components) - 1 and 1 - sum(value for _, value in present) < MIN_SITE_FRACTION:
                absent.extend(set(map(str, components)) - {str(key.species) for key, _ in fractions})
                removed.append(max(present, key=lambda fraction: fraction[1])[0])
            if len(removed) > 0:
                conds = type(conds)(conds)
            for key in removed:
                del conds[key]
        return conds, absent

    @classmethod
    def from_dict(cls, d):
        if isinstance(d, Conditions):
            return d
        obj = cls(wks=None)
        obj.update(d)
        return obj

    def _find_matching_index(self, prop: "ComputableProperty"):
        for idx, (key, _) in enumerate(self._conds):
            # TODO: Use more sophisticated matching
            if str(prop) == str(key):
                return idx
        return None

    @classmethod
    def cast_from(cls, key) -> "Conditions":
        return cls.from_dict(key)

    def __getitem__(self, item):
        key = as_property(item)
        idx = self._find_matching_index(key)
        if idx is None:
            raise IndexError(f"{item} is not a condition")
        entry = self._conds[idx]
        # Important to use the _key_ display_units, and not the entry.prop
        # This is because v.T['K'] == v.T['degC'], so conditions can be
        # stored and queried with distinct units
        return entry.value.to(key.display_units).magnitude

    def get(self, item, default=_default):
        try:
            return self.__getitem__(item)
        except IndexError:
            if default is not _default:
                return default
            else:
                raise

    def __delitem__(self, item):
        idx = self._find_matching_index(as_property(item))
        if idx is None:
            raise IndexError(f"{item} is not a condition")
        del self._conds[idx]
    
    def _fractions_within_limits(self, prop, fractions):
        """
        Fractions clipped to their limits. Of the mole and mass fractions of the system, zero and one are exact: a
        component with no amount is absent (without_absent_components). What the lower limit of the site fractions
        leaves of an absent component in a result is zero as well.
        """
        minimum = MIN_SITE_FRACTION if isinstance(prop, v.SiteFraction) else self.minimum_composition
        exact = 100 * MIN_SITE_FRACTION if not isinstance(prop, v.SiteFraction) and prop.phase_name is None else -np.inf
        within = [0.0 if fraction < exact else 1.0 if 1 - fraction < exact else min(max(fraction, minimum), 1 - minimum)
                  for fraction in fractions]
        # "Zero" composition is a common pattern. Do not warn for that case.
        if any(0 < fraction < minimum <= clipped for fraction, clipped in zip(fractions, within)):
            warnings.warn(f"Some specified compositions are below the minimum allowed composition of {minimum}.")
        return within

    def __setitem__(self, item, value):
        prop = as_property(item)
        if isinstance(prop, (v.MoleFraction, v.MassFraction, v.SiteFraction)):
            vals = unpack_condition(value)
            if isinstance(vals, Q_):
                vals = vals.to(prop.implementation_units).magnitude
            value = self._fractions_within_limits(prop, vals)
        else:
            value = unpack_condition(value)

        if len(value) == 0:
            raise ConditionError('Condition cannot be zero-length array')

        value = as_quantity(prop, value).to(prop.implementation_units)

        if isinstance(prop, (v.MoleFraction, v.MassFraction)) and prop.species not in self._wks.components:
            raise ConditionError('{} refers to non-existent component'.format(prop))
        if isinstance(prop, v.ChemicalPotential) and prop.species not in self._wks.components:
            # MU(component) is well-defined for any component over the system's elements
            # (a fixed linear combination of element chemical potentials), even if the
            # component is not part of the (possibly redefined) component basis.
            active_elements = set()
            for comp in self._wks.components:
                active_elements.update(comp.constituents.keys())
            missing = set(prop.species.constituents.keys()) - {'VA'} - active_elements
            if missing:
                raise ConditionError(f'{prop} refers to non-existent elements {sorted(missing)}')

        if isinstance(prop, LinearCombination):
            for symbol in prop.symbols:
                if symbol == 1:
                    continue
                if symbol.phase_name is not None:
                    raise ConditionError(f'{symbol} in {item} is phase-local; linear combination conditions only support overall mole fractions')
                if symbol.species not in self._wks.components:
                    raise ConditionError(f'{symbol} in {item} refers to non-existent component')

        if isinstance(prop, v.Moles) and getattr(prop, "phase_name", None) is not None:
            raise ConditionError(f"{prop}: phase-local moles conditions are not supported")

        if isinstance(prop, (v.Moles, v.MassFraction, v.MoleFraction, v.ChemicalPotential)) and getattr(prop, "species", None) is not None:
            if prop.species.number_of_atoms == 0:
                raise ConditionError(f"{prop}: pure vacancy components cannot be conditions")
            # ChemicalPotential of a non-basis component is allowed (validated above)
            if not isinstance(prop, v.ChemicalPotential) and prop.species not in self._wks.components:
                raise ConditionError(f"{prop} refers to non-existent component")

        if isinstance(prop, v.SiteFraction) and prop not in self._wks.models[prop.phase_name].variables:
            raise ConditionError('{} refers to non-existent constituent'.format(prop))

        if isinstance(prop, v.Moles) and np.any(np.asarray(value.magnitude) <= 0):
            raise ConditionError('{} must be positive, got {}'.format(prop, value))

        entry = ConditionsEntry(prop=prop, value=value)

        idx = self._find_matching_index(prop)

        if idx is None:
            # Condition is not yet specified
            self._conds.append(entry)
        else:
            self._conds[idx] = entry

        self._conds = sorted(self._conds, key=lambda k: str(k[0]))

    def keys(self):
        for key, _ in self._conds:
            yield key

    def str_keys(self):
        for key, _ in self._conds:
            yield str(key)

    def values(self, units='display_units'):
        for key, value in self._conds:
            yield value.to(getattr(key, units, '')).magnitude

    def update(self, d):
        for key, value in d.items():
            self.__setitem__(key, value)

    def items(self, units='display_units'):
        for key, value in self._conds:
            yield key, value.to(getattr(key, units, '')).magnitude

    def __len__(self):
        return len(self._conds)

    def __iter__(self):
        yield from self.keys()

    def __str__(self):
        result = ""
        with np.printoptions(threshold=10):
            for key, value in self._conds:
                result += str(key) + "=" + str(value) + os.linesep
        return result

    __repr__ = __str__
