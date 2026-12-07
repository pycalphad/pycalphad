import numpy as np
from pycalphad.core.constants import ABSENT_POTENTIAL, COMPOSITION_RESOLUTION, MIN_SITE_FRACTION
from pycalphad.core.errors import ConditionError
from pycalphad.property_framework import as_property, as_quantity
from pycalphad.property_framework.computed_property import LinearCombination
from pycalphad.property_framework.units import Q_
import pycalphad.variables as v
from collections.abc import Iterable, Mapping, Sequence
from typing import List, NamedTuple, Optional, TYPE_CHECKING
import warnings
import os

if TYPE_CHECKING:
    from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
    from pycalphad.core.phase_rec import PhaseRecord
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
    fraction_names: tuple  # the conditions that the rows are of
    amount_coefficients: np.ndarray  # of the moles n of the elements: coefficients . n = rhs
    amount_rhs: np.ndarray
    amount_names: tuple
    fixed_chempot_indices: np.ndarray  # elements with a fixed chemical potential, the absent elements too
    absent_element_indices: np.ndarray  # elements that only components with no amount have
    chempot_coefficients: np.ndarray  # of the chemical potentials mu of the elements: coefficients . mu = rhs
    chempot_rhs: np.ndarray
    chempot_names: tuple

    def of_mole_fractions(self):
        """
        Coefficients and right-hand sides of all rows on the mole fractions of the elements. The rows are the prescribed
        fractions, the sum of the fractions, which is one, and the ratios of the prescribed amounts. The size of the
        prescribed amounts does not change the mole fractions.
        """
        num_elements = self.fraction_coefficients.shape[1]
        ratios = [self.amount_rhs[0] * row - rhs * self.amount_coefficients[0]
                  for row, rhs in zip(self.amount_coefficients[1:], self.amount_rhs[1:])]
        coefficients = np.concatenate([self.fraction_coefficients, np.ones((1, num_elements)),
                                       np.array(ratios, dtype=np.float64).reshape(-1, num_elements)])
        return coefficients, np.concatenate([self.fraction_rhs, [1.0], np.zeros(len(ratios))])


def fixed_composition_is_negative(coefficients: np.ndarray, rhs: np.ndarray) -> bool:
    """
    Whether the rows on the mole fractions of the elements (ConditionRows.of_mole_fractions) fix all mole fractions, and
    the mole fraction of an element is negative. No composition meets the rows then, for example X(A) + X(B) > 1 in
    A-B-C. In the basis AO2, B2O3, O2, the composition X(AO2) = 0.6, X(B2O3) = 0.5 exists, because the fraction
    X(O2) = -0.1 leaves positive fractions of the elements.
    """
    if coefficients.shape[0] != coefficients.shape[1]:
        return False
    try:
        return bool(np.any(np.linalg.solve(coefficients, rhs) < -COMPOSITION_RESOLUTION))
    except np.linalg.LinAlgError:
        return False


def _fraction_row(key, value: float, numerator: np.ndarray, denominator: np.ndarray) -> tuple[np.ndarray, float, str]:
    """
    The row of the condition `key` = value on a fraction, its right-hand side and its name. The row over the mole
    fractions x of the elements is (numerator - value * denominator) . x = 0. The row of the mole fraction of one
    element among all atoms is numerator . x = value. SystemSpecification can then use the balance of the dependent
    element in place of the balance of the element with the largest fraction. No composition of the elements meets a
    fraction whose row has coefficients of one sign, for example a negative fraction of an element, so the function
    raises a ConditionError for it. A fraction of a component can be negative.
    """
    plain = np.all(denominator == 1) and sorted(numerator)[-2:] == [0, 1]
    row = numerator if plain else numerator - value * denominator
    if isinstance(key, v.MolesRatio) and ((not 0 <= value <= 1) if plain else (min(row) > 0 or max(row) < 0)):
        raise ConditionError(f'No composition of the elements has {key} = {value}')
    return row, value if plain else 0.0, str(key)


def condition_rows(conds: Mapping, phase_records: "PhaseRecordFactory | PhaseRecord",
                   chemical_potentials: np.ndarray) -> ConditionRows:
    """
    The conditions at one point, a dict of property to value, as ConditionRows. The function writes the prescribed
    chemical potentials of elements to chemical_potentials. State variables and phase-local conditions are not part of
    the rows.

    `phase_records`, a PhaseRecordFactory or a PhaseRecord, has the components of the conditions. The components are the
    elements, or a basis of as many combinations of the elements (S, with one row of elements for each component). The
    moles, the mass or a fraction of components is a linear combination of the moles of the elements, or the ratio of
    two such combinations (the `coefficients` of the property). The row of an amount is numerator . n = value. The row
    of a fraction is (numerator - value * denominator) . x = 0. The row of MU(c) = k is S[c] . mu = k.
    """
    phase_records = getattr(phase_records, 'phase_record_factory', phase_records)
    elements = list(phase_records.nonvacant_elements)
    components = phase_records.basis_component_index
    fractions, amounts, chempots, fixed_chempot_indices, absent_elements = [], [], [], [], []

    conds, absent = Conditions.without_absent_components(conds, phase_records.basis_components)
    # A component with no amount makes absent the elements that only components with no amount have. These elements get
    # the fixed chemical potential ABSENT_POTENTIAL. If the other components have all elements of a component with no
    # amount, that component is not absent. Its zero amount is then a condition like other conditions, for example zero
    # oxygen beyond the oxides of a join.
    basis = np.asarray(phase_records.component_basis)
    present = [idx for name, idx in components.items() if name not in absent]
    for name in absent:
        own = [el for el in np.flatnonzero(basis[components[name]]) if not np.any(basis[present, el])]
        if len(own) == 0:
            fractions.append((phase_records.component_rows[name][0], 0.0, str(v.X(name))))
        for el in own:
            fixed_chempot_indices.append(int(el))
            absent_elements.append(int(el))
            chemical_potentials[el] = ABSENT_POTENTIAL
    for key, value in conds.items():
        if isinstance(key, str):
            # A Solver can be given the names of conditions
            key = v.N if key == 'N' else v.Moles(key[2:]) if key.startswith('N_') else v.MU(key[3:]) if key.startswith('MU_') else key
        value = float(np.asarray(value).flat[0])
        if isinstance(key, (str, v.IndependentPotential, v.SiteFraction)) or getattr(key, 'phase_name', None) is not None:
            continue
        for symbol in getattr(key, 'symbols', [key]):
            if getattr(symbol, 'species', None) is not None and str(symbol.species) not in components:
                raise ConditionError(f"{str(symbol.species)!r} is not one of the components {list(components)}")
        if isinstance(key, v.ChemicalPotential):
            # The chemical potential of a component is the combination of the chemical potentials of its elements
            row = basis[components[str(key.species)]]
            if np.count_nonzero(row) == 1:
                el = int(np.flatnonzero(row)[0])
                fixed_chempot_indices.append(el)
                chemical_potentials[el] = value / row[el]
            else:
                chempots.append((row, value, str(key)))
            continue
        if not hasattr(key, 'coefficients'):
            raise ValueError(f'Unsupported condition {key}')
        numerator, denominator = key.coefficients(phase_records)
        if denominator is None:
            amounts.append((numerator, value, str(key)))
        else:
            fractions.append(_fraction_row(key, value, numerator, denominator))

    def rows(triples):
        return (np.array([coefficients for coefficients, _, _ in triples], dtype=np.float64).reshape(-1, len(elements)),
                np.array([rhs for _, rhs, _ in triples], dtype=np.float64), tuple(name for _, _, name in triples))
    return ConditionRows(*rows(fractions), *rows(amounts), np.array(fixed_chempot_indices, dtype=np.int32),
                         np.array(absent_elements, dtype=np.int32), *rows(chempots))


class Conditions:
    _wks: "Workspace"
    _conds: List[ConditionsEntry]

    minimum_composition: float = 1e-10

    def __init__(self, wks: Optional["Workspace"]):
        self._wks = wks
        self._conds = []

    @staticmethod
    def without_absent_components(conds: Mapping, components: Sequence[v.Component]) -> tuple[Mapping, list[str]]:
        """
        The conditions at one point, a dict of property to value, without the conditions of the components that have no
        amount, and the names of those components. The function changes a copy of the conditions. The components with no
        amount are the components with a mole or mass fraction of zero, and the dependent component when the fractions
        of the other components add up to one. In the second case the largest fraction is removed, because it depends on
        the other fractions.

        A component with no amount is absent and not dilute. At the minimum composition, the component would still
        dissolve in phases or form trace amounts of other phases, and its mass balance would be the difference of all
        the other mass balances.
        """
        absent = []
        for kind in (v.MoleFraction, v.MassFraction):
            fractions = [(key, float(np.asarray(value).flat[0])) for key, value in conds.items()
                         if isinstance(key, kind) and key.phase_name is None]
            present = [(key, value) for key, value in fractions if value != 0]
            removed = [key for key, value in fractions if value == 0]
            absent.extend(str(key.species) for key in removed)
            total = sum(value for _, value in present)
            if len(fractions) == len(components) - 1 and abs(1 - total) < COMPOSITION_RESOLUTION:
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
        Fractions clipped to their limits. For the mole and mass fractions of the system, zero and one are exact,
        because a component with no amount is absent (without_absent_components). A fraction up to
        COMPOSITION_RESOLUTION, which is what the lower limit of the site fractions leaves of an absent component in a
        result, is zero too. A fraction of the system below zero or above one is not clipped, because a fraction of a
        component of several elements can be negative (an oxygen deficit is a negative X(O2) of the components AO2,
        B2O3, O2). condition_rows raises for a fraction that no composition of the elements has.
        """
        minimum = MIN_SITE_FRACTION if isinstance(prop, v.SiteFraction) else self.minimum_composition
        of_system = not isinstance(prop, v.SiteFraction) and prop.phase_name is None
        exact = COMPOSITION_RESOLUTION if of_system else -np.inf
        within = [0.0 if abs(fraction) < exact else 1.0 if abs(1 - fraction) < exact
                  else fraction if of_system and not 0 < fraction < 1 else min(max(fraction, minimum), 1 - minimum)
                  for fraction in fractions]
        # "Zero" composition is a common pattern. Do not warn for that case.
        if any(0 < fraction < minimum <= clipped for fraction, clipped in zip(fractions, within)):
            warnings.warn(f"Some specified compositions are below the minimum allowed composition of {minimum}.")
        return within

    def _check(self, prop, value):
        "Raise a ConditionError for a condition on what the system does not have, or with a value that it cannot have."
        components = self._wks.components
        symbols = [symbol for symbol in prop.symbols if symbol != 1] if isinstance(prop, LinearCombination) else [prop]
        for symbol in symbols:
            species = getattr(symbol, 'species', None)
            phase_name = getattr(symbol, 'phase_name', None)
            if isinstance(symbol, v.SiteFraction):
                if symbol not in self._wks.models[phase_name].variables:
                    raise ConditionError(f'{symbol} refers to non-existent constituent')
            elif phase_name is not None and (symbol is not prop or isinstance(symbol, v.Moles)):
                raise ConditionError(f'{symbol} is of one phase: moles, masses and the terms of a linear combination can only be of the system')
            elif species is not None and species.number_of_atoms == 0:
                raise ConditionError(f'{symbol}: pure vacancy components cannot be conditions')
            elif species is not None and species not in components:
                raise ConditionError(f'{symbol} is not of one of the components {[str(c) for c in components]}')
        if isinstance(prop, v.Moles) and np.any(np.asarray(value.magnitude) <= 0):
            raise ConditionError(f'{prop} must be positive, got {value}')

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

        self._check(prop, value)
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
