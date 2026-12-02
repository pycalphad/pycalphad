import numpy as np
from pycalphad.core.constants import ABSENT_POTENTIAL, MIN_SITE_FRACTION
from pycalphad.core.errors import ConditionError
from pycalphad.property_framework import as_property, as_quantity
from pycalphad.property_framework.computed_property import LinearCombination
from pycalphad.property_framework.units import Q_
import pycalphad.variables as v
from collections.abc import Iterable
from typing import List, NamedTuple, Optional, TYPE_CHECKING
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

class Conditions:
    _wks: "Workspace"
    _conds: List[ConditionsEntry]

    minimum_composition: float = 1e-10

    def __init__(self, wks: Optional["Workspace"]):
        self._wks = wks
        self._conds = []
        # Default to N=1
        self.__setitem__(v.N, Q_(np.atleast_1d(1.0), 'mol'))

    @staticmethod
    def without_absent_components(conds, components):
        """
        The conditions at one point (property: value) with the components that have no amount taken out of the mass
        balance (in a copy, if there are any): each gets the chemical potential ABSENT_POTENTIAL instead. These are
        the components with a mole or mass fraction of zero, and the dependent component when the fractions of the
        others add up to one (the largest of them then depends on the rest).

        A component with no amount is absent, not dilute. At the minimum composition it would still dissolve or
        form trace amounts of other phases, and its mass balance would be the difference of all the others.
        """
        for kind in (v.MoleFraction, v.MassFraction):
            fractions = [(key, float(np.asarray(value).flat[0])) for key, value in conds.items()
                         if isinstance(key, kind) and key.phase_name is None]
            present = [(key, value) for key, value in fractions if value > 0]
            removed = [key for key, value in fractions if not value > 0]
            absent = [str(key.species) for key in removed]
            if len(fractions) == len(components) - 1 and 1 - sum(value for _, value in present) < MIN_SITE_FRACTION:
                absent.extend(set(map(str, components)) - {str(key.species) for key, _ in fractions})
                removed.append(max(present, key=lambda fraction: fraction[1])[0])
            if len(removed) > 0:
                conds = type(conds)(conds)
            for key in removed:
                del conds[key]
            for component in absent:
                conds[v.MU(component)] = ABSENT_POTENTIAL
        return conds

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

        if isinstance(prop, (v.MoleFraction, v.MassFraction, v.ChemicalPotential)) and prop.species not in self._wks.components:
            raise ConditionError('{} refers to non-existent component'.format(prop))

        if isinstance(prop, LinearCombination):
            for symbol in prop.symbols:
                if symbol == 1:
                    continue
                if symbol.phase_name is not None:
                    raise ConditionError(f'{symbol} in {item} is phase-local; linear combination conditions only support overall mole fractions')
                if symbol.species not in self._wks.components:
                    raise ConditionError(f'{symbol} in {item} refers to non-existent component')

        if isinstance(prop, v.SiteFraction) and prop not in self._wks.models[prop.phase_name].variables:
            raise ConditionError('{} refers to non-existent constituent'.format(prop))

        if (prop == v.N) and np.any(value != Q_(1.0, 'mol')):
            raise ConditionError('N!=1 is not yet supported, got N={}'.format(value))
        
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
