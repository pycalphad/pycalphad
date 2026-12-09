#pylint: disable=C0103,R0903,W0232
"""
Classes and constants for representing thermodynamic variables.
"""

from typing import Optional
from symengine import Float, Symbol
from pycalphad.core.cache import lru_cache
from pycalphad.io.grammar import parse_chemical_formula
from pycalphad.property_framework.types import JanssonDerivativeDeltas
from pycalphad.core.equilibrium_system import site_fraction_differential, state_variable_differential, \
    chemical_potential_differential, fixed_condition_row_differential
from pycalphad.core.errors import ConditionError
import numpy as np
from copy import copy


def _component_rows(component: "Component", phase_record) -> tuple[np.ndarray, np.ndarray, float]:
    """
    The coefficients over the nonvacant elements of the moles of `component` and of the moles that `component` is a
    fraction of, and the molar mass of `component` (PhaseRecordFactory.component_rows). `phase_record` is a PhaseRecord
    or a PhaseRecordFactory.
    """
    factory = getattr(phase_record, 'phase_record_factory', phase_record)
    try:
        return factory.component_rows[str(component)]
    except KeyError:
        raise ConditionError(
            f"Component {str(component)!r} is not part of the calculation's component basis "
            f"{[str(c) for c in factory.basis_components]}; only basis components and pure "
            f"elements can be requested as N/X/W outputs.") from None


def _jansson_deltas(state, delta_chemical_potentials, delta_statevars, delta_phase_amounts):
    "JanssonDerivativeDeltas of the differentials, with those of the site fractions (Sundman et al, 2015, Eq. 73)."
    delta_sitefracs = [site_fraction_differential(cs_state, delta_chemical_potentials, delta_statevars)
                       for cs_state in state.cs_states]
    return JanssonDerivativeDeltas(delta_chemical_potentials=delta_chemical_potentials, delta_statevars=delta_statevars,
                                   delta_phase_amounts=delta_phase_amounts, delta_sitefracs=delta_sitefracs,
                                   delta_parameters=None)


class Component(object):
    """
    A chemical component, either a pure element or a linear combination of pure elements.

    Attributes
    ----------
    name : string
        Name of the component
    constituents : dict
        Dictionary of {element: quantity} where the element is a string and the quantity a float.
    """
    def __new__(cls, name, constituents=None):
        if constituents is not None:
            new_self = object.__new__(cls)
            new_self.name = name
            new_self.constituents = constituents
            return new_self
        else:
            arg = name
        # if a Component is passed in, return it
        if arg.__class__ == cls:
            return arg
        new_self = object.__new__(cls)
        if isinstance(arg, Species):
            # TODO: maybe should have some base class so Component-Species aren't coupled, but it's probably okay?
            new_self.name = arg.name
            new_self.constituents = arg.constituents
            return new_self
        if arg == '*':
            new_self = object.__new__(cls)
            new_self.name = '*'
            new_self.constituents = dict()
            return new_self
        if arg is None:
            new_self = object.__new__(cls)
            new_self.name = ''
            new_self.constituents = dict()
            return new_self

        if isinstance(arg, str):
            parse_list = parse_chemical_formula(arg.upper())
        else:
            parse_list = arg
        new_self.name = name
        parse_list = parse_list[0]
        new_self.constituents = dict(parse_list)
        return new_self

    def __getnewargs__(self):
        return self.name, self.constituents

    def __eq__(self, other):
        """Two components are the same if their names and constituents are the same."""
        if isinstance(other, self.__class__):
            return (self.name == other.name) and (self.constituents == other.constituents)
        else:
            return False

    def __ne__(self, other):
        return not self.__eq__(other)

    def __lt__(self, other):
        return self.escaped_name < other.escaped_name

    def __str__(self):
        return self.name

    @classmethod
    def cast_from(cls, s: str) -> "Component":
        return cls(s)

    @property
    def number_of_atoms(self):
        "Number of atoms per formula unit. Vacancies do not count as atoms."
        return sum(value for key, value in self.constituents.items() if key != 'VA')

    def __repr__(self):
        if self.name == '*':
            return str(self.__class__.__name__)+'(\'*\')'
        if self.name == '':
            return str(self.__class__.__name__)+"(None)"
        constituents = ''.join(['{}{}'.format(el, val) for el, val in sorted(self.constituents.items(), key=lambda t: t[0])])
        return str(self.__class__.__name__) + f"(\'{self.name.upper()}\', \'{constituents}\')"

    def __hash__(self):
        return hash(self.name)

    @property
    def escaped_name(self):
        "Name safe to embed in the variable name of complex arithmetic expressions."
        return str(self)

class Species(object):
    """
    A chemical species.

    Attributes
    ----------
    name : string
        Name of the specie
    constituents : dict
        Dictionary of {element: quantity} where the element is a string and the quantity a float.
    charge : int
        Integer charge. Can be positive or negative.
    """
    def __new__(cls, name, constituents=None, charge=0):
        if constituents is not None:
            new_self = object.__new__(cls)
            new_self.name = name
            new_self.constituents = constituents
            new_self.charge = charge
            return new_self
        else:
            arg = name
        # if a Species is passed in, return it
        if arg.__class__ == cls:
            return arg
        new_self = object.__new__(cls)
        if isinstance(arg, Component):
            # TODO: maybe should have some base class so Component-Species aren't coupled, but it's probably okay?
            new_self.name = arg.name
            new_self.constituents = arg.constituents
            new_self.charge = 0
            return new_self
        if arg == '*':
            new_self = object.__new__(cls)
            new_self.name = '*'
            new_self.constituents = dict()
            new_self.charge = 0
            return new_self
        if arg is None:
            new_self = object.__new__(cls)
            new_self.name = ''
            new_self.constituents = dict()
            new_self.charge = 0
            return new_self

        if isinstance(arg, str):
            parse_list = parse_chemical_formula(arg.upper())
        else:
            parse_list = arg
        new_self.name = name
        new_self.charge = parse_list[1]
        parse_list = parse_list[0]
        new_self.constituents = dict(parse_list)
        return new_self

    def __getnewargs__(self):
        return self.name, self.constituents, self.charge

    def __eq__(self, other):
        """Two species are the same if their names and constituents are the same."""
        if isinstance(other, self.__class__):
            return (self.name == other.name) and (self.constituents == other.constituents)
        else:
            return False

    def __ne__(self, other):
        return not self.__eq__(other)

    def __lt__(self, other):
        # escaped_name to match sorting order of SiteFraction objects
        return self.escaped_name < other.escaped_name

    def __str__(self):
        return self.name

    @classmethod
    def cast_from(cls, s: str) -> "Species":
        return cls(s)

    @property
    def escaped_name(self):
        "Name safe to embed in the variable name of complex arithmetic expressions."
        return str(self).replace('-', '_NEG').replace('+', '_POS').replace('/', 'Z')

    @property
    def number_of_atoms(self):
        "Number of atoms per formula unit. Vacancies do not count as atoms."
        return sum(value for key, value in self.constituents.items() if key != 'VA')

    @property
    def weight(self):
        "Number of grams per formula unit."
        return NotImplementedError

    def __repr__(self):
        if self.name == '*':
            return str(self.__class__.__name__)+'(\'*\')'
        if self.name == '':
            return str(self.__class__.__name__)+"(None)"
        species_constituents = ''.join(
            ['{}{}'.format(el, val) for el, val in sorted(self.constituents.items(), key=lambda t: t[0])])
        if self.charge == 0:
            repr_str = "(\'{0}\', \'{1}\')"
        else:
            repr_str = "(\'{0}\', \'{1}\', charge={2})"
        return str(self.__class__.__name__)+repr_str.format(self.name.upper(), species_constituents, self.charge)

    def __hash__(self):
        return hash(self.name)


def unpack_components(components: "Sequence[Component | Species | str]", dbf: Optional["Database"] = None):
    """
    Build a set of Components from ones provided by the caller.

    The components can be given as:
    1. Component objects, which are directly used
    2. Species objects, which will be converted to Component objects
    3. str objects, which will be resolved to a Component by:

        a) matching with the name of a Species object present in the Database, or
        b) by parsing the string via the Component constructor

    Parameters
    ----------
    comps : Sequence[Component | Species | str]
        Names of components to consider in the calculation.
    dbf : Optional[Database]
        Thermodynamic database containing elements and species. If no database is
        passed, constructing Component objects via pattern matching to Species defined
        in the Database (3a) will not be possible.

    Returns
    -------
    set
        Set of Component objects

    Examples
    --------
    >>> from pycalphad import Database, variables as v
    >>> dbf = Database()
    >>> dbf.species.add(v.Species("WCL4", {"W": 1, "CL": 4}))
    >>> dbf.species.add(v.Species("H+", {"H": 1.0}, charge=1.0))
    >>> unpack_components([v.Component("NACL"), v.Species("H2O"), "SIO2", "K1CL1", "WCL4", "H+"], dbf)
    """
    desired_components = set()
    if dbf is not None:
        known_species = {sp.name: sp for sp in dbf.species}
    else:
        known_species = {}
    for c in components:
        if isinstance(c, Component):
            desired_components.add(c)
        elif isinstance(c, Species):
            desired_components.add(Component(c.name, c.constituents))
        else:
            if c in known_species:
                c = known_species[c]
                desired_components.add(Component(c.name, c.constituents))
            else:
                desired_components.add(Component(c))
    return desired_components


class StateVariable(Symbol):
    """
    State variables are symbols with built-in assumptions of being real.
    """
    implementation_units = ''
    display_units = ''

    @lru_cache(maxsize=10000)
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls, *args, **kwargs)

    @property
    def display_name(self):
        return self.name

    def __init__(self, name):
        super().__init__(name.upper())

    @property
    def shape(self):
        return tuple()

    @property
    def is_global_property(self):
        return (not hasattr(self, 'phase_name')) or (self.phase_name is None)

    @property
    def multiplicity(self):
        if self.phase_name is not None:
            tokens = self.phase_name.split('#')
            if len(tokens) > 1:
                return int(tokens[1])
            else:
                return 1
        else:
            return None

    @property
    def phase_name_without_suffix(self):
        if self.phase_name is not None:
            tokens = self.phase_name.split('#')
            return tokens[0]
        else:
            return None

    def filtered(self, input_compsets):
        "Return a generator of CompositionSets applicable to the current property"
        multiplicity_seen = 0
        of_phase = not self.is_global_property

        for cs_idx, compset in enumerate(input_compsets):
            if of_phase and compset.phase_record.phase_name != self.phase_name_without_suffix:
                continue
            if (compset.NP == 0) and (not compset.fixed):
                continue
            if of_phase:
                multiplicity_seen += 1
                if self.multiplicity != multiplicity_seen:
                    continue
            yield cs_idx, compset

    def compute_property(self, compsets, cur_conds, chemical_potentials):
        if len(compsets) == 0:
            return np.nan
        state_variables = compsets[0].phase_record.state_variables
        statevar_idx = state_variables.index(self)
        return compsets[0].dof[statevar_idx]

    def jansson_derivative(self, compsets, cur_conds, chemical_potentials, deltas: JanssonDerivativeDeltas):
        "Compute Jansson derivative with self as numerator, with the given deltas"
        state_variables = compsets[0].phase_record.state_variables
        statevar_idx = state_variables.index(self)
        return deltas.delta_statevars[statevar_idx]

    def jansson_deltas(self, spec, state) -> JanssonDerivativeDeltas:
        state_variables = state.compsets[0].phase_record.state_variables
        statevar_idx = sorted(state_variables, key=str).index(self)
        return _jansson_deltas(state, *state_variable_differential(spec, state, statevar_idx))

    def __reduce__(self):
        return self.__class__, (self.name,)

    @classmethod
    @lru_cache(maxsize=10000)
    def _with_display_units(cls, args, display_units):
        "Shared display_units variant, so unit overrides don't allocate each time; StateVariable objects are never freed (gh-656)"
        newobj = copy(cls(*args))
        newobj.display_units = display_units
        return newobj

    def __reduce_ex__(self, protocol):
        cls, args = self.__reduce__()
        if 'display_units' in self.__dict__:
            return cls._with_display_units, (args, self.display_units)
        return cls, args

    def __eq__(self, other):
        """Two species are the same if their names are the same."""
        if isinstance(other, self.__class__):
            return self.name == other.name
        else:
            return False

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((self.__class__, self.name))

    def __getitem__(self, new_units: str) -> "StateVariable":
        "Get StateVariable with different display units"
        cls, args = self.__reduce__()
        if self.__dict__ == cls(*args).__dict__:
            return cls._with_display_units(args, new_units)
        newobj = copy(self)
        newobj.display_units = new_units
        return newobj

    __iter__ = None  # gh-547

    def __copy__(self):
        """Create a shallow copy that bypasses the __new__ cache.

        This is necessary because @lru_cache on __new__ would otherwise
        return the same cached object, causing mutations on the 'copy'
        to affect the original.
        """
        # Access the uncached __new__ via the __wrapped__ attribute
        # that lru_cache provides
        cls = self.__class__
        wrapped_new = cls.__new__.__wrapped__

        # Get the args needed to reconstruct this object from __reduce__
        reduce_result = self.__reduce__()
        _, args = reduce_result[0], reduce_result[1]

        # Create new object bypassing the cache
        newobj = wrapped_new(cls, *args)

        # Run __init__ to set up instance attributes
        newobj.__init__(*args)

        # Copy any instance-level attribute overrides (like display_units)
        # StateVariable subclasses may have __dict__ even though Symbol uses __slots__
        if hasattr(self, '__dict__'):
            newobj.__dict__.update(self.__dict__)

        return newobj

    def __deepcopy__(self, memo):
        # StateVariable objects are never freed (gh-656), so deepcopy must not allocate. Use copy to mutate.
        return self

class SiteFraction(StateVariable):
    """
    Site fractions are symbols with built-in assumptions of being real
    and nonnegative. The constructor handles formatting of the name.
    """
    implementation_units = 'fraction'
    display_units = 'fraction'
    def __init__(self, phase_name, subl_index, species): #pylint: disable=W0221
        varname = phase_name + str(subl_index) + Species(species).escaped_name
        #pylint: disable=E1121
        super().__init__(varname)
        self.phase_name = phase_name.upper()
        if subl_index == '*':
            self.sublattice_index = '*'
        else:
            self.sublattice_index = int(subl_index)
        self.species = Species(species)
        if '#' in phase_name:
            self._self_without_suffix = self.__class__(self.phase_name_without_suffix, subl_index, species)
        else:
            self._self_without_suffix = self

    def compute_property(self, compsets, cur_conds, chemical_potentials):
        result = np.atleast_1d(np.full(self.shape, fill_value=np.nan))
        state_variables = None
        for _, compset in self.filtered(compsets):
            # we'll only hit this code path if this phase is present in the list of compsets
            if state_variables is None:
                state_variables = compsets[0].phase_record.state_variables
            if np.all(np.isnan(result)):
                result[0] = 0.0
            site_fractions = compset.phase_record.variables
            sitefrac_idx = site_fractions.index(self._self_without_suffix)
            result[0] += compset.dof[len(state_variables)+sitefrac_idx]
        return result

    def __reduce__(self):
        return self.__class__, (self.phase_name, self.sublattice_index, self.species)

    def __eq__(self, other):
        """Two species are the same if their names and constituents are the same."""
        if isinstance(other, self.__class__):
            return self.name == other.name
        else:
            return False

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((self.phase_name, self.sublattice_index, self.species))

    def expand_wildcard(self, phase_names=None, components=None, sublattice_indices=None):
        if phase_names is not None:
            return [self.__class__(phase_name, self.sublattice_index, self.species) for phase_name in phase_names]
        elif components is not None:
            return [self.__class__(self.phase_name, self.sublattice_index, comp) for comp in components]
        elif sublattice_indices is not None:
            return [self.__class__(self.phase_name, idx, self.species) for idx in sublattice_indices]
        else:
            raise ValueError('All arguments are None')

    def _latex(self, printer=None):
        "LaTeX representation."
        return r'y^{\mathrm{'+self.phase_name.replace('_', '-') + \
            '}}_{'+str(self.sublattice_index)+r',\mathrm{'+self.species.escaped_name+'}}'

    def __str__(self):
        "String representation."
        if self.sublattice_index == '*':
            return 'Y(%s,%s,%s)' % \
                (self.phase_name, self.sublattice_index, self.species.escaped_name)
        else:
            return 'Y(%s,%d,%s)' % \
                (self.phase_name, self.sublattice_index, self.species.escaped_name)

class PhaseFraction(StateVariable):
    """
    Phase fractions are symbols with built-in assumptions of being real
    and nonnegative. The constructor handles formatting of the name.
    """
    implementation_units = 'fraction'
    display_units = 'fraction'
    def __init__(self, phase_name): #pylint: disable=W0221
        varname = 'NP_' + str(phase_name)
        super().__init__(varname)
        self.phase_name = phase_name.upper()

    def compute_property(self, compsets, cur_conds, chemical_potentials):
        result = np.atleast_1d(np.full(self.shape, fill_value=np.nan))
        for _, compset in self.filtered(compsets):
            if np.all(np.isnan(result[0])):
                result[0] = 0.0
            result[0] += compset.NP
        return result

    def jansson_derivative(self, compsets, cur_conds, chemical_potentials, deltas: JanssonDerivativeDeltas):
        "Compute Jansson derivative with self as numerator, with the given deltas"
        jansson_derivative = np.nan
        for idx, _ in self.filtered(compsets):
            if np.isnan(jansson_derivative):
                jansson_derivative = 0.0
            jansson_derivative += deltas.delta_phase_amounts[idx]
        return jansson_derivative

    def expand_wildcard(self, phase_names):
        return [self.__class__(phase_name) for phase_name in phase_names]

    def __reduce__(self):
        return self.__class__, (self.phase_name,)

    def _latex(self, printer=None):
        "LaTeX representation."
        #pylint: disable=E1101
        return 'f^{'+self.phase_name.replace('_', '-')

class MolesRatio(StateVariable):
    """
    A linear combination of the moles of the elements, or the ratio of two such combinations, for the system or for one
    phase. Examples are the moles, the mass and a fraction of a component. A subclass gives the coefficients
    (`coefficients`). The value, the Jansson derivative and the row among the equilibrium conditions
    (pycalphad.core.conditions.condition_rows) follow from the coefficients.
    """
    _prefix = ''

    def __init__(self, *args):
        if len(args) not in (1, 2):
            raise ValueError(f'{type(self).__name__} is not defined for arguments: {args!r}')
        # The arguments are a component of the system, or a phase name and a component of one phase
        phase_name = args[0].upper() if len(args) == 2 else None
        species = Component(args[-1])
        super().__init__('_'.join(filter(None, (self._prefix, phase_name, species.escaped_name.upper()))))
        self.phase_name = phase_name
        self.species = species

    def expand_wildcard(self, phase_names=None, components=None):
        if phase_names is not None and self.phase_name is not None:
            return [self.__class__(phase_name, self.species) for phase_name in phase_names]
        elif components is not None:
            if self.phase_name is None:
                return [self.__class__(comp) for comp in components]
            return [self.__class__(self.phase_name, comp) for comp in components]
        raise ValueError('Both phase_names and components are None')

    def __reduce__(self):
        if self.phase_name is None:
            return self.__class__, (self.species,)
        return self.__class__, (self.phase_name, self.species)

    def coefficients(self, phase_record):
        "Coefficients of the numerator and of the denominator (None for an amount) over the nonvacant elements."
        raise NotImplementedError

    def _moles(self, compsets, deltas=None):
        """
        The coefficients, the moles of the elements of the property and, with the deltas of a Jansson derivative, the
        change of those moles. None if no composition set is part of the property.
        """
        selected = list(self.filtered(compsets))
        if len(selected) == 0:
            return None
        phase_record = selected[0][1].phase_record
        numerator, denominator = self.coefficients(phase_record)
        num_statevars = len(phase_record.state_variables)
        moles = np.zeros(len(numerator))
        change = np.zeros(len(numerator))
        # A fraction of one phase does not depend on its amount, which can be zero (a fixed phase)
        of_phase = denominator is not None and not self.is_global_property
        for idx, compset in selected:
            amount = 1.0 if of_phase else compset.NP
            moles += amount * np.asarray(compset.X)
            if deltas is not None:
                # The moles of the elements in the composition set are NP x, which change by dNP x + NP dx
                formula_moles = np.zeros(len(numerator))
                jacobian = np.zeros((len(numerator), compset.dof.shape[0]))
                compset.phase_record.formulamoles(formula_moles, compset.dof)
                compset.phase_record.formulamoles_jac(jacobian, compset.dof)
                delta_formula = jacobian[:, :num_statevars] @ deltas.delta_statevars \
                    + jacobian[:, num_statevars:] @ deltas.delta_sitefracs[idx]
                delta_x = (delta_formula - np.asarray(compset.X) * delta_formula.sum()) / formula_moles.sum()
                change += (0.0 if of_phase else deltas.delta_phase_amounts[idx]) * np.asarray(compset.X) + amount * delta_x
        if denominator is not None and denominator @ moles == 0:
            raise ValueError(f"{self} is a fraction of nothing. Got composition sets: {compsets}")
        return numerator, denominator, moles, change

    def compute_property(self, compsets, cur_conds, chemical_potentials):
        result = np.atleast_1d(np.full(self.shape, np.nan))
        of = self._moles(compsets)
        if of is not None:
            numerator, denominator, moles, _ = of
            result[0] = numerator @ moles / (1.0 if denominator is None else denominator @ moles)
        return result

    def jansson_derivative(self, compsets, cur_conds, chemical_potentials, deltas: JanssonDerivativeDeltas):
        "Compute Jansson derivative with self as numerator, with the given deltas"
        of = self._moles(compsets, deltas)
        if of is None:
            return np.nan
        numerator, denominator, moles, change = of
        if denominator is None:
            return numerator @ change
        # By the quotient rule. The denominator changes too, unless the moles of the system are prescribed.
        value = numerator @ moles / (denominator @ moles)
        return (numerator @ change - value * (denominator @ change)) / (denominator @ moles)

    def jansson_deltas(self, spec, state) -> JanssonDerivativeDeltas:
        "Differentials for a unit change of this amount or fraction, which is one of the conditions."
        _, denominator = self.coefficients(state.compsets[0].phase_record)
        row = spec.condition_names.index(str(self)) if str(self) in spec.condition_names else -1
        deltas = fixed_condition_row_differential(spec, state, row)
        if denominator is None:
            # The row of an amount is numerator . n = value
            return _jansson_deltas(state, *deltas)
        # The row of the fraction is (numerator - value * denominator) . x. A unit change of the value changes the row
        # by denominator . x.
        moles = sum(compset.NP * np.asarray(compset.X) for compset in state.compsets)
        scale = denominator @ moles / moles.sum()
        return _jansson_deltas(state, *(scale * delta for delta in deltas))


class MoleFraction(MolesRatio):
    """
    MoleFractions are symbols with built-in assumptions of being real
    and nonnegative.
    """
    implementation_units = 'fraction'
    display_units = 'fraction'
    _prefix = 'X'

    def coefficients(self, phase_record):
        moles, moles_of_all, _ = _component_rows(self.species, phase_record)
        return moles, moles_of_all

    def _latex(self, printer=None):
        "LaTeX representation."
        #pylint: disable=E1101
        if self.phase_name:
            return 'x^{'+self.phase_name.replace('_', '-') + \
                '}_{'+self.species.escaped_name+'}'
        else:
            return 'x_{'+self.species.escaped_name+'}'


class MassFraction(MolesRatio):
    """
    Weight fractions are symbols with built-in assumptions of being real and nonnegative.
    """
    implementation_units = 'fraction'
    display_units = 'fraction'
    _prefix = 'W'

    def coefficients(self, phase_record):
        moles, _, molar_mass = _component_rows(self.species, phase_record)
        return molar_mass * moles, np.asarray(phase_record.molar_masses, dtype=np.float64)

    def _latex(self, printer=None):
        "LaTeX representation."
        # pylint: disable=E1101
        if self.phase_name:
            return 'w^{'+self.phase_name.replace('_', '-') + \
                '}_{'+self.species.escaped_name+'}'
        else:
            return 'w_{'+self.species.escaped_name+'}'


def get_mole_fractions(mass_fractions, dependent_species, pure_element_mass_dict):
    """
    Return a mapping of MoleFractions for a point composition.

    Parameters
    ----------
    mass_fractions : Mapping[MassFraction, float]

    dependent_species : Union[Component, str]
        Dependent species not appearing in the independent mass fractions.

    pure_element_mass_dict : Union[Mapping[str, float], pycalphad.Database]
        Either a mapping from pure elements to their mass, or a Database from
        which they can be retrieved.

    Returns
    -------
    Dict[MoleFraction, float]

    """
    if not all(isinstance(mf, MassFraction) for mf in mass_fractions):
        from pycalphad.core.errors import ConditionError
        raise ConditionError("All mass_fractions must be instances of MassFraction (v.W). Got ", mass_fractions)
    dependent_species = Component(dependent_species)
    species_mass_fracs = {mf.species: frac for mf, frac in mass_fractions.items()}
    all_species = set(species_mass_fracs.keys()) | {dependent_species}
    # Check if the mass dict is a Database, which is the source of the mass_dict
    from pycalphad import Database  # Imported here to avoid circular import
    if isinstance(pure_element_mass_dict, Database):
        pure_element_mass_dict = {el: refdict['mass'] for el, refdict in pure_element_mass_dict.refstates.items()}

    species_mass_dict = {}
    for species in all_species:
        species_mass_dict[species] = sum([pure_element_mass_dict[pe]*natoms for pe, natoms in species.constituents.items()])

    # add dependent species
    species_mass_fracs[dependent_species] = 1 - sum(species_mass_fracs.values())
    # compute moles
    species_moles = {species: mass_frac/species_mass_dict[species] for species, mass_frac in species_mass_fracs.items()}
    # normalize
    total_moles = sum(species_moles.values())
    species_mole_fractions = {species: moles/total_moles for species, moles in species_moles.items()}
    # remove dependent species
    species_mole_fractions.pop(dependent_species)
    return {MoleFraction(species): fraction for species, fraction in species_mole_fractions.items()}


def get_mass_fractions(mole_fractions, dependent_species, pure_element_mass_dict):
    """
    Return a mapping of MassFractions for a point composition.

    Parameters
    ----------
    mass_fractions : Mapping[MoleFraction, float]

    dependent_species : Union[Component, str]
        Dependent species not appearing in the independent mass fractions.

    pure_element_mass_dict : Union[Mapping[str, float], pycalphad.Database]
        Either a mapping from pure elements to their mass, or a Database from
        which they can be retrieved.

    Returns
    -------
    Dict[MassFraction, float]

    """
    if not all(isinstance(mf, MoleFraction) for mf in mole_fractions):
        from pycalphad.core.errors import ConditionError
        raise ConditionError("All mole_fractions must be instances of MoleFraction (v.X). Got ", mole_fractions)
    dependent_species = Component(dependent_species)
    species_mole_fracs = {mf.species: frac for mf, frac in mole_fractions.items()}
    all_species = set(species_mole_fracs.keys()) | {dependent_species}
    # Check if the mass dict is a Database, which is the source of the mass_dict
    from pycalphad import Database  # Imported here to avoid circular import
    if isinstance(pure_element_mass_dict, Database):
        pure_element_mass_dict = {el: refdict['mass'] for el, refdict in pure_element_mass_dict.refstates.items()}

    species_mass_dict = {}
    for species in all_species:
        species_mass_dict[species] = sum([pure_element_mass_dict[pe]*natoms for pe, natoms in species.constituents.items()])

    # add dependent species
    species_mole_fracs[dependent_species] = 1 - sum(species_mole_fracs.values())
    # compute mass
    species_mass = {species: mole_frac*species_mass_dict[species] for species, mole_frac in species_mole_fracs.items()}
    # normalize
    total_mass = sum(species_mass.values())
    species_mass_fractions = {species: mass/total_mass for species, mass in species_mass.items()}
    # remove dependent species
    species_mass_fractions.pop(dependent_species)
    return {MassFraction(species): fraction for species, fraction in species_mass_fractions.items()}


class ChemicalPotential(StateVariable):
    """
    Chemical potentials are symbols with built-in assumptions of being real.
    """
    implementation_units = 'J / mol'
    display_units = 'J / mol'
    display_name = property(lambda self: f'Chemical Potential {self.species}')

    def __init__(self, species):
        species = Component(species)
        varname = 'MU_' + species.escaped_name.upper()
        super().__init__(varname)
        self.species = species

    def expand_wildcard(self, components):
        return [self.__class__(comp) for comp in components]

    def compute_property(self, compsets, cur_conds, chemical_potentials):
        if len(compsets) == 0:
            return np.atleast_1d(np.full(self.shape, fill_value=np.nan))
        phase_record = compsets[0].phase_record
        el_indices = [(phase_record.nonvacant_elements.index(k), v)
                       for k, v in self.species.constituents.items()]
        result = np.atleast_1d(np.zeros(self.shape))
        for el_idx, multiplicity in el_indices:
            result[0] += multiplicity * chemical_potentials[el_idx]
        return result

    def jansson_derivative(self, compsets, cur_conds, chemical_potentials, deltas: JanssonDerivativeDeltas):
        "Compute Jansson derivative with self as numerator, with the given deltas"
        if len(compsets) == 0:
            return np.full(self.shape, np.nan)
        phase_record = compsets[0].phase_record
        el_indices = [(phase_record.nonvacant_elements.index(k), v)
                       for k, v in self.species.constituents.items()]
        result = np.zeros(self.shape)
        for el_idx, multiplicity in el_indices:
            result += multiplicity * deltas.delta_chemical_potentials[el_idx]
        return result

    def jansson_deltas(self, spec, state) -> JanssonDerivativeDeltas:
        "Differentials for a unit change of this chemical potential, which is one of the conditions."
        factory = state.compsets[0].phase_record.phase_record_factory
        row = factory.component_basis[factory.basis_component_index[str(self.species)]]
        if np.count_nonzero(row) > 1:
            condition_row = spec.condition_names.index(str(self))
            return _jansson_deltas(state, *fixed_condition_row_differential(spec, state, condition_row))
        # The chemical potential of a component of one element, for example O2, fixes the chemical potential of the
        # element
        el = int(np.flatnonzero(row)[0])
        return _jansson_deltas(state, *(delta / row[el] for delta in chemical_potential_differential(spec, state, el)))

    def __reduce__(self):
        return self.__class__, (self.species,)

    def _latex(self, printer=None):
        "LaTeX representation."
        return r'\mu_{'+self.species.escaped_name+'}'

    def __str__(self):
        "String representation."
        return 'MU_%s' % self.species.name


class IndependentPotential(StateVariable):
    pass


class TemperatureType(IndependentPotential):
    implementation_units = 'kelvin'
    display_units = 'kelvin'
    display_name = 'Temperature'

    def __init__(self):
        super().__init__('T')
    def __reduce__(self):
        return self.__class__, ()


class PressureType(IndependentPotential):
    implementation_units = 'pascal'
    display_units = 'pascal'
    display_name = 'Pressure'

    def __init__(self):
        super().__init__('P')
    def __reduce__(self):
        return self.__class__, ()

class Moles(MolesRatio):
    """
    Number of moles of atoms in the system.

    Construct via:

    * ``Moles()``                -> total system moles (returns a ``SystemMolesType``)
    * ``Moles('AL')``            -> moles of a component (symbol ``N_AL``)
    * ``Moles('FCC_A1', 'AL')``  -> phase-local moles of a component; valid to construct (like ``X('FCC_A1', 'AL')``) but not yet a solver condition
    """
    implementation_units = 'mol'
    display_units = 'mol'
    _prefix = 'N'

    def __new__(cls, *args):
        # Without arguments, the result is the moles of the system (``Moles() is v.N``) or the mass of the system
        # (``Mass() is v.B``). These have their own types, so that ``isinstance`` can identify them.
        if len(args) == 0 and cls in (Moles, Mass):
            return (SystemMolesType if cls is Moles else SystemMassType)()
        return StateVariable.__new__(cls, *args)
    # StateVariable.__copy__ calls the unwrapped constructor, cls.__new__.__wrapped__, which is not in the lru_cache.
    # This __new__ would hide that attribute, so the attribute is set again.
    __new__.__wrapped__ = StateVariable.__new__.__wrapped__

    @property
    def display_name(self):
        if self.phase_name is None:
            return f'Moles {self.species}'
        return f'Moles {self.phase_name} {self.species}'

    def coefficients(self, phase_record):
        return _component_rows(self.species, phase_record)[0], None


class SystemMolesType(Moles):
    """
    Moles of atoms in the system (the ``N`` condition). It has no ``species`` and no ``phase_name``. Code uses
    ``hasattr(v.N, 'species')`` to identify a composition variable.
    """
    display_name = 'No. Moles'

    def __init__(self):
        StateVariable.__init__(self, self._prefix)

    def coefficients(self, phase_record):
        return np.ones(len(phase_record.nonvacant_elements)), None

    def compute_property(self, compsets, cur_conds, chemical_potentials):
        # A scalar like the state variables T and P, for callers that use N as a state variable (mapping)
        return float(MolesRatio.compute_property(self, compsets, cur_conds, chemical_potentials)[0])

    def __reduce__(self):
        return self.__class__, ()


class Mass(Moles):
    """
    Mass of a component in the system, in grams, which is its moles times its molar mass (``Mass('AL')``, symbol
    ``B_AL``). ``Mass()`` is the mass of the system (a ``SystemMassType``, ``v.B``).
    """
    implementation_units = 'g'
    display_units = 'g'
    _prefix = 'B'

    @property
    def display_name(self):
        return f'Mass {self.species}'

    def coefficients(self, phase_record):
        moles, _, molar_mass = _component_rows(self.species, phase_record)
        return molar_mass * moles, None


class SystemMassType(Mass):
    "Mass of the system in grams (the ``B`` condition). Like SystemMolesType, it has no species."
    display_name = 'Mass'
    __init__ = SystemMolesType.__init__
    compute_property = SystemMolesType.compute_property
    __reduce__ = SystemMolesType.__reduce__

    def coefficients(self, phase_record):
        return np.asarray(phase_record.molar_masses, dtype=np.float64), None


temperature = T = TemperatureType()
pressure = P = PressureType()
moles = N = SystemMolesType()
mass = B = SystemMassType()
site_fraction = Y = SiteFraction
X = MoleFraction
W = MassFraction
MU = ChemicalPotential
NP = PhaseFraction
si_gas_constant = R = Float(8.3145) # ideal gas constant

CONDITIONS_REQUIRING_HESSIANS = {ChemicalPotential, PhaseFraction}
