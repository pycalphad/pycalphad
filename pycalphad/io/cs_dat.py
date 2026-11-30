# Purpose: Read ChemSage DAT records and round-trip supported MQMQA edits.
# Created: Pre-existing; header updated 2026-11-30.
# Authoring agent/model: Original authors retained in Git; curated by OpenAI Codex
# (exact runtime model identifier unavailable).
# Rationale: Keep model metadata and source coefficient bindings consistent.
# Inputs: DAT text streams and thermodynamic databases.
# Outputs: Database records or serialized DAT text.

"""
Support for reading ChemSage DAT files.
"""

from typing import Dict, List, Optional, Tuple
import math
import re
import warnings
import numpy as np
import itertools
from dataclasses import dataclass, field
from collections import deque
from symengine import S, Symbol, log, Piecewise, And, sympify
from pycalphad import Database, variables as v
from .grammar import parse_chemical_formula

# From ChemApp Documentation, section 11.1 "The format of a ChemApp data-file"
# We use a leading zero term because the data file's indices are 1-indexed and
# this prevents us from needing to shift the indicies.
# Exponents are in floating point so that round-trip write/read passes equality checks
GIBBS_TERMS = (S.Zero, S.One, v.T, v.T*log(v.T), v.T**2.0, v.T**3.0, v.T**(-1.0))
CP_TERMS = (S.Zero, S.One, v.T, v.T**2.0, v.T**(-2.0))
EXCESS_TERMS = (S.Zero, S.One, v.T, v.T*log(v.T), v.T**2.0, v.T**3.0, v.T**(-1.0), v.P, v.P**2.0)
DEFAULT_T_MIN = 0.01  # The same as for TDBs when no minimum temperature is given.

def _parse_species_postfix_charge(formula) -> v.Species:
    name = formula
    # handle postfix charge: FE[2+] CU[+] CL[-] O[2-]
    match = re.search(r'\[([0-9]+)?([-+])\]', formula)
    if match is not None:
        # remove the charge from the formula
        formula = formula[:match.start()]
        charge = int(f'{match.groups()[1]}{match.groups()[0] or 1}')
    else:
        charge = 0
    # assumes that the remaining formula is a pure element
    constituents = dict(parse_chemical_formula(formula)[0])
    return v.Species(name, constituents=constituents, charge=charge)

class TokenParserError(Exception):
    """Exception raised when the TokenParser hits a parsing error."""
    pass

class TokenParser():
    def __init__(self, string, record_positions=False):
        self._line_number = 1  # user facing, so make it one-indexed
        self._lines_deque = deque(string.split("\n"))
        self._current_line = self._lines_deque.popleft()
        self._tokens_deque = deque(self._current_line.split())
        self._record_positions = record_positions
        self.heat_capacity_functions = None

    def __getitem__(self, i: int):
        # Instantiate a new TokenParser for the current state so we can look ahead without messing up our line numbers
        lines = "\n".join(deque([" ".join(self._tokens_deque)]) + self._lines_deque)
        tmp_parser = TokenParser(lines)
        if i > 0:
            for _ in range(i - 1):
                token = tmp_parser._next()
        return tmp_parser._next()

    def _next(self):
        try:
            token = self._tokens_deque.popleft()
        except IndexError as e:
            # If we're out of tokens, get the next line and try to grab a token again
            self._current_line = self._lines_deque.popleft()
            self._line_number += 1
            self._tokens_deque.extend(self._current_line.split())
            # call next instead of popleft() on the deque in case self._current_line has no tokens
            token = self._next()
        return token

    def parse(self, cls: type):
        next_token = self._next()
        try:
            obj = cls(next_token)
        except ValueError as e:
            # Return the token and re-raise with a ParseError
            self._tokens_deque.appendleft(next_token)
            raise TokenParserError(f"Error at line number {self._line_number + 1}: {e.args} for line:\n    {self._current_line}") from e
        else:
            return obj

    def parseN(self, N: int, cls: type):
        if N < 1:
            raise ValueError(f'N must be >=1, got {N}')
        return [self.parse(cls) for _ in range(N)]

    def parse_coefficients(self, count):
        if not self._record_positions:
            return self.parseN(count, float), ()
        values, positions = [], []
        for _ in range(count):
            values.append(self.parse(float))
            column = len(self._current_line.split()) - len(self._tokens_deque) - 1
            positions.append((self._line_number, column))
        return values, tuple(positions)

    def _discard_remaining_tokens(self):
        self._tokens_deque.clear()


@dataclass
class Header:
    list_soln_species_count: List[int]
    num_stoich_phases: int
    pure_elements: List[str]
    pure_elements_mass: List[float]
    gibbs_coefficient_idxs: List[int]
    excess_coefficient_idxs: List[int]
    heat_capacity_functions: dict = field(default_factory=dict)


@dataclass
class AdditionalCoefficientPair:
    coefficient: float
    exponent: float

    def expr(self):
        if self.exponent == 99:
            # this is a special case and means log(v.T)
            # See ChemApp documentation, section 11.1 cosi.dat, Line 5
            return self.coefficient*log(v.T)
        if abs(self.exponent) > 9:
            warnings.warn(f"Additional coefficient pair has an exponent of {self.exponent}, which should be between -9 and +9.")
        return self.coefficient * v.T**(self.exponent)


@dataclass
class PTVmTerms:
    terms: List[float]


@dataclass
class IntervalBase:
    T_max: float

    def expr(self):
        raise NotImplementedError("Subclasses of IntervalBase must define an expression for the energy")

    def cond(self, T_min=DEFAULT_T_MIN):
        if T_min == self.T_max:
            # To avoid an impossible, always False condition an open interval
            # is assumed. We choose 10000 K as the dummy (as in TDBs).
            return And((T_min <= v.T), (v.T < 10000))
        return And((T_min <= v.T), (v.T < self.T_max))

    def expr_cond_pair(self, *args, T_min=DEFAULT_T_MIN, **kwargs):
        """Return an (expr, cond) tuple used to construct Piecewise expressions"""
        expr = self.expr(*args, **kwargs)
        cond = self.cond(T_min)
        return (expr, cond)


@dataclass
class IntervalG(IntervalBase):
    coefficients: List[float]
    additional_coeff_pairs: List[AdditionalCoefficientPair]
    PTVm_terms: List[PTVmTerms]
    coefficient_positions: tuple = ()

    def expr(self, indices):
        """Return an expression for the energy in this temperature interval"""
        energy = S.Zero
        # Add fixed energy terms
        energy += sum([C*GIBBS_TERMS[i] for C, i in zip(self.coefficients, indices)])
        # Add additional energy coefficient-exponent pair terms
        energy += sum([addit_term.expr() for addit_term in self.additional_coeff_pairs])
        # P-T molar volume terms, not supported
        if len(self.PTVm_terms) > 0:
            raise NotImplementedError("P-T molar volume terms are not supported")
        return energy


@dataclass
class IntervalHeatCapacityGibbs(IntervalBase):
    gibbs: object

    def expr(self, indices):
        return self.gibbs


@dataclass
class HeatCapacityFunction:
    intervals: List[IntervalHeatCapacityGibbs]
    reference_positions: tuple
    coefficient_positions: list

    def expr(self):
        if len(self.intervals) == 1:
            return self.intervals[0].gibbs
        # A compound may combine functions with unequal final temperatures.
        # Its own last bound limits the extrapolation of a shorter function.
        return Piecewise(
            *((interval.gibbs, v.T < interval.T_max) for interval in self.intervals[:-1]),
            (self.intervals[-1].gibbs, S.true),
        )


def _integrate_power(power):
    if power == -1:
        return log(v.T)
    return v.T ** (power + 1) / (power + 1)


def _parse_hscp(toks, count, name, *, inline=False):
    reference, reference_positions = toks.parse_coefficients(2)
    enthalpy, entropy = reference
    lower = 298.15
    intervals = []
    coefficient_positions = []
    for _ in range(count):
        upper = toks.parse(float)
        if upper <= lower:
            raise TokenParserError(
                f"H–S–Cp {name} at line {toks._line_number + 1}: "
                f"temperature bound {upper} must exceed {lower}"
            )
        coefficients, positions = toks.parse_coefficients(4)
        # Inline records can include a zero-valued extension before the
        # additional term count.
        if inline and not re.fullmatch(r"[+-]?\d+", toks[0]):
            transition = toks.parse(float)
            if transition != 0:
                raise TokenParserError(
                    f"H–S–Cp {name} at line {toks._line_number + 1}: "
                    "nonzero interval extension is unsupported"
                )
        powers = (0, 1, 2, -2)
        terms = list(zip(coefficients, powers))
        positions_by_power = dict(zip(powers, positions))
        for _ in range(toks.parse(int)):
            (coefficient, power), positions = toks.parse_coefficients(2)
            terms.append((coefficient, power))
            if positions:
                positions_by_power.setdefault(power, positions[0])
        coefficient_positions.append(positions_by_power)
        h_integral = sum(coef * _integrate_power(power) for coef, power in terms if coef)
        s_integral = sum(coef * _integrate_power(power - 1) for coef, power in terms if coef)
        h_integral = sympify(h_integral)
        s_integral = sympify(s_integral)
        h = enthalpy + h_integral - h_integral.subs({v.T: lower})
        s = entropy + s_integral - s_integral.subs({v.T: lower})
        intervals.append(IntervalHeatCapacityGibbs(upper, (h - v.T * s).expand()))
        enthalpy, entropy = h.subs({v.T: upper}), s.subs({v.T: upper})
        lower = upper
    if not intervals:
        raise TokenParserError(f"H–S–Cp {name} at line {toks._line_number + 1}: no intervals")
    return HeatCapacityFunction(intervals, reference_positions, coefficient_positions)


def _parse_hscp_functions(toks):
    function_count = toks.parse(int)
    if any(toks.parseN(3, int)):
        raise TokenParserError(f"Unsupported H–S–Cp function header at line {toks._line_number + 1}")
    functions = {}
    for _ in range(function_count):
        name = toks.parse(str)
        if name in functions:
            raise TokenParserError(f"Duplicate H–S–Cp function {name} at line {toks._line_number + 1}")
        functions[name] = _parse_hscp(toks, toks.parse(int), name)
    return functions


def _parse_modern_endmember_intervals(toks, species_name, interval_count, data_type):
    if data_type != 10:
        raise TokenParserError(
            f"FactSage H–S–Cp {species_name} at line {toks._line_number + 1}: "
            f"unsupported thermodynamic data option {data_type}"
        )
    function_count, reserved = toks.parseN(2, int)
    if reserved != 0 or function_count < 0:
        raise TokenParserError(f"Invalid H–S–Cp function reference for {species_name} at line {toks._line_number + 1}")
    if function_count == 0:
        return _parse_hscp(toks, interval_count, species_name, inline=True).intervals

    references = []
    for _ in range(function_count):
        toks.parseN(3, int)  # Function index and interval indices accompany the function name.
        multiplier = toks.parse(float)
        name = toks.parse(str)
        try:
            references.append((name, multiplier, toks.heat_capacity_functions[name].intervals))
        except KeyError as exc:
            raise TokenParserError(f"Unknown H–S–Cp function {name} for {species_name} at line {toks._line_number + 1}") from exc
    # Combine the component functions on their common set of interval bounds.
    # The final interval of each function supplies values beyond its bound.
    upper_bounds = sorted({interval.T_max for _, _, intervals in references for interval in intervals[:-1]})
    upper_bounds.append(max(intervals[-1].T_max for _, _, intervals in references))
    if len(upper_bounds) != interval_count:
        raise TokenParserError(
            f"H–S–Cp {species_name} at line {toks._line_number + 1}: "
            f"expected {interval_count} intervals, found {len(upper_bounds)}"
        )
    gibbs = sum(multiplier * Symbol(name) for name, multiplier, _ in references)
    return [IntervalHeatCapacityGibbs(upper_bounds[-1], gibbs)]


# TODO: not yet supported
@dataclass
class IntervalCP(IntervalBase):
    # Fixed term heat capacity interval with extended terms
    H298: float
    S298: float
    CP_coefficients: float
    H_trans: float
    additional_coeff_pairs: List[AdditionalCoefficientPair]
    PTVm_terms: List[PTVmTerms]

    def expr(self, indices, T_min=DEFAULT_T_MIN):
        """Return an expression for the energy in this temperature interval"""
        raise NotImplementedError("Heat capacity descriptions of the Gibbs energy are not implemented.")


@dataclass
class Endmember():
    species_name: str
    gibbs_eq_type: str
    stoichiometry_pure_elements: List[float]
    intervals: List[IntervalBase]
    is_dummy: bool = field(default=False, kw_only=True)

    def expr(self, indices):
        """Return a Piecewise (in temperature) energy expression for this endmember (i.e. only the data from the energy intervals)"""
        T_min = DEFAULT_T_MIN
        expr_cond_pairs = []
        for interval in self.intervals:
            expr_cond_pairs.append(interval.expr_cond_pair(indices, T_min=T_min))
            T_min = interval.T_max
        # a (expr, True) condition must be at the end
        expr_cond_pairs.append((S.Zero, S.true))
        return Piecewise(*expr_cond_pairs)

    def constituents(self, pure_elements: List[str]) -> Dict[str, float]:
        return {el: amnt for el, amnt in zip(pure_elements, self.stoichiometry_pure_elements) if amnt != 0.0}

    def constituent_array(self) -> List[List[str]]:
        return [[sp] for sp in self.species_name.split(':')]

    def species(self, pure_elements) -> List[v.Species]:
        """Return an unordered list of Species objects detected in this endmember"""
        if len(self.species_name.split(':')) > 1:
            # If given in sublattice notation, assume species are pure elements
            # i.e. multi-sublattice models cannot have associates
            all_species = self.species_name.split(':')
            return np.unique([v.Species(sp_str) for sp_str in all_species]).tolist()
        else:
            # We only have one sublattice, this can be a non-pure element species
            return [v.Species(self.species_name, constituents=self.constituents(pure_elements))]

    def insert(self, dbf: Database, phase_name: str, constituent_array: List[List[str]], gibbs_coefficient_idxs: List[int]):
        dbf.add_parameter('G', phase_name, constituent_array, 0, self.expr(gibbs_coefficient_idxs), force_insert=False)

@dataclass
class EndmemberQKTO(Endmember):
    stoichiometric_factor: float
    chemical_group: int

    def constituent_array(self):
        # A colon suffix can denote particles per formula unit in a
        # single-sublattice QKTO species such as (AL2O3):2.
        return [[self.species_name]]

    def species(self, pure_elements):
        return [v.Species(self.species_name, constituents=self.constituents(pure_elements))]

    def insert(self, dbf: Database, phase_name: str, constituent_array: List[List[str]], gibbs_coefficient_idxs: List[int]):
        dbf.add_parameter('G', phase_name, constituent_array, 0, self.expr(gibbs_coefficient_idxs), force_insert=False)
        # Most databases in the wild use stoichiometric factors of unity,
        # so we're avoiding the complexity of non-unity factors for now.
        if not np.isclose(self.stoichiometric_factor, 1.0):
            raise ValueError(f"QKTO endmembers with stoichiometric factors other than 1 are not yet supported. For {phase_name}: got {self.stoichiometric_factor} for {self}")


@dataclass
class EndmemberMagnetic(Endmember):
    curie_temperature: float
    magnetic_moment: float

    def insert(self, dbf: Database, phase_name: str, constituent_array: List[List[str]], gibbs_coefficient_idxs: List[int]):
        # add Gibbs energy
        super().insert(dbf, phase_name, constituent_array, gibbs_coefficient_idxs)

        # also add magnetic parameters
        dbf.add_parameter('BMAGN', phase_name, constituent_array,
                          0, self.magnetic_moment, force_insert=False)
        dbf.add_parameter('TC', phase_name, constituent_array,
                          0, self.curie_temperature, force_insert=False)


@dataclass
class EndmemberRealGas(Endmember):
    # Tsonopoulos data
    Tc: float
    Pc: float
    Vc: float
    acentric_factor: float
    dipole_moment: float

    def insert(*args, **kwargs):
        raise NotImplementedError("Inserting parameters for real gas Endmembers is not supported.")


@dataclass
class EndmemberAqueous(Endmember):
    charge: float

    def insert(*args, **kwargs):
        raise NotImplementedError("Inserting parameters for aqueous Endmembers is not supported.")


@dataclass
class ExcessBase:
    interacting_species_idxs: List[int]

    def _map_const_idxs_to_subl_idxs(self, num_subl_species: List[int]) -> List[List[int]]:
        """
        Converts from one-indexed linear phase species indices to zero-indexed
        sublattice species indices.

        Parameters
        ----------
        num_subl_species: List[int]
            Number of species in each sublattice, i.e. [1, 2, 1] could
            correspond to a sublattice model of [['A'], ['A', 'B'], ['C']]

        Returns
        -------
        List[List[int]] - a list of species index lists

        """
        cum_num_subl_species = np.cumsum(num_subl_species)
        # initialize an empty sublattice model
        subl_species_idxs = [[] for _ in range(len(num_subl_species))]
        for linear_idx in self.interacting_species_idxs:
            # Find which sublattice this species belongs to by seeing that the
            # linear_idx is contained within the cumulative number of species
            # on each sublattice
            subl_idx = (cum_num_subl_species >= linear_idx).tolist().index(True)
            # Determine the index of the species within the sublattice
            # This is still the one-indexed value
            if subl_idx == 0:
                subl_sp_idx = linear_idx
            else:
                subl_sp_idx = linear_idx - cum_num_subl_species[subl_idx - 1]
            # convert one-indexed species index to zero-indexed
            subl_sp_idx -= 1
            # add the species index to the right sublattice
            subl_species_idxs[subl_idx].append(subl_sp_idx)
        # all sublattices must be occupied
        assert all(len(subl) > 0 for subl in subl_species_idxs)
        return subl_species_idxs

    def constituent_array(self, phase_constituents: List[List[str]]) -> List[List[str]]:
        """
        Return the constituent array of this interaction using the entire phase
        sublattice model.

        This doesn't take into account any re-ordering of the phase_constituents
        or interacting_species_idxs. All mapping on to proper v.Species objects
        occurs in Database.add_parameter.

        Examples
        --------
        >>> phase_constituents = [['A'], ['A', 'B'], ['A', 'B', 'C']]
        >>> ex = ExcessBase([1, 2, 4, 6])
        >>> ix_const_arr = ex.constituent_array(phase_constituents)
        >>> assert ix_const_arr == [['A'], ['A'], ['A', 'C']]
        """
        num_subl_species = [len(subl) for subl in phase_constituents]
        subl_species_idxs = self._map_const_idxs_to_subl_idxs(num_subl_species)
        return [[phase_constituents[subl_idx][idx] for idx in subl] for subl_idx, subl in enumerate(subl_species_idxs)]

    def insert(self, dbf: Database, phase_name: str, phase_constituents: List[List[str]], excess_coefficient_idxs: List[int]):
        raise NotImplementedError(f"Subclass {type(self).__name__} of ExcessBase must implement `insert` to add the phase, constituents and parameters to the Database.")


@dataclass
class ExcessRKM(ExcessBase):
    """
    Examples
    --------
    >>> assert ExcessRKM([1, 2, 3, 4], 0, [0])._map_const_idxs_to_subl_idxs([2, 3]) == [[0, 1], [0, 1]]
    >>> assert ExcessRKM([1, 3, 4], 0, [0])._map_const_idxs_to_subl_idxs([2, 3]) == [[0], [0, 1]]
    >>> assert ExcessRKM([1, 2], 0, [0])._map_const_idxs_to_subl_idxs([4]) == [[0, 1]]
    >>> assert ExcessRKM([1, 2, 3], 0, [0])._map_const_idxs_to_subl_idxs([3]) == [[0, 1, 2]]
    >>> assert ExcessRKM([1, 2, 3, 4], 0, [0])._map_const_idxs_to_subl_idxs([1, 1, 2]) == [[0], [0], [0, 1]]
    """
    parameter_order: int
    coefficients: List[float]

    def expr(self, indices):
        """Return an expression for the energy in this temperature interval"""
        energy = S.Zero
        # Add fixed energy terms
        energy += sum([C*EXCESS_TERMS[i] for C, i in zip(self.coefficients, indices)])
        return energy

    def insert(self, dbf: Database, phase_name: str, phase_constituents: List[List[str]], excess_coefficient_idxs: List[int]):
        """
        Requires all Species in dbf.species to be defined.
        """
        # Note: Thermochimica does _not_ sort species alphabetically (as is done by TDB formats),
        # so a constituent array of ("A", "B") != ("B", "A") for odd order terms.
        const_array = self.constituent_array(phase_constituents)
        dbf.add_parameter('L', phase_name, const_array, self.parameter_order, self.expr(excess_coefficient_idxs), force_insert=False)


@dataclass
class ExcessRKMMagnetic(ExcessBase):
    parameter_order: int
    curie_temperature: float
    magnetic_moment: float

    def insert(self, dbf: Database, phase_name: str, phase_constituents: List[List[str]], excess_coefficient_idxs: List[int]):
        """
        Requires all Species in dbf.species to be defined.
        """
        # See the comment about sorting in ExcessRKM
        const_array = self.constituent_array(phase_constituents)
        dbf.add_parameter('TC', phase_name, const_array, self.parameter_order, self.curie_temperature, force_insert=False)
        dbf.add_parameter('BMAGN', phase_name, const_array, self.parameter_order, self.magnetic_moment, force_insert=False)


@dataclass
class ExcessQKTO(ExcessBase):
    exponents: List[int]
    coefficients: List[float]

    def expr(self, indices):
        """Return an expression for the energy in this temperature interval"""
        energy = S.Zero
        # Add fixed energy terms
        energy += sum([C*EXCESS_TERMS[i] for C, i in zip(self.coefficients, indices)])
        return energy

    def insert(self, dbf: Database, phase_name: str, phase_constituents: List[str], excess_coefficient_idxs: List[int]):
        const_array = self.constituent_array(phase_constituents)
        exponents = [exponent - 1 for exponent in self.exponents]  # For some reason, an exponent of 1 really means an exponent of zero
        dbf.add_parameter(
            "QKT", phase_name, const_array, param_order=None,
            param=self.expr(excess_coefficient_idxs), exponents=exponents,
            force_insert=False,
            )

@dataclass
class PhaseBase:
    phase_name: str
    phase_type: str
    endmembers: List[Endmember]

    def insert(self, dbf: Database, pure_elements: List[str], gibbs_coefficient_idxs: List[int], excess_coefficient_idxs: List[int]):
        """Enter this phase and its parameters into the Database.

        This method should call:

        * `dbf.add_phase`
        * `dbf.structure_entry`
        * `dbf.add_phase_constituents`
        * `dbf.add_parameter` for all parameters

        """
        raise NotImplementedError(f"Subclass {type(self).__name__} of PhaseBase must implement `insert` to add the phase, constituents and parameters to the Database.")


@dataclass
class Phase_Stoichiometric(PhaseBase):
    magnetic_afm_factor: Optional[float]
    magnetic_structure_factor: Optional[float]

    def insert(self, dbf: Database, pure_elements: List[str], gibbs_coefficient_idxs: List[int], excess_coefficient_idxs: List[int]):
        model_hints = {}
        if self.magnetic_afm_factor is not None or self.magnetic_structure_factor is not None:
            # This follows the Redlich-Kister Muggianu IHJ model. The ChemSage
            # docs don't indicate that it's an IHJ model, but Eriksson and Hack,
            # Met. Trans. B 21B (1990) 1013 says that it follows IHJ.
            model_hints['ihj_magnetic_structure_factor'] = self.magnetic_structure_factor
            # The TDB syntax would define the AFM factor for FCC as -3
            # while ChemSage defines +0.333. This is likely because the
            # model divides by the AFM factor (-1/3). We convert the AFM
            # factor to the version used in the TDB/Model.
            model_hints['ihj_magnetic_afm_factor'] = -1/self.magnetic_afm_factor

        assert len(self.endmembers) == 1  # stoichiometric phase
        if self.endmembers[0].is_dummy:
            model_hints["chemsage_dummy"] = True

        # For stoichiometric endmembers, the endmember "constituent array" is
        # just the phase name. We can just define the real constituent array in
        # terms of pure elements, where each element gets it's own sublattice.
        constituent_dict = self.endmembers[0].constituents(pure_elements)
        constituent_array = [[el] for el in sorted(constituent_dict.keys())]
        subl_stoich_ratios = [constituent_dict[el] for el in sorted(constituent_dict.keys())]

        dbf.add_phase(self.phase_name, model_hints=model_hints, sublattices=subl_stoich_ratios)
        dbf.add_structure_entry(self.phase_name, self.phase_name)
        dbf.add_phase_constituents(self.phase_name, constituent_array)
        self.endmembers[0].insert(dbf, self.phase_name, constituent_array, gibbs_coefficient_idxs)


@dataclass
class Phase_CEF(PhaseBase):
    subl_ratios: List[float]
    constituent_array: List[List[str]]
    endmember_constituent_idxs: List[List[int]]
    excess_parameters: List[ExcessBase]
    magnetic_afm_factor: Optional[float]
    magnetic_structure_factor: Optional[float]

    def insert(self, dbf: Database, pure_elements: List[str], gibbs_coefficient_idxs: List[int], excess_coefficient_idxs: List[int]):
        model_hints = {}
        if self.magnetic_afm_factor is not None and self.magnetic_structure_factor is not None:
            # This follows the Redlich-Kister Muggianu IHJ model. The ChemSage
            # docs don't indicate that it's an IHJ model, but Eriksson and Hack,
            # Met. Trans. B 21B (1990) 1013 says that it follows IHJ.
            model_hints['ihj_magnetic_structure_factor'] = self.magnetic_structure_factor
            # The TDB syntax would define the AFM factor for FCC as -3
            # while ChemSage defines +0.333. This is likely because the
            # model divides by the AFM factor (-1/3). We convert the AFM
            # factor to the version used in the TDB/Model.
            model_hints['ihj_magnetic_afm_factor'] = -1/self.magnetic_afm_factor
        if any(isinstance(xs, (ExcessQKTO)) for xs in self.excess_parameters) and any(isinstance(xs, (ExcessRKM)) for xs in self.excess_parameters):
            raise ValueError("ExcessQKTO and ExcessRKM parameters found, but they cannot co-exist.")

        # Try adding model hints for chemical groups from endmembers
        chemical_groups = {}
        for endmember in self.endmembers:
            if hasattr(endmember, "chemical_group"):
                endmember_species = endmember.species(pure_elements)
                # make the assumption that there's only one species in this endmember
                # currently, only QKTO model endmembers supply chemical groups
                # and QKTO models in the DAT can only have one sublattice.
                species = endmember_species[0]
                if species in chemical_groups:
                    raise ValueError(f"Species {species} is already present in the chemical groups dictionary for phase {self.phase_name}  with endmembers {self.endmembers}.")
                else:
                    chemical_groups[species] = endmember.chemical_group
        if len(chemical_groups.keys()) > 0:
            model_hints["chemical_groups"] = chemical_groups

        dbf.add_phase(self.phase_name, model_hints=model_hints, sublattices=self.subl_ratios)
        dbf.add_structure_entry(self.phase_name, self.phase_name)

        # This does two things:
        # 1. set the self.constituent_array
        # 2. add species to the database
        if self.constituent_array is None:
            # Before we add parameters, we need to first add all the species to dbf,
            # since dbf.add_parameter takes a constituent array of string species
            # names which are mapped to Species objects
            for endmember in self.endmembers:
                for sp in endmember.species(pure_elements):
                    invalid_shared_names = [(sp.name == esp.name and sp != esp) for esp in dbf.species]
                    if any(invalid_shared_names):
                        # names match some already  but constituents do not
                        raise ValueError(f"A Species named {sp.name} (defined for phase {self.phase_name}) already exists in the database's species ({dbf.species}), but the constituents do not match.")
                    dbf.species.add(sp)

            # Construct constituents for this phase, this loop could be merged with
            # the parameter additions above (it's not dependent like the species
            # step), but we are keeping it logically separate to make it clear how
            # it's working. This assumes that all constituents are present in
            # endmembers (i.e. there are no endmembers that are implicit).

            constituents = [[] for _ in range(len(self.subl_ratios))]
            for endmember in self.endmembers:
                for subl, const_subl in zip(endmember.constituent_array(), constituents):
                    const_subl.extend(subl)
            self.constituent_array = constituents  # Be careful to preserve ordering here, since the mapping from species indices to species depends on the order of this
        else:
            # ChemSage uses electron columns for CEF charge constraints.
            # Bracketed valences in constituent names can also be labels.
            has_electrons = any(el.startswith("E(") or el == "E-" for el in pure_elements)
            for subl in self.constituent_array:
                for const in subl:
                    species = _parse_species_postfix_charge(const)
                    if species.charge and not has_electrons:
                        species = v.Species(species.name, constituents=species.constituents)
                    dbf.species.add(species)
        dbf.add_phase_constituents(self.phase_name, self.constituent_array)

        # Now that all the species are in the database, we are free to add the parameters
        if self.endmember_constituent_idxs is None:
            # we have to guess at the constituent array
            for endmember in self.endmembers:
                endmember.insert(dbf, self.phase_name, endmember.constituent_array(), gibbs_coefficient_idxs)
        else:
            # we know the constituent array from the indices and we don't have
            # to guess
            for endmember, const_idxs in zip(self.endmembers, self.endmember_constituent_idxs):
                em_const_array = [[self.constituent_array[i][sp_idx - 1]] for i, sp_idx in enumerate(const_idxs)]
                endmember.insert(dbf, self.phase_name, em_const_array, gibbs_coefficient_idxs)

        for excess_param in self.excess_parameters:
            excess_param.insert(dbf, self.phase_name, self.constituent_array, excess_coefficient_idxs)


def rename_element_charge(element, charge):
    """We use the _ to separate so we have something to split on."""
    if charge == 0:
        return f'{element}'
    elif charge > 0:
        return f'{element}+{charge}'
    else:
        return f'{element}-{abs(charge)}'


@dataclass
class SUBQPair(Endmember):
    stoichiometry_quadruplet: List[float]
    zeta: float
    zeta_positions: tuple = ()

    def insert(self, dbf: Database, phase_name: str, constituent_array: List[str],
               gibbs_coefficient_idxs: List[int], pure_elements: List[str]):
        # Here the constituent array should be the pair name using the corrected
        # names, i.e. CU1.0CL1.0
        dbf.add_parameter(
            'MQMG', phase_name, constituent_array, param_order=None,
            param=self.expr(gibbs_coefficient_idxs), zeta=self.zeta,
            stoichiometry=self.stoichiometry_quadruplet,
            elemental_stoichiometry=self.constituents(pure_elements),
            chemsage_pair_name=self.species_name,
            force_insert=False,
            )


@dataclass
class SUBQQuadrupletCoordinations:
    quadruplet_idxs: List[int]  # exactly four
    quadruplet_coordinations: List[float]  # exactly four
    coefficient_positions: tuple = ()

    def sort_indices(self, linear_species):
        keys = [linear_species[index] for index in self.quadruplet_idxs]
        return sorted((0, 1), key=keys.__getitem__) + sorted((2, 3), key=keys.__getitem__)

    def insert(self, dbf: Database, phase_name: str, As: List[str], Xs: List[str]):
        """Add a Z_i_AB:XY parameter for each species defined in the quadruplet"""
        linear_species = [''] + As + Xs  # the leading '' element pads for one-indexed quadruplet_idxs
        # Constituents and coordinations need to be canonically sorted (within each sublattice)
        order = self.sort_indices(linear_species)
        ordered_names = [linear_species[self.quadruplet_idxs[i]] for i in order]
        constituent_array = [ordered_names[:2], ordered_names[2:]]
        coordinations = [self.quadruplet_coordinations[i] for i in order]
        dbf.add_parameter(
            "MQMZ", phase_name, constituent_array, param_order=None, param=None,
            coordinations=coordinations, force_insert=False,
            )


@dataclass
class SUBQExcessQuadruplet:
    mixing_type: int
    mixing_code: str  # G, Q, B, or R
    mixing_const: List[int]  # exactly four
    mixing_exponents: List[int]  # exactly four
    metadata: List[float]  # exactly twelve
    additional_cation_mixing_const: int
    additional_anion_mixing_const: int
    excess_coeffs: List[float]
    coefficient_positions: tuple = ()

    def expr(self, indices):
        """Return an expression for the energy in this temperature interval"""
        energy = S.Zero
        # Add fixed energy terms
        energy += sum([C*EXCESS_TERMS[i] for C, i in zip(self.excess_coeffs, indices)])
        return energy

    def insert(self, dbf: Database, phase_name: str, As: List[str], Xs: List[str], excess_coeff_indices: List[int]):
        linear_species = [None] + As + Xs  # the leading '' element pads for one-indexed quadruplet_idxs
        A, B, X, Y = tuple(linear_species[idx] for idx in self.mixing_const)
        constituent_array = [[A, B], [X, Y]]
        mixing_code = self.mixing_code
        exponents = self.mixing_exponents
        expr = self.expr(excess_coeff_indices)

        addtl_cation_mixing_const = linear_species[self.additional_cation_mixing_const]
        addtl_anion_mixing_const = linear_species[self.additional_anion_mixing_const]
        if addtl_cation_mixing_const is not None and addtl_anion_mixing_const is not None:
            addtl_mixing_const = [addtl_cation_mixing_const, addtl_anion_mixing_const]
            addtl_mixing_expon = exponents
        elif addtl_cation_mixing_const is not None:
            addtl_mixing_const = addtl_cation_mixing_const
            addtl_mixing_expon = exponents[2]
        elif addtl_anion_mixing_const is not None:
            addtl_mixing_const = addtl_anion_mixing_const
            addtl_mixing_expon = exponents[3]
        else:
            addtl_mixing_const = None
            addtl_mixing_expon = 0
        species_dict = {s.name: s for s in dbf.species}
        if addtl_mixing_const is not None:
            if not isinstance(addtl_mixing_const, list):
                additional_mixing_constituent = species_dict.get(addtl_mixing_const.upper(), v.Species(addtl_mixing_const))
            else:
                additional_mixing_constituent = [species_dict.get(spec.upper(), v.Species(spec)) for spec in addtl_mixing_const]
        else:
            additional_mixing_constituent = v.Species(None)

        dbf.add_parameter(
            "MQMX", phase_name, constituent_array, param_order=None, param=expr,
            mixing_code=mixing_code, exponents=exponents,
            additional_mixing_constituent=additional_mixing_constituent,
            additional_mixing_exponent=addtl_mixing_expon,
            chemsage_mixing_type=self.mixing_type,
            chemsage_interaction_auxiliary=tuple(self.metadata),
            force_insert=False,
            )


def _species(el_chg):
    el, chg = el_chg
    name = rename_element_charge(el, chg)
    constituents = _parse_species_postfix_charge(el).constituents
    return v.Species(name, constituents=constituents, charge=chg)


def _process_chemical_group_override_string(s):
    """
    Parse strings for special MQMQA (SUBG/SUBQ) parameters that indicate Kohler/Toop
    mixing special cases that are not expressed in the specified chemical groups
    ("chemical group overrides").

    Examples
    --------
    >>> overrides = _process_chemical_group_override_string('3 1 4T3 3 1K 3 4T4 1 4 5')
    >>> assert overrides['ternary_element_indices'] == [3, 1, 4]
    >>> assert [bx['interaction_type'] for bx in overrides['binary_interactions']] == ['T', 'K', 'T']
    >>> assert [bx.get('toop_element_index') for bx in overrides['binary_interactions']] == [3, None, 4]
    >>> assert [bx['interacting_element_indices'] for bx in overrides['binary_interactions']] == [[3, 1], [3, 4], [1, 4]]
    >>> assert overrides['non_mixing_element_index'] == 5

    """
    override_tokens = TokenParser(s.upper().replace("K", " K").replace("T", " T "))
    override_dict = {}
    ternary_element_indices = override_tokens.parseN(3, int)
    override_dict["ternary_element_indices"] = ternary_element_indices
    override_dict["binary_interactions"] = []
    for _ in range(3):
        # Parse the extrapolation type of each binary interaction in the ternary,
        # with the appropriate metadata according to the interaction type
        binary_interaction_dict = {}
        interaction_type = override_tokens.parse(str)
        binary_interaction_dict["interaction_type"] = interaction_type
        if interaction_type == "K":
            # Kohler, no special handling
            pass
        elif interaction_type == "T":
            # Toop, parse which element is the odd-element-out
            binary_interaction_dict["toop_element_index"] = override_tokens.parse(int)
        else:
            raise ValueError(f"Unknown extrapolation type {interaction_type} encountered while processing override string.")
        binary_interaction_dict["interacting_element_indices"] = override_tokens.parseN(2, int)
        override_dict["binary_interactions"].append(binary_interaction_dict)
    override_dict["non_mixing_element_index"] = override_tokens.parse(int)
    return override_dict


@dataclass
class Phase_SUBQ(PhaseBase):
    num_pairs: int
    num_quadruplets: int
    num_subl_1_const: int
    num_subl_2_const: int
    subl_1_const: List[str]
    subl_2_const: List[str]
    subl_1_charges: List[float]
    subl_1_chemical_groups: List[int]
    subl_2_charges: List[float]
    subl_2_chemical_groups: List[int]
    subl_const_idx_pairs: List[Tuple[int, int]]
    quadruplets: List[SUBQQuadrupletCoordinations]
    excess_parameters: List[SUBQExcessQuadruplet]
    chemical_group_overrides: List[str]
    weighted_quadruplet_entropy: bool = True

    def insert(self, dbf: Database, pure_elements: List[str], gibbs_coefficient_idxs: List[int],
               excess_coefficient_idxs: List[int], write_bindings=None):
        # First: get the pair and quadruplet species added to the database:
        # Here we rename the species names according to their charges, to avoid creating duplicate pairs/quadruplets
        cation_el_chg_pairs = list(zip(self.subl_1_const, self.subl_1_charges))
        # anion charges are given as positive values, but should be negative in
        # order to make the species entered in the expected way (`CL-1`).
        anion_el_chg_pairs = list(zip(self.subl_2_const, [-1*c for c in self.subl_2_charges]))
        # pycalphad usually uses Species to differentiate charged species, for
        # example Species('CU', charge=1) vs. Species('CU', charge=2). In the
        # implementation of the model, we will use Speices to refer to a
        # quadruplet which may have both CU+1 and CU+2 species inside, so we
        # need to add an additional qualifier that mangles the name of the
        # elements in the species so that we can clearly differentiate the
        # (CU+1 CU+1):(XY) quadruplet from the (CU+2 CU+2):(XY) quadruplet. We
        # do that by adding the charge to the name (without +/-), i.e. CU_1 or
        # CU_1.0. This mangling frees us from worrying about Species name
        # collisions within the Database.
        cations = [rename_element_charge(el, chg) for el, chg in cation_el_chg_pairs]
        anions = [rename_element_charge(el, chg) for el, chg in anion_el_chg_pairs]
        # Add the (renamed) species to the database so the phase constituents can be added
        dbf.species.update(map(_species, cation_el_chg_pairs))
        dbf.species.update(map(_species, anion_el_chg_pairs))

        # Second: add the phase and phase constituents
        model_hints = {
            "mqmqa": {
                "type": self.phase_type,
                "chemsage_constituent_order": (tuple(cations), tuple(anions)),
                "chemical_groups": {
                    "cations": dict(zip(map(_species, cation_el_chg_pairs), self.subl_1_chemical_groups)),
                    "anions": dict(zip(map(_species, anion_el_chg_pairs), self.subl_2_chemical_groups)),
                }
            }
        }
        if not self.weighted_quadruplet_entropy:
            model_hints["mqmqa"]["weighted_quadruplet_entropy"] = False
        if self.chemical_group_overrides:
            model_hints["mqmqa"]["chemical_group_overrides"] = tuple(self.chemical_group_overrides)
            linear_species = [None] + [_species(item) for item in cation_el_chg_pairs + anion_el_chg_pairs]
            rules = {}
            for record in self.chemical_group_overrides:
                override = _process_chemical_group_override_string(record)
                indices = set(override["ternary_element_indices"])
                toop = {entry["toop_element_index"] for entry in override["binary_interactions"]
                        if entry["interaction_type"] == "T"}
                if len(indices) != 3 or not toop <= indices or len(toop) not in (0, 2):
                    raise ValueError(f"{self.phase_name}: invalid ternary interpolation override {record}")
                fixed = linear_species[override["non_mixing_element_index"]]
                ternary = tuple(sorted(linear_species[i] for i in indices))
                # Toop records identify the two nonconstant constituents.
                constant = linear_species[next(iter(indices - toop))] if toop else None
                rules[fixed, ternary] = constant
            model_hints["mqmqa"]["interpolation_overrides"] = rules
        dbf.add_phase(self.phase_name, model_hints, sublattices=[1.0])
        dbf.add_structure_entry(self.phase_name, self.phase_name)
        dbf.add_phase_constituents(self.phase_name, [cations, anions])

        # Third: add the endmember (pair) Gibbs energies
        num_pairs = len(list(itertools.product(cations, anions)))
        assert len(self.endmembers) == num_pairs

        # Endmember pairs came in order of the specified subl_const_idx_pairs labels.
        for (i, j), endmember in zip(self.subl_const_idx_pairs, self.endmembers):
            endmember.insert(dbf, self.phase_name, [[cations[i-1]], [anions[j-1]]],
                             gibbs_coefficient_idxs, pure_elements)
            if write_bindings is not None:
                index = len(dbf._parameter_queue) - 1
                if all(isinstance(interval, IntervalG) for interval in endmember.intervals):
                    write_bindings[index] = (
                        tuple(GIBBS_TERMS[i] for i in gibbs_coefficient_idxs),
                        tuple(interval.coefficient_positions for interval in endmember.intervals),
                        True,
                    )
                if endmember.zeta_positions:
                    write_bindings[index, "zeta"] = endmember.zeta_positions

        # Fourth: add parameters for coordinations
        for quadruplet in self.quadruplets:
            quadruplet.insert(dbf, self.phase_name, cations, anions)
            if write_bindings is not None and quadruplet.coefficient_positions:
                order = quadruplet.sort_indices([""] + cations + anions)
                write_bindings[len(dbf._parameter_queue) - 1, "coordinations"] = tuple(
                    quadruplet.coefficient_positions[i] for i in order
                )

        # Fifth: add excess parameters
        for excess_param in self.excess_parameters:
            excess_param.insert(dbf, self.phase_name, cations, anions, excess_coefficient_idxs)
            if write_bindings is not None:
                write_bindings[len(dbf._parameter_queue) - 1] = (
                    tuple(EXCESS_TERMS[index] for index in excess_coefficient_idxs),
                    (excess_param.coefficient_positions,),
                    False,
                )

# TODO: not yet supported
@dataclass
class Phase_RealGas(PhaseBase):
    endmembers: List[EndmemberRealGas]


# TODO: not yet supported
@dataclass
class Phase_Aqueous(PhaseBase):
    endmembers: List[EndmemberAqueous]


def tokenize(instring, startline=0, force_upper=False, record_positions=False):
    if force_upper:
        instring = instring.upper()
    return TokenParser('\n'.join(instring.splitlines()[startline:]), record_positions)


def parse_header(toks: TokenParser) -> Header:
    num_pure_elements = toks.parse(int)
    num_soln_phases = toks.parse(int)
    list_soln_species_count = toks.parseN(num_soln_phases, int)
    num_stoich_phases = toks.parse(int)
    toks._discard_remaining_tokens()  # drop remainder of this line
    pure_elements = toks.parseN(num_pure_elements, str)
    pure_elements_mass = toks.parseN(num_pure_elements, float)
    num_gibbs_coeffs = toks.parse(int)
    gibbs_coefficient_idxs = toks.parseN(num_gibbs_coeffs, int)
    num_excess_coeffs = toks.parse(int)
    excess_coefficient_idxs = toks.parseN(num_excess_coeffs, int)
    header = Header(list_soln_species_count, num_stoich_phases, pure_elements, pure_elements_mass, gibbs_coefficient_idxs, excess_coefficient_idxs)
    return header


def parse_additional_terms(toks: TokenParser) -> List[AdditionalCoefficientPair]:
    num_additional_terms = toks.parse(int)
    if num_additional_terms == 0:
        return []
    return [AdditionalCoefficientPair(*toks.parseN(2, float)) for _ in range(num_additional_terms)]


def parse_PTVm_terms(toks: TokenParser) -> PTVmTerms:
    # parse molar volume terms, there seem to always be 11 terms (at least in the one file I have)
    return PTVmTerms(toks.parseN(11, float))


def parse_interval_Gibbs(toks: TokenParser, num_gibbs_coeffs, has_additional_terms, has_PTVm_terms) -> IntervalG:
    temperature_max = toks.parse(float)
    coefficients, positions = toks.parse_coefficients(num_gibbs_coeffs)
    additional_coeff_pairs = parse_additional_terms(toks) if has_additional_terms else []
    PTVm_terms = parse_PTVm_terms(toks) if has_PTVm_terms else []
    return IntervalG(temperature_max, coefficients, additional_coeff_pairs, PTVm_terms, positions)


def parse_interval_heat_capacity(toks: TokenParser, num_gibbs_coeffs, H298, S298, has_H_trans, has_additional_terms, has_PTVm_terms) -> IntervalCP:
    # 6 coefficients are required
    assert num_gibbs_coeffs == 6
    if has_H_trans:
        H_trans = toks.parse(float)
    else:
        H_trans = 0.0  # 0.0 will be added to the first (or only) interval
    temperature_max = toks.parse(float)
    CP_coefficients = toks.parseN(4, float)
    additional_coeff_pairs = parse_additional_terms(toks) if has_additional_terms else []
    PTVm_terms = parse_PTVm_terms(toks) if has_PTVm_terms else []
    return IntervalCP(temperature_max, H298, S298, CP_coefficients, H_trans, additional_coeff_pairs, PTVm_terms)


def parse_endmember(toks: TokenParser, num_pure_elements, num_gibbs_coeffs, is_stoichiometric=False):
    species_name = toks.parse(str)
    is_dummy = is_stoichiometric and species_name.endswith('#')
    if is_dummy:
        species_name = species_name[:-1]
    if toks[0] == '#':
        toks.parse(str)
        is_dummy = is_stoichiometric
    try:
        gibbs_eq_type = toks.parse(int)
    except TokenParserError:
        # There may be two floats that come after the species name on the same
        # line. The meaning is not yet clear, but they are often zero. If they
        # are zero, we will throw them away. This drops into some private APIs
        # for TokenParser until there's another way to handle these values.
        f1 = toks.parse(float)
        if f1 != 0.0:
            raise TokenParserError(f"Non-zero values are not yet supported after species {species_name}. Got {f1} at line number {toks._line_number + 1} for line:\n    {toks._current_line}")
        f2 = toks.parse(float)
        if f2 != 0.0:
            raise TokenParserError(f"Non-zero values are not yet supported after species {species_name}. Got {f2} at line number {toks._line_number + 1} for line:\n    {toks._current_line}")
        gibbs_eq_type = toks.parse(int)
    # Determine how to parse the type of thermodynamic option
    has_magnetic = gibbs_eq_type > 12
    gibbs_eq_type_reduced = (gibbs_eq_type - 12) if has_magnetic else gibbs_eq_type
    is_gibbs_energy_interval = gibbs_eq_type_reduced in (1, 2, 3, 4, 5, 6)
    is_heat_capacity_interval = gibbs_eq_type_reduced in (7, 8, 9, 10, 11, 12)
    has_additional_terms = gibbs_eq_type_reduced in (4, 5, 6, 10, 11, 12)
    has_constant_Vm_terms = gibbs_eq_type_reduced in (2, 5, 8, 11)
    has_PTVm_terms = gibbs_eq_type_reduced in (3, 6, 9, 12)
    num_intervals = toks.parse(int)
    stoichiometry_pure_elements = toks.parseN(num_pure_elements, float)
    if toks.heat_capacity_functions is None and has_constant_Vm_terms:
        raise ValueError("Constant molar volume equations (thermodynamic data options (2, 5, 8, 11)) are not supported yet.")
    # Piecewise endmember energy intervals
    if toks.heat_capacity_functions is not None:
        intervals = _parse_modern_endmember_intervals(toks, species_name, num_intervals, gibbs_eq_type_reduced)
    elif is_gibbs_energy_interval:
        intervals = [parse_interval_Gibbs(toks, num_gibbs_coeffs, has_additional_terms, has_PTVm_terms) for _ in range(num_intervals)]
    elif is_heat_capacity_interval:
        H298 = toks.parse(float)
        S298 = toks.parse(float)
        # parse the first without H_trans, then parse the rest
        intervals = [parse_interval_heat_capacity(toks, num_gibbs_coeffs, H298, S298, False, has_additional_terms, has_PTVm_terms)]
        for _ in range(num_intervals - 1):
            intervals.append(parse_interval_heat_capacity(toks, num_gibbs_coeffs, H298, S298, True, has_additional_terms, has_PTVm_terms))
    else:
        raise ValueError(f"Unknown thermodynamic data option type {gibbs_eq_type}. A number in [1, 24].")
    # magnetic terms
    if has_magnetic:
        curie_temperature = toks.parse(float)
        magnetic_moment = toks.parse(float)
        return EndmemberMagnetic(species_name, gibbs_eq_type, stoichiometry_pure_elements, intervals, curie_temperature, magnetic_moment, is_dummy=is_dummy)
    return Endmember(species_name, gibbs_eq_type, stoichiometry_pure_elements, intervals, is_dummy=is_dummy)


def parse_endmember_qkto(toks: TokenParser, num_pure_elements: int, num_gibbs_coeffs: int):
    # add an extra "pure element" to parse the charge
    em = parse_endmember(toks, num_pure_elements, num_gibbs_coeffs)
    if isinstance(em, EndmemberMagnetic) and (em.curie_temperature or em.magnetic_moment):
        raise TokenParserError(
            f"Unsupported QKTOM magnetic endmember {em.species_name} at line {toks._line_number + 1}"
        )
    stoichiometric_factor = toks.parse(float)
    chemical_group = toks.parse(int)
    return EndmemberQKTO(em.species_name, em.gibbs_eq_type, em.stoichiometry_pure_elements, em.intervals, stoichiometric_factor, chemical_group)


def parse_endmember_aqueous(toks: TokenParser, num_pure_elements: int, num_gibbs_coeffs: int):
    # add an extra "pure element" to parse the charge
    em = parse_endmember(toks, num_pure_elements + 1, num_gibbs_coeffs)
    return EndmemberAqueous(em.species_name, em.gibbs_eq_type, em.stoichiometry_pure_elements[1:], em.intervals, em.stoichiometry_pure_elements[0])


def parse_endmember_subq(toks: TokenParser, num_pure_elements, num_gibbs_coeffs, shared_zeta=None):
    em = parse_endmember(toks, num_pure_elements, num_gibbs_coeffs)
    # The first two entries are the stoichiometry of the pair (the cation and anion). It's unclear to what the last three are for.
    stoichiometry_quadruplet = toks.parseN(5, float)
    # SUBG shares one field across every pair. SUBQ specifies one field per pair.
    values, positions = shared_zeta if shared_zeta is not None else toks.parse_coefficients(1)
    return SUBQPair(em.species_name, em.gibbs_eq_type, em.stoichiometry_pure_elements,
                    em.intervals, stoichiometry_quadruplet, values[0], positions)


def parse_quadruplet(toks):
    quad_idx = toks.parseN(4, int)
    quad_coords, positions = toks.parse_coefficients(4)
    return SUBQQuadrupletCoordinations(quad_idx, quad_coords, positions)


def parse_subq_excess(toks, mixing_type, num_excess_coeffs):
    mixing_code = toks.parse(str)
    mixing_const = toks.parseN(4, int)
    mixing_exponents = toks.parseN(4, int)
    metadata = toks.parseN(12, float)  # TODO: not sure what this metadata is - could it be more parameters? They are usually all zeros.
    additional_cation_mixing_const = toks.parse(int)
    additional_anion_mixing_exponent = toks.parse(int)
    excess_coeffs, positions = toks.parse_coefficients(num_excess_coeffs)
    return SUBQExcessQuadruplet(mixing_type, mixing_code, mixing_const, mixing_exponents,
                              metadata, additional_cation_mixing_const,
                              additional_anion_mixing_exponent, excess_coeffs, positions)


def parse_phase_subq(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs):
    if phase_type == 'SUBG':
        zeta = toks.parse_coefficients(1)
    else:
        zeta = None
    num_pairs = toks.parse(int)
    num_quadruplets = toks.parse(int)
    endmembers = [parse_endmember_subq(toks, num_pure_elements, num_gibbs_coeffs, shared_zeta=zeta)
                  for _ in range(num_pairs)]
    num_subl_1_const = toks.parse(int)
    num_subl_2_const = toks.parse(int)
    subl_1_const = toks.parseN(num_subl_1_const, str)
    subl_2_const = toks.parseN(num_subl_2_const, str)
    subl_1_charges = toks.parseN(num_subl_1_const, float)
    subl_1_chemical_groups = toks.parseN(num_subl_1_const, int)
    subl_2_charges = toks.parseN(num_subl_2_const, float)
    subl_2_chemical_groups = toks.parseN(num_subl_2_const, int)
    subl_1_pair_idx = toks.parseN(num_subl_1_const*num_subl_2_const, int)
    subl_2_pair_idx = toks.parseN(num_subl_1_const*num_subl_2_const, int)
    subl_const_idx_pairs = [(s1i, s2i) for s1i, s2i in zip(subl_1_pair_idx, subl_2_pair_idx)]
    quadruplets = [parse_quadruplet(toks) for _ in range(num_quadruplets)]
    excess_parameters = []
    chemical_group_overrides = []
    while True:
        mixing_type = toks.parse(int)
        if mixing_type == 0:
            break
        elif mixing_type < 0:
            # For mixing type -N, there are N*10 tokens.
            # The tokens look something like `1 2 3K 1 2K 1 3K 2 3 6`
            for _ in range(-mixing_type):
                # For each entry, simply parse the whole string
                chemical_group_overrides.append(" ".join(toks.parseN(10, str)))
            break
        excess_parameters.append(parse_subq_excess(toks, mixing_type, num_excess_coeffs))

    return Phase_SUBQ(phase_name, phase_type, endmembers, num_pairs, num_quadruplets, num_subl_1_const, num_subl_2_const, subl_1_const, subl_2_const, subl_1_charges, subl_1_chemical_groups, subl_2_charges, subl_2_chemical_groups, subl_const_idx_pairs, quadruplets, excess_parameters, chemical_group_overrides,
                      weighted_quadruplet_entropy=toks.heat_capacity_functions is None)


def parse_excess_magnetic_parameters(toks):
    excess_terms = []
    while True:
        num_interacting_species = toks.parse(int)
        if num_interacting_species == 0:
            break
        interacting_species_idxs = toks.parseN(num_interacting_species, int)
        num_terms = toks.parse(int)
        for parameter_order in range(num_terms):
            curie_temperature = toks.parse(float)
            magnetic_moment = toks.parse(float)
            excess_terms.append(ExcessRKMMagnetic(interacting_species_idxs, parameter_order, curie_temperature, magnetic_moment))
    return excess_terms


def parse_excess_parameters(toks, num_excess_coeffs):
    excess_terms = []
    while True:
        num_interacting_species = toks.parse(int)
        if num_interacting_species == 0:
            break
        interacting_species_idxs = toks.parseN(num_interacting_species, int)
        num_terms = toks.parse(int)
        for parameter_order in range(num_terms):
            excess_terms.append(ExcessRKM(interacting_species_idxs, parameter_order, toks.parseN(num_excess_coeffs, float)))
    return excess_terms


def parse_excess_parameters_pitz(toks, num_excess_coeffs):
    excess_terms = []
    while True:
        num_interacting_species = toks.parse(int)
        if num_interacting_species == 0:
            break
        # there are always 3 ints, regardless of the above "number of interacting species", if the number of interactings species is 2, we'll just throw the third number away for now
        if num_interacting_species == 2:
            interacting_species_idxs = toks.parseN(num_interacting_species, int)
            toks.parse(int)
        elif num_interacting_species == 3:
            interacting_species_idxs = toks.parseN(num_interacting_species, int)
        else:
            raise ValueError(f"Invalid number of interacting species for Pitzer model, got {num_interacting_species} (expected 2 or 3).")
        parameter_order = None
        excess_terms.append(ExcessRKM(interacting_species_idxs, parameter_order, toks.parseN(num_excess_coeffs, float)))
    return excess_terms


def parse_excess_qkto(toks, num_excess_coeffs):
    excess_terms = []
    chemical_group_overrides = []
    while True:
        num_interacting_species = toks.parse(int)
        if num_interacting_species == 0:
            break
        elif num_interacting_species < 0:
            for _ in range(-num_interacting_species):
                chemical_group_overrides.append(" ".join(toks.parseN(10, str)))
            break
        interacting_species_idxs = toks.parseN(num_interacting_species, int)
        exponents = toks.parseN(num_interacting_species, int)
        coefficients = toks.parseN(num_excess_coeffs, float)
        excess_terms.append(ExcessQKTO(interacting_species_idxs, exponents, coefficients))
    return excess_terms


def parse_phase_cef(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs, num_const):
    is_magnetic_phase_type = len(phase_type) == 5 and phase_type[4] == 'M'
    sanitized_phase_type = phase_type[:4]  # drop the magnetic contribution, only used for matching later (i.e. SUBLM -> SUBL)
    if is_magnetic_phase_type:
        allowed_magnetic_phase_types = ('RKMP', 'QKTO', 'SUBL', 'SUBM', 'SUBG', 'SUBQ', 'WAGN')
        if sanitized_phase_type not in allowed_magnetic_phase_types:
            raise ValueError(f'Magnetic phase type {phase_type} is only supported for {allowed_magnetic_phase_types}')
        magnetic_afm_factor = toks.parse(float)
        magnetic_structure_factor = toks.parse(float)
    else:
        magnetic_afm_factor = None
        magnetic_structure_factor = None

    endmembers = []
    for _ in range(num_const):
        if sanitized_phase_type == 'PITZ':
            endmembers.append(parse_endmember_aqueous(toks, num_pure_elements, num_gibbs_coeffs))
        elif sanitized_phase_type == 'QKTO':
            endmembers.append(parse_endmember_qkto(toks, num_pure_elements, num_gibbs_coeffs))
        else:
            endmembers.append(parse_endmember(toks, num_pure_elements, num_gibbs_coeffs))

    # defining sublattice model
    if sanitized_phase_type in ('SUBL',):
        num_subl = toks.parse(int)
        subl_atom_fracs = toks.parseN(num_subl, float)
        # some phases have number of atoms after a colon in the phase name, e.g. SIGMA:30
        if len(phase_name.split(':')) > 1:
            num_atoms = float(phase_name.split(':')[1])
        else:
            num_atoms = 1.0
        subl_ratios = [num_atoms*subl_frac for subl_frac in subl_atom_fracs]
        # read the data used to recover the mass, it's redundant and doesn't need to be stored
        subl_constituents = toks.parseN(num_subl, int)
        constituent_array = []
        for num_subl_species in subl_constituents:
            constituent_array.append(toks.parseN(num_subl_species, str))
        num_endmembers = int(np.prod(subl_constituents))
        endmember_constituent_idxs = []
        for _ in range(num_subl):
            endmember_constituent_idxs.append(toks.parseN(num_endmembers, int))
        # endmember_constituents now is like [[1, 2, 3, 4], [1, 1, 1, 1]] for
        # a two sublattice phase with (4, 1) constituents
        # we want to invert this so each endmember is a pair, i.e.
        # endmember_constituents = [[1, 1], [2, 1], [3, 1], [4, 1]]
        endmember_constituent_idxs = list(zip(*endmember_constituent_idxs))
    elif sanitized_phase_type in ('IDMX', 'RKMP', 'QKTO', 'PITZ'):
        subl_ratios = [1.0]
        constituent_array = None  # implictly defined by the endmembers
        endmember_constituent_idxs = None
    else:
        raise NotImplementedError(f"Phase type {phase_type} does not have method defined for determing the sublattice ratios")

    # excess terms
    if sanitized_phase_type in ('IDMX',):
        # No excess parameters
        excess_parameters = []
    elif sanitized_phase_type in ('PITZ',):
        excess_parameters = parse_excess_parameters_pitz(toks, num_excess_coeffs)
    elif sanitized_phase_type in ('RKMP', 'SUBL'):
        # SUBL will have no excess parameters, but it will have the "0" terminator like it has excess parameters so we can use the excess parameter parsing to process it all the same.
        excess_parameters = []
        if is_magnetic_phase_type:
            excess_parameters.extend(parse_excess_magnetic_parameters(toks))
        excess_parameters.extend(parse_excess_parameters(toks, num_excess_coeffs))
    elif sanitized_phase_type in ('QKTO',):
        if is_magnetic_phase_type and toks.parse(int) != 0:
            raise TokenParserError(f"Unsupported QKTOM magnetic interaction in {phase_name} at line {toks._line_number + 1}")
        excess_parameters = parse_excess_qkto(toks, num_excess_coeffs)
    return Phase_CEF(phase_name, phase_type, endmembers, subl_ratios, constituent_array, endmember_constituent_idxs, excess_parameters, magnetic_afm_factor=magnetic_afm_factor, magnetic_structure_factor=magnetic_structure_factor)


def parse_phase_real_gas(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_const):
    endmembers = []
    for _ in range(num_const):
        em = parse_endmember(toks, num_pure_elements, num_gibbs_coeffs)
        Tc = toks.parse(float)
        Pc = toks.parse(float)
        Vc = toks.parse(float)
        acentric_factor = toks.parse(float)
        dipole_moment = toks.parse(float)
        endmembers.append(EndmemberRealGas(em.species_name, em.gibbs_eq_type, em.stoichiometry_pure_elements, em.intervals, Tc, Pc, Vc, acentric_factor, dipole_moment))
    return Phase_RealGas(phase_name, phase_type, endmembers)


def parse_phase_aqueous(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_const):
    endmembers = [parse_endmember_aqueous(toks, num_pure_elements, num_gibbs_coeffs) for _ in range(num_const)]
    return Phase_Aqueous(phase_name, phase_type, endmembers)


def parse_phase(toks, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs, num_const):
    """Dispatches to the correct parser depending on the phase type"""
    phase_name = toks.parse(str)
    phase_type = toks.parse(str)
    if phase_type in ('SUBQ', 'SUBG'):
        phase = parse_phase_subq(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs)
    elif phase_type == 'IDVD':
        phase = parse_phase_real_gas(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_const)
    elif phase_type == 'IDWZ':
        phase = parse_phase_aqueous(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_const)
    elif phase_type in ('IDMX', 'RKMP', 'RKMPM', 'QKTO', 'QKTOM', 'SUBL', 'SUBLM', 'PITZ'):
        # all these phases parse the same
        phase = parse_phase_cef(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs, num_const)
    else:
        raise NotImplementedError(f"phase type {phase_type} not yet supported")
    return phase


def parse_stoich_phase(toks, num_pure_elements, num_gibbs_coeffs):
    endmember = parse_endmember(toks, num_pure_elements, num_gibbs_coeffs, is_stoichiometric=True)
    if isinstance(endmember, EndmemberMagnetic):
        magnetic_afm_factor = toks.parse(float)
        magnetic_structure_factor = toks.parse(float)
    else:
        magnetic_afm_factor = None
        magnetic_structure_factor = None
    phase_name = endmember.species_name
    return Phase_Stoichiometric(phase_name, None, [endmember], magnetic_afm_factor=magnetic_afm_factor, magnetic_structure_factor=magnetic_structure_factor)


def parse_cs_dat(instring, record_positions=False):
    toks = tokenize(instring, startline=1, record_positions=record_positions)
    if instring.partition("\n")[0].upper().split()[-2:] == ["L", "F"]:
        toks.heat_capacity_functions = _parse_hscp_functions(toks)
    header = parse_header(toks)
    if toks.heat_capacity_functions is not None:
        header.heat_capacity_functions = toks.heat_capacity_functions
    num_pure_elements = len(header.pure_elements)
    num_gibbs_coeffs = len(header.gibbs_coefficient_idxs)
    num_excess_coeffs = len(header.excess_coefficient_idxs)
    # num_const = 0 is gas phase that isn't present, so skip it
    solution_phases = [parse_phase(toks, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs, num_const) for num_const in header.list_soln_species_count if num_const != 0]
    stoichiometric_phases = [parse_stoich_phase(toks, num_pure_elements, num_gibbs_coeffs) for _ in range(header.num_stoich_phases)]
    # By convention there are sometimes comments at the end that we ignore.
    # Any remaining lines after the number of prescribed phases and
    # stoichiometric compounds are not parsed.
    return header, solution_phases, stoichiometric_phases


def read_cs_dat(dbf: Database, fd, *, _write_bindings=None):
    """
    Parse a ChemSage DAT file into a pycalphad Database object.

    Parameters
    ----------
    dbf : Database
        A pycalphad Database.
    fd : file-like
        File descriptor.
    """
    source = fd.read()
    header, solution_phases, stoichiometric_phases = parse_cs_dat(
        source.upper(), record_positions=_write_bindings is not None
    )
    for name, function in header.heat_capacity_functions.items():
        dbf.symbols[name] = function.expr()
        if _write_bindings is not None:
            _write_bindings[name] = function
    # add elements and their reference states
    for el, mass in zip(header.pure_elements, header.pure_elements_mass):
        if 'E(' not in str(el):
            dbf.elements.add(el)
            dbf.species.add(v.Species(el))
            # add element reference state data
            dbf.refstates[el] = {
                'mass': mass,
                # the following metadata is not given in DAT files,
                # but is standard for our Database files
                'phase': 'BLANK',
                'H298': 0.0,
                'S298': 0.0,
            }
    # Each phase subclass knows how to insert itself into the database.
    # The insert method will appropriately insert all endmembers as well.
    processed_phases = []
    for parsed_phase in (*solution_phases, *stoichiometric_phases):
        if parsed_phase.phase_name in processed_phases:
            # DAT files allow multiple entries of the same phase to handle
            # miscibility gaps. We discard the duplicate phase definitions.
            continue
        kwargs = {}
        if isinstance(parsed_phase, Phase_SUBQ):
            kwargs["write_bindings"] = _write_bindings
        parsed_phase.insert(dbf, header.pure_elements, header.gibbs_coefficient_idxs,
                            header.excess_coefficient_idxs, **kwargs)
        processed_phases.append(parsed_phase.phase_name)

    # process all the parameters that got added with dbf.add_parameter
    dbf.process_parameter_queue()
    dbf._chemsage_source = source


def _monomial(term):
    """Separate a scalar coefficient and powers of the symbolic factors."""
    coefficient = S.One
    factors = {}
    for factor in term.args if term.is_Mul else (term,):
        if factor.is_Number:
            coefficient *= factor
        else:
            base, exponent = factor.args if factor.is_Pow else (factor, S.One)
            factors[base] = exponent
    return coefficient, frozenset((base, float(exponent)) for base, exponent in factors.items())


def _coefficient_deltas(expression, terms):
    basis = {_monomial(term)[1]: index for index, term in enumerate(terms) if term != 0}
    expression = expression.expand()
    offsets = [0.0] * len(terms)
    for term in expression.args if expression.is_Add else (expression,):
        coefficient, monomial = _monomial(term)
        if coefficient == 0:
            continue
        if monomial not in basis:
            raise ValueError(f"cannot represent term {term} with the DAT coefficients")
        offset = float(coefficient)
        if not math.isfinite(offset):
            raise ValueError("DAT coefficients must be finite")
        offsets[basis[monomial]] += offset
    return offsets


def _parameter_offsets(before, after, terms, blocks, piecewise):
    if piecewise and isinstance(before, Piecewise) and isinstance(after, Piecewise):
        conditions = before.args[1::2]
        if conditions != after.args[1::2] or len(conditions) != len(blocks) + 1:
            raise ValueError("cannot change DAT temperature ranges")
        if before.args[-2] != after.args[-2]:
            raise ValueError("cannot change the expression outside the DAT temperature ranges")
        return [_coefficient_deltas(new - old, terms)
                for old, new in zip(before.args[0:-2:2], after.args[0:-2:2])]
    delta = _coefficient_deltas(sympify(after) - sympify(before), terms)
    return [delta] * len(blocks)


def _heat_capacity_offsets(before, after, function):
    """Convert an edited Gibbs function back to its original H–S–Cp fields."""
    after = sympify(after)
    if isinstance(after, Piecewise):
        if not isinstance(before, Piecewise) or before.args[1::2] != after.args[1::2]:
            raise ValueError("cannot change H–S–Cp temperature intervals")
        deltas = [new - old for old, new in zip(before.args[::2], after.args[::2])]
    else:
        delta = (after - before).expand()
        if delta.atoms(Piecewise):
            raise ValueError("cannot change H–S–Cp temperature intervals")
        deltas = [delta] * len(function.intervals)

    if len(deltas) != len(function.intervals):
        raise ValueError("cannot change H–S–Cp temperature intervals")
    derivatives = [delta.diff(v.T) for delta in deltas]
    for i, interval in enumerate(function.intervals[:-1]):
        at_bound = {v.T: interval.T_max}
        for values in (deltas, derivatives):
            gap = (values[i] - values[i + 1]).subs(at_bound)
            if not math.isclose(float(gap), 0, abs_tol=1e-7):
                raise ValueError(f"discontinuous Gibbs energy or entropy at {interval.T_max:g} K")

    at_reference = {v.T: 298.15}
    ds = -derivatives[0]
    dh = deltas[0] + v.T * ds
    offsets = dict(zip(function.reference_positions,
                       (float(dh.subs(at_reference)), float(ds.subs(at_reference)))))
    for derivative, positions in zip(derivatives, function.coefficient_positions):
        cp = -v.T * derivative.diff(v.T)
        offsets.update(zip(positions.values(), _coefficient_deltas(cp, [v.T**power for power in positions])))
    return offsets


def write_cs_dat(dbf: Database, fd, *, preserve_source=True):
    """Write an authored database or preserve the layout of an imported DAT."""
    from io import StringIO

    source = getattr(dbf, "_chemsage_source", None)
    if source is None or not preserve_source:
        from .cs_dat_export import render_authored_dat

        fd.write(render_authored_dat(dbf))
        return
    bindings = {}
    baseline = Database()
    read_cs_dat(baseline, StringIO(source), _write_bindings=bindings)
    excluded = {"_chemsage_source", "_parameters", "symbols"}
    if ({key: value for key, value in vars(dbf).items() if key not in excluded}
            != {key: value for key, value in vars(baseline).items() if key not in excluded}):
        raise NotImplementedError("DAT export cannot preserve source layout after structural changes. "
                                  "Use preserve_source=False to generate a new DAT for supported models.")
    source_parameters = baseline._parameters.all()
    current_parameters = dbf._parameters.all()
    if len(source_parameters) != len(current_parameters):
        raise NotImplementedError("DAT export cannot add or remove parameters.")
    edits = {}
    if dbf.symbols.keys() != baseline.symbols.keys():
        raise NotImplementedError("DAT export cannot add or remove shared functions.")
    for name, before in baseline.symbols.items():
        after = dbf.symbols[name]
        if before == after:
            continue
        function = bindings[name]
        try:
            offsets = _heat_capacity_offsets(before, after, function)
        except (TypeError, ValueError) as exc:
            line = function.reference_positions[0][0] + 1
            raise ValueError(f"DAT export at line {line}, H–S–Cp {name}: {exc}") from exc
        for (line, column), offset in offsets.items():
            if offset:
                edits.setdefault(line, {})[column] = offset

    metadata_values = {}
    for index, (before, after) in enumerate(zip(source_parameters, current_parameters)):
        label = f"{before['phase_name']} {before['parameter_type']} ({before['constituent_array']})"
        for key in (before.keys() | after.keys()) - {"parameter"}:
            positions = bindings.get((index, key))
            if positions is None:
                if before.get(key) != after.get(key):
                    raise NotImplementedError(f"DAT export cannot edit {key} for {label}.")
                continue
            old = [before[key]] if key == "zeta" else before[key]
            new = [after[key]] if key == "zeta" else after[key]
            if new != old and (len(new) != len(positions) or not all(math.isfinite(x) and x > 0 for x in new)):
                raise ValueError(f"DAT export {label}: {key} must contain {len(positions)} positive finite values.")
            for position, old_value, new_value in zip(positions, old, new):
                if metadata_values.get(position, new_value) != new_value:
                    raise ValueError(f"DAT export at line {position[0] + 1}: {key} is shared by multiple pairs.")
                metadata_values[position] = new_value
                if new_value != old_value:
                    line, column = position
                    edits.setdefault(line, {})[column] = new_value - old_value
        if before["parameter"] == after["parameter"]:
            continue
        if index not in bindings:
            raise NotImplementedError(f"DAT export cannot edit {label}.")
        terms, blocks, piecewise = bindings[index]
        try:
            offsets = _parameter_offsets(before["parameter"], after["parameter"], terms, blocks, piecewise)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"DAT export at line {blocks[0][0][0] + 1}, {label}: {exc}") from exc
        for block, deltas in zip(blocks, offsets):
            for (line, column), offset in zip(block, deltas):
                if offset:
                    edits.setdefault(line, {})[column] = offset

    lines = source.splitlines(keepends=True)
    for line, columns in edits.items():
        tokens = list(re.finditer(r"\S+", lines[line]))
        for column in sorted(columns, reverse=True):
            token = tokens[column]
            value = float(token.group()) + columns[column]
            if not math.isfinite(value):
                raise ValueError(f"DAT export at line {line + 1}: coefficient must be finite.")
            lines[line] = lines[line][:token.start()] + repr(value) + lines[line][token.end():]
    fd.write("".join(lines))


Database.register_format("dat", read=read_cs_dat, write=write_cs_dat)
