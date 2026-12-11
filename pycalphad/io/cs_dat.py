"""
Support for reading ChemSage DAT files.
"""

from typing import Dict, List, Optional, Tuple
import re
import warnings
import numpy as np
import itertools
from dataclasses import dataclass, field
from functools import lru_cache
from collections import deque
from fractions import Fraction
from symengine import S, log, Piecewise, And
from pycalphad import Database, variables as v

# From ChemApp Documentation, section 11.1 "The format of a ChemApp data-file"
# We use a leading zero term because the data file's indices are 1-indexed and
# this prevents us from needing to shift the indicies.
# Exponents are in floating point so that round-trip write/read passes equality checks
GIBBS_TERMS = (S.Zero, S.One, v.T, v.T*log(v.T), v.T**2.0, v.T**3.0, v.T**(-1.0))
EXCESS_TERMS = (S.Zero, S.One, v.T, v.T*log(v.T), v.T**2.0, v.T**3.0, v.T**(-1.0), v.P, v.P**2.0)
DEFAULT_T_MIN = 0.01  # The same as for TDBs when no minimum temperature is given.
# DAT files print real numbers to about eight significant digits. A number that is calculated from a DAT file is
# equal to a printed number if their relative difference is less than DAT_RTOL.
DAT_RTOL = 1e-6
# A SUBL endmember stoichiometry is a rounding of the stoichiometry that its site ratios give if their relative
# difference is less than SUBL_STOICHIOMETRY_RTOL
SUBL_STOICHIOMETRY_RTOL = 1e-3
# One dalton in g/mol. Every atom is heavier, so a DAT component that is lighter is an electron.
DALTON = 1.0

def _species_name(composition, charge):
    """Return the name of the species with these element amounts and charge, such as FE, AL2, C1O1, FE+3 or O-2."""
    if not composition:
        formula = "VA"
    elif len(composition) == 1 and next(iter(composition.values())) == 1:
        formula = next(iter(composition))
    else:
        formula = "".join(f"{el}{n:g}" for el, n in sorted(composition.items()))
    return formula + (f"{charge:+g}" if charge else "")

def _add_species(dbf: Database, composition, charge, names) -> v.Species:
    """Add the species with these element amounts and charge to the Database and return it. Its name is the first of
    names that no species with other constituents or another charge has."""
    constituents = composition or {"VA": 1.0}
    for name in names:
        if not any(sp.name == name and (sp.constituents, sp.charge) != (constituents, charge) for sp in dbf.species):
            species = v.Species(name, constituents=constituents, charge=charge)
            dbf.species.add(species)
            return species
    raise ValueError(f"Species {', '.join(names)} already exist in the database with other constituents or charges "
                     f"than {constituents} and {charge:g}")

def _split_electrons(amounts, elements):
    """Return the element amounts and the charge of these amounts of DAT components, whose electrons are the components
    that are not elements."""
    composition = {c: n for c, n in amounts.items() if n and c in elements}
    return composition, -sum(n for c, n in amounts.items() if c not in elements)

def _simplest(x, tol):
    """Return the simplest fraction within tol of x, as a float."""
    exact, max_denominator = Fraction(x), 1
    while abs(exact.limit_denominator(max_denominator) - exact) > tol:
        max_denominator *= 2
    return float(exact.limit_denominator(max_denominator))

class TokenParserError(Exception):
    """Exception raised when the TokenParser hits a parsing error."""
    pass

class TokenParser():
    def __init__(self, string):
        self.name_width = 25  # 28 in files whose title has L in column 78
        self.functions = None  # functions by name, for files whose title has F in column 80
        self._line_number = 1  # user facing, so make it one-indexed
        self._lines_deque = deque(string.split("\n"))
        self._current_line = self._lines_deque.popleft()
        self._tokens_deque = deque(self._current_line.split())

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

    def end_record(self):
        self._tokens_deque.clear()

    def parse_record(self, N: int, cls: type):
        values = self.parseN(N, cls)
        self.end_record()
        return values

    def parse_line(self):
        self.parse(str)  # moves to the line of the next record
        self.end_record()
        return self._current_line

    def parse_name(self):
        """Return the name and the status flag of a species record from their fixed columns. Ignore the remainder of the
        line."""
        line = self.parse_line()
        return line[:self.name_width].strip(), line[self.name_width:self.name_width + 1]

    def parse_phase_name(self):
        return self.parse_line().strip()[:27].rstrip()

    def parse_function_name(self):
        """Return the name of a function, which starts in column 2."""
        return self.parse_line()[1:].strip()


@dataclass
class Header:
    list_soln_species_count: List[int]
    num_stoich_phases: int
    pure_elements: List[str]
    pure_elements_mass: List[float]
    gibbs_coefficient_idxs: List[int]
    excess_coefficient_idxs: List[int]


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
class IntervalCP(IntervalBase):
    """Temperature interval of a heat capacity description, with the Gibbs energy integrated from 298.15 K."""
    gibbs: object

    def expr(self, indices):
        return self.gibbs


@dataclass
class Endmember():
    species_name: str
    gibbs_eq_type: str
    stoichiometry_pure_elements: List[float]
    intervals: List[IntervalBase]
    dummy: bool = field(default=False, kw_only=True)
    gas: bool = field(default=False, kw_only=True)

    def expr(self, indices):
        """Return a Piecewise (in temperature) energy expression for this endmember."""
        pressure_energy = v.R*v.T*log(v.P/v.P0) if self.gas else S.Zero
        T_min = DEFAULT_T_MIN
        expr_cond_pairs = []
        for interval in self.intervals:
            energy, cond = interval.expr_cond_pair(indices, T_min=T_min)
            expr_cond_pairs.append((energy + pressure_energy, cond))
            T_min = interval.T_max
        # a (expr, True) condition must be at the end
        expr_cond_pairs.append((S.Zero, S.true))
        return Piecewise(*expr_cond_pairs)

    def constituents(self, pure_elements: List[str]) -> Dict[str, float]:
        return {el: amnt for el, amnt in zip(pure_elements, self.stoichiometry_pure_elements) if amnt != 0.0}

    def insert(self, dbf: Database, phase_name: str, constituent_array: List[List[str]], gibbs_coefficient_idxs: List[int]):
        dbf.add_parameter('G', phase_name, constituent_array, 0, self.expr(gibbs_coefficient_idxs), force_insert=False)

@dataclass
class EndmemberQKTO(Endmember):
    stoichiometric_factor: float
    chemical_group: int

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
        super().insert(dbf, phase_name, constituent_array, gibbs_coefficient_idxs)
        dbf.add_parameter('BMAGN', phase_name, constituent_array, 0, self.magnetic_moment, force_insert=False)
        dbf.add_parameter('TC', phase_name, constituent_array, 0, self.curie_temperature, force_insert=False)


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

        # Add the species first, because dbf.add_parameter maps the names in constituent arrays to the Species of dbf
        if self.constituent_array is None:
            # One sublattice with the endmembers as constituents in file order, because excess parameters refer to the
            # constituents by index. Labels are only names, so a species whose label another species has is named after
            # its composition, e.g. C1O1 for carbon monoxide CO when the species CO is cobalt (gh-425).
            species = []
            for endmember in self.endmembers:
                composition, charge = _split_electrons(endmember.constituents(pure_elements), dbf.elements)
                names = [endmember.species_name, _species_name(composition, charge)]
                species.append(_add_species(dbf, composition, charge, names))
            constituent_array = [[sp.name for sp in species]]
            endmember_constituent_idxs = [[i] for i in range(1, len(species) + 1)]
            # Model hints for the chemical groups of QKTO endmembers
            chemical_groups = {}
            for endmember, sp in zip(self.endmembers, species):
                if hasattr(endmember, "chemical_group"):
                    if sp in chemical_groups:
                        raise ValueError(f"Species {sp} is already present in the chemical groups dictionary for phase {self.phase_name}  with endmembers {self.endmembers}.")
                    chemical_groups[sp] = endmember.chemical_group
            if chemical_groups:
                model_hints["chemical_groups"] = chemical_groups
        else:
            # The element amounts and charges of the constituents come from the endmember records, not from the labels
            amounts = _constituent_compositions(
                self.phase_name, self.constituent_array, self.endmember_constituent_idxs,
                [self.subl_ratios] * len(self.endmembers), self.endmembers, pure_elements,
                [c for c in pure_elements if c not in dbf.elements], SUBL_STOICHIOMETRY_RTOL)
            species = _add_constituent_species(
                dbf, self.constituent_array, [[_split_electrons(a, dbf.elements) for a in subl] for subl in amounts])
            constituent_array = [[sp.name for sp in subl] for subl in species]
            endmember_constituent_idxs = self.endmember_constituent_idxs

        dbf.add_phase(self.phase_name, model_hints=model_hints, sublattices=self.subl_ratios)
        dbf.add_structure_entry(self.phase_name, self.phase_name)
        dbf.add_phase_constituents(self.phase_name, constituent_array)
        for endmember, const_idxs in zip(self.endmembers, endmember_constituent_idxs):
            em_const_array = [[constituent_array[i][sp_idx - 1]] for i, sp_idx in enumerate(const_idxs)]
            endmember.insert(dbf, self.phase_name, em_const_array, gibbs_coefficient_idxs)
        for excess_param in self.excess_parameters:
            excess_param.insert(dbf, self.phase_name, constituent_array, excess_coefficient_idxs)


@dataclass
class Phase_SUBI(PhaseBase):
    """Ionic two-sublattice liquid (cations)_P(anions, VA, neutrals)_Q."""
    constituents: list[list[str]]
    charges: list[list[float]]
    endmember_constituent_idxs: list[tuple[int, int]]
    excess_parameters: list[ExcessRKM]

    def insert(self, dbf: Database, pure_elements: list[str], gibbs_coefficient_idxs: list[int], excess_coefficient_idxs: list[int]):
        # DAT files give anion charges with either sign. The charge of VA has no effect.
        is_va = [label == "VA" for label in self.constituents[1]]
        charges = [[abs(q) for q in self.charges[0]], [0 if va else -abs(q) for va, q in zip(is_va, self.charges[1])]]
        # A species record with VA holds 1 cation. A species record with an anion or a neutral holds -q_a cations and
        # q_c anions or neutrals, for the cation charge q_c and the anion charge q_a, which is 0 for a neutral.
        ion_amounts = [(1, 0) if is_va[j - 1] else (-charges[1][j - 1], charges[0][i - 1])
                       for i, j in self.endmember_constituent_idxs]
        amounts = _constituent_compositions(self.phase_name, self.constituents, self.endmember_constituent_idxs,
                                            ion_amounts, self.endmembers, pure_elements, [], DAT_RTOL)
        identities = [[(_split_electrons(a, dbf.elements)[0], q) for a, q in zip(subl_amounts, subl_charges)]
                      for subl_amounts, subl_charges in zip(amounts, charges)]
        cations, anions = _add_constituent_species(dbf, self.constituents, identities)
        constituent_array = [[sp.name for sp in cations], [sp.name for sp in anions]]
        dbf.add_phase(self.phase_name, {"ionic_liquid_2SL": True}, sublattices=[1.0, 1.0])
        dbf.add_structure_entry(self.phase_name, self.phase_name)
        dbf.add_phase_constituents(self.phase_name, constituent_array)

        # The model has one Gibbs energy for each neutral. A DAT file gives the Gibbs energy of a neutral times the
        # cation charge in the species record of the neutral with each cation. The species records of all cations must
        # give the same Gibbs energy of the neutral at one temperature in each interval. The G parameter of the
        # neutral is the Gibbs energy from the species record of the first cation.
        neutral_copies = {}
        for (i, j), endmember in zip(self.endmember_constituent_idxs, self.endmembers):
            cation, anion = cations[i - 1], anions[j - 1]
            if anion.charge == 0 and anion != v.Species("VA"):
                # Divide each temperature interval, because a parameter must be a Piecewise to be written to a TDB
                pieces = endmember.expr(gibbs_coefficient_idxs).args
                copy = Piecewise(*((e / cation.charge, c) for e, c in zip(pieces[::2], pieces[1::2])))
                neutral_copies.setdefault(anion.name, []).append(copy)
            else:
                endmember.insert(dbf, self.phase_name, [[cation.name], [anion.name]], gibbs_coefficient_idxs)
        bounds = sorted({DEFAULT_T_MIN, *(iv.T_max for em in self.endmembers for iv in em.intervals)})
        temperatures = [(lo + hi) / 2 for lo, hi in itertools.pairwise(bounds)]
        for neutral, copies in neutral_copies.items():
            energies = [[float(copy.subs({v.T: T})) for T in temperatures] for copy in copies]
            if not np.allclose(energies, energies[0], rtol=DAT_RTOL):
                raise NotImplementedError(f"The species records of neutral {neutral} in phase {self.phase_name} have "
                                          f"Gibbs energies that are not proportional to the charges of their cations.")
            dbf.add_parameter("G", self.phase_name, [[neutral]], 0, copies[0], force_insert=False)

        neutrals = {sp.name for sp in anions if sp.charge == 0 and sp != v.Species("VA")}
        for excess_param in self.excess_parameters:
            const_array = excess_param.constituent_array(constituent_array)
            if neutrals.issuperset(const_array[1]):
                # A cation in a parameter of only neutral species is a placeholder
                const_array = const_array[1:]
            dbf.add_parameter("L", self.phase_name, const_array, excess_param.parameter_order,
                              excess_param.expr(excess_coefficient_idxs), force_insert=False)


@dataclass
class SUBQPair(Endmember):
    stoichiometry_quadruplet: List[float]
    zeta: float

    def insert(self, dbf: Database, phase_name: str, constituent_array: List[str], gibbs_coefficient_idxs: List[int]):
        # Here the constituent array should be the pair name using the corrected
        # names, i.e. CU1.0CL1.0
        dbf.add_parameter(
            'MQMG', phase_name, constituent_array, param_order=None,
            param=self.expr(gibbs_coefficient_idxs), zeta=self.zeta,
            stoichiometry=self.stoichiometry_quadruplet,
            force_insert=False,
            )


@dataclass
class SUBQQuadrupletCoordinations:
    quadruplet_idxs: List[int]  # exactly four
    quadruplet_coordinations: List[float]  # exactly four

    def insert(self, dbf: Database, phase_name: str, As: List[str], Xs: List[str]):
        """Add a Z_i_AB:XY parameter for each species defined in the quadruplet"""
        linear_species = [''] + As + Xs  # the leading '' element pads for one-indexed quadruplet_idxs
        A, B, X, Y = tuple(linear_species[idx] for idx in self.quadruplet_idxs)
        Z_A, Z_B, Z_X, Z_Y = self.quadruplet_coordinations
        # Constituents and coordinations need to be canonically sorted (within each sublattice)
        constituent_array = []  # Should be split by sublattice, List[List[float]]
        coordinations = []  # Should be "linear", List[float]
        for const_subl, coord_subl in zip([[A, B], [X, Y]], [[Z_A, Z_B], [Z_X, Z_Y]]):
            sorted_const, sorted_coord = zip(*[(const, coord) for const, coord in sorted(zip(const_subl, coord_subl))])
            constituent_array.append(list(sorted_const))
            coordinations.extend(sorted_coord)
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

    def expr(self, indices):
        """Return the energy expression of this excess parameter."""
        energy = S.Zero
        # Add fixed energy terms
        energy += sum([C*EXCESS_TERMS[i] for C, i in zip(self.excess_coeffs, indices)])
        # The metadata are six (coefficient, exponent) pairs. The coefficients a, b and c of the first three pairs add
        # (P - 1 bar)*(a + b*T + c*T*ln(T)), and their exponents have no effect. Each of the last three pairs adds an
        # AdditionalCoefficientPair term.
        a, b, c = self.metadata[0:6:2]
        if any((a, b, c)):
            energy += (v.P/v.P0 - 1)*(a + b*v.T + c*v.T*log(v.T))
        for coefficient, exponent in zip(self.metadata[6::2], self.metadata[7::2]):
            if coefficient != 0:
                energy += AdditionalCoefficientPair(coefficient, exponent).expr()
        return energy

    def insert(self, dbf: Database, phase_name: str, As: List[str], Xs: List[str], excess_coeff_indices: List[int]):
        linear_species = [None] + As + Xs  # the leading '' element pads for one-indexed quadruplet_idxs
        A, B, X, Y = tuple(linear_species[idx] for idx in self.mixing_const)
        constituent_array = [[A, B], [X, Y]]
        mixing_code = self.mixing_code
        exponents = self.mixing_exponents
        expr = self.expr(excess_coeff_indices)

        # additional_cation_mixing_const and additional_anion_mixing_const are indices of additional constituents on
        # either sublattice. Except in R parameters, the index of a constituent of the parameter itself does not give
        # an additional constituent. The additional exponent is the first exponent of R parameters and the third
        # exponent of all other parameters.
        species_dict = {s.name: s for s in dbf.species}
        additional = [species_dict[linear_species[i].upper()] for i in (self.additional_cation_mixing_const, self.additional_anion_mixing_const)
                      if i != 0 and (mixing_code == "R" or i not in self.mixing_const)]
        dbf.add_parameter(
            "MQMX", phase_name, constituent_array, param_order=None, param=expr,
            mixing_code=mixing_code, exponents=exponents,
            additional_mixing_constituent=(additional if len(additional) > 1 else additional[0]) if additional else v.Species(None),
            additional_mixing_exponent=exponents[0] if mixing_code == "R" else exponents[2],
            force_insert=False,
            )


@lru_cache
def _element_symbols(pure_elements):
    """Return a regular expression that matches the element symbols. Longer symbols come first, so that CL matches
    before C."""
    return re.compile("|".join(map(re.escape, sorted(pure_elements, key=len, reverse=True))))


def _element_hints(label, pure_elements):
    """Return the element symbols in a constituent label, without text in brackets, charges and numbers."""
    return set(_element_symbols(tuple(pure_elements)).findall(re.sub(r"\[.*?\]", "", label.upper())))


def _constituent_compositions(phase_name, labels, idxs, amounts, records, components, electrons, rtol):
    """Return the amounts of the components in each constituent of each sublattice of a phase, solved from its records,
    for example the endmembers of a SUBL phase or the pairs of an MQMQA phase. The labels of the constituents are only
    names.

    Record k has amounts[k][s] of constituent idxs[k][s] of sublattice s, so sum_s amounts[k][s] c_s = r_k, within
    rtol, for the amount r_k of each component in record k. These equations stay true if an amount of a component
    moves from one sublattice to another, so more than one solution can fit the records. For an element, the solution
    without negative amounts that has the element in the fewest constituents whose labels do not contain its symbol is
    used, then the solution with the element in the fewest constituents. For an electron, the solution that gives no
    electrons to the vacancies, the constituents without elements, is used, then the solution with the fewest
    constituents that have electrons. The amounts are the simplest numbers that fit the records within rtol.
    """
    offsets = np.cumsum([0] + [len(subl) for subl in labels])
    flat = [label for subl in labels for label in subl]
    M = np.zeros((len(records), len(flat)))
    for k, (record_idxs, record_amounts) in enumerate(zip(idxs, amounts)):
        for s, (i, a) in enumerate(zip(record_idxs, record_amounts)):
            M[k, offsets[s] + i - 1] += a
    n_free = len(flat) - np.linalg.matrix_rank(M)
    if n_free > len(labels) - 1:
        raise ValueError(f"The records of phase {phase_name} do not determine the compositions of its constituents "
                         f"{flat}")
    # The least-squares solution, and the solutions with n_free constituents left out, which fixes the free amounts
    masks = [np.ones(len(flat))] + [np.isin(range(len(flat)), left_out, invert=True)
                                    for left_out in itertools.combinations(range(len(flat)), n_free)]
    hints = [_element_hints(label, components) for label in flat]
    record_amounts = np.array([record.stoichiometry_pure_elements for record in records])
    solutions = [np.linalg.lstsq(M * mask, record_amounts, rcond=None)[0] for mask in masks]
    compositions = [{} for _ in flat]
    # Elements come first, so that the vacancies are known when the electrons are solved
    for c in sorted(np.flatnonzero(record_amounts.any(axis=0)), key=lambda c: components[c] in electrons):
        component, rhs = components[c], record_amounts[:, c]
        tol = rtol * np.abs(rhs).max()
        fits = [np.where(np.abs(solution[:, c]) <= tol, 0, solution[:, c]) for solution in solutions]
        fits = [x for x in fits if np.abs(M @ x - rhs).max() <= tol]
        if component in electrons:
            vacancies = np.array([not composition for composition in compositions])
            scores = [(np.count_nonzero(x[vacancies] == 0), np.count_nonzero(x == 0)) for x in fits]
        else:
            named = np.array([component in h for h in hints])
            fits = [x for x in fits if np.all(x >= 0)]
            scores = [(-np.count_nonzero(x[~named]), np.count_nonzero(x == 0)) for x in fits]
        if not fits:
            raise ValueError(f"The records of phase {phase_name} disagree on the {component} content of its "
                             f"constituents {flat}")
        x = fits[scores.index(max(scores))]
        for t in np.flatnonzero(x):
            compositions[t][component] = _simplest(x[t], tol)
    return [compositions[offsets[s]:offsets[s + 1]] for s in range(len(labels))]


def _add_constituent_species(dbf, labels, identities):
    """Add the species of the constituents of each sublattice to the Database and return them by sublattice. identities
    gives the element amounts and the charge of each constituent, which give the name of its species. Constituents of
    one sublattice with equal element amounts and charges are different constituents, so they are named after their
    labels."""
    species = []
    for subl_labels, subl_identities in zip(labels, identities):
        keys = [(tuple(sorted(composition.items())), charge) for composition, charge in subl_identities]
        species.append([])
        for label, (composition, charge), key in zip(subl_labels, subl_identities, keys):
            label_names = [label, label + (f"{charge:+g}" if charge else "")]
            names = label_names if keys.count(key) > 1 else [_species_name(composition, charge)] + label_names
            species[-1].append(_add_species(dbf, composition, charge, names))
        if len({sp.name for sp in species[-1]}) < len(species[-1]):
            raise ValueError(f"Two of the constituents {subl_labels} have the same label, element amounts and charge")
    return species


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

    def _warn_pair_record_charges(self, cation_species, anion_species):
        """Warn about pair records whose ion amounts are not charge-balanced for the ions of their pair-index
        column, for example records that are not in pair-index order."""
        for (i, j), pair in zip(self.subl_const_idx_pairs, self.endmembers):
            A, X = cation_species[i - 1], anion_species[j - 1]
            nu_A, nu_X = pair.stoichiometry_quadruplet[:2]
            if "VA" in A.constituents or "VA" in X.constituents or not (nu_A and nu_X):
                continue
            if not np.isclose(nu_A * abs(A.charge), nu_X * abs(X.charge), rtol=DAT_RTOL):
                warnings.warn(f"Pair record {pair.species_name} of phase {self.phase_name} fills pair-index column "
                              f"({A.name}, {X.name}) with {nu_A:g}:{nu_X:g} ions, which is not charge-balanced. "
                              f"Records fill the pair-index columns in order, whatever their names.")

    def _charge_neutral(self, quadruplet):
        """Return the quadruplet with the anion coordination numbers of charge neutrality, Z_X = Z_A*q_X/q_A, if it is a
        pure quadruplet A2/X2. The anion coordination numbers in the record of a pure quadruplet have no effect in DAT
        files."""
        i, j, k, l = quadruplet.quadruplet_idxs
        if i != j or k != l:
            return quadruplet
        Z_A, Z_X = quadruplet.quadruplet_coordinations[0], quadruplet.quadruplet_coordinations[2]
        Z_X_neutral = Z_A * self.subl_2_charges[k - self.num_subl_1_const - 1] / self.subl_1_charges[i - 1]
        if not np.isclose(Z_X, Z_X_neutral, rtol=DAT_RTOL, atol=0):
            warnings.warn(f"Quadruplet {i} {j} {k} {l} of phase {self.phase_name} has anion coordination number {Z_X:g}, "
                          f"which is not charge-neutral with its cation's {Z_A:g}; using {Z_X_neutral:g}.")
        return SUBQQuadrupletCoordinations(quadruplet.quadruplet_idxs, [Z_A, Z_A, Z_X_neutral, Z_X_neutral])

    def _in_index_order(self, records, quadruplet_idxs):
        """Return the records whose constituent indices do not decrease within a sublattice. Warn about the other
        records, which have no effect."""
        kept = []
        for record in records:
            i, j, k, l = quadruplet_idxs(record)
            if i > j or k > l:
                warnings.warn(f"Ignoring the record for quadruplet {i} {j} {k} {l} of phase {self.phase_name}: its "
                              f"constituent indices decrease within a sublattice, so it has no effect. List each "
                              f"sublattice's constituents in increasing order to include it.")
            else:
                kept.append(record)
        return kept

    def insert(self, dbf: Database, pure_elements: List[str], gibbs_coefficient_idxs: List[int], excess_coefficient_idxs: List[int]):
        # First: add the species of the cations and anions. Their element amounts come from the pair records, not from
        # their labels. Anion charges are written as positive values.
        labels = [self.subl_1_const, self.subl_2_const]
        ion_amounts = [pair.stoichiometry_quadruplet[:2] for pair in self.endmembers]
        amounts = _constituent_compositions(self.phase_name, labels, self.subl_const_idx_pairs, ion_amounts,
                                            self.endmembers, pure_elements, [], DAT_RTOL)
        charges = [self.subl_1_charges, [-c for c in self.subl_2_charges]]
        identities = [[(_split_electrons(a, dbf.elements)[0], q) for a, q in zip(subl_amounts, subl_charges)]
                      for subl_amounts, subl_charges in zip(amounts, charges)]
        cation_species, anion_species = _add_constituent_species(dbf, labels, identities)
        cations = [sp.name for sp in cation_species]
        anions = [sp.name for sp in anion_species]
        self._warn_pair_record_charges(cation_species, anion_species)

        # Second: add the phase and phase constituents
        model_hints = {
            "mqmqa": {
                "type": self.phase_type,
                "chemical_groups": {
                    "cations": dict(zip(cation_species, self.subl_1_chemical_groups)),
                    "anions": dict(zip(anion_species, self.subl_2_chemical_groups)),
                }
            }
        }
        # A chemical group override sets the Kohler or Toop extrapolation of each binary of a ternary that mixes
        # around one ion of the other sublattice
        linear_species = [None] + cation_species + anion_species
        overrides = []
        for override_string in self.chemical_group_overrides:
            override = _process_chemical_group_override_string(override_string)
            binaries = {}
            for binary in override["binary_interactions"]:
                pair = frozenset(linear_species[i] for i in binary["interacting_element_indices"])
                binaries[pair] = linear_species[binary.get("toop_element_index", 0)]  # None for Kohler
            overrides.append({"ternary": frozenset(linear_species[i] for i in override["ternary_element_indices"]),
                              "binaries": binaries, "common_ion": linear_species[override["non_mixing_element_index"]]})
        if overrides:
            model_hints["mqmqa"]["chemical_group_overrides"] = overrides
        dbf.add_phase(self.phase_name, model_hints, sublattices=[1.0])
        dbf.add_structure_entry(self.phase_name, self.phase_name)
        dbf.add_phase_constituents(self.phase_name, [cations, anions])

        # Third: add the endmember (pair) Gibbs energies
        num_pairs = len(list(itertools.product(cations, anions)))
        assert len(self.endmembers) == num_pairs

        # Endmember pairs came in order of the specified subl_const_idx_pairs labels.
        for (i, j), endmember in zip(self.subl_const_idx_pairs, self.endmembers):
            endmember.insert(dbf, self.phase_name, [[cations[i-1]], [anions[j-1]]], gibbs_coefficient_idxs)

        # Fourth: add parameters for coordinations
        for quadruplet in self._in_index_order(self.quadruplets, lambda q: q.quadruplet_idxs):
            self._charge_neutral(quadruplet).insert(dbf, self.phase_name, cations, anions)

        # Fifth: add excess parameters
        for excess_param in self._in_index_order(self.excess_parameters, lambda x: x.mixing_const):
            excess_param.insert(dbf, self.phase_name, cations, anions, excess_coefficient_idxs)


# TODO: not yet supported
@dataclass
class Phase_RealGas(PhaseBase):
    endmembers: List[EndmemberRealGas]


# TODO: not yet supported
@dataclass
class Phase_Aqueous(PhaseBase):
    endmembers: List[EndmemberAqueous]


def tokenize(instring, startline=0, force_upper=False):
    if force_upper:
        return TokenParser('\n'.join(instring.upper().splitlines()[startline:]))
    else:
        return TokenParser('\n'.join(instring.splitlines()[startline:]))


def parse_header(toks: TokenParser) -> Header:
    num_pure_elements = toks.parse(int)
    num_soln_phases = toks.parse(int)
    list_soln_species_count = toks.parseN(num_soln_phases, int)
    num_stoich_phases = toks.parse(int)
    toks.end_record()
    pure_elements = toks.parse_record(num_pure_elements, str)
    pure_elements_mass = toks.parse_record(num_pure_elements, float)
    num_gibbs_coeffs = toks.parse(int)
    gibbs_coefficient_idxs = toks.parse_record(num_gibbs_coeffs, int)
    num_excess_coeffs = toks.parse(int)
    excess_coefficient_idxs = toks.parse_record(num_excess_coeffs, int)
    header = Header(list_soln_species_count, num_stoich_phases, pure_elements, pure_elements_mass, gibbs_coefficient_idxs, excess_coefficient_idxs)
    return header


def parse_additional_terms(toks: TokenParser) -> List[AdditionalCoefficientPair]:
    num_additional_terms = toks.parse(int)
    terms = [AdditionalCoefficientPair(*toks.parseN(2, float)) for _ in range(num_additional_terms)]
    toks.end_record()
    return terms


def parse_PTVm_terms(toks: TokenParser) -> PTVmTerms:
    # parse molar volume terms, there seem to always be 11 terms (at least in the one file I have)
    return PTVmTerms(toks.parse_record(11, float))


def parse_interval_Gibbs(toks: TokenParser, num_gibbs_coeffs, has_additional_terms, has_PTVm_terms) -> IntervalG:
    temperature_max = toks.parse(float)
    coefficients = toks.parse_record(num_gibbs_coeffs, float)
    additional_coeff_pairs = parse_additional_terms(toks) if has_additional_terms else []
    PTVm_terms = parse_PTVm_terms(toks) if has_PTVm_terms else []
    return IntervalG(temperature_max, coefficients, additional_coeff_pairs, PTVm_terms)


def _cp_integrals(coefficient, exponent):
    """Return the antiderivatives of the heat capacity term c*T**e for the enthalpy and the entropy. An exponent of 99
    is a power of T here, not ln(T) as in Gibbs energy terms."""
    enthalpy = log(v.T) if exponent == -1 else v.T**(exponent + 1) / (exponent + 1)
    entropy = log(v.T) if exponent == 0 else v.T**exponent / exponent
    return coefficient * enthalpy, coefficient * entropy


def parse_intervals_heat_capacity(toks: TokenParser, num_intervals, has_additional_terms,
                                  has_transitions=True) -> List[IntervalCP]:
    """Parse H298 and S298 and the heat capacity intervals that follow them. Each interval has T_max, the coefficients
    of Cp = a + b*T + c*T**2 + d/T**2, the transformation enthalpy at T_max and the additional Cp terms. The last
    interval and the intervals of functions have no transformation enthalpy."""
    H_low, S_low = toks.parse_record(2, float)
    T_low, intervals = 298.15, []
    for i in range(num_intervals):
        T_max = toks.parse(float)
        terms = list(zip(toks.parseN(4, float), (0, 1, 2, -2)))
        H_trans = toks.parse(float) if has_transitions and i < num_intervals - 1 else 0.0
        toks.end_record()
        if has_additional_terms:
            terms += [toks.parseN(2, float) for _ in range(toks.parse(int))]
            toks.end_record()
        integrals = [_cp_integrals(c, e) for c, e in terms if c != 0]
        H_int, S_int = sum((h for h, _ in integrals), S.Zero), sum((s for _, s in integrals), S.Zero)
        H = H_low - float(H_int.subs({v.T: T_low})) + H_int
        entropy = S_low - float(S_int.subs({v.T: T_low})) + S_int
        intervals.append(IntervalCP(T_max, H - v.T * entropy))
        H_low = float(H.subs({v.T: T_max})) + H_trans
        S_low = float(entropy.subs({v.T: T_max})) + H_trans / T_max
        T_low = T_max
    return intervals


def parse_functions(toks: TokenParser) -> Dict[str, List[IntervalCP]]:
    """Parse the functions block of the functions format, which has the number of functions and then the name and the
    heat capacity description of each function."""
    num_functions = toks.parse(int)
    toks.end_record()
    functions = {}
    for _ in range(num_functions):
        name = toks.parse_function_name()
        num_intervals = toks.parse(int)
        toks.end_record()
        functions[name] = parse_intervals_heat_capacity(toks, num_intervals, True, has_transitions=False)
    return functions


def parse_function_terms(toks: TokenParser, num_terms) -> List[IntervalCP]:
    """Parse a Gibbs energy that is a sum of functions and return its intervals. Each term has three integers c0, c1
    and c2, a coefficient and a function name. A term uses the first c2 - c1 + 1 intervals of its function."""
    terms = []
    for _ in range(num_terms):
        _, first, last = toks.parseN(3, int)
        coefficient = toks.parse(float)
        toks.end_record()
        terms.append((coefficient, toks.functions[toks.parse_function_name()][:last - first + 1]))
    # The sum has an interval up to each T_max of the function intervals. In the interval up to T_max, each term uses
    # the first interval of its function that ends at or above T_max.
    bounds = sorted({interval.T_max for _, intervals in terms for interval in intervals})
    return [IntervalCP(T_max, sum(c * next((iv.gibbs for iv in intervals if iv.T_max >= T_max), S.Zero)
                                  for c, intervals in terms))
            for T_max in bounds]


def parse_endmember(toks: TokenParser, num_pure_elements, num_gibbs_coeffs, is_stoichiometric=False):
    species_name, flag = toks.parse_name()
    # The status flag "#" marks a dummy (eliminated) species and "!" marks a dormant species. These species are not
    # part of equilibria.
    dummy = flag in ("#", "!")
    if dummy and not is_stoichiometric:
        raise NotImplementedError(f"Eliminated or dormant solution species (marked {flag}) are not supported, "
                                  f"got {species_name}.")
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
    stoichiometry_pure_elements = toks.parse_record(num_pure_elements, float)
    # In the functions format, a species record has a number of function terms and a number of molar volume terms
    num_function_terms, num_volume_terms = toks.parse_record(2, int) if toks.functions is not None else (0, 0)
    if num_function_terms and num_volume_terms:
        raise NotImplementedError(f"Molar volume terms are not supported, got {num_volume_terms} for {species_name}")
    if has_constant_Vm_terms:
        raise ValueError("Constant molar volume equations (thermodynamic data options (2, 5, 8, 11)) are not supported yet.")
    # Piecewise endmember energy intervals
    if num_function_terms:
        intervals = parse_function_terms(toks, num_function_terms)
    elif is_gibbs_energy_interval:
        intervals = [parse_interval_Gibbs(toks, num_gibbs_coeffs, has_additional_terms, has_PTVm_terms) for _ in range(num_intervals)]
    elif is_heat_capacity_interval:
        if has_PTVm_terms:
            raise NotImplementedError("P-T molar volume terms are not supported")
        intervals = parse_intervals_heat_capacity(toks, num_intervals, has_additional_terms)
    else:
        raise ValueError(f"Unknown thermodynamic data option type {gibbs_eq_type}. A number in [1, 24].")
    # magnetic terms
    if has_magnetic:
        curie_temperature = toks.parse(float)
        magnetic_moment = toks.parse(float)
        if not is_stoichiometric:  # The record of a stoichiometric phase continues with its AFM and structure factors
            toks.end_record()
        return EndmemberMagnetic(species_name, gibbs_eq_type, stoichiometry_pure_elements, intervals, curie_temperature, magnetic_moment, dummy=dummy)
    return Endmember(species_name, gibbs_eq_type, stoichiometry_pure_elements, intervals, dummy=dummy)


def parse_endmember_qkto(toks: TokenParser, num_pure_elements: int, num_gibbs_coeffs: int):
    em = parse_endmember(toks, num_pure_elements, num_gibbs_coeffs)
    if isinstance(em, EndmemberMagnetic) and (em.curie_temperature or em.magnetic_moment):
        raise NotImplementedError(f"Magnetic QKTO species are not supported, got {em.species_name}")
    stoichiometric_factor = toks.parse(float)
    chemical_group = toks.parse(int)
    toks.end_record()
    return EndmemberQKTO(em.species_name, em.gibbs_eq_type, em.stoichiometry_pure_elements, em.intervals, stoichiometric_factor, chemical_group)


def parse_endmember_aqueous(toks: TokenParser, num_pure_elements: int, num_gibbs_coeffs: int):
    # add an extra "pure element" to parse the charge
    em = parse_endmember(toks, num_pure_elements + 1, num_gibbs_coeffs)
    return EndmemberAqueous(em.species_name, em.gibbs_eq_type, em.stoichiometry_pure_elements[1:], em.intervals, em.stoichiometry_pure_elements[0])


def parse_endmember_subq(toks: TokenParser, num_pure_elements, num_gibbs_coeffs, zeta=None):
    em = parse_endmember(toks, num_pure_elements, num_gibbs_coeffs)
    # The numbers of cations and anions in the pair, then the coefficients A, B and C of the pair energy
    # A + B*T + C*T*ln(T), which has an effect only in reciprocal phases
    stoichiometry_quadruplet = toks.parse_record(5, float)
    if zeta is None:
        # This is SUBQ we need to parse it. If zeta is passed, that means we're in SUBG mode
        zeta = toks.parse(float)
        toks.end_record()
    return SUBQPair(em.species_name, em.gibbs_eq_type, em.stoichiometry_pure_elements, em.intervals, stoichiometry_quadruplet, zeta)


def parse_quadruplet(toks):
    quad_idx = toks.parseN(4, int)
    quad_coords = toks.parseN(4, float)
    toks.end_record()
    return SUBQQuadrupletCoordinations(quad_idx, quad_coords)


def parse_subq_excess(toks, mixing_type, num_excess_coeffs):
    mixing_code = toks.parse(str)
    mixing_const = toks.parseN(4, int)
    mixing_exponents = toks.parseN(4, int)
    toks.end_record()
    metadata = toks.parse_record(12, float)
    additional_cation_mixing_const = toks.parse(int)
    additional_anion_mixing_exponent = toks.parse(int)
    excess_coeffs = toks.parseN(num_excess_coeffs, float)
    toks.end_record()
    return SUBQExcessQuadruplet(mixing_type, mixing_code, mixing_const, mixing_exponents, metadata, additional_cation_mixing_const, additional_anion_mixing_exponent, excess_coeffs)


def parse_phase_subq(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs):
    if phase_type == 'SUBG':
        zeta = toks.parse(float)
        toks.end_record()
    else:
        zeta = None
    num_pairs, num_quadruplets = toks.parse_record(2, int)
    endmembers = [parse_endmember_subq(toks, num_pure_elements, num_gibbs_coeffs, zeta=zeta) for _ in range(num_pairs)]
    num_subl_1_const, num_subl_2_const = toks.parse_record(2, int)
    subl_1_const = toks.parse_record(num_subl_1_const, str)
    subl_2_const = toks.parse_record(num_subl_2_const, str)
    subl_1_charges = toks.parse_record(num_subl_1_const, float)
    subl_1_chemical_groups = toks.parse_record(num_subl_1_const, int)
    subl_2_charges = toks.parse_record(num_subl_2_const, float)
    subl_2_chemical_groups = toks.parse_record(num_subl_2_const, int)
    subl_1_pair_idx = toks.parse_record(num_subl_1_const*num_subl_2_const, int)
    subl_2_pair_idx = toks.parse_record(num_subl_1_const*num_subl_2_const, int)
    subl_const_idx_pairs = [(s1i, s2i) for s1i, s2i in zip(subl_1_pair_idx, subl_2_pair_idx)]
    quadruplets = [parse_quadruplet(toks) for _ in range(num_quadruplets)]
    excess_parameters = []
    chemical_group_overrides = []
    while True:
        mixing_type = toks.parse(int)
        toks.end_record()
        if mixing_type == 0:
            break
        elif mixing_type < 0:
            # For mixing type -N, there are N*10 tokens.
            # The tokens look something like `1 2 3K 1 2K 1 3K 2 3 6`
            for _ in range(-mixing_type):
                # For each entry, simply parse the whole string
                chemical_group_overrides.append(" ".join(toks.parse_record(10, str)))
            break
        excess_parameters.append(parse_subq_excess(toks, mixing_type, num_excess_coeffs))

    return Phase_SUBQ(phase_name, phase_type, endmembers, num_pairs, num_quadruplets, num_subl_1_const, num_subl_2_const, subl_1_const, subl_2_const, subl_1_charges, subl_1_chemical_groups, subl_2_charges, subl_2_chemical_groups, subl_const_idx_pairs, quadruplets, excess_parameters, chemical_group_overrides)


def parse_excess_magnetic_parameters(toks):
    excess_terms = []
    while True:
        num_interacting_species = toks.parse(int)
        toks.end_record()
        if num_interacting_species == 0:
            break
        interacting_species_idxs = toks.parseN(num_interacting_species, int)
        num_terms = toks.parse(int)
        toks.end_record()
        for parameter_order in range(num_terms):
            curie_temperature, magnetic_moment = toks.parse_record(2, float)
            excess_terms.append(ExcessRKMMagnetic(interacting_species_idxs, parameter_order, curie_temperature, magnetic_moment))
    return excess_terms


def parse_excess_parameters(toks, num_excess_coeffs):
    excess_terms = []
    while True:
        num_interacting_species = toks.parse(int)
        toks.end_record()
        if num_interacting_species == 0:
            break
        interacting_species_idxs = toks.parseN(num_interacting_species, int)
        num_terms = toks.parse(int)
        toks.end_record()
        for parameter_order in range(num_terms):
            excess_terms.append(ExcessRKM(interacting_species_idxs, parameter_order, toks.parse_record(num_excess_coeffs, float)))
    return excess_terms


def parse_excess_parameters_pitz(toks, num_excess_coeffs):
    excess_terms = []
    while True:
        num_interacting_species = toks.parse(int)
        toks.end_record()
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
        excess_terms.append(ExcessRKM(interacting_species_idxs, parameter_order, toks.parse_record(num_excess_coeffs, float)))
    return excess_terms


def parse_excess_qkto(toks, num_excess_coeffs):
    excess_terms = []
    chemical_group_overrides = []
    while True:
        num_interacting_species = toks.parse(int)
        toks.end_record()
        if num_interacting_species == 0:
            break
        elif num_interacting_species < 0:
            for _ in range(-num_interacting_species):
                chemical_group_overrides.append(" ".join(toks.parse_record(10, str)))
            break
        interacting_species_idxs = toks.parseN(num_interacting_species, int)
        exponents = toks.parseN(num_interacting_species, int)
        coefficients = toks.parse_record(num_excess_coeffs, float)
        excess_terms.append(ExcessQKTO(interacting_species_idxs, exponents, coefficients))
    return excess_terms


def parse_phase_cef(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs, num_const):
    is_magnetic_phase_type = len(phase_type) == 5 and phase_type[4] == 'M'
    sanitized_phase_type = phase_type[:4]  # drop the magnetic contribution, only used for matching later (i.e. SUBLM -> SUBL)
    if is_magnetic_phase_type:
        allowed_magnetic_phase_types = ('RKMP', 'QKTO', 'SUBL', 'SUBM', 'SUBG', 'SUBQ', 'WAGN')
        if sanitized_phase_type not in allowed_magnetic_phase_types:
            raise ValueError(f'Magnetic phase type {phase_type} is only supported for {allowed_magnetic_phase_types}')
        magnetic_afm_factor, magnetic_structure_factor = toks.parse_record(2, float)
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
        toks.end_record()
        subl_ratios = toks.parse_record(num_subl, float)
        # read the data used to recover the mass, it's redundant and doesn't need to be stored
        subl_constituents = toks.parse_record(num_subl, int)
        constituent_array = []
        for num_subl_species in subl_constituents:
            constituent_array.append(toks.parse_record(num_subl_species, str))
        num_endmembers = int(np.prod(subl_constituents))
        endmember_constituent_idxs = []
        for _ in range(num_subl):
            endmember_constituent_idxs.append(toks.parse_record(num_endmembers, int))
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
        # A SUBL phase with one species has no excess list and no "0" terminator
        if not (phase_type == 'SUBL' and num_const == 1):
            if is_magnetic_phase_type:
                excess_parameters.extend(parse_excess_magnetic_parameters(toks))
            excess_parameters.extend(parse_excess_parameters(toks, num_excess_coeffs))
    elif sanitized_phase_type in ('QKTO',):
        if is_magnetic_phase_type and parse_excess_magnetic_parameters(toks):
            raise NotImplementedError(f"Magnetic excess parameters of QKTO phases are not supported, got some for "
                                      f"{phase_name}")
        excess_parameters = parse_excess_qkto(toks, num_excess_coeffs)
    return Phase_CEF(phase_name, phase_type, endmembers, subl_ratios, constituent_array, endmember_constituent_idxs, excess_parameters, magnetic_afm_factor=magnetic_afm_factor, magnetic_structure_factor=magnetic_structure_factor)


def parse_phase_subi(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs, num_const):
    endmembers = [parse_endmember(toks, num_pure_elements, num_gibbs_coeffs) for _ in range(num_const)]
    num_cations, num_anions = toks.parse_record(2, int)
    constituents = [toks.parse_record(num_cations, str), toks.parse_record(num_anions, str)]
    toks.parse_record(1, int)  # index of VA in the second sublattice
    charges = [toks.parse_record(num_cations, float), toks.parse_record(num_anions, float)]
    cation_idxs = toks.parse_record(num_const, int)
    anion_idxs = toks.parse_record(num_const, int)
    excess_parameters = parse_excess_parameters(toks, num_excess_coeffs)
    return Phase_SUBI(phase_name, phase_type, endmembers, constituents, charges, list(zip(cation_idxs, anion_idxs)), excess_parameters)


def parse_phase_real_gas(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_const):
    endmembers = []
    for _ in range(num_const):
        em = parse_endmember(toks, num_pure_elements, num_gibbs_coeffs)
        Tc, Pc, Vc, acentric_factor, dipole_moment = toks.parse_record(5, float)
        endmembers.append(EndmemberRealGas(em.species_name, em.gibbs_eq_type, em.stoichiometry_pure_elements, em.intervals, Tc, Pc, Vc, acentric_factor, dipole_moment))
    return Phase_RealGas(phase_name, phase_type, endmembers)


def parse_phase_aqueous(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_const):
    endmembers = [parse_endmember_aqueous(toks, num_pure_elements, num_gibbs_coeffs) for _ in range(num_const)]
    return Phase_Aqueous(phase_name, phase_type, endmembers)


def parse_phase(toks, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs, num_const):
    """Dispatches to the correct parser depending on the phase type"""
    phase_name = toks.parse_phase_name()
    phase_type = toks.parse(str)
    toks.end_record()
    if phase_type in ('SUBQ', 'SUBG'):
        phase = parse_phase_subq(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs)
    elif phase_type == 'SUBI':
        phase = parse_phase_subi(toks, phase_name, phase_type, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs, num_const)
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
        magnetic_afm_factor, magnetic_structure_factor = toks.parse_record(2, float)
    else:
        magnetic_afm_factor = None
        magnetic_structure_factor = None
    phase_name = endmember.species_name
    return Phase_Stoichiometric(phase_name, None, [endmember], magnetic_afm_factor=magnetic_afm_factor, magnetic_structure_factor=magnetic_structure_factor)


def parse_cs_dat(instring):
    toks = tokenize(instring, startline=1)
    title = instring.partition("\n")[0]
    if title[77:78] in ("L", "l"):
        toks.name_width = 28
    if title[79:80] in ("F", "f"):
        toks.functions = parse_functions(toks)
    header = parse_header(toks)
    num_pure_elements = len(header.pure_elements)
    num_gibbs_coeffs = len(header.gibbs_coefficient_idxs)
    num_excess_coeffs = len(header.excess_coefficient_idxs)
    # num_const = 0 is gas phase that isn't present, so skip it
    solution_phases = [parse_phase(toks, num_pure_elements, num_gibbs_coeffs, num_excess_coeffs, num_const) for num_const in header.list_soln_species_count if num_const != 0]
    # The first phase of the header is the gas phase, whatever its model
    if header.list_soln_species_count[0] != 0:
        for endmember in solution_phases[0].endmembers:
            endmember.gas = True
    stoichiometric_phases = [parse_stoich_phase(toks, num_pure_elements, num_gibbs_coeffs) for _ in range(header.num_stoich_phases)]
    # By convention there are sometimes comments at the end that we ignore.
    # Any remaining lines after the number of prescribed phases and
    # stoichiometric compounds are not parsed.
    return header, solution_phases, stoichiometric_phases


def read_cs_dat(dbf: Database, fd):
    """
    Parse a ChemSage DAT file into a pycalphad Database object.

    Parameters
    ----------
    dbf : Database
        A pycalphad Database.
    fd : file-like
        File descriptor.
    """
    header, solution_phases, stoichiometric_phases = parse_cs_dat(fd.read().upper())
    # Dummy and dormant phases are not part of equilibria, so they are not added to the Database
    phases = (*solution_phases, *(ph for ph in stoichiometric_phases if not ph.endmembers[0].dummy))
    # The amount of an electron component is minus the charge of a species. A total of zero electrons is the same as
    # zero charge in each phase only if one phase has the electrons.
    for c, (component, mass) in enumerate(zip(header.pure_elements, header.pure_elements_mass)):
        if mass < DALTON:
            users = sorted({ph.phase_name for ph in phases for em in ph.endmembers
                            if em.stoichiometry_pure_elements[c]})
            if len(users) > 1:
                raise NotImplementedError(f"Electron component {component} is in more than one phase, {users}")
    # add elements and their reference states
    for el, mass in zip(header.pure_elements, header.pure_elements_mass):
        if mass >= DALTON:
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
    for parsed_phase in phases:
        if parsed_phase.phase_name in processed_phases:
            # DAT files allow multiple entries of the same phase to handle
            # miscibility gaps. We discard the duplicate phase definitions.
            continue
        parsed_phase.insert(dbf, header.pure_elements, header.gibbs_coefficient_idxs, header.excess_coefficient_idxs)
        processed_phases.append(parsed_phase.phase_name)

    # process all the parameters that got added with dbf.add_parameter
    dbf.process_parameter_queue()

Database.register_format("dat", read=read_cs_dat, write=None)
