import itertools
from typing import List, Union
from collections import OrderedDict
from functools import partial
from symengine import log, S, Symbol
from tinydb import where
from pycalphad.model import _MAX_PARAM_NESTING
import pycalphad.variables as v
from pycalphad.core.utils import unpack_species, wrap_symbol
from pycalphad import Model
from pycalphad.core.errors import DofError


def _get_species(i, j, k, l) -> v.Species:
    """Return a Species for quadruplet given by constituents

    Canonicalizes the Species by sorting among the cation and anion sublattices.

    Parameters
    ----------
    constituents : List[Union[str, v.Species]]

    """
    constituents = [i, j, k, l]
    if all(isinstance(c, v.Species) for c in constituents):
        # if everything is a species, get the string names as constituents
        constituents = [c.name for c in constituents]
    if len(constituents) == 4:
        constituents = sorted(constituents[0:2]) + sorted(constituents[2:4])
    name = "".join(constituents)
    constituent_dict = {}
    # using get() will increment c instead of overriding if c is already defined
    for c in constituents:
        constituent_dict[c] = constituent_dict.get(c, 0.0) + 1.0
    return v.Species(name, constituents=constituent_dict)


class ModelMQMQA(Model):
    """
    Symbolic implementation of the modified quasichemical model in the
    quadruplet approximation developed by Pelton _et al._ [1]_. SUBQ phases use
    the equations of Pelton's book [3]_ for the entropy exponents, chi and the
    zeta of each pair. SUBG phases use the equations of [1]_. The formulation
    here largely follows the derivation by Poschmann _et al._ [2]_.

    Following pycalphad convention, ``ModelMQMQA.G`` defines the energy for one
    "formula unit" of this phase. The MQMQA formulations by Pelton _et al._ and
    Poschmann _et al._ do not formally define the energy per formula unit in
    the same way as is done for the CEF. However, it is convienient to define
    one formula unit of an MQMQA phase to be the energy corresponding to one
    mole of quadruplets. In terms of the equations from Poschmann _et al._,
    which are largely followed in this class, that means
    :math:`\\sum_{ab/xy} n_{ab/xy} = 1` and therefore
    :math:`n_{ab/xy} = X_{ij/kl}` by definition.

    This class is only semantically a subclass of ``Model``. It implements the
    API expected for a Model in a self-contained way without any need to rely
    on the Model superclass, but it is created as a subclass to satisfy various
    ``isinstance`` checks in the codebase. The subclassing on Model should be
    removed once a suitable abstract base class or protocol is defined.

    References
    ----------
    .. [1] Pelton, Chartrand, and Eriksson, The Modified Quasi-chemical Model: Part IV. Two-Sublattice Quadruplet Approximation, Metallurgical and Materials Transactions A, 32(6) (2001) 1409-1416 doi: `10.1007/s11661-001-0230-7 <https://doi.org/10.1007/s11661-001-0230-7>`_
    .. [2] Poschmann, Bajpai, Fitzpatrick, and Piro, Recent developments for molten salt systems in Thermochimica, CALPHAD 75 (2021) 102341 doi: `10.1016/j.calphad.2021.102341 <https://doi.org/10.1016/j.calphad.2021.102341>`_
    .. [3] Pelton, Phase Diagrams and Thermodynamic Modeling of Solutions, Elsevier (2018), Chapter 17 doi: `10.1016/B978-0-12-801494-3.00017-8 <https://doi.org/10.1016/B978-0-12-801494-3.00017-8>`_

    """

    contributions = [
        ("ref", "reference_energy"),
        ("idmix", "ideal_mixing_energy"),
        ("xsmix", "excess_mixing_energy"),
    ]

    def __init__(self, dbe, comps, phase_name, parameters=None):
        self._dbe = dbe
        self._coordinations = {}  # cache of the coordination numbers of the four ions of each quadruplet
        self._reference_model = None
        self.components = set()
        self.constituents = []
        self.phase_name = phase_name.upper()
        phase = dbe.phases[self.phase_name]
        self.site_ratios = tuple(list(phase.sublattices))

        active_species = unpack_species(dbe, comps)
        constituents = []
        for sublattice in dbe.phases[phase_name].constituents:
            sublattice_comps = set(sublattice).intersection(active_species)
            self.components |= sublattice_comps
            constituents.append(sublattice_comps)
        self.components = sorted(self.components)
        # create self.cations and self.anions properties to use instead of constituents
        if len(constituents) == 2:
            self.cations = sorted(constituents[0])
            self.anions = sorted(constituents[1])
        else:
            raise ValueError(f"Exactly two sublattices are required for the MQMQA. Got {len(constituents)} sublattices: {constituents}.")

        # In several places we use the assumption that the cation lattice and
        # anion lattice have no common species; we validate that assumption here
        shared_species = set(self.cations).intersection(set(self.anions))
        assert len(shared_species) == 0, f"No species can be shared between the two MQMQA lattices, got {shared_species}"

        # Verify that this phase is still possible to build
        if len(self.cations) == 0:
            raise DofError(f"{self.phase_name}: Cation sublattice of {phase.constituents[0]} has no active species in {self.components}")
        if len(self.anions) == 0:
            raise DofError(f"{self.phase_name}: Anion sublattice of {phase.constituents[1]} has no active species in {self.components}")

        self._pairs = list(itertools.product(self.cations, self.anions))
        quads = list(itertools.product(
            itertools.combinations_with_replacement(self.cations, 2),
            itertools.combinations_with_replacement(self.anions, 2),
        ))
        self._quadruplets = [(A, B, X, Y) for (A, B), (X, Y) in quads]
        quad_species = [_get_species(A, B, X, Y) for (A, B), (X, Y) in quads]
        self.constituents = [sorted(quad_species)]

        # Convert string symbol names to symengine Symbol objects
        # This makes xreplace work with the symbols dict
        symbols = {Symbol(s): val for s, val in dbe.symbols.items()}

        if parameters is not None:
            self._parameters_arg = parameters
            if isinstance(parameters, dict):
                symbols.update([(wrap_symbol(s), val) for s, val in parameters.items()])
            else:
                # Lists of symbols that should remain symbolic
                for s in parameters:
                    symbols.pop(wrap_symbol(s))
        else:
            self._parameters_arg = None

        self._symbols = {wrap_symbol(key): value for key, value in symbols.items()}

        self.models = OrderedDict()
        self.build_phase(dbe)

        for name, value in self.models.items():
            self.models[name] = self.symbol_replace(value, symbols)

    def __eq__(self, other):
        if self is other:
            return True
        elif type(self) != type(other):
            return False
        else:
            return self.__dict__ == other.__dict__

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(repr(self))

    # Default methods, don't need to be overridden unless you want to change the behavior
    @property
    def state_variables(self) -> List[v.StateVariable]:
        """Return a sorted list of state variables used in the ast which are not site fractions."""
        return sorted((x for x in self.ast.free_symbols if not isinstance(x, v.SiteFraction) and isinstance(x, v.StateVariable)), key=str)

    @property
    def site_fractions(self) -> List[v.SiteFraction]:
        """Return a sorted list of site fractions used in the ast."""
        return sorted((x for x in self.ast.free_symbols if isinstance(x, v.SiteFraction)), key=str)

    @property
    def ast(self):
        "Return the full abstract syntax tree of the model."
        return sum(self.models.values())

    def _pair_test(self, constituent_array):
        """Return True if the constituent array represents a pair.

        Pairs have only one species in each sublattice.
        """
        for subl in constituent_array:
            if len(subl) > 1:
                return False
            constituent = subl[0]
            if constituent not in self.components:
                return False
        return True

    def _array_validity(self, constituent_array):
        """Return True if the constituent array is satisfies all components."""
        for subl in constituent_array:
            for constituent in subl:
                if constituent not in self.components:
                    return False
        return True

    def _pair_record(self, i, k):
        pair_query = (
            (where("phase_name") == self.phase_name) & \
            (where("parameter_type") == "MQMG") & \
            (where("constituent_array").test(lambda x: x == ((i,), (k,))))
        )
        params = list(self._dbe._parameters.search(pair_query))
        assert len(params) == 1, f"Expected exactly one pair parameter for ({i, k}), got {len(params)}: {params}"
        return params[0]

    def _zeta_ik(self, i, k):
        return self._pair_record(i, k)["zeta"]

    def _anions_per_cation(self, i, k):
        nu_i, nu_k = self._pair_record(i, k)["stoichiometry"][:2]
        return nu_k / nu_i

    def _X_ijkl(self, i, j, k, l) -> v.SiteFraction:
        """
        Shorthand for creating a site fraction object v.Y for a quadruplet (ij/kl)
        """
        return v.Y(self.phase_name, 0, _get_species(i, j, k, l))

    def _zeta_n_ik(self, i, k):
        """
        Return zeta_i/k n_i/k for the pair i/k, the right-hand side of Pelton 2018 Eq. 17.19.
        """
        zeta_n_ik = S.Zero
        for a, b, x, y in self._quadruplets:
            zeta_n_ik += self._X_ijkl(a, b, x, y) * ((a == i) + (b == i)) * ((x == k) + (y == k))
        return zeta_n_ik

    def _n_ik(self, i, k):
        """
        Return the amount n_i/k of the pair i/k with the zeta of the pair, Pelton 2018 Eq. 17.19.
        """
        return self._zeta_n_ik(i, k) / self._zeta_ik(i, k)

    def _X_ik(self, i: v.Species, k: v.Species):
        """
        Return the pair fraction X_i/k with one zeta for all pairs, Pelton 2018 Eq. 17.7 expanded with Eq. 17.19 and
        17.20.
        """
        return self._zeta_n_ik(i, k) / (4 * sum(self._X_ijkl(*quadruplet) for quadruplet in self._quadruplets))

    def _n_i(self, dbe, species):
        """
        Return the amount of the species from the quadruplet fractions and the coordination numbers, Pelton 2018
        Eq. 17.17.

        The amount of an anion comes from the cations of each quadruplet. Each cation adds the number of anions per
        cation of its pair record, and the two anions of the quadruplet share these anions in proportion to q/Z. For
        charge-neutral quadruplets and charge-balanced pair records, this amount is Pelton 2001 Eq. 16 (Pelton 2018
        Eq. 17.18 has misprinted numerators). For pair records that are not charge-balanced, this amount also agrees
        with the anion amounts of the pair records.
        """
        Z = partial(self.Z, dbe)  # alias for notation
        n_i = S.Zero
        if species in self.cations:
            i = species
            for a, b, x, y in self._quadruplets:
                n_i += self._X_ijkl(a, b, x, y) * ((a == i) / Z(a, a, b, x, y) + (b == i) / Z(b, a, b, x, y))
        else:
            assert species in self.anions
            k = species
            anions_per_cation = {c: self._anions_per_cation(c, k) for c in self.cations}
            for a, b, x, y in self._quadruplets:
                if k not in (x, y):
                    continue
                q_Z = {x: abs(x.charge) / Z(x, a, b, x, y), y: abs(y.charge) / Z(y, a, b, x, y)}
                share = q_Z[k] * ((x == k) + (y == k)) / (q_Z[x] + q_Z[y])
                anions = sum(anions_per_cation[c] / Z(c, a, b, x, y) for c in (a, b))
                n_i += self._X_ijkl(a, b, x, y) * share * anions
        return n_i

    def _X_i(self, dbe, species: v.Species):
        """
        Return the site fraction of species on its sublattice, Pelton 2018 Eq. 17.6.
        """
        if species in self.cations:
            return self._n_i(dbe, species) / sum(self._n_i(dbe, a) for a in self.cations)
        else:
            assert species in self.anions
            return self._n_i(dbe, species) / sum(self._n_i(dbe, x) for x in self.anions)

    def _Y_i(self, species: v.Species):
        """
        Return the coordination-equivalent fraction of species, Pelton 2018 Eq. 17.13 and 17.14.
        """
        Y_i = S.Zero
        if species in self.cations:
            i = species
            for a, b, x, y in self._quadruplets:
                Y_i += self._X_ijkl(a, b, x, y) * ((a == i) + (b == i)) / 2
        else:
            assert species in self.anions
            k = species
            for a, b, x, y in self._quadruplets:
                Y_i += self._X_ijkl(a, b, x, y) * ((x == k) + (y == k)) / 2
        return Y_i

    def _chemical_group_filter(self, dbe, symmetric_species, asymmetric_species, common_ion, sublattice):
        """
        Return a function ``f(m)`` that returns ``True`` if m is symmetric with
        the symmetric_species and asymmetric with the asymmetric_species, for
        the binary mixing around common_ion.
        """
        # sublattice should be "cations" or "anions"
        hints = dbe.phases[self.phase_name].model_hints["mqmqa"]
        chem_group_dict = hints["chemical_groups"][sublattice]
        pair = frozenset((symmetric_species, asymmetric_species))
        def _f(species):
            if species in pair:
                return False
            for override in hints.get("chemical_group_overrides", []):
                if override["common_ion"] == common_ion and override["ternary"] == pair | {species} and pair in override["binaries"]:
                    # For a Kohler binary (None), the third constituent is symmetric with neither constituent. For a
                    # Toop binary, the third constituent is symmetric with the Toop constituent only.
                    return override["binaries"][pair] == symmetric_species
            return chem_group_dict[species] == chem_group_dict[symmetric_species] and chem_group_dict[species] != chem_group_dict[asymmetric_species]
        return _f

    def _Chi_mix(self, dbe, i, j, k, l):
        """
        (:math:`\\chi_{ij/k}`) following Pelton 2018 Eq. 17.51 (SUBQ), or Pelton 2001 Eq. 45 (SUBG), which counts only
        the quadruplets that contain the common ion twice.

        The cations i and j mix around the anion k = l, or the anions k and l mix around the cation i = j.
        """
        if (i != j) == (k != l):
            raise ValueError(f"Chi_mix needs mixing on exactly one sublattice. Got quadruplet {(i, j, k, l)}")
        soln_type = dbe.phases[self.phase_name].model_hints["mqmqa"]["type"]
        cation_mixing = i != j
        a, b, common_ion = (i, j, k) if cation_mixing else (k, l, i)
        sublattice, constituents = ("cations", self.cations) if cation_mixing else ("anions", self.anions)
        nu = list(filter(self._chemical_group_filter(dbe, a, b, common_ion, sublattice), constituents))
        gamma = list(filter(self._chemical_group_filter(dbe, b, a, common_ion, sublattice), constituents))

        def quadruplet_sum(group):
            # Sum of the fractions of the quadruplets with both mixing constituents in group, each times half its
            # number of common ions
            total = S.Zero
            for A, B, X, Y in self._quadruplets:
                mixing, other = ((A, B), (X, Y)) if cation_mixing else ((X, Y), (A, B))
                n_common = other.count(common_ion)
                if mixing[0] in group and mixing[1] in group and (n_common == 2 or soln_type == "SUBQ"):
                    total += self._X_ijkl(A, B, X, Y) * n_common / 2
            return total
        return quadruplet_sum([a] + nu) / quadruplet_sum([a, b] + nu + gamma)

    def _Xi_mix(self, dbe, i, j, k, l):
        """
        (:math:`\\xi_{ij/k}`) following Poschmann Eq. 19, Y_k times the xi of Pelton 2018 Eq. 16.63 as used in Eq. 17.52
        """
        # For mixing in cations (i != j, k == l), nu are cations (nu != i, nu != j) where i and nu have the same
        # chemical group and j has a different chemical group.
        if (i != j) == (k != l):
            raise ValueError(f"Xi_mix needs mixing on exactly one sublattice. Got quadruplet {(i, j, k, l)}")
        if i != j:  # Mixing on first sublattice
            nu = filter(self._chemical_group_filter(dbe, i, j, k, "cations"), self.cations)
            return sum((self._X_ik(a, k) for a in [i, *nu]), S.Zero)
        nu = filter(self._chemical_group_filter(dbe, k, l, i, "anions"), self.anions)
        return sum((self._X_ik(i, x) for x in [k, *nu]), S.Zero)

    def _calc_Z(self, dbe, species, A, B, X, Y):
        # In derivations of the MQMQA, charges are written as if they have the same sign. The absolute values of the charges are used here.
        Z = partial(self.Z, dbe)
        if (species == A) or (species == B):
            species_is_cation = True
        elif (species == X) or (species == Y):
            species_is_cation = False
        else:
            raise ValueError(f"{species} is not A ({A}), B ({B}), X ({X}) or Y ({Y}).")

        if A == B and X == Y:
            raise ValueError(f"Z({species}, {A}{B}/{X}{Y}) is a pure pair and must be defined explictly")
        elif A != B and X != Y:
            # This is a reciprocal AB/XY quadruplet and needs to be calculated by Pelton 2018 Eq. 17.24 and 17.25
            F = 1/8 * (  # Eq. 17.25
                  abs(A.charge) / Z(A, A,A,X,Y)
                + abs(B.charge) / Z(B, B,B,X,Y)
                + abs(X.charge) / Z(X, A,B,X,X)
                + abs(Y.charge) / Z(Y, A,B,Y,Y)
                )
            if species_is_cation:
                inv_Z = F * (
                    Z(X, A,B,X,X) / (abs(X.charge) * Z(species, A,B,X,X))
                    + Z(Y, A,B,Y,Y) / (abs(Y.charge) * Z(species, A,B,Y,Y))
                            )

            else:
                inv_Z = F * (
                    Z(A, A,A,X,Y) / (abs(A.charge) * Z(species, A,A,X,Y))
                    + Z(B, B,B,X,Y) / (abs(B.charge) * Z(species, B,B,X,Y))
                            )

            return 1 / inv_Z
        elif A != B:  # X == Y
            # Need to calculate Z^i_AB/XX (Y = X).
            # We assume Z^A_ABXX = Z^A_AAXX = Z^A_AAYY
            # and Z^X_ABXX = (q_X + q_Y)/(q_A/Z^A_AAXX + q_B/Z^B_BBXX)  # note: q_X = q_Y, etc. since Y = X
            # We don't know if these are correct, but that's what's implemented in Thermochimica
            if species_is_cation:
                return Z(species, species, species, X, X)
            else:
                return 2*abs(species.charge) / (
                    abs(A.charge) / Z(A, A,A,species,species) + abs(B.charge) / Z(B, B,B,species,species)
                    )
        elif X != Y:  # A == B
            # These use the same equations as A != B case with the same assumptions
            if species_is_cation:
                # similarly, Z^A_AAXY = (q_A + q_B)/(q_X/Z^X_AAXX + q_Y/Z^Y_AAYY)
                return 2*abs(species.charge)/(abs(X.charge)/Z(X, species, species, X, X) + abs(Y.charge)/Z(Y, species, species, Y, Y))
            else:
                return Z(species, A, A, species, species)
        raise ValueError("This should be unreachable")


    def Z(self, dbe, species: v.Species, A: v.Species, B: v.Species, X: v.Species, Y: v.Species):
        # Canonicalize the order of cations and anions in alphabetical order
        # Note that the coordination number parameters (the constituents and
        # the values) _must_ obey this canonical sorted order.
        A, B = sorted((A, B))
        X, Y = sorted((X, Y))
        if (A, B, X, Y) not in self._coordinations:
            Zs = dbe._parameters.search(
                (where("phase_name") == self.phase_name) & \
                (where("parameter_type") == "MQMZ") & \
                (where("constituent_array").test(lambda x: x == ((A, B), (X, Y))))
            )
            if len(Zs) > 1:
                raise ValueError(f"Expected exactly one Z for {((A, B), (X, Y))}, got {len(Zs)}")
            self._coordinations[A, B, X, Y] = (Zs[0]["coordinations"] if Zs else
                                                [self._calc_Z(dbe, s, A, B, X, Y) for s in (A, B, X, Y)])
        return self._coordinations[A, B, X, Y][[A, B, X, Y].index(species)]

    def get_internal_constraints(self):
        constraints = []
        # Site fraction constraint
        site_frac_sum = S.Zero
        for a, b, x, y in self._quadruplets:
            site_frac_sum += self._X_ijkl(a, b, x, y)
        constraints.append(site_frac_sum - 1)  # = 0
        return constraints

    @property
    def normalization(self):
        """
        Total number of moles of this phase.

        Divide by this normalization factor to convert from J/mole-formula to J/mole-atoms
        """
        return sum(self._n_i(self._dbe, i) * i.number_of_atoms for i in self.cations + self.anions if i.number_of_atoms)

    def moles(self, species, per_formula_unit=False):
        "Number of moles of an element, from the element amount of each constituent (e.g. two Al per Al2)."
        element = next(iter(v.Species(species).constituents))
        result = S.Zero
        for i in self.cations + self.anions:
            if element in i.constituents:
                result += self._n_i(self._dbe, i) * i.constituents[element]
        if per_formula_unit:
            return result
        else:
            return result / self.normalization

    degree_of_ordering = DOO = S.Zero
    curie_temperature = TC = S.Zero
    beta = BMAG = S.Zero
    neel_temperature = NT = S.Zero

    # pylint: disable=C0103
    # These are standard abbreviations from Thermo-Calc for these quantities
    GM = property(lambda self: self.ast / self.normalization)
    G = property(lambda self: self.ast)
    energy = GM
    entropy = SM = property(lambda self: -self.GM.diff(v.T))
    enthalpy = HM = property(lambda self: self.GM - v.T * self.GM.diff(v.T))
    heat_capacity = CPM = property(lambda self: -v.T * self.GM.diff(v.T, v.T))
    # pylint: enable=C0103
    mixing_energy = GM_MIX = property(lambda self: self.GM - self.reference_model.GM)
    mixing_enthalpy = HM_MIX = property(lambda self: self.GM_MIX - v.T * self.GM_MIX.diff(v.T))
    mixing_entropy = SM_MIX = property(lambda self: -self.GM_MIX.diff(v.T))
    mixing_heat_capacity = CPM_MIX = property(lambda self: -v.T * self.GM_MIX.diff(v.T, v.T))

    def reference_energy(self, dbe):
        """
        Returns energies contributed by pairs.

        The reference energy of the quadruplet AB/XY is the mean of its four pair energies, weighted by the anion
        charges and the coordination numbers of the quadruplet, Pelton 2018 Eq. 17.38 without its excess terms. For
        quadruplets that are not reciprocal, this mean is Eq. 17.26, 17.32 and 17.36.

        In reciprocal phases, the coefficients A, B and C of a pair record give the pair energy
        E = A + B*T + C*T*ln(T) per mole of pairs. The amount of these pairs is the random pair amount minus the actual
        pair amount, 4/zeta (Y_A Y_X - X_A/X) per mole of quadruplets, as in the conversion of pair energies by
        Eq. 17.28.
        """
        pair_query = (
            (where("phase_name") == self.phase_name) & \
            (where("parameter_type") == "MQMG") & \
            (where("constituent_array").test(self._pair_test))
        )
        # g[a, x] is twice the energy of the pair record a/x per mole of cations
        g = {}
        terms = S.Zero
        for param in dbe._parameters.search(pair_query):
            (a,), (x,) = param["constituent_array"]
            g[a, x] = 2 * param["parameter"] / param["stoichiometry"][0]
            A, B, C = param["stoichiometry"][2:5]
            if any((A, B, C)) and len(self.cations) > 1 and len(self.anions) > 1:
                E = A + B * v.T + C * v.T * log(v.T)
                terms += 4 / param["zeta"] * E * (self._Y_i(a) * self._Y_i(x) - self._X_ik(a, x))
        for A, B, X, Y in self._quadruplets:
            Z_A, Z_B, Z_X, Z_Y = (self.Z(dbe, s, A, B, X, Y) for s in (A, B, X, Y))
            q_X, q_Y = abs(X.charge), abs(Y.charge)
            g_ref = (q_X * g[A, X] / (2 * Z_A * Z_X) + q_X * g[B, X] / (2 * Z_B * Z_X)
                     + q_Y * g[A, Y] / (2 * Z_A * Z_Y) + q_Y * g[B, Y] / (2 * Z_B * Z_Y)) / (q_X / Z_X + q_Y / Z_Y)
            terms += self._X_ijkl(A, B, X, Y) * g_ref
        return terms

    def ideal_mixing_energy(self, dbe):
        # notational niceties
        n_i = partial(self._n_i, dbe)
        X_i = partial(self._X_i, dbe)
        Y_i = self._Y_i
        X_ijkl = self._X_ijkl
        soln_type = dbe.phases[self.phase_name].model_hints["mqmqa"]["type"]
        if soln_type == "SUBG":
            pow_X_ik = 1.0
            pow_Y_i = 1.0
        elif soln_type == "SUBQ":
            pow_X_ik = 0.75
            pow_Y_i = 0.5
        X_ik = {(i, k): self._X_ik(i, k) for i, k in self._pairs}
        # Configurational entropy, Pelton 2018 Eq. 17.40 (SUBQ) or Pelton 2001 Eq. 39 (SUBG). The pair term uses the
        # zeta of each pair (Pelton 2018 Eq. 17.19, 17.41 and 17.45). SUBG phases have one zeta, which has an effect
        # only in reciprocal phases. The quadruplet term uses one zeta for all pairs, and this zeta cancels from the
        # pair fractions (text after Pelton 2018 Eq. 17.44).
        n_ik = {(i, k): self._n_ik(i, k) for i, k in self._pairs}
        X_ik_pair_zeta = {ik: n / sum(n_ik.values()) for ik, n in n_ik.items()}
        F = {s: sum(x for ik, x in X_ik_pair_zeta.items() if s in ik) for s in self.cations + self.anions}

        Sid = S.Zero
        # Individual constituents
        for A in self.cations:
            Sid += n_i(A) * log(X_i(A))
        for X in self.anions:
            Sid += n_i(X) * log(X_i(X))
        # Pairs
        for (i, k), n in n_ik.items():
            Sid += n * log(X_ik_pair_zeta[i, k] / (F[i] * F[k]))
        # Quadruplets
        for i, j, k, l in self._quadruplets:
            C_ijkl = (2 - (i == j)) * (2 - (k == l))
            Sid += X_ijkl(i, j, k, l) * log(X_ijkl(i, j, k, l) / (C_ijkl * (X_ik[i, k] * X_ik[i, l] * X_ik[j, k] * X_ik[j, l])**pow_X_ik / (Y_i(i) * Y_i(j) * Y_i(k) * Y_i(l))**pow_Y_i))
        return Sid * v.T * v.R

    def _one_sublattice_mixing(self, dbe, A, B, X, Y, mixing_code, p, q, r, m):
        """
        Return the mixing term of a G, Q or B parameter for the cations A and B around the anion X = Y, or for the
        anions X and Y around the cation A = B, with the ternary factor of the additional constituent m. G terms follow
        Pelton 2018 Eq. 17.52 and 17.53, Q terms follow Eq. 17.54, and B terms follow Eq. 17.61 in Eq. 17.54.
        """
        if A != B:
            i, j, common_ion, sublattice, constituents = A, B, X, "cations", self.cations
            ij, ji, pair_fraction = (A, B, X, X), (B, A, X, X), lambda s: self._X_ik(s, X)
        else:
            i, j, common_ion, sublattice, constituents = X, Y, A, "anions", self.anions
            ij, ji, pair_fraction = (A, A, X, Y), (A, A, Y, X), lambda s: self._X_ik(A, s)
        xi_i, xi_j = self._Xi_mix(dbe, *ij), self._Xi_mix(dbe, *ji)
        if mixing_code == "G":
            term = self._Chi_mix(dbe, *ij)**p * self._Chi_mix(dbe, *ji)**q
        elif mixing_code == "Q":
            term = xi_i**p * xi_j**q / (xi_i + xi_j)**(p + q)
        elif mixing_code == "B":
            # Bragg-Williams term, with the random pair probabilities and the Kohler or Toop exponents
            term = (pair_fraction(i) * pair_fraction(j) / self._Y_i(common_ion)
                    * (xi_i / (xi_i + xi_j))**p * (xi_j / (xi_i + xi_j))**q)
        else:
            raise ValueError(f"Unknown mixing code {mixing_code}")
        if m is None:
            return term
        if m not in constituents:  # m is on the other sublattice, Pelton 2018 Eq. 17.52 and 17.53
            return term * self._Y_i(m) * (1 - self._Y_i(common_ion))**(r - 1)
        nu = list(filter(self._chemical_group_filter(dbe, i, j, common_ion, sublattice), constituents))
        gamma = list(filter(self._chemical_group_filter(dbe, j, i, common_ion, sublattice), constituents))
        if m in gamma:
            return term * pair_fraction(m) / xi_j * (1 - pair_fraction(j) / xi_j)**(r - 1)
        if m in nu:
            return term * pair_fraction(m) / xi_i * (1 - pair_fraction(i) / xi_i)**(r - 1)
        Y_k = self._Y_i(common_ion)
        return term * pair_fraction(m) / Y_k * (1 - (xi_i + xi_j) / Y_k)**(r - 1)

    def excess_mixing_energy(self, dbe):
        params = dbe._parameters.search(
            (where("phase_name") == self.phase_name) &
            (where("parameter_type") == "MQMX") &
            (where("constituent_array").test(self._array_validity))
        )

        cations = self.cations
        anions = self.anions

        X_ijkl = self._X_ijkl
        Z = partial(self.Z, dbe)

        energy = S.Zero
        for param in params:
            (A, B), (X, Y) = param["constituent_array"]
            exponents = param["exponents"]
            mixing_code = param["mixing_code"]
            m = param["additional_mixing_constituent"]
            m = None if m == v.Species(None) else m
            r = param["additional_mixing_exponent"]
            if mixing_code == "H":
                raise NotImplementedError(f"MQMQA excess parameters with code H are not supported: {param}")
            if A != B and X != Y:
                # A reciprocal parameter with the additional constituents m and n adds 1/2 L X_AB/XY X_mm/nn^r (Pelton
                # 2018 Eq. 17.39 and 17.55). A reciprocal parameter without additional constituents and with zero
                # exponents adds L X_AB/XY (the constant of Eq. 17.38). All other reciprocal parameters add no energy.
                if mixing_code != "R":
                    raise ValueError(f"Unknown mixing code {mixing_code} for parameter {param}. Expected 'R'.")
                if not isinstance(m, list):
                    if m is None and not any(exponents):
                        energy += param["parameter"] * X_ijkl(A, B, X, Y)
                    continue
                m, n = sorted(m, key=lambda s: s.charge, reverse=True)
                mixing_term = (X_ijkl(m, m, n, n) if m in cations and n in anions else S.Zero)**r
            elif A == B and X == Y:
                if mixing_code == "B":
                    raise ValueError(f"Bragg-Williams parameter {param} needs mixing on one sublattice")
                mixing_term = S.One  # No mixing, this is a modification to the formation energy of this quadruplet
            else:
                if exponents[3] != 0:
                    raise NotImplementedError(f"MQMQA excess parameter with a nonzero fourth exponent: {param}")
                if r == 0:
                    m = None  # a zero third exponent makes the term binary
                if isinstance(m, list):
                    raise NotImplementedError(f"MQMQA excess parameter with two additional constituents: {param}")
                if m is not None and m not in cations + anions:
                    continue  # the term is zero because its additional constituent is not active
                mixing_term = self._one_sublattice_mixing(dbe, A, B, X, Y, mixing_code, exponents[0], exponents[1], r, m)
            g = param["parameter"] * mixing_term
            if mixing_code == "B":
                # B terms are per mole of quadruplets and are not distributed over the quadruplets like G and Q terms
                # (Pelton 2018 Eq. 17.60)
                energy += g
                continue

            # Distribute the term over the quadruplets that contain the binary, Pelton 2018 Eq. 17.39
            cation_factor = S.Zero
            if A == B:
                for m in cations:
                    if m != A:
                        cation_factor += X_ijkl(A,m,X,Y) / Z(A, A,m,X,Y)
                cation_factor *= Z(A, A,B,X,Y) / 2
            anion_factor = S.Zero
            if X == Y:
                for m in anions:
                    if m != X:
                        anion_factor += X_ijkl(A,B,X,m) / Z(X, A,B,X,m)
                anion_factor *= Z(X, A,B,X,Y) / 2
            energy += 0.5 * g * (X_ijkl(A,B,X,Y) + cation_factor + anion_factor)

        return energy

    def shift_reference_state(self, reference_states, dbe, contrib_mods=None, output=("GM", "HM", "SM", "CPM"), fmt_str="{}R"):
        raise NotImplementedError()

    def build_phase(self, dbe):
        """
        Generate the symbolic form of all the contributions to this phase.

        Parameters
        ----------
        dbe : 'pycalphad.io.Database'
        """
        self.models.clear()
        for key, value in self.__class__.contributions:
            self.models[key] = S(getattr(self, value)(dbe))

    @staticmethod
    def symbol_replace(obj, symbols):
        """
        Substitute values of symbols into 'obj'.

        Parameters
        ----------
        obj : symengine object
        symbols : dict mapping symengine.Symbol to symengine object

        Returns
        -------
        symengine object
        """
        try:
            # Need to do more substitutions to catch symbols that are functions
            # of other symbols
            for iteration in range(_MAX_PARAM_NESTING):
                obj = obj.xreplace(symbols)
                # Symbols without a value, e.g. parameters kept symbolic, cannot be substituted by further passes
                if obj.free_symbols.isdisjoint(symbols):
                    break
        except AttributeError:
            # Can't use xreplace on a float
            pass
        return obj

    def _build_reference_model(self, preserve_ideal=True):
        raise NotImplementedError()

    @property
    def reference_model(self):
        raise NotImplementedError("Endmember reference models do not have a physical meaning for MQMQA models")
