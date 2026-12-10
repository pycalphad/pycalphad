from importlib.resources import files
import re

import numpy as np
import pytest

import pycalphad.tests.databases
from pycalphad import Database, Model, variables as v
from pycalphad.io.cs_dat import TokenParser, TokenParserError, parse_header


@pytest.mark.parametrize(
    ("extras", "blank_lines"),
    [("", ""), ("  7  8", ""), ("\t7   8  9   ", "\n  \t")],
)
def test_parse_header_discards_only_second_line_extra_tokens(extras, blank_lines):
    toks = TokenParser(
        "title\n"
        f"2 1 1 0{extras}\n"
        f"{blank_lines}AL NI\n"
        "26.9815 58.6934\n"
        "2 1 2\n"
        "2 3 4\n"
    )

    assert toks.parse(str) == "title"
    header = parse_header(toks)

    assert header.list_soln_species_count == [1]
    assert header.num_stoich_phases == 0
    assert header.pure_elements == ["AL", "NI"]
    assert header.pure_elements_mass == [26.9815, 58.6934]
    assert header.gibbs_coefficient_idxs == [1, 2]
    assert header.excess_coefficient_idxs == [3, 4]


def test_parse_header_extras_do_not_hide_later_malformed_line():
    toks = TokenParser("title\n1 1 1 0 7 8\nAL\nnot-a-mass\n")

    assert toks.parse(str) == "title"
    with pytest.raises(TokenParserError, match="not-a-mass"):
        parse_header(toks)


def _dat_text(name):
    return files(pycalphad.tests.databases).joinpath(name).read_text()


def _mqmqa_constituents(dbf, phase):
    return {s.name: dict(s.constituents) for sublattice in dbf.phases[phase].constituents for s in sublattice}


@pytest.mark.parametrize("database, phase, expected", [
    ("Shishin_Fe-Sb-O-S_slag.dat", "SLAG-LIQ", {"FE+2": {"FE": 1.0}, "FE+3": {"FE": 1.0}, "SB+3": {"SB": 1.0}}),
    ("ClAlNa.dat", "MSSOLN", {"AL+3": {"AL": 1.0}, "AL2+6": {"AL": 2.0}, "VA-1": {"VA": 1.0}}),
    ("FeTiVO.dat", "SLAGBSOLN", {"FE+2": {"FE": 1.0}, "TI+4": {"TI": 1.0}, "O3V2+4": {"V": 2.0, "O": 3.0}}),
])
def test_mqmqa_constituent_compositions_come_from_pair_records(database, phase, expected):
    """MQMQA constituents take their elements from the pair records, not from their labels."""
    constituents = _mqmqa_constituents(Database.from_string(_dat_text(database), fmt="dat"), phase)
    for name, composition in expected.items():
        assert constituents[name] == composition


def test_mqmqa_constituent_labelled_with_other_elements_than_its_pair_records():
    """A constituent labelled K whose pair record is LiF is the Li constituent."""
    text = _dat_text("Ocadiz-Flores.dat")
    relabelled = text.replace(" Li                       Ni\n", " K                        Ni\n")
    assert Database.from_string(relabelled, fmt="dat") == Database.from_string(text, fmt="dat")


def test_mqmqa_inconsistent_pair_records_raise():
    """Pair records that give different compositions for a constituent raise."""
    record = " NaCl                         0.00    0.00\n   4  2           1.0    0.0    1.0\n"
    text = _dat_text("ClAlNa.dat").replace(record, record.replace("1.0    0.0    1.0", "2.0    0.0    1.0"))
    with pytest.raises(ValueError, match="disagree on the CL content"):
        Database.from_string(text, fmt="dat")


def test_subl_charges_come_from_the_electron_component():
    """SUBL constituents take their charges from the electron component of the endmember records, not from labels such
    as FE[3+]. A component lighter than one dalton is an electron component, whatever its name."""
    text = _dat_text("Viitala.dat")
    dbf = Database.from_string(text, fmt="dat")
    cucl = {sp.name for sublattice in dbf.phases["CUCL"].constituents for sp in sublattice}
    assert cucl == {"CU+1", "ZN+2", "VA", "CL-1"}
    for edited in (text.replace("[3+]", "[+3]").replace("[2+]", "[+2]"),
                   text.replace("[3+]", "").replace("[2+]", "").replace("[-]", ""),
                   text.replace("e(CuCl)", "Xx     ")):
        assert Database.from_string(edited, fmt="dat") == dbf


def test_subl_constituent_labels_are_only_names():
    """Renaming the constituents of a SUBL phase changes nothing."""
    text = _dat_text("FeTiVO.dat")
    labels = " Ti[4+]                   V[5+]                    Va\n Fe[3+]\n O[2-]                    Va\n"
    relabelled = text.replace(labels, " A                        B                        C\n D\n E                        F\n")
    assert relabelled != text
    assert Database.from_string(relabelled, fmt="dat") == Database.from_string(text, fmt="dat")


def test_subi_neutral_species_repeat_one_gibbs_energy():
    """Reading fails for a SUBI neutral whose species records with different cations give different Gibbs energies."""
    text = _dat_text("Al-Fe-O_Lindwall2015.dat").replace("-1607850.80", "-1597850.80")
    with pytest.raises(NotImplementedError, match="AL1O1.5"):
        Database.from_string(text, fmt="dat")


def test_text_after_the_status_column_of_a_species_name_is_ignored():
    """Numbers or text after the status column of a species name record are ignored."""
    text = _dat_text("Shishin_Fe-Sb-O-S_slag.dat")
    edited = text.replace("\n FeO\n", "\n FeO                       0.500000    0.418400E+07\n")
    assert Database.from_string(edited, fmt="dat") == Database.from_string(text, fmt="dat")


def test_text_after_a_phase_name_or_a_record_is_ignored():
    """Text after a phase name or after the last value of a record is ignored (gh-418)."""
    text = _dat_text("Starykh_Cu-O-Si-Sn.dat")
    edited = re.sub(r"(?m)^ \S+$(?=\n (?:IDMX|SUBG|SUBQ|SUBLM)$)", lambda m: f"{m[0]:<30}= MIXTURE PHASE =  2", text)
    edited = re.sub(r"(?m)^ +0$", lambda m: f"{m[0]:<33}= end of excess parameters", edited)
    assert Database.from_string(edited, fmt="dat") == Database.from_string(text, fmt="dat")


def test_species_labelled_like_an_element_is_named_after_its_formula():
    """Carbon monoxide labelled CO is not cobalt (gh-425)."""
    dat = """\
 System Co-O-C
    3    1  2  0
 Co                       O                        C
    58.93319500              15.99940000              12.01070000
   6   1   2   3   4   5   6
   6   1   2   3   4   5   6
 gas_ideal
 IDMX
 CO
   4  3    0.0    1.0    1.0
  1700.0000     -203680.54      609.35468     -90.753584     0.31175713E-02
 0.00000000      770627.67
 2  32063.316      99.00 -10357.020       0.50
  6000.0000     -224220.54      142.21490     -44.086320     0.00000000
 0.00000000      5816543.2
 2  20893.908      99.00 -2749.1074       0.50
  6001.0000     -133600.03      72.371771     -38.372791     0.00000000
 0.00000000     0.00000000
 1 0.00000000       0.00
 Co
   4  1    1.0    0.0    0.0
  6000.0000      421421.87     -3.5737662     -26.233680     0.00000000
 0.00000000     0.00000000
 1 0.00000000       0.00
"""
    dbf = Database.from_string(dat, fmt="dat")
    constituents = {s.name: s.constituents for s in dbf.phases["GAS_IDEAL"].constituents[0]}
    assert constituents == {"C1O1": {"C": 1.0, "O": 1.0}, "CO": {"CO": 1.0}}


def test_species_labels_are_only_names():
    """Swapping the labels of the Pd and Ru species does not change the energies (gh-425)."""
    swap = {"Pd": "Ru", "Ru": "Pd"}
    text = re.sub(r"^ (Pd|Ru)$", lambda m: " " + swap[m[1]], _dat_text("Kaye_Pd-Ru-Tc-Mo.dat"), flags=re.MULTILINE)
    dbf = Database.from_string(text, fmt="dat")
    mod = Model(dbf, ["PD", "RU", "TC", "MO"], "LIQN")
    fractions = {"MO": 0.025, "TC": 0.5, "RU": 0.4, "PD": 0.075}
    point = {v.Y("LIQN", 0, s): fractions[next(iter(s.constituents))] for s in dbf.phases["LIQN"].constituents[0]}
    assert np.isclose(float(mod.GM.subs({**point, v.T: 2500.0})), -1.85308E+05, rtol=1e-5)


def test_dummy_and_dormant_phases_are_left_out():
    """A "#" (dummy) or "!" (dormant) in the status column after a stoichiometric phase's name leaves the phase out."""
    text = _dat_text("Shishin_Fe-Sb-O-S_slag.dat")
    assert set(Database.from_string(text, fmt="dat").phases) == {"SLAG-LIQ"}
    assert set(Database.from_string(text.replace("#\n", "!\n"), fmt="dat").phases) == {"SLAG-LIQ"}
    attached = Database.from_string(re.sub(r"[ \t]+#$", "#", text, flags=re.MULTILINE), fmt="dat")
    assert {"SLAG-LIQ", "FEO#", "S#"} <= set(attached.phases)


def test_number_after_a_colon_in_a_SUBL_phase_name_is_part_of_the_name():
    """A number after a colon in a SUBL phase name, as in SIGMA:30, does not multiply the site ratios."""
    text = _dat_text("FeTiVO.dat")
    renamed = Database.from_string(text.replace("\n Hemasoln\n", "\n Hemasoln:5\n"), fmt="dat")
    assert renamed.phases["HEMASOLN:5"].sublattices == Database.from_string(text, fmt="dat").phases["HEMASOLN"].sublattices


def test_SUBI_excess_parameter_of_neutral_species_does_not_depend_on_the_cation():
    """A SUBI excess parameter of only neutral species (Cs+ : Cs2Te, Te) is their interaction, whatever the cation."""
    # Liquid of the Cs-Te assessment of Pham Thi et al., Calphad 48 (2015) 1-12
    dat = """\
 System Cs-Te
   2   2    0    3    0
 Cs                       Te
              132.91000000             127.60000000
6    1  2  3  4  5  6
6    1  2  3  4  5  6
IONIC_LIQUID                 = MIXTURE PHASE =  2
SUBI
Cs+:Va
 4  2     1.00    0.00
    301.5900  -15282.679       429.96875      -90.521258      0.20294220     -0.12790767E-03   245245.00
  1 -0.35686700E-17   7.00
   6000.0000  -11454.038       211.72884      -46.727330      0.20432690E-01 -0.40748460E-05   181528.00
 1 0.00000000       0.00
Cs2Te                                         *         1.00
 4  1     2.00    1.00
   6000.0000  -350241.00       282.54823      -73.043000     -0.91226000E-02  0.73432900E-06   17688.000
 1 0.00000000       0.00
Te                                         *         1.00
 4  4    -0.00    1.00
    626.4900  -17554.731       685.87764      -126.31800      0.22194350     -0.94207500E-04   827930.00
 1 0.00000000       0.00
    722.6600  -3165763.5       46756.357      -7196.4100       7.0977500     -0.13069283E-02  0.25805100E+09
 1 0.00000000       0.00
   1150.0000   180326.96      -1500.5791       202.74300     -0.14201600      0.16129733E-04  -24238450.
 1 0.00000000       0.00
   1600.0000   6328.6870       148.70830      -32.559600       0.0000000       0.0000000       0.0000000
 1 0.00000000       0.00
    1    3
 Cs+
 Va                       Cs2Te                    Te
   2
   1.00000
   1.0000   0.0000   0.00000
  1   1   1
  1   2   3
    3
    1    3    4    3
  -62848.000      -41.615000       0.0000000       0.0000000       0.0000000       0.0000000
   50917.000       0.0000000       0.0000000       0.0000000       0.0000000       0.0000000
  -11938.000       0.0000000       0.0000000       0.0000000       0.0000000       0.0000000
 0
"""
    mod = Model(Database.from_string(dat, fmt="dat"), ["CS", "TE", "VA"], "IONIC_LIQUID")
    y = {sf.species.name: sf for sf in mod.site_fractions}
    for y_cs2te, GM in ((0.5, -146173.875), (0.25, -118684.320)):
        point = {v.T: 700.0, v.P: 1e5, y["CS+1"]: 1.0, y["VA"]: 1e-12, y["CS2TE1"]: y_cs2te, y["TE"]: 1 - y_cs2te}
        assert np.isclose(float(mod.GM.subs(point)), GM, rtol=0, atol=1e-2)
