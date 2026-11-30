"""Tests for the ChemSage DAT parser.

Purpose: Verify DAT syntax handling and selected parser semantic contracts.
Created: Pre-existing; provenance header added 2026-10-10.
Authoring agent/model: Original authors unknown; header and MQMQA semantic
    contracts added by gpt-5.6-sol.
Rationale: Keep parser-level meaning independently testable from model and solver
    behavior.
Inputs: Synthetic token streams and packaged ChemSage DAT fixtures.
Outputs: Pytest pass/fail results; no side effects.
"""

import math
from importlib.resources import files
import re

import pytest

from pycalphad import Database, Model, variables as v
from pycalphad.io.cs_dat import Endmember, Phase_CEF, TokenParser, TokenParserError, _species, parse_header
from pycalphad.tests.fixtures import load_database, select_database


EXPECTED_DIXON_RECIPROCAL_ENERGY = -4500.0
EXPECTED_SWITCHED_COORDINATIONS = (3.0, 6.0, 3.0, 3.0)


def _authored_cef_database(phase_name, energy):
    database = Database()
    database.elements.update(("AL", "NI"))
    database.species.update((v.Species("AL"), v.Species("NI")))
    database.refstates.update({"AL": {"mass": 26.98}, "NI": {"mass": 58.69}})
    database.add_phase(phase_name, {}, [30] if ":" in phase_name else [1])
    database.add_phase_constituents(phase_name, [["AL", "NI"]])
    for element in ("AL", "NI"):
        database.add_parameter("G", phase_name, [[element]], 0, energy)
    return database


def test_chemsage_authored_export_rejects_molar_basis_suffix():
    database = _authored_cef_database("SIGMA:30", -10000)
    with pytest.raises(ValueError, match="molar-basis suffix"):
        database.to_string(fmt="dat", preserve_source=False)


def test_chemsage_authored_export_rejects_nonrepresentable_lower_bound():
    from symengine import And, Piecewise, S

    energy = Piecewise((-10000, And(v.T >= 298.15, v.T < 2000)), (S.Zero, S.true))
    database = _authored_cef_database("SOLID", energy)
    with pytest.raises(ValueError, match="lower temperature bound"):
        database.to_string(fmt="dat", preserve_source=False)


@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_chemsage_authored_export_rejects_active_interpolation_overrides(load_database):
    database = load_database()
    phase = database.phases["SLAG-LIQ"]
    cations, anions = phase.constituents
    phase.model_hints["mqmqa"]["interpolation_overrides"] = {
        (min(anions), tuple(sorted(cations))): None,
    }
    with pytest.raises(ValueError, match="active interpolation overrides"):
        database.to_string(fmt="dat", preserve_source=False)


@pytest.mark.parametrize("separator", [" ", ""])
def test_chemsage_preserves_stoichiometric_dummy_markers(separator):
    source = files("pycalphad.tests.databases").joinpath("Shishin_Fe-Sb-O-S_slag.dat").read_text()
    source = re.sub(r"[ \t]+#$", separator + "#", source, flags=re.MULTILINE)
    dbf = Database.from_string(source, fmt="dat")

    assert dbf.phases["S"].model_hints["chemsage_dummy"] is True
    assert "chemsage_dummy" not in dbf.phases["SLAG-LIQ"].model_hints


def test_chemsage_mqm_species_separates_bracketed_charge_from_elements():
    iron = _species(("FE[3+]", 3))
    assert iron.constituents == {"FE": 1}
    assert iron.charge == 3


@pytest.mark.parametrize("electrons", [False, True])
def test_chemsage_cef_label_charge_requires_an_electron_column(electrons):
    dbf = Database()
    elements = ["TI", "O"] + (["E(1)"] if electrons else [])
    endmember = Endmember("TIO2", 1, [1, 2] + ([-1] if electrons else []), [])
    phase = Phase_CEF("RUTILE", "SUBL", [endmember], [1, 2], [["TI[4+]"], ["O[2-]"]],
                      [(1, 1)], [], None, None)
    phase.insert(dbf, elements, [1], [1])

    titanium, oxygen = (next(iter(sublattice)) for sublattice in dbf.phases["RUTILE"].constituents)
    assert titanium.name == "TI[4+]"
    assert titanium.constituents == {"TI": 1}
    assert (titanium.charge, oxygen.charge) == ((4, -2) if electrons else (0, 0))


@pytest.mark.parametrize("parameter_type", ["MQMG", "MQMX"])
def test_chemsage_export_round_trips_and_retains_an_energy_edit(tmp_path, parameter_type):
    original = files("pycalphad.tests.databases").joinpath("Shishin_Fe-Sb-O-S_slag.dat").read_text()
    dbf = Database.from_string(original, fmt="dat")
    assert dbf.to_string(fmt="dat") == original

    parameter = next(p for p in dbf._parameters.all() if p["parameter_type"] == parameter_type)
    dbf._parameters.update(
        {"parameter": parameter["parameter"] + 2000 + v.T / 10}, doc_ids=[parameter.doc_id],
    )
    exported_filename = tmp_path / "edited.dat"
    dbf.to_file(exported_filename, fmt="dat")
    reread = Database(exported_filename)

    evaluated = reread._parameters.get(doc_id=parameter.doc_id)["parameter"]
    for temperature in (800, 1100):
        expected = parameter["parameter"].subs({v.T: temperature}) + 2000 + temperature / 10
        assert float(evaluated.subs({v.T: temperature})) == pytest.approx(float(expected))
    assert reread.phases == dbf.phases
    assert reread.species == dbf.species


def test_chemsage_export_rejects_an_unrepresentable_energy_edit(tmp_path):
    original = files("pycalphad.tests.databases").joinpath("Shishin_Fe-Sb-O-S_slag.dat").read_text()
    dbf = Database.from_string(original, fmt="dat")
    parameter = next(p for p in dbf._parameters.all() if p["parameter_type"] == "MQMX")
    dbf._parameters.update(
        {"parameter": parameter["parameter"] + v.N}, doc_ids=[parameter.doc_id],
    )
    target = tmp_path / "existing.dat"
    target.write_text(original)
    with pytest.raises(ValueError, match="DAT export at line .* cannot represent term"):
        dbf.to_file(target, fmt="dat", if_exists="overwrite")
    assert target.read_text() == original


FACTSAGE_HSCP_DATABASE = """System aluminium L F
1 0 0 0
ALFUNC
2
-10000 20
500 10 0 0 0
0
2000 30 0 0 0
0
1 1 0 3
Al
26.98
6 1 2 3 4 5 6
6 1 2 3 4 5 6
REFERENCED
10 2 1
1 0
1 1 2 1 ALFUNC
SCALED
10 2 1
1 0
1 1 2 0.5 ALFUNC
INLINE
10 2 1
0 0
-10000 20
500 10 0 0 0
0.0 0
2000 30 0 0 0
0
"""


def _pure_al_models(database):
    return {name: Model(database, ["AL"], name) for name in database.phases}


def _pure_al_value(model, property_name, temperature):
    state = {v.T: temperature, model.site_fractions[0]: 1}
    return float(getattr(model, property_name).subs(state))


def test_fact_sage_function_records_integrate_heat_capacity_across_intervals():
    database = Database.from_string(FACTSAGE_HSCP_DATABASE, fmt="dat")
    assert database.to_string(fmt="dat") == FACTSAGE_HSCP_DATABASE
    models = _pure_al_models(database)
    for temperature in [298.15, 450.0, 500.0, 800.0]:
        first, second = min(temperature, 500), max(temperature, 500)
        enthalpy = -10000 + 10 * (first - 298.15) + 30 * (second - 500)
        entropy = 20 + 10 * math.log(first / 298.15) + 30 * math.log(second / 500)
        for phase, scale in {"REFERENCED": 1, "SCALED": 0.5, "INLINE": 1}.items():
            assert _pure_al_value(models[phase], "GM", temperature) == pytest.approx(
                scale * (enthalpy - temperature * entropy)
            )
    with pytest.raises(TokenParserError, match="Unknown H–S–Cp function MISSING.* at line"):
        Database.from_string(FACTSAGE_HSCP_DATABASE.replace("2 1 ALFUNC", "2 1 MISSING"), fmt="dat")


def test_fact_sage_shared_function_edits_reach_all_references_after_export(tmp_path):
    from symengine import log

    database = Database.from_string(FACTSAGE_HSCP_DATABASE, fmt="dat")
    before = _pure_al_models(database)
    anchor = 298.15
    database.symbols["ALFUNC"] += 200 - 2 * v.T + 7 * (v.T - anchor - v.T * log(v.T / anchor))
    target = tmp_path / "edited.dat"
    database.to_file(target, fmt="dat")
    lines = target.read_text().splitlines()
    original_lines = FACTSAGE_HSCP_DATABASE.splitlines()
    assert lines[:4] == original_lines[:4]
    assert lines[9:] == original_lines[9:]  # The references and inline data remain intact.
    assert [float(line.split()[1]) for line in (lines[5], lines[7])] == pytest.approx([17, 37])
    assert [float(token) for token in lines[4].split()] == pytest.approx([-9800, 22])

    reloaded = _pure_al_models(Database(target))
    for temperature in (298.15, 450.0, 800.0):
        delta_h = 200 + 7 * (temperature - anchor)
        delta_s = 2 + 7 * math.log(temperature / anchor)
        for phase, scale in {"REFERENCED": 1, "SCALED": 0.5, "INLINE": 0}.items():
            for prop, delta in {"GM": delta_h - temperature * delta_s, "HM": delta_h,
                                "SM": delta_s, "CPM": 7}.items():
                expected = _pure_al_value(before[phase], prop, temperature) + scale * delta
                assert _pure_al_value(reloaded[phase], prop, temperature) == pytest.approx(expected)


def test_fact_sage_shared_function_export_rejects_new_cp_basis():
    db = Database.from_string(FACTSAGE_HSCP_DATABASE, fmt="dat")
    db.symbols["ALFUNC"] += v.T**4
    with pytest.raises(ValueError, match="line 5, H–S–Cp ALFUNC: cannot represent term"):
        db.to_string(fmt="dat")


def test_chemsage_export_retains_coordination_and_zeta_metadata():
    db = Database(files("pycalphad.tests.databases").joinpath("Shishin_Fe-Sb-O-S_slag.dat"))
    pair = next(record for record in db._parameters if record["parameter_type"] == "MQMG")
    quad = next(record for record in db._parameters if record["parameter_type"] == "MQMZ")
    db._parameters.update({"zeta": pair["zeta"] + 0.25}, doc_ids=[pair.doc_id])
    db._parameters.update({"coordinations": [3, 4, 5, 6]}, doc_ids=[quad.doc_id])
    reread = Database.from_string(db.to_string(fmt="dat"), fmt="dat")
    assert reread._parameters.get(doc_id=pair.doc_id)["zeta"] == pair["zeta"] + 0.25
    assert reread._parameters.get(doc_id=quad.doc_id)["coordinations"] == [3, 4, 5, 6]


def test_chemsage_unedited_file_preserves_crlf(tmp_path):
    source = files("pycalphad.tests.databases").joinpath("KF-NIF2_switched.dat").read_text()
    source_path = tmp_path / "source.dat"
    source_path.write_bytes(source.replace("\n", "\r\n").encode())
    output = tmp_path / "copy.dat"
    Database(source_path).to_file(output)
    assert output.read_bytes() == source_path.read_bytes()


def test_chemsage_export_rejects_conflicting_subg_zeta_edits():
    db = Database(files("pycalphad.tests.databases").joinpath("KF-NIF2_switched.dat"))
    pair = next(record for record in db._parameters if record["parameter_type"] == "MQMG")
    db._parameters.update({"zeta": pair["zeta"] + 0.25}, doc_ids=[pair.doc_id])
    with pytest.raises(ValueError, match="at line .* zeta is shared"):
        db.to_string(fmt="dat")


@pytest.mark.parametrize("record, include_third", [
    ("1 2 3K 1 2K 1 3K 2 3 4", False),
    ("1 2 3T1 1 2K 1 3T3 2 3 4", True),
])
def test_chemsage_ternary_interpolation_override_changes_binary_grouping(record, include_third):
    source = files("pycalphad.tests.databases").joinpath("Shishin_Fe-Sb-O-S_slag.dat").read_text()
    source, count = re.subn(r"^ +0\n(?= Sb2O3 +#)", f"   -1\n {record}\n", source, flags=re.MULTILINE)
    assert count == 1
    db = Database.from_string(source, fmt="dat")
    assert db.to_string(fmt="dat") == source
    model = Model(db, ["FE", "SB", "O", "S"], "SLAG-LIQ")
    cations, anions = db.phases["SLAG-LIQ"].model_hints["mqmqa"]["chemsage_constituent_order"]
    species = {item.name: item for item in model.cations + model.anions}
    first, second, third = (species[name] for name in cations)
    grouping = model._chemical_group_filter(db, first, second, "cations", species[anions[0]])
    assert grouping(third) is include_third


def test_chemsage_writes_new_mqm_and_cef_without_a_source_file():
    database = Database()
    lithium, fluorine, potassium = v.Species("LI"), v.Species("F"), v.Species("K")
    li_ion = v.Species("LI+1.0", {"LI": 1}, charge=1)
    k_ion = v.Species("K+1.0", {"K": 1}, charge=1)
    anion = v.Species("F-1.0", {"F": 1}, charge=-1)
    database.elements.update(("LI", "F", "K"))
    database.species.update((lithium, fluorine, potassium, li_ion, k_ion, anion))
    database.refstates.update({el: {"mass": mass} for el, mass in [("LI", 6.94), ("F", 19), ("K", 39.1)]})
    groups = {"cations": {li_ion: 1, k_ion: 2}, "anions": {anion: 1}}
    database.add_phase("MELT", {"mqmqa": {"type": "SUBQ", "chemical_groups": groups}}, [1])
    database.add_phase_constituents("MELT", [[k_ion.name, li_ion.name], [anion.name]])
    for cation, energy, zeta in [(li_ion, -10000, 1.5), (k_ion, -9000, 2.0)]:
        database.add_parameter("MQMG", "MELT", [[cation.name], [anion.name]], None, energy + v.T,
                               zeta=zeta, stoichiometry=[1, 1, 0, 0, 0],
                               elemental_stoichiometry={next(iter(cation.constituents)): 1, "F": 1})
        database.add_parameter("MQMZ", "MELT", [[cation.name] * 2, [anion.name] * 2],
                               None, None, coordinations=[2, 2, 2, 2])
    database.add_parameter("MQMX", "MELT", [[k_ion.name, li_ion.name], [anion.name] * 2], None,
                           -500, mixing_code="Q", exponents=[0, 0, 0, 0],
                           additional_mixing_constituent=v.Species(None), additional_mixing_exponent=0)
    database.add_parameter("MQMX", "MELT", [[k_ion.name, li_ion.name], [anion.name] * 2], None,
                           -100, mixing_code="B", exponents=[1, 0, 0, 0],
                           additional_mixing_constituent=v.Species(None), additional_mixing_exponent=0)
    database.add_phase("SOLID", {}, [1, 1])
    database.add_phase_constituents("SOLID", [[potassium.name, lithium.name], [fluorine.name]])
    for cation, energy in [(lithium, -11000), (potassium, -10000)]:
        database.add_parameter("G", "SOLID", [[cation.name], [fluorine.name]], 0, energy)
    database.add_parameter("L", "SOLID", [[potassium.name, lithium.name], [fluorine.name]], 0, 300)
    reread = Database.from_string(database.to_string(fmt="dat"), fmt="dat")
    for phase in ["MELT", "SOLID"]:
        before = Model(database, ["F", "K", "LI"], phase)
        after = Model(reread, ["F", "K", "LI"], phase)
        assert before.site_fractions == after.site_fractions
        values = {site: 0.35 for site in before.site_fractions}
        state = {**values, v.T: 800}
        assert float(before.GM.subs(state)) == pytest.approx(float(after.GM.subs(state)))



def _find_parameter(dbf, phase_name, parameter_type, constituent_array):
    matches = [
        parameter
        for parameter in dbf._parameters.all()
        if parameter["phase_name"] == phase_name
        and parameter["parameter_type"] == parameter_type
        and parameter["constituent_array"] == constituent_array
    ]
    assert len(matches) == 1
    return matches[0]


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


@select_database("2026-Dixon-Na-K-Cl-I.dat")
def test_subq_parser_preserves_reciprocal_parameter_semantics(load_database):
    dbf = load_database()
    phase = dbf.phases["MSCL"]
    species = {item.name: item for item in dbf.species}
    # The doubled charge suffixes are the lookup keys currently emitted from
    # this fixture's already charged labels, not a canonical naming claim.
    na = species["NA+1+1.0"]
    k = species["K+1+1.0"]
    cl = species["CL-1.0"]
    iodine = species["I-1.0"]

    mqmqa_hints = phase.model_hints["mqmqa"]
    assert mqmqa_hints["type"] == "SUBQ"
    assert mqmqa_hints["chemical_groups"] == {
        "cations": {na: 1, k: 1},
        "anions": {cl: 1, iodine: 1},
    }
    assert phase.constituents == (frozenset({na, k}), frozenset({cl, iodine}))
    assert {
        item.name: (item.charge, item.constituents)
        for item in (na, k, cl, iodine)
    } == {
        "NA+1+1.0": (1.0, {"NA": 1.0}),
        "K+1+1.0": (1.0, {"K": 1.0}),
        "CL-1.0": (-1.0, {"CL": 1.0}),
        "I-1.0": (-1.0, {"I": 1.0}),
    }

    kcl = _find_parameter(dbf, "MSCL", "MQMG", ((k,), (cl,)))
    assert kcl["zeta"] == 6.0
    assert kcl["stoichiometry"] == [1.0, 1.0, 0.0, 0.0, 0.0]
    for temperature in (400.0, 1200.0, 2400.0):
        expected = (
            -443767.726
            + 406.397574 * temperature
            - 73.59656 * temperature * math.log(temperature)
        )
        assert float(kcl["parameter"].subs({v.T: temperature})) == pytest.approx(
            expected
        )

    reciprocal = _find_parameter(
        dbf, "MSCL", "MQMX", ((na, k), (cl, iodine))
    )
    assert reciprocal["mixing_code"] == "R"
    assert reciprocal["exponents"] == [1, 0, 0, 0]
    assert reciprocal["parameter"] == EXPECTED_DIXON_RECIPROCAL_ENERGY
    assert reciprocal["additional_mixing_constituent"] == [na, cl]
    assert reciprocal["additional_mixing_exponent"] == [1, 0, 0, 0]


@select_database("KF-NIF2_switched.dat")
def test_subg_parser_canonically_reorders_coordination_numbers(load_database):
    dbf = load_database()
    phase = dbf.phases["LIQUID2"]
    species = {item.name: item for item in dbf.species}
    k = species["K+1.0"]
    nickel = species["NI+2.0"]
    fluorine = species["F-1.0"]

    mqmqa_hints = phase.model_hints["mqmqa"]
    assert mqmqa_hints["type"] == "SUBG"
    assert mqmqa_hints["chemical_groups"] == {
        "cations": {nickel: 2, k: 1},
        "anions": {fluorine: 1},
    }
    assert phase.constituents == (
        frozenset({k, nickel}),
        frozenset({fluorine}),
    )
    assert {
        item.name: (item.charge, item.constituents)
        for item in (k, nickel, fluorine)
    } == {
        "K+1.0": (1.0, {"K": 1.0}),
        "NI+2.0": (2.0, {"NI": 1.0}),
        "F-1.0": (-1.0, {"F": 1.0}),
    }

    mixed_coordination = _find_parameter(
        dbf,
        "LIQUID2",
        "MQMZ",
        ((k, nickel), (fluorine, fluorine)),
    )
    assert tuple(mixed_coordination["coordinations"]) == EXPECTED_SWITCHED_COORDINATIONS
