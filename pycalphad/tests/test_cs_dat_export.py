# Purpose: Verify authored ChemSage export round trips and failure atomicity.
# Created: 2026-11-30.
# Authoring agent/model: OpenAI Codex; exact model identifier unavailable.
# Rationale: Protect supported writer contracts independently of source replay.
# Inputs: Authored databases and packaged ChemSage fixtures.
# Outputs: Pytest assertions and temporary DAT files.
"""Public export contracts for databases without a preserved DAT layout."""

from importlib.resources import files

import pytest
from symengine import And, Piecewise, S, Symbol, log

from pycalphad import Database, Model, variables as v
from pycalphad.io.cs_dat import parse_cs_dat


def _cef(*, members=("AL", "NI"), hints=None, energy=0, ratios=(1,)):
    db = Database()
    db.elements.update(("AL", "NI"))
    db.species.update(v.Species(name) for name in members)
    db.refstates.update({"AL": {"mass": 26.98}, "NI": {"mass": 58.69}})
    db.add_phase("SOLID", hints or {}, ratios)
    db.add_phase_constituents("SOLID", [members])
    for name in members:
        db.add_parameter("G", "SOLID", [[name]], 0, energy)
    return db


def _roundtrip(db):
    return Database.from_string(db.to_string(fmt="dat", preserve_source=False), fmt="dat")


def _parameters(db, kind, phase="SOLID"):
    return [p for p in db._parameters.all()
            if p["phase_name"] == phase and p["parameter_type"] == kind]


def _assert_models_equal(before, after, phase="SOLID"):
    components = sorted(before.elements)
    left, right = (Model(db, components, phase) for db in (before, after))
    assert left.site_fractions == right.site_fractions
    for temperature in (400, 1200):
        state = {v.T: temperature, **{y: 1 / len(left.site_fractions) for y in left.site_fractions}}
        for prop in ("GM", "HM", "SM", "CPM"):
            assert float(getattr(left, prop).subs(state)) == pytest.approx(
                float(getattr(right, prop).subs(state)), abs=1e-8)


@pytest.mark.parametrize("members", [("AL",), ("AL", "NI")])
def test_authored_magnetic_cef_roundtrip(members):
    hints = {"ihj_magnetic_afm_factor": -3, "ihj_magnetic_structure_factor": 0.28}
    db = _cef(members=members, hints=hints, energy=-10000 + 3 * v.T)
    db.add_parameter("TC", "SOLID", [["AL"]], 0, 1043)
    db.add_parameter("BMAGN", "SOLID", [["AL"]], 0, 2.22)
    reread = _roundtrip(db)
    assert reread.phases["SOLID"].model_hints == hints
    for kind, expected in (("TC", 1043), ("BMAGN", 2.22)):
        assert float(_parameters(reread, kind)[0]["parameter"]) == pytest.approx(expected)
    _assert_models_equal(db, reread)


def test_authored_qkto_preserves_groups_and_binary_ternary_interactions():
    db = _cef(members=("AL", "NI", "CU"), energy=-20000 + v.T)
    db.elements.add("CU")
    db.refstates["CU"] = {"mass": 63.546}
    groups = {v.Species("NI"): 2, v.Species("CU"): 3, v.Species("AL"): 1}
    db.phases["SOLID"].model_hints["chemical_groups"] = groups
    for members, powers, energy in [(["AL", "NI"], [1, 0], 500 - 2 * v.T),
                                    (["AL", "CU", "NI"], [0, 1, 2], 800 + v.T)]:
        db.add_parameter("QKT", "SOLID", [members], 0, energy, exponents=powers)
    reread = _roundtrip(db)
    assert reread.phases["SOLID"].model_hints["chemical_groups"] == groups
    original = {(p["constituent_array"], tuple(p["exponents"])): p["parameter"]
                for p in _parameters(db, "QKT")}
    restored = {(p["constituent_array"], tuple(p["exponents"])): p["parameter"]
                for p in _parameters(reread, "QKT")}
    assert original.keys() == restored.keys()
    for key in original:
        assert float((original[key] - restored[key]).expand()) == 0
    _assert_models_equal(db, reread)


def test_authored_extended_gibbs_terms_resolve_symbols_and_preserve_intervals():
    first = 3 * log(v.T) + 2 * v.T**4 + 5 / v.T**3
    energy = Piecewise((Symbol("OUTER"), And(v.T >= 0.01, v.T < 700)),
                       (7 + 2 * v.T, And(v.T >= 700, v.T < 3000)), (S.Zero, S.true))
    db = _cef(energy=energy)
    db.symbols.update({"OUTER": Symbol("INNER") + first, "INNER": -1000})
    reread = _roundtrip(db)
    restored = _parameters(reread, "G")[0]["parameter"]
    for temperature in (300.0, 699.0, 700.0, 1500.0, 2999.0):
        expected = first - 1000 if temperature < 700 else 7 + 2 * v.T
        assert float(restored.subs({v.T: temperature})) == pytest.approx(
            float(expected.subs({v.T: temperature})))
    assert float(restored.subs({v.T: 3001})) == 0


def test_authored_cef_interaction_fills_missing_polynomial_orders():
    db = _cef()
    db.add_parameter("L", "SOLID", [["AL", "NI"]], 2, 100 + 2 * v.T)
    reread = _roundtrip(db)
    restored = {p["parameter_order"]: p["parameter"] for p in _parameters(reread, "L")}
    assert set(restored) == {0, 1, 2}
    assert restored[0] == restored[1] == 0
    assert float((restored[2] - (100 + 2 * v.T)).expand()) == 0
    _assert_models_equal(db, reread)


@pytest.mark.parametrize("suffix", ["[2+]", "+2", "+2.0"])
def test_authored_charged_cef_preserves_valence_and_electron_stoichiometry(suffix):
    db = Database()
    species = v.Species("FE" + suffix, {"FE": 1}, charge=2)
    db.elements.add("FE")
    db.refstates["FE"] = {"mass": 55.845}
    db.species.add(species)
    db.add_phase("ION", {}, [1])
    db.add_phase_constituents("ION", [[species.name]])
    db.add_parameter("G", "ION", [[species.name]], 0, -100 + v.T)
    exported = db.to_string(fmt="dat", preserve_source=False)
    header, solutions, _ = parse_cs_dat(exported.upper())
    assert header.pure_elements == ["FE", "E(1)"]
    assert solutions[0].endmembers[0].stoichiometry_pure_elements == [1, -2]
    reread = Database.from_string(exported, fmt="dat")
    restored, = reread.phases["ION"].constituents[0]
    assert restored.constituents == {"FE": 1}
    assert restored.charge == 2
    assert float(_parameters(reread, "G", "ION")[0]["parameter"].subs({v.T: 800})) == 700


def test_authored_export_reuses_existing_elemental_dummy_reference():
    db = _cef(members=("AL",), hints={"chemsage_dummy": True})
    reread = _roundtrip(db)
    assert set(reread.phases) == {"SOLID", "NI_DAT_REF"}
    assert all(phase.model_hints["chemsage_dummy"] for phase in reread.phases.values())


@pytest.mark.parametrize("energy, message", [
    (v.T**10, "cannot represent Gibbs term"),
    (v.T * log(v.T)**2, "cannot represent Gibbs term"),
    (Piecewise((1, And(v.T >= 0.01, v.T < 500)),
               (2, And(v.T >= 600, v.T < 1000)), (S.Zero, S.true)), "adjacent and ordered"),
    (Piecewise((1, v.P < 1000), (S.Zero, S.true)), "explicit temperature bounds"),
])
def test_authored_unrepresentable_gibbs_preserves_existing_file(tmp_path, energy, message):
    db = _cef(energy=energy)
    _assert_rejected_without_overwrite(db, tmp_path, message)


def _assert_rejected_without_overwrite(db, tmp_path, message):
    target = tmp_path / "existing.dat"
    sentinel = "Existing user database\n"
    target.write_text(sentinel)
    with pytest.raises(ValueError, match=message):
        db.to_file(target, fmt="dat", if_exists="overwrite", preserve_source=False)
    assert target.read_text() == sentinel


@pytest.mark.parametrize("case, message", [
    ("no-elements", "at least one element"),
    ("mass", "positive atomic mass"),
    ("duplicate", "duplicate record"),
    ("undeclared", "undeclared phases"),
    ("phase-label", "invalid ChemSage constituent label"),
    ("kind", "unsupported CEF parameter kinds"),
    ("hint", "unsupported CEF model hints"),
    ("endmember", "every CEF endmember"),
    ("magnetic-hints", "require IHJ factors"),
    ("magnetic-interaction", "magnetic CEF interactions are unsupported"),
    ("gas", "IDMX export requires"),
    ("interaction-shape", "every sublattice"),
    ("interaction-order", "nonnegative integers"),
    ("reference-conflict", "conflicts with elemental reference"),
    ("symbol-cycle", "symbol nesting limit"),
    ("species-formula", "no lossless ChemSage formula label"),
    ("fractional-valence", "noninteger CEF valence"),
])
def test_authored_cef_rejects_lossy_export_atomically(tmp_path, case, message):
    db = _cef()
    phase = db.phases["SOLID"]
    if case == "no-elements":
        db.elements.clear()
    elif case == "mass":
        db.refstates["AL"]["mass"] = float("nan")
    elif case == "duplicate":
        db.add_parameter("G", "SOLID", [["AL"]], 0, 123)
    elif case == "undeclared":
        db.add_parameter("G", "MISSING", [["AL"]], 0, 123)
    elif case == "phase-label":
        phase.name = "A" * 26
    elif case == "kind":
        db.add_parameter("V0", "SOLID", [["AL"]], 0, 1)
    elif case == "hint":
        phase.model_hints["unknown"] = True
    elif case == "endmember":
        db._parameters.remove(doc_ids=[_parameters(db, "G")[0].doc_id])
    elif case in ("magnetic-hints", "magnetic-interaction"):
        if case == "magnetic-interaction":
            phase.model_hints.update(ihj_magnetic_afm_factor=-3, ihj_magnetic_structure_factor=0.28)
        db.add_parameter("TC", "SOLID", [["AL", "NI"]], 0, 100)
    elif case == "gas":
        phase.model_hints["chemsage_ideal_gas"] = True
        db.add_parameter("L", "SOLID", [["AL", "NI"]], 0, 100)
    elif case == "interaction-shape":
        db.add_parameter("L", "SOLID", [[]], 0, 100)
    elif case == "interaction-order":
        db.add_parameter("L", "SOLID", [["AL", "NI"]], -1, 100)
    elif case == "reference-conflict":
        db.add_phase("AL_DAT_REF", {}, [1])
        db.add_phase_constituents("AL_DAT_REF", [["AL"]])
        db.add_parameter("G", "AL_DAT_REF", [["AL"]], 0, 0)
    elif case == "symbol-cycle":
        db.symbols.update(A=Symbol("B") + 1, B=Symbol("A") + 1)
        db._parameters.update({"parameter": Symbol("A")})
    elif case in ("species-formula", "fractional-valence"):
        name = "MYSTERY" if case == "species-formula" else "AL"
        species = v.Species(name, {"AL": 1}, charge=0 if case == "species-formula" else 0.5)
        phase.constituents = (frozenset([species]),)
    _assert_rejected_without_overwrite(db, tmp_path, message)


@pytest.mark.parametrize("case, message", [
    ("shape", "one nonmagnetic unit-ratio sublattice"),
    ("kind", "unsupported QKTO parameter kinds"),
    ("groups", "one group for each neutral constituent"),
    ("endmember", "every QKTO constituent"),
    ("interaction", "invalid QKT interaction size"),
])
def test_authored_qkto_rejects_incomplete_or_unsupported_models(tmp_path, case, message):
    db = _cef(hints={"chemical_groups": {v.Species("AL"): 1, v.Species("NI"): 2}})
    phase = db.phases["SOLID"]
    if case == "shape":
        phase.sublattices = (2,)
    elif case == "kind":
        db.add_parameter("L", "SOLID", [["AL", "NI"]], 0, 1)
    elif case == "groups":
        phase.model_hints["chemical_groups"].pop(v.Species("NI"))
    elif case == "endmember":
        db._parameters.remove(doc_ids=[_parameters(db, "G")[0].doc_id])
    else:
        db.add_parameter("QKT", "SOLID", [["AL", "NI"]], 0, 1, exponents=[0])
    _assert_rejected_without_overwrite(db, tmp_path, message)


@pytest.mark.parametrize("case, message", [
    ("type", "unsupported MQM form"),
    ("entropy", "entropy variant requires its source DAT"),
    ("sublattices", "two ionic sublattices"),
    ("order", "constituent order does not match"),
    ("charge", "charges must identify"),
    ("kind", "unsupported MQM parameter kinds"),
    ("pair", "every cation–anion pair"),
    ("zeta", "zeta must be finite and positive"),
    ("common-zeta", "one common zeta"),
    ("pure-quad", "pure quadruplets need MQMZ"),
    ("stoichiometry", "needs pair stoichiometry"),
    ("quad-shape", "invalid MQMZ quadruplet shape"),
    ("code", "unsupported MQMX record"),
    ("interaction-order", "interaction order conflicts"),
    ("modifier", "unknown MQMX interpolation constituent"),
    ("auxiliary", "twelve finite values"),
    ("mixing-type", "unsupported MQMX parameter type"),
])
def test_authored_mqm_rejects_unrepresentable_records_atomically(tmp_path, case, message):
    db = Database(files("pycalphad.tests.databases").joinpath("KF-NIF2_switched.dat"))
    phase = next(p for p in db.phases.values() if "mqmqa" in p.model_hints)
    hints = phase.model_hints["mqmqa"]
    pair = _parameters(db, "MQMG", phase.name)[0]
    quad = _parameters(db, "MQMZ", phase.name)[0]
    interaction = _parameters(db, "MQMX", phase.name)[0]
    if case == "type":
        hints["type"] = "UNKNOWN"
    elif case == "entropy":
        hints.update(type="SUBQ", weighted_quadruplet_entropy=False)
    elif case == "sublattices":
        phase.constituents = phase.constituents[:1]
    elif case == "order":
        hints["chemsage_constituent_order"] = (("MISSING",), ("F",))
    elif case == "charge":
        phase.constituents = tuple(reversed(phase.constituents))
        hints.pop("chemsage_constituent_order", None)
    elif case == "kind":
        db.add_parameter("G", phase.name, [["AL"]], 0, 1)
    elif case == "pair":
        db._parameters.remove(doc_ids=[pair.doc_id])
    elif case in ("zeta", "common-zeta"):
        db._parameters.update({"zeta": 0 if case == "zeta" else pair["zeta"] + 1}, doc_ids=[pair.doc_id])
    elif case == "pure-quad":
        db._parameters.remove(doc_ids=[quad.doc_id])
    elif case == "stoichiometry":
        db._parameters.update({"stoichiometry": [1]}, doc_ids=[pair.doc_id])
    elif case == "quad-shape":
        db._parameters.update({"coordinations": [2, 2]}, doc_ids=[quad.doc_id])
    elif case == "interaction-order":
        cations, anions = hints["chemsage_constituent_order"]
        hints["chemsage_constituent_order"] = (tuple(reversed(cations)), anions)
    else:
        changes = {"code": {"mixing_code": "X"},
                   "modifier": {"additional_mixing_constituent": v.Species("AL")},
                   "auxiliary": {"chemsage_interaction_auxiliary": [0] * 11},
                   "mixing-type": {"chemsage_mixing_type": 2}}[case]
        db._parameters.update(changes, doc_ids=[interaction.doc_id])
    _assert_rejected_without_overwrite(db, tmp_path, message)
