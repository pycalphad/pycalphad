"""The contracts of the core: local equilibrium, candidates, sensitivities, phase record sources and reproducibility."""
import pickle
import re
import threading
from pathlib import Path

import numpy as np
import pytest
import symengine
from numpy.testing import assert_allclose

import pycalphad.core
from pycalphad import Database, Workspace, calculate, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory, SourcePhaseRecord
from pycalphad.core.calculate import starting_grids
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.compset_refinement import refine
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.equilibrium_system import Equilibrium
from pycalphad.core.global_minimization import find_candidates, global_equilibria, global_equilibrium
from pycalphad.core.grid import Grid
from pycalphad.core.minimizer import local_equilibrium
from pycalphad.core.problem import EquilibriumProblem
from pycalphad.core.sampling import sample_phase_record
from pycalphad.core.utils import instantiate_models
from pycalphad.property_framework import as_property
from pycalphad.property_framework.computed_property import JanssonDerivative, parameter_sensitivities
from pycalphad.tests.fixtures import load_database, select_database

# The modules of the core, which read phases only through phase records and are neutral to their language
CORE_MODULES = ["composition_set", "compset_refinement", "constants", "equilibrium_system", "global_minimization",
                "grid", "halton", "hyperplane", "linalg", "minimizer", "phase_rec", "polytope", "problem", "sampling",
                "tolerances"]


def test_core_reads_phases_only_through_phase_records():
    "No module of the core imports the Python layer, symengine or a package above the core, or reads a factory or Models."
    core = Path(pycalphad.core.__file__).parent
    for name in CORE_MODULES:
        for path in [core / f"{name}{suffix}" for suffix in (".py", ".pyx", ".pxd")]:
            if not path.exists():
                continue
            source = path.read_text()
            imported = re.findall(r"^\s*(?:from|c?import)\s+([\w.]+)", source, flags=re.MULTILINE)
            for module in imported:
                assert not module.startswith("symengine"), f"{path.name} imports {module}"
                if module.startswith("pycalphad"):
                    assert module.split(".")[:2] == ["pycalphad", "core"] and module.split(".")[2] in CORE_MODULES, \
                        f"{path.name} imports {module}"
            assert not re.search(r"\.(phase_record_factory|models)\b", source), f"{path.name} reads a factory or Models"


def _solve(dbf, conditions, components=("AL", "ZN", "VA"), phases=("FCC_A1", "HCP_A3", "LIQUID")):
    wks = Workspace(dbf, list(components), list(phases), conditions)
    compsets = wks.get_composition_sets()
    problem = equilibrium_problem(wks.conditions, wks.phase_record_factory)
    return wks, Equilibrium(compsets, problem, np.squeeze(wks.eq.MU), True)


@select_database("alzn_mey.tdb")
def test_local_equilibrium_adds_no_composition_set_and_can_be_metastable(load_database):
    "From FCC_A1 alone in the FCC_A1 + HCP_A3 field, the local equilibrium is FCC_A1 alone, metastable to the HCP_A3."
    dbf = load_database()
    conditions = {v.N: 1, v.P: 101325, v.T: 500, v.X("ZN"): 0.6}
    wks, global_result = _solve(dbf, conditions)
    assert sorted(cs.phase_record.phase_name for cs in global_result.composition_sets) == ["FCC_A1", "HCP_A3"]
    fcc = CompositionSet(wks.phase_record_factory["FCC_A1"])
    fcc.update(np.array([0.4, 0.6]), 1.0, np.array([101325.0, 500.0]))
    result = local_equilibrium([fcc], global_result.problem)
    assert result.converged
    assert result.composition_sets == [fcc]
    assert fcc.NP == pytest.approx(1)
    grid = Grid(wks.phase_record_factory, {name: sample_phase_record(wks.phase_record_factory[name])
                                          for name in wks.phase_record_factory.keys()}).at([101325.0, 500.0])
    assert any(cs.phase_record.phase_name == "HCP_A3"
               for cs in find_candidates(result.composition_sets, result.problem, result.chemical_potentials, grid))


@select_database("cumg.tdb")
def test_a_composition_set_of_a_phase_that_cannot_form_takes_no_amount(load_database):
    """
    CUMG2 holds Mg in every configuration. Under X(MG) = 0, a CUMG2 composition set gives no local equilibrium, and the
    global equilibrium from it is that of a start from the grid.
    """
    dbf = load_database()
    conditions = {v.N: 1, v.P: 101325, v.T: 600}
    wks, _ = _solve(dbf, {**conditions, v.X('MG'): 2 / 3}, ('CU', 'MG', 'VA'), ('CUMG2', 'FCC_A1', 'LIQUID'))
    assert [cs.phase_record.phase_name for cs in wks.get_composition_sets()] == ['CUMG2']
    problem = equilibrium_problem({**conditions, v.X('MG'): 0}, wks.phase_record_factory)
    assert not local_equilibrium(wks.get_composition_sets(), problem).converged
    grid = Grid(wks.phase_record_factory, {name: sample_phase_record(wks.phase_record_factory[name])
                                          for name in wks.phase_record_factory.keys()}).at([101325.0, 600.0])
    warm, cold = global_equilibrium(wks.get_composition_sets(), problem, grid), global_equilibrium([], problem, grid)
    assert warm.converged and cold.converged
    assert [cs.phase_record.phase_name for cs in warm.composition_sets] == ['FCC_A1']
    assert_allclose(warm.chemical_potentials, cold.chemical_potentials, rtol=1e-12)


@select_database("alzn_mey.tdb")
def test_refinement_and_candidates_meet_the_phase_local_conditions(load_database):
    """
    X(LIQUID, ZN) = 0.9 allows one liquid, above the hyperplane of the X(ZN) = 0.1 liquid raised by 1000 J/mol. The
    refinement of the X(ZN) = 0.1 liquid goes to it, and no candidate comes from a grid without phase-local conditions.
    """
    dbf = load_database()
    conditions = {v.N: 1, v.P: 101325, v.T: 1000, v.X('ZN'): 0.1}
    wks = Workspace(dbf, ['AL', 'ZN', 'VA'], ['LIQUID'], conditions)
    problem = equilibrium_problem({**conditions, v.X('LIQUID', 'ZN'): 0.9}, wks.phase_record_factory)
    chemical_potentials = np.squeeze(wks.eq.MU) + 1000
    compset = wks.get_composition_sets()[0]
    driving_force = refine(compset, problem, chemical_potentials)
    gm = calculate(dbf, ['AL', 'ZN', 'VA'], 'LIQUID', P=101325, T=1000, points=np.array([[0.1, 0.9]])).GM.squeeze()
    assert_allclose(compset.X, [0.1, 0.9], atol=1e-12)
    assert_allclose(driving_force, chemical_potentials @ [0.1, 0.9] - gm, rtol=1e-10)
    factory = wks.phase_record_factory
    grid = Grid(factory, {'LIQUID': sample_phase_record(factory['LIQUID'])}).at([101325.0, 1000.0])
    assert find_candidates([], problem, chemical_potentials, grid) == []


@select_database("Al-Fe_sundman2009.tdb")
def test_local_equilibrium_is_a_minimum_and_never_a_saddle_point(load_database):
    """
    Started from the disordered configuration of BCC_4SL at x(AL) = 0.25 and 300 K, where D03 ordering lowers the
    energy, the local equilibrium is ordered: the disordered configuration is a saddle point.
    """
    dbf = load_database()
    models = instantiate_models(dbf, ["AL", "FE", "VA"], ["BCC_4SL"])
    prf = PhaseRecordFactory(dbf, ["AL", "FE", "VA"], {v.P, v.T}, models)
    problem = equilibrium_problem({v.N: 1, v.P: 101325, v.T: 300, v.X("AL"): 0.25}, prf)
    compset = CompositionSet(prf["BCC_4SL"])
    # (AL, FE) on each of the four sublattices, then VA
    compset.update(np.array([0.25, 0.75] * 4 + [1.0]), 1.0, np.array([101325.0, 300.0]))
    result = local_equilibrium([compset], problem)
    assert result.converged
    sublattice_al = np.asarray(compset.dof[2:10:2])
    assert np.ptp(sublattice_al) > 0.5
    # No configuration of the phase near it is below the hyperplane
    trial = CompositionSet(compset.phase_record)
    trial.update(compset.dof[2:], 0.0, compset.dof[:2])
    assert refine(trial, problem, result.chemical_potentials) < 1e-5


@select_database("alzn_mey.tdb")
def test_find_candidates_finds_nothing_at_a_global_equilibrium(load_database):
    "At a global equilibrium, no configuration of any phase is below its hyperplane."
    dbf = load_database()
    wks, result = _solve(dbf, {v.N: 1, v.P: 101325, v.T: 650, v.X("ZN"): 0.8})
    assert len(result.composition_sets) == 2
    prf = wks.phase_record_factory
    grid = Grid(prf, {name: sample_phase_record(prf[name]) for name in prf.keys()}).at([101325.0, 650.0])
    assert find_candidates(result.composition_sets, result.problem, result.chemical_potentials, grid) == []


@select_database("alzn_mey.tdb")
def test_global_equilibrium_with_a_free_temperature_finds_candidates_at_the_solved_temperature(load_database):
    """
    The solidus of Al-30Zn (a fixed LIQUID with no amount and a free temperature) from a grid at 1000 K: the candidates
    are found at the solved temperature, so none is left there.
    """
    dbf = load_database()
    prf = PhaseRecordFactory(dbf, ["AL", "ZN", "VA"], {v.N, v.P, v.T}, instantiate_models(dbf, ["AL", "ZN", "VA"],
                                                                                         ["FCC_A1", "LIQUID"]))
    grid = Grid(prf, {name: sample_phase_record(prf[name]) for name in prf.keys()}).at([101325.0, 1000.0])
    liquid, fcc = CompositionSet(prf["LIQUID"]), CompositionSet(prf["FCC_A1"])
    liquid.update(np.array([0.7, 0.3]), 0.0, np.array([101325.0, 1000.0]))
    liquid.fixed = True
    fcc.update(np.array([0.7, 0.3, 1.0]), 1.0, np.array([101325.0, 1000.0]))
    problem = equilibrium_problem({v.N: 1, v.P: 101325, v.X("ZN"): 0.3}, prf)
    result = global_equilibrium([liquid, fcc], problem, grid)
    assert result.converged
    assert [compset.phase_record.phase_name for compset in result.composition_sets] == ["LIQUID", "FCC_A1"]
    solved = result.composition_sets[0].dof[:2]
    assert find_candidates(result.composition_sets, problem, result.chemical_potentials, grid.at(solved)) == []


@select_database("alzn_mey.tdb")
def test_sensitivities_to_conditions_equal_central_differences(load_database):
    "The sensitivities of a two-phase equilibrium to T and X(ZN) equal the central differences of the equilibria."
    dbf = load_database()
    conditions = {v.N: 1, v.P: 101325, v.T: 550, v.X("ZN"): 0.6}
    wks, result = _solve(dbf, conditions)
    sensitivities = result.sensitivities()
    for condition, step in ((v.T, 1e-3), (v.X("ZN"), 1e-6)):
        delta_mu, delta_statevars, delta_amounts, _ = sensitivities.of_condition(str(condition))
        shifted = [_solve(dbf, {**conditions, condition: conditions[condition] + sign * step})[1] for sign in (1, -1)]
        # In the two-phase field of a binary, the chemical potentials do not depend on X(ZN)
        assert_allclose(delta_mu, (shifted[0].chemical_potentials - shifted[1].chemical_potentials) / (2 * step),
                        rtol=1e-5, atol=1e-6)
        amounts = [np.array([cs.NP for cs in eq.composition_sets]) for eq in shifted]
        assert_allclose(delta_amounts, (amounts[0] - amounts[1]) / (2 * step), rtol=1e-4, atol=1e-8)


@select_database("alzn_mey.tdb")
def test_sensitivities_are_of_the_current_state_of_the_equilibrium(load_database):
    "The kept sensitivities of an equilibrium are computed again after its composition sets change."
    dbf = load_database()
    _, result = _solve(dbf, {v.N: 1, v.P: 101325, v.T: 550, v.X("ZN"): 0.6})
    sensitivities = result.sensitivities()
    assert result.sensitivities() is sensitivities
    result.composition_sets[0].NP *= 2
    assert result.sensitivities() is not sensitivities


@select_database("cumg_parameters.tdb")
def test_sensitivities_to_parameters_equal_central_differences(load_database):
    """
    The sensitivities of the chemical potentials and of the amounts of LAVES_C15 + LIQUID to the parameters equal the
    central differences.
    """
    dbf = load_database()
    parameters = {'VV0000': -33134.699474175846, 'VV0001': 7734.114029426941, 'VV0002': -13498.542175596054,
                  'VV0003': -26555.048975092268, 'VV0004': 20777.637577083482, 'VV0005': 41915.70425630003,
                  'VV0006': -34525.21964215504, 'VV0007': 95457.14639216446, 'VV0008': 21139.578967453144,
                  'VV0009': 19047.833726419598, 'VV0010': 20468.91829601273, 'VV0011': 19601.617855958328,
                  'VV0012': -4546.9325861738, 'VV0013': -1640.6354331231278, 'VV0014': -35682.950005357634}
    conditions = {v.N: 1, v.P: 101325, v.T: 1000, v.X('MG'): 0.4}

    def solve(parameters):
        wks = Workspace(dbf, ['CU', 'MG', 'VA'], ['LIQUID', 'LAVES_C15'], conditions, parameters=parameters)
        problem = equilibrium_problem(wks.conditions, wks.phase_record_factory)
        return wks, Equilibrium(wks.get_composition_sets(), problem, np.squeeze(wks.eq.MU), True)
    wks, result = solve(parameters)
    assert len(result.composition_sets) == 2
    delta_mu, _, delta_amounts, _ = parameter_sensitivities(result)
    names = [str(symbol) for symbol in wks.phase_record_factory.param_symbols]
    for name in ('VV0006', 'VV0013', 'VV0014'):
        idx = names.index(name)
        step = 1e-2
        shifted = [solve({**parameters, name: parameters[name] + sign * step})[1] for sign in (1, -1)]
        assert_allclose(delta_mu[:, idx], (shifted[0].chemical_potentials - shifted[1].chemical_potentials) / (2 * step),
                        rtol=1e-6)
        amounts = [np.array([compset.NP for compset in equilibrium.composition_sets]) for equilibrium in shifted]
        assert_allclose(delta_amounts[:, idx], (amounts[0] - amounts[1]) / (2 * step), rtol=1e-6, atol=1e-12)


@pytest.mark.filterwarnings("ignore:Type definitions using IF/THEN logic is not supported:UserWarning")
@select_database("Al-Fe-O_Lindwall2015.tdb")
def test_sensitivities_to_the_energy_of_an_absent_element_are_zero(load_database):
    """
    The energy of FeO in the ionic liquid does not change the equilibrium of Al-Fe without O, so the sensitivities of
    the chemical potentials, amounts and site fractions to it are zero.
    """
    dbf = load_database()
    temperature = 2000
    # GFEOLIQ of the database at the temperature
    parameters = {'GFEOLIQ': -137252 + 224.641 * temperature - 37.1815 * temperature * np.log(temperature)}
    wks = Workspace(dbf, ['AL', 'FE', 'O', 'VA'], ['IONIC_LIQ'],
                    {v.N: 1, v.P: 101325, v.T: temperature, v.X('O'): 0, v.X('AL'): 0.3}, parameters=parameters)
    problem = equilibrium_problem(wks.conditions, wks.phase_record_factory)
    result = Equilibrium(wks.get_composition_sets(), problem, np.squeeze(wks.eq.MU), True)
    delta_mu, _, delta_amounts, delta_site_fractions = parameter_sensitivities(result)
    assert_allclose(delta_mu, 0, atol=1e-9)
    assert_allclose(delta_amounts, 0, atol=1e-12)
    assert_allclose(delta_site_fractions[0], 0, atol=1e-12)


@select_database("alzn_mey.tdb")
def test_sensitivities_of_equivalent_conditions_follow_the_chain_rule(load_database):
    """
    With N(AL) and N(ZN) in place of N and X(ZN), dmu/dN(ZN) at fixed N(AL) is dmu/dX(ZN) dX(ZN)/dN(ZN), with
    dX(ZN)/dN(ZN) = (1 - X(ZN)) / N, because the chemical potentials do not depend on N.
    """
    dbf = load_database()
    by_fraction = _solve(dbf, {v.N: 1, v.P: 101325, v.T: 600, v.X("ZN"): 0.5})[1]
    by_amounts = _solve(dbf, {v.Moles("AL"): 0.5, v.Moles("ZN"): 0.5, v.P: 101325, v.T: 600})[1]
    of_fraction = by_fraction.sensitivities().of_condition(str(v.X("ZN")))[0]
    of_amount = by_amounts.sensitivities().of_condition(str(v.Moles("ZN")))[0]
    assert_allclose(of_amount, of_fraction * (1 - 0.5) / 1, rtol=1e-8)


@select_database("cumg.tdb")
def test_sensitivities_are_nan_only_for_properties_that_the_equilibrium_does_not_determine(load_database):
    """
    On the boundary of the line compound CUMG2 with HCP_A3 at a fixed X(MG), the equilibrium does not determine T or the
    chemical potentials, but it determines the composition and the amount of CUMG2.
    """
    dbf = load_database()
    wks = Workspace(dbf, ["CU", "MG", "VA"], ["CUMG2", "HCP_A3"], {v.N: 1, v.P: 101325, v.T: 600, v.X("MG"): 0.8})
    compsets = wks.get_composition_sets()
    for compset in compsets:
        compset.fixed = compset.phase_record.phase_name == "HCP_A3"
        compset.NP = 0.0 if compset.fixed else 1.0
    chemical_potentials = np.squeeze(wks.get("MU(CU)", "MU(MG)"))
    conditions = {v.N: 1, v.P: 101325, v.X("MG"): 2 / 3}
    derivatives = [JanssonDerivative(prop, v.N).compute_property(compsets, conditions, chemical_potentials)
                   for prop in ("T", "MU(MG)", "X(CUMG2,MG)", "NP(CUMG2)")]
    assert np.all(np.isnan(derivatives[:2]))
    assert_allclose(derivatives[2:], [0, 1], atol=1e-12)


class CuMgLiquidSource:
    """
    A phase record source of the Cu-Mg liquid of cumg.tdb from 923 K to 1358 K, compiled with symengine from its
    formula, without a Model.
    """
    nonvacant_elements = ["CU", "MG"]
    state_variables = [v.P, v.T]

    def __init__(self):
        self.parameters = np.zeros(0)
        self._site_fractions = [v.SiteFraction("LIQUID", 0, "CU"), v.SiteFraction("LIQUID", 0, "MG")]
        cu, mg = self._site_fractions
        T, ln = v.T, symengine.log
        ghsercu = -7770.458 + 130.485403*T - 24.112392*T*ln(T) - .00265684*T**2 + 1.29223E-07*T**3 + 52478/T
        ghsermg = -14130.185 + 204.718543*T - 34.3088*T*ln(T) + 1.038192E+28*T**(-9)
        liquid_cu = 12964.84 - 9.510243*T - 5.83932E-21*T**7 + ghsercu
        liquid_mg = 8690.32 - 9.39216*T - 1.03819E+28*T**(-9) + ghsermg
        excess = cu * mg * ((-36984.00 + 4.75612*T) + (-8191.29) * (cu - mg))
        self._energy = cu * liquid_cu + mg * liquid_mg + 8.3145 * T * (cu * ln(cu) + mg * ln(mg)) + excess
        self._moles = [cu, mg]

    def site_fractions(self, phase_name):
        return self._site_fractions

    def functions(self, phase_name, name, order):
        inputs = [v.P, v.T] + self._site_fractions
        outputs = {"G": [self._energy], "GM": [self._energy], "moles": self._moles, "X": self._moles,
                   "constraints": [sum(self._site_fractions) - 1]}[name]
        if order == 2 and name in ("moles", "X"):
            return None
        for _ in range(order):
            outputs = [expr.diff(variable) for expr in outputs for variable in inputs]
        return symengine.lambdify(inputs, [outputs], backend='llvm'), len(outputs)


@select_database("cumg.tdb")
def test_a_source_without_a_model_gives_the_equilibrium_of_the_factory(load_database):
    "The liquid from a formula (CuMgLiquidSource) has the equilibrium of the liquid from the database (PhaseRecordFactory)."
    dbf = load_database()
    record = SourcePhaseRecord(CuMgLiquidSource(), "LIQUID")
    factory = PhaseRecordFactory(dbf, ["CU", "MG"], {v.P, v.T}, instantiate_models(dbf, ["CU", "MG"], ["LIQUID"]))
    # X(MG) = 0.4 and N = 1 at 1000 K
    problem = EquilibriumProblem(2, np.array([[0.0, 1.0]]), np.array([0.4]), np.ones((1, 2)), np.array([1.0]),
                                 np.zeros((0, 2)), np.zeros(0), ("X_MG", "N", "P", "T"), np.zeros(0, dtype=np.int32), np.zeros(0),
                                 np.zeros(0, dtype=np.int32), np.array([0, 1], dtype=np.int32),
                                 np.array([101325.0, 1000.0]), 1.0)
    results = []
    for phase_record in (record, factory["LIQUID"]):
        grid = Grid({"LIQUID": phase_record}, {"LIQUID": sample_phase_record(phase_record)}).at([101325.0, 1000.0])
        results.append(global_equilibrium([], problem, grid))
    assert all(result.converged for result in results)
    assert_allclose(results[0].chemical_potentials, results[1].chemical_potentials, rtol=1e-10)


@select_database("alzn_mey.tdb")
def test_equilibria_do_not_depend_on_history_or_threads(load_database):
    "The equilibria of a grid group are bit-identical alone, after other calculations and on several threads."
    dbf = load_database()
    wks = Workspace(dbf, ["AL", "ZN", "VA"], ["FCC_A1", "HCP_A3", "LIQUID"], {v.N: 1, v.P: 101325, v.T: 600, v.X("ZN"): 0.1})
    prf = wks.phase_record_factory
    grid = Grid(prf, {name: sample_phase_record(prf[name]) for name in prf.keys()}).at([101325.0, 600.0])
    problems = [equilibrium_problem({v.N: 1, v.P: 101325, v.T: 600, v.X("ZN"): x}, prf) for x in (0.1, 0.45, 0.8, 0.95)]

    def state(result):
        return [(cs.phase_record.phase_name, cs.NP, tuple(cs.dof)) for cs in result.composition_sets], \
            tuple(result.chemical_potentials)
    alone = [state(global_equilibrium([], problem, grid)) for problem in problems]
    after_others = [state(result) for result in global_equilibria(problems[::-1], grid)][::-1]
    threaded = [None] * len(problems)

    def work(idx):
        threaded[idx] = state(global_equilibrium([], problems[idx], grid))
    threads = [threading.Thread(target=work, args=(idx,)) for idx in range(len(problems))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert alone == after_others == threaded


@select_database("alzn_mey.tdb")
def test_an_equilibrium_made_again_from_its_record_has_the_same_properties_and_sensitivities(load_database):
    "Conditions, chemical potentials and composition sets (phase, amount, site fractions) make the equilibrium again."
    dbf = load_database()
    conditions = {v.N: 1, v.P: 101325, v.T: 600, v.X("ZN"): 0.9}
    wks, result = _solve(dbf, conditions)
    record = ({key: float(np.squeeze(value)) for key, value in wks.conditions.items()}, np.array(result.chemical_potentials),
              [(cs.phase_record.phase_name, cs.NP, np.array(cs.dof[2:])) for cs in result.composition_sets])
    stored_conditions, stored_mu, stored_compsets = record
    compsets = []
    for name, amount, site_fractions in stored_compsets:
        compset = CompositionSet(wks.phase_record_factory[name])
        compset.update(site_fractions, amount, np.array([stored_conditions[v.P], stored_conditions[v.T]], dtype=float))
        compsets.append(compset)
    bound = Equilibrium(compsets, equilibrium_problem(stored_conditions, wks.phase_record_factory), stored_mu, True)
    for name in ("GM", "HM", "X(HCP_A3,ZN)"):
        prop = as_property(name)
        assert np.array_equal(prop.compute_property(compsets, stored_conditions, stored_mu),
                              prop.compute_property(result.composition_sets, stored_conditions, result.chemical_potentials))
    current = result.sensitivities().of_condition(str(v.T))
    again = bound.sensitivities().of_condition(str(v.T))
    for a, b in zip(current[:3], again[:3]):
        assert np.array_equal(a, b)


@select_database("alzn_mey.tdb")
def test_grid_arrays_follow_the_configurations_of_each_phase(load_database):
    """
    The rows of each phase (phase_slices) of the arrays of a Grid have its configurations, their mole fractions and
    their energies, after one fictitious point for each element.
    """
    dbf = load_database()
    factory = PhaseRecordFactory(dbf, ['AL', 'ZN', 'VA'], [v.P, v.T], instantiate_models(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1', 'LIQUID']))
    configurations = {name: sample_phase_record(factory[name]) for name in ['FCC_A1', 'LIQUID']}
    grid = Grid(factory, configurations).at([101325.0, 600.0])
    assert grid.phase_name(0) == grid.phase_name(1) == ''
    for name, points in configurations.items():
        rows = grid.phase_slices[name]
        record = factory[name]
        assert grid.phase_name(rows.start) == grid.phase_name(rows.stop - 1) == name
        assert_allclose(grid.site_fractions[rows, :record.phase_dof], points)
        compositions = np.zeros((points.shape[0], 2))
        record.mole_fractions_2d(compositions, np.hstack([np.tile([101325.0, 600.0], (points.shape[0], 1)), points]))
        assert_allclose(grid.compositions[rows], compositions)
        assert_allclose(grid.energies[rows], record.molar_energies(np.array([101325.0, 600.0]), np.ascontiguousarray(points)))


@select_database("alzn_mey.tdb")
def test_starting_grid_follows_explicit_points_changed_in_place(load_database):
    "Explicit points that the caller changes in place give the next starting grid their compositions and energies."
    dbf = load_database()
    points = np.array([[0.4, 0.6], [0.8, 0.2]])
    wks = Workspace(dbf, ['AL', 'ZN', 'VA'], ['LIQUID'], {v.N: 1, v.P: 101325, v.T: 1000, v.X('ZN'): 0.4},
                    calc_opts={'points': points})
    grid = lambda: starting_grids(wks.phase_record_factory, wks.phases, wks.conditions, wks.calc_opts.unwrap())[0, 0]
    grid()
    points[0] = [0.65, 0.35]
    expected = Grid(wks.phase_record_factory, {'LIQUID': points}).at([101325.0, 1000.0])
    np.testing.assert_array_equal(grid().compositions, expected.compositions)
    np.testing.assert_array_equal(grid().energies, expected.energies)


@select_database("alcrni.tdb")
def test_an_equilibrium_problem_after_pickling_gives_the_same_equilibrium(load_database):
    "A problem with an absent element and a phase-local condition gives the same equilibrium after a pickle round trip."
    dbf = load_database()
    conditions = {v.N: 1, v.P: 101325, v.T: 1273, v.X('AL'): 0.2, v.X('CR'): 0, v.X('L12_FCC', 'AL'): 0.22}
    phases = ['L12_FCC', 'BCC_A2']
    factory = PhaseRecordFactory(dbf, ['AL', 'CR', 'NI', 'VA'], [v.P, v.T], instantiate_models(dbf, ['AL', 'CR', 'NI', 'VA'], phases))
    problem = equilibrium_problem(conditions, factory)
    assert len(problem.absent_element_indices) == 1 and 'L12_FCC' in problem.phases
    grid = Grid(factory, {name: sample_phase_record(factory[name], problem.phases.get(name)) for name in phases})
    grid = grid.at([101325.0, 1273.0])
    results = [global_equilibrium([], p, grid) for p in (problem, pickle.loads(pickle.dumps(problem)))]
    assert all(result.converged for result in results)
    np.testing.assert_array_equal(results[0].chemical_potentials, results[1].chemical_potentials)


@select_database("cumg_parameters.tdb")
def test_parameters_written_into_a_shared_phase_record_factory_reach_the_next_equilibrium(load_database):
    """
    Parameter values written into a phase record factory that Workspaces share, as ESPEI does, give the equilibrium of a
    new factory with those values, also after an equilibrium at other values with the same grid. Each Workspace
    evaluates its properties with its own parameters.
    """
    dbf = load_database()
    conditions = {v.N: 1, v.P: 101325, v.T: 1000, v.X('MG'): 0.4}
    phases = ['LIQUID', 'LAVES_C15']
    first = Workspace(dbf, ['CU', 'MG', 'VA'], phases, conditions, parameters={'VV0006': -39591.3})
    shared = first.phase_record_factory
    first.get('GM')
    energies = [compset.energy for compset in first.get_composition_sets()]
    second = Workspace(dbf, ['CU', 'MG', 'VA'], phases, conditions, parameters={'VV0006': -30000.0},
                       models=first.models, phase_record_factory=shared)
    fresh = Workspace(dbf, ['CU', 'MG', 'VA'], phases, conditions, parameters={'VV0006': -30000.0})
    assert second.get('GM') == fresh.get('GM')
    assert second.get('GM') != first.get('GM')
    assert_allclose(first.get('GM'), first.eq.GM, rtol=1e-12)
    assert [compset.energy for compset in first.get_composition_sets()] == energies



@select_database("alzn_mey.tdb")
def test_sensitivities_to_a_named_condition(load_database):
    """
    of_condition gives the changes for a unit change of the value of the named condition: MU(ZN2) = 2 MU(ZN), so a unit
    change of MU(ZN2) changes MU(ZN) by 1/2.
    """
    dbf = load_database()
    zn2 = v.Component('ZN2', {'ZN': 2})
    conditions = {v.N: 1, v.P: 101325, v.T: 900, v.MU(zn2): -107240.0}
    wks = Workspace(dbf, ['AL', zn2, 'VA'], ['FCC_A1', 'HCP_A3', 'LIQUID'], conditions)
    problem = equilibrium_problem(conditions, wks.phase_record_factory)
    sensitivities = Equilibrium(wks.get_composition_sets(), problem, np.squeeze(wks.eq.MU), True).sensitivities()
    assert sensitivities.of_condition(str(v.MU(zn2)))[0][1] == 0.5


@select_database("alzn_mey.tdb")
def test_problems_with_potentials_of_other_compounds_share_a_grid(load_database):
    """
    Problems that fix the chemical potentials of other compounds give their own global equilibria from one grid, also
    together in either order.
    """
    dbf = load_database()
    alzn, alzn3 = v.Component('A', {'AL': 1, 'ZN': 1}), v.Component('Z', {'AL': 1, 'ZN': 3})
    wks = Workspace(dbf, [alzn, alzn3, 'VA'], list(dbf.phases), {v.N: 1, v.P: 101325, v.T: 600, v.X(alzn): 0.5})
    factory = wks.phase_record_factory
    grid = Grid(factory, {name: sample_phase_record(factory[name]) for name in factory.keys()}).at([101325.0, 600.0])
    problems = [equilibrium_problem({v.N: 1, v.P: 101325, v.T: 600, v.MU(alzn): -60000}, factory),
                equilibrium_problem({v.N: 1, v.P: 101325, v.T: 600, v.MU(alzn3): -130000}, factory)]
    separate = [global_equilibrium([], problem, grid) for problem in problems]
    assert all(result.converged for result in separate)
    for together in (global_equilibria(problems, grid), global_equilibria(problems[::-1], grid)[::-1]):
        for result, expected in zip(together, separate):
            assert result.converged
            assert_allclose(result.chemical_potentials, expected.chemical_potentials, rtol=1e-12)


@select_database("alcrni.tdb")
def test_global_equilibrium_of_conditions_that_fix_a_negative_mole_fraction(load_database):
    "X(AL) + X(CR) > 1 in Al-Cr-Ni fixes a negative X(NI), so the global equilibrium has no composition sets and NaN."
    dbf = load_database()
    phases = ['LIQUID', 'FCC_A1', 'B2']
    factory = PhaseRecordFactory(dbf, ['AL', 'CR', 'NI', 'VA'], [v.P, v.T], instantiate_models(dbf, ['AL', 'CR', 'NI', 'VA'], phases))
    problem = equilibrium_problem({v.N: 1, v.P: 101325, v.T: 1373, v.X('AL'): 0.49, v.X('CR'): 0.53}, factory)
    grid = Grid(factory, {name: sample_phase_record(factory[name]) for name in phases}).at([101325.0, 1373.0])
    result = global_equilibrium([], problem, grid)
    assert not result.converged and result.composition_sets == []
    assert np.all(np.isnan(result.chemical_potentials))
