"""
The equilibrium test module verifies that the Equilibrium class produces the
correct solution for thermodynamic equilibrium.
"""

import warnings
import os
import pytest
from importlib.resources import files
from symengine import Symbol
from numpy.testing import assert_allclose
import numpy as np
from pycalphad import Database, Model, Workspace, calculate, equilibrium, EquilibriumError, ConditionError
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.minimizer import local_equilibrium
from pycalphad.core.sampling import sample_phase_record
from pycalphad.core.utils import get_state_variables, instantiate_models
import pycalphad.variables as v
from pycalphad.tests.fixtures import load_database, select_database
import pycalphad.tests.databases

warnings.simplefilter("always", UserWarning) # so we can test warnings


@pytest.mark.solver
@select_database("rose.tdb")
def test_rose_nine(load_database):
    "Nine-component rose diagram point equilibrium calculation."
    dbf = load_database()
    my_phases_rose = ['TEST']
    comps = ['H', 'HE', 'LI', 'BE', 'B', 'C', 'N', 'O', 'F']
    conds = dict({v.T: 1000, v.P: 101325, v.N: 1})
    for comp in comps[:-1]:
        conds[v.X(comp)] = 1.0/float(len(comps))
    eqx = equilibrium(dbf, comps, my_phases_rose, conds, verbose=True)
    assert_allclose(eqx.GM.values.flat[0], -5.8351e3, atol=0.1)


@pytest.mark.solver
@select_database("alfe.tdb")
def test_eq_binary(load_database):
    "Binary phase diagram point equilibrium calculation with magnetism."
    dbf = load_database()
    my_phases = ['LIQUID', 'FCC_A1', 'HCP_A3', 'AL5FE2',
                 'AL2FE', 'AL13FE4', 'AL5FE4']
    comps = ['AL', 'FE', 'VA']
    conds = {v.T: 1400, v.P: 101325, v.N: 1, v.X('AL'): 0.55}
    eqx = equilibrium(dbf, comps, my_phases, conds, verbose=True)
    assert_allclose(eqx.GM.values.flat[0], -9.608807e4)


@select_database("alfe.tdb")
def test_phase_records_passed_to_equilibrium(load_database):
    "Pre-built phase records can be passed to equilibrium."
    dbf = load_database()
    my_phases = ['LIQUID', 'FCC_A1', 'HCP_A3', 'AL5FE2', 'AL2FE', 'AL13FE4', 'AL5FE4']
    comps = ['AL', 'FE', 'VA']
    conds = {v.T: 1400, v.P: 101325, v.N: 1.0, v.X('AL'): 0.55}

    models = instantiate_models(dbf, comps, my_phases)
    phase_records = PhaseRecordFactory(dbf, comps, sorted(conds.keys(), key=str), models)

    # With models passed
    eqx = equilibrium(dbf, comps, my_phases, conds, verbose=True, model=models, phase_records=phase_records)
    assert_allclose(eqx.GM.values.flat[0], -9.608807e4)


@pytest.mark.solver
@select_database("alfe.tdb")
def test_eq_single_phase(load_database):
    "Equilibrium energy should be the same as for a single phase with no miscibility gaps."
    dbf = load_database()
    res = calculate(dbf, ['AL', 'FE'], 'LIQUID', T=[1400, 2500], P=101325,
                    points={'LIQUID': [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7],
                                       [0.7, 0.3], [0.8, 0.2]]})
    eq = equilibrium(dbf, ['AL', 'FE'], 'LIQUID',
                     {v.T: [1400, 2500], v.P: 101325, v.N: 1,
                      v.X('AL'): [0.1, 0.2, 0.3, 0.7, 0.8]}, verbose=True)
    assert_allclose(np.squeeze(eq.GM), np.squeeze(res.GM), atol=0.1)


@select_database("alnipt.tdb")
def test_eq_b2_without_all_comps(load_database):
    """
    All-vacancy endmembers are correctly excluded from the computation when fewer than
    all components in a Database are selected for the calculation.
    """
    dbf = load_database()
    equilibrium(dbf, ['AL', 'NI', 'VA'], 'BCC_B2', {v.X('NI'): 0.4, v.P: 101325, v.N: 1, v.T: 1200},
                verbose=True)


@select_database("alfe.tdb")
def test_eq_underdetermined_comps(load_database):
    """
    The number of composition conditions should yield exactly one dependent component.
    This is the underdetermined case.
    """
    dbf = load_database()
    with pytest.raises(ValueError):
        equilibrium(dbf, ['AL', 'FE'], 'LIQUID', {v.T: 2000, v.P: 101325, v.N: 1})


@select_database("alfe.tdb")
def test_eq_overdetermined_comps(load_database):
    """
    The number of composition conditions should yield exactly one dependent component.
    This is the overdetermined case.
    """
    dbf = load_database()
    with pytest.raises(ValueError):
        equilibrium(dbf, ['AL', 'FE'], 'LIQUID', {v.T: 2000, v.P: 101325, v.N: 1,
                                                  v.X('FE'): 0.2, v.X('AL'): 0.8})

@pytest.mark.solver
@select_database("alfe.tdb")
def test_dilute_condition(load_database):
    """
    'Zero' and dilute composition conditions are correctly handled.
    """
    dbf = load_database()
    # if exactly zero is specified as composition, we do not warn about dilute composition
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        eq = equilibrium(dbf, ['AL', 'FE', 'VA'], 'FCC_A1', {v.T: 1300, v.P: 101325, v.N: 1, v.X('AL'): 0}, verbose=True)
    assert_allclose(np.squeeze(eq.GM.values), -64415.84, atol=0.1)
    # if the user specifies a small (but nonzero) value below the supported limit, then we warn
    with pytest.warns(UserWarning, match='Some specified compositions are below the minimum allowed composition'):
        eq = equilibrium(dbf, ['AL', 'FE', 'VA'], 'FCC_A1', {v.T: 1300, v.P: 101325, v.N: 1, v.X('AL'): 1e-12}, verbose=True)
    assert_allclose(np.squeeze(eq.GM.values), -64415.841)
    assert_allclose(np.squeeze(eq.MU.values), [-385499.682936,  -64415.837878], atol=1.0)


@pytest.mark.solver
@select_database("alfe.tdb")
def test_eq_illcond_hessian(load_database):
    """
    Check equilibrium of a system with an ill-conditioned Hessian.
    This is difficult to reproduce so we only include some known examples here (gh-23).
    """
    dbf = load_database()
    # This set of conditions is known to trigger the issue
    eq = equilibrium(dbf, ['AL', 'FE', 'VA'], 'LIQUID',
                     {v.X('FE'): 0.73999999999999999, v.T: 401.5625, v.P: 1e5, v.N: 1})
    assert_allclose(np.squeeze(eq.GM.values), -16507.22325998)
    # chemical potentials were checked in TC and accurate to 1 J/mol
    # pycalphad values used for more significant figures
    # once again, py33 converges to a slightly different value versus every other python
    assert_allclose(np.squeeze(eq.MU.values), [-55611.954141,  -2767.72322], atol=0.1)


@pytest.mark.solver
@select_database("alfe.tdb")
def test_eq_illcond_magnetic_hessian(load_database):
    """
    Check equilibrium of a system with an ill-conditioned Hessian due to magnetism (Tc->0).
    This is difficult to reproduce so we only include some known examples here.
    """
    dbf = load_database()
    # This set of conditions is known to trigger the issue
    eq = equilibrium(dbf, ['AL', 'FE', 'VA'], ['FCC_A1', 'AL13FE4'],
                     {v.X('AL'): 0.8, v.T: 300, v.P: 1e5, v.N: 1}, verbose=True)
    assert_allclose(np.squeeze(eq.GM.values), -31414.46677)
    # These chemical potentials have a strong dependence on MIN_SITE_FRACTION
    # Smaller values tend to shift the potentials +- 1 J/mol
    # Numbers below based on MIN_SITE_FRACTION=1e-12 (TC's default setting)
    assert_allclose(np.squeeze(eq.MU.values), [-8490.140, -123111.773], rtol=1e-4)


@select_database("alfe.tdb")
def test_eq_composition_cond_sorting(load_database):
    """
    Composition conditions are correctly constructed when the dependent component does not
    come last in alphabetical order (gh-21).
    """
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'FE'], 'LIQUID',
                     {v.T: 2000, v.P: 101325, v.N: 1, v.X('FE'): 0.2})
    # Values computed by Thermo-Calc
    tc_energy = -143913.3
    tc_mu_fe = -184306.01
    tc_mu_al = -133815.12
    assert_allclose(np.squeeze(eq.GM.values), tc_energy)
    assert_allclose(np.squeeze(eq.MU.values), [tc_mu_al, tc_mu_fe], rtol=1e-6)


@select_database("alfe.tdb")
def test_eq_output_property(load_database):
    """
    Extra properties can be specified to `equilibrium`.
    """
    dbf = load_database()
    equilibrium(dbf, ['AL', 'FE', 'VA'], ['LIQUID', 'B2_BCC'],
                {v.X('AL'): 0.25, v.T: (300, 2000, 500), v.P: 101325, v.N: 1},
                output=['heat_capacity', 'degree_of_ordering'])


@select_database("alfe.tdb")
def test_eq_on_endmember(load_database):
    """
    When the composition condition is right on top of an end-member
    the convex hull is still correctly constructed (gh-28).
    """
    dbf = load_database()
    equilibrium(dbf, ['AL', 'FE', 'VA'], ['LIQUID', 'B2_BCC'],
                {v.X('AL'): [0.4, 0.5, 0.6], v.T: [300, 600], v.P: 101325, v.N: 1}, verbose=True)


@pytest.mark.solver
@select_database("alnifcc4sl.tdb")
def test_eq_four_sublattice(load_database):
    """
    Balancing mass in a multi-sublattice phase in a single-phase configuration.
    """
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'NI', 'VA'], 'FCC_L12',
                     {v.T: 1073, v.X('NI'): 0.7601, v.P: 101325, v.N: 1})
    assert_allclose(np.squeeze(eq.X.sel(vertex=0).values), [1-.7601, .7601])
    # Not a strict equality here because we can't yet reach TC's value of -87260.6
    assert eq.GM.values < -87256.3


@select_database("alnifcc4sl.tdb")
def test_eq_missing_component(load_database):
    """
    Specifying a non-existent component raises an error.
    """
    dbf = load_database()
    # No Co or Cr in this database ; Co component specification should cause failure
    with pytest.raises(EquilibriumError):
        equilibrium(dbf, ['AL', 'CO', 'CR', 'VA'], ['LIQUID'],
                    {v.T: 1523, v.X('AL'): 0.88811111111111107,
                     v.X('CO'): 0.11188888888888888, v.P: 101325, v.N: 1})


@select_database("alnifcc4sl.tdb")
def test_eq_missing_component(load_database):
    """
    Specifying a condition involving a non-existent component raises an error.
    """
    dbf = load_database()
    # No Co or Cr in this database ; Co condition specification should cause failure
    with pytest.raises(ConditionError):
        equilibrium(dbf, ['AL', 'NI', 'VA'], ['LIQUID'],
                    {v.T: 1523, v.X('AL'): 0.88811111111111107,
                     v.X('CO'): 0.11188888888888888, v.P: 101325, v.N: 1})


@pytest.mark.solver
@select_database("alcocrni.tdb")
def test_eq_ternary_edge_case_mass(load_database):
    """
    Equilibrium along an edge of composition space will still balance mass.
    """
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'CO', 'CR', 'VA'], ['L12_FCC', 'BCC_B2', 'LIQUID'],
                     {v.T: 1523, v.X('AL'): 0.8881111111,
                      v.X('CO'): 0.1118888888, v.P: 101325, v.N: 1}, verbose=True)
    mass_error = np.nansum(np.squeeze(eq.NP * eq.X), axis=-2) - \
                 [0.8881111111, 0.1118888888, 1e-10]
    assert_allclose(eq.GM.values, -97913.542)  # from Thermo-Calc 2017b
    result_chempots = eq.MU.values.flatten()
    assert_allclose(result_chempots[:2], [-86994.575, -184582.17], atol=0.1)  # from Thermo-Calc 2017b
    assert result_chempots[2] < -300000  # Estimated
    assert np.all(np.abs(mass_error) < 1.5e-10)


@pytest.mark.solver
@select_database("alcocrni.tdb")
def test_eq_ternary_inside_mass(load_database):
    """
    Equilibrium in interior of composition space will still balance mass.
    """
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'CO', 'CR', 'VA'], ['L12_FCC', 'BCC_B2', 'LIQUID'],
                     {v.T: 1523, v.X('AL'): 0.44455555555555554,
                      v.X('CO'): 0.22277777777777777, v.P: 101325, v.N: 1}, verbose=True)
    assert_allclose(eq.GM.values, -105871.54, atol=0.1)  # Thermo-Calc: -105871.54
    # Thermo-Calc: [-104653.83, -142595.49, -82905.784]
    assert_allclose(eq.MU.values.flatten(), [-104653.83, -142595.49, -82905.784], atol=0.1)


@pytest.mark.solver
@select_database("alcocrni.tdb")
def test_eq_ternary_edge_misc_gap(load_database):
    """
    Equilibrium at edge of miscibility gap will still balance mass.
    """
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'CO', 'CR', 'VA'], ['L12_FCC', 'BCC_B2', 'LIQUID'],
                     {v.T: 1523, v.X('AL'): 0.33366666666666667,
                      v.X('CO'): 0.44455555555555554, v.P: 101325, v.N: 1}, verbose=True)
    mass_error = np.nansum(np.squeeze(eq.NP * eq.X), axis=-2) - \
                 [0.33366666666666667, 0.44455555555555554, 0.22177777777777785]
    assert np.all(np.abs(mass_error) < 0.001)


@pytest.mark.solver
@select_database("issue43.tdb")
def test_eq_issue43_chempots_misc_gap(load_database):
    """
    Equilibrium for complex ternary miscibility gap (gh-43).
    """
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'NI', 'CR', 'VA'], 'GAMMA_PRIME',
                     {v.X('AL'): .1246, v.X('CR'): 1e-9, v.T: 1273, v.P: 101325, v.N: 1},
                     verbose=True)
    chempots = np.array([-206144.57, -272150.79, -64253.652])
    assert_allclose(np.nansum(np.squeeze(eq.NP * eq.X), axis=-2), [0.1246, 1e-9, 1-(.1246+1e-9)], rtol=3e-5)
    assert_allclose(np.squeeze(eq.MU.values), chempots, rtol=1e-5)
    assert_allclose(np.squeeze(eq.GM.values), -81933.259)


@pytest.mark.solver
@select_database("issue43.tdb")
def test_eq_issue43_chempots_tricky_potentials(load_database):
    """
    Ternary equilibrium with difficult convergence for chemical potentials (gh-43).
    """
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'NI', 'CR', 'VA'], ['FCC_A1', 'GAMMA_PRIME'],
                     {v.X('AL'): .1246, v.X('CR'): 0.6, v.T: 1273, v.P: 101325, v.N: 1},
                     verbose=True)
    chempots = np.array([-135620.9960449, -47269.29002414, -92304.23688281])
    assert_allclose(eq.GM.values, -70680.53695)
    assert_allclose(np.squeeze(eq.MU.values), chempots)


@pytest.mark.solver
@select_database("alni_dupin_2001.tdb")
def test_eq_large_vacancy_hessian(load_database):
    """
    Vacancy contribution to phase matrix must be included to get the correct answer.
    """
    dbf = load_database()
    comps = ['AL', 'NI', 'VA']
    phases = ['BCC_B2']
    eq = equilibrium(dbf, comps, phases, {v.P: 101325, v.T: 1804, v.N: 1, v.X('AL'): 0.4798})
    assert_allclose(eq.GM.values, -154338.129)
    assert_allclose(eq.MU.values.flatten(), [-167636.23822714, -142072.78317111])
    assert_allclose(eq.X.sel(vertex=0).values.flatten(), [0.4798, 0.5202])


@pytest.mark.solver
@select_database("alni_tough_chempot.tdb")
def test_eq_stoichiometric_phase_in_binary(load_database):
    """
    A stoichiometric phase in a binary system should converge.

    As of PyCalphad 0.11, this test relied on the behavior that we converge within
    the solver to a single phase (AL3NI5 - which is the correct answer), but we didn't
    converge with respect to global min (because it kept adding another phase with
    driving force that were below the (meaningless) chemical potentials and
    eventually the global min loop would fail and return the single phase solution.
    """
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'NI', 'VA'], list(dbf.phases.keys()),
                     {v.P: 101325, v.N: 1, v.T: 780, v.X('NI'): 0.625}, verbose=True)
    # GM = -84676.46413558903
    # Chempots are meaningless, i.e. as of 0.11 we get something like [-59771.62174277 -99619.36957128]
    # Proper chemical potentials on the Al-rich side of the stoichiometric phase are:
    # [-130391.1791948, -57247.63510006] and the Ni-rich side: [-138436.02031521, -52420.73042782]
    assert eq.Phase.values.squeeze().tolist() == ["AL3NI5", "", ""]
    assert_allclose(eq.GM, -84676.46413558903)
    # The chemical potentials of the stoichiometric phase alone are not unique, but no other phase may be stable
    assert -138436.021 <= eq.MU.values.squeeze()[0] <= -130391.179

def test_eq_issue62_last_component_not_va():
    """
    VA is not last when components are sorted alphabetically.
    """
    test_tdb = """
    ELEMENT VA   VACUUM                    0.0000E+00  0.0000E+00  0.0000E+00!
    ELEMENT AL   FCC_A1                    2.6982E+01  4.5773E+03  2.8322E+01!
    ELEMENT CO   HCP_A3                    5.8933E+01  4.7656E+03  3.0040E+00!
    ELEMENT CR   BCC_A2                    5.1996E+01  4.0500E+03  2.3560E+01!
    ELEMENT W    BCC_A2                    1.8385E+02  4.9700E+03  3.2620E+01!
    PHASE FCC_A1  %  2 1   1 !
    CONSTITUENT FCC_A1  :AL,CO,CR,W : VA% :  !
    """
    equilibrium(Database(test_tdb), ['AL', 'CO', 'CR', 'W', 'VA'], ['FCC_A1'],
                {"T": 1248, "P": 101325, v.N: 1, v.X("AL"): 0.081, v.X("CR"): 0.020, v.X("W"): 0.094})


@select_database("alfe.tdb")
def test_eq_avoid_phase_cycling(load_database):
    """
    Converge without getting stuck in an add/remove phase cycle.
    """
    dbf = load_database()
    # This set of conditions is known to trigger the issue
    my_phases_alfe = ['LIQUID', 'B2_BCC', 'FCC_A1', 'HCP_A3', 'AL5FE2', 'AL2FE', 'AL13FE4', 'AL5FE4']
    equilibrium(dbf, ['AL', 'FE', 'VA'], my_phases_alfe, {v.X('AL'): 0.44,
                                                          v.T: 1600, v.P: 101325, v.N: 1}, verbose=True)


@pytest.mark.solver
@select_database("alfe.tdb")
def test_eq_issue76_dilute_potentials(load_database):
    """
    Convergence for two-phase mixtures at dilute composition (gh-76).
    """
    dbf = load_database()
    my_phases = ['LIQUID', 'FCC_A1']
    Tvector = np.arange(900.0, 950.0, 1.0)
    eq = equilibrium(dbf, ['AL', 'FE', 'VA'], my_phases,
                     {v.X('FE'): 1.5e-3, v.T: Tvector, v.P: 101325, v.N: 1}, verbose=True)
    # Spot check at one temperature, plus monotonic decrease of chemical potential
    np.testing.assert_allclose(eq.GM.sel(T=930, P=101325).values, -37799.510894)
    assert np.all(np.diff(eq.MU.sel(component='FE').values <= 0))


@select_database("alfe.tdb")
def test_eq_model_phase_name(load_database):
    """
    Phase name is set in PhaseRecord when using Model-based JIT compilation.
    """
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'FE', 'VA'], 'LIQUID',
                     {v.X('FE'): 0.3, v.T: 1000, v.P: 101325, v.N: 1}, model=Model)
    assert eq.Phase.sel(vertex=0).isel(T=0, P=0, X_FE=0) == 'LIQUID'


@select_database("alfe.tdb")
def test_unused_equilibrium_kwarg_warns(load_database):
    "Check that an unused keyword argument raises a warning"
    dbf = load_database()
    with pytest.warns(UserWarning, match='The following equilibrium keyword arguments were passed, but unused'):
        equilibrium(dbf, ['AL', 'FE', 'VA'], 'FCC_A1', {v.T: 1300, v.P: 101325, v.N: 1, v.X('AL'): 0}, unused_kwarg='should raise a warning')


@select_database("alfe.tdb")
def test_eq_unary_issue78(load_database):
    "Unary equilibrium calculations work with property calculations."
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'VA'], 'FCC_A1', {v.T: 1200, v.P: 101325, v.N: 1}, output='SM')
    np.testing.assert_allclose(eq.SM, 68.143273)
    eq = equilibrium(dbf, ['AL', 'VA'], 'FCC_A1', {v.T: 1200, v.P: 101325, v.N: 1}, output='SM', parameters={'GHSERAL': 1000})
    np.testing.assert_allclose(eq.GM, 1000)
    np.testing.assert_allclose(eq.SM, 0, atol=1e-14)


@pytest.mark.solver
@select_database("cuo.tdb")
def test_eq_gas_phase(load_database):
    dbf = load_database()
    eq = equilibrium(dbf, ['O'], 'GAS', {v.T: 1000, v.P: 1e5, v.N: 1}, verbose=True)
    np.testing.assert_allclose(eq.GM, -110380.61071, atol=0.1)
    eq = equilibrium(dbf, ['O'], 'GAS', {v.T: 1000, v.P: 1e9, v.N: 1}, verbose=True)
    np.testing.assert_allclose(eq.GM, -7.20909E+04, atol=0.1)


@pytest.mark.solver
@select_database("cuo.tdb")
def test_eq_ionic_liquid(load_database):
    dbf = load_database()
    eq = equilibrium(dbf, ['CU', 'O', 'VA'], 'IONIC_LIQ', {v.T: 1000, v.P: 1e5, v.N: 1, v.X('CU'): 0.6618}, verbose=True)
    np.testing.assert_allclose(eq.GM, -9.25057E+04, atol=0.1)


@select_database("al_parameter.tdb")
def test_eq_parameter_override(load_database):
    """
    Check that overriding parameters works in equilibrium().
    """
    comps = ["AL"]
    dbf = load_database()
    phases = ['FCC_A1']
    conds = {v.P: 101325, v.N: 1, v.T: 500}

    # Check that current database should work as expected
    eq_res = equilibrium(dbf, comps, phases, conds)
    np.testing.assert_allclose(eq_res.GM.values.squeeze(), 5000.0)

    # Check that overriding parameters works
    eq_res = equilibrium(dbf, comps, phases, conds, parameters={'VV0000': 10000})
    np.testing.assert_allclose(eq_res.GM.values.squeeze(), 10000.0)


@select_database("al_parameter.tdb")
def test_eq_phase_record_factory_with_parameters(load_database):
    """
    Check PhaseRecordFactory compatibility with the parameters kwarg.
    """
    comps = ["AL"]
    dbf = load_database()
    phases = ['FCC_A1']
    conds = {v.P: 101325, v.T: 500, v.N: 1}
    models = {'FCC_A1': Model(dbf, comps, 'FCC_A1', parameters=['VV0000'])}
    # build PhaseRecordFactory with a parameter of 20000.0
    prf = PhaseRecordFactory(dbf, comps, sorted(conds.keys(), key=str),
                             models, parameters={'VV0000': 20000})

    # use the values from 'VV0000' as passed in parameters
    eq_res = equilibrium(dbf, comps, phases, conds, phase_records=prf, model=models, parameters={'VV0000': 10000})
    np.testing.assert_allclose(eq_res.GM.values.squeeze(), 10000.0)

    # use the values from Symbol('VV0000') as passed in parameters
    eq_res = equilibrium(dbf, comps, phases, conds, phase_records=prf, model=models, parameters={Symbol('VV0000'): 10000})
    np.testing.assert_allclose(eq_res.GM.values.squeeze(), 10000.0)


@select_database("alfe.tdb")
def test_eq_some_phases_filtered(load_database):
    """
    Phases are filtered out from equilibrium() when some cannot be built.
    """
    dbf = load_database()
    # should not raise; AL13FE4 should be filtered out
    equilibrium(dbf, ['AL', 'VA'], ['FCC_A1', 'AL13FE4'], {v.T: 1200, v.P: 101325, v.N: 1})


@select_database("alfe.tdb")
def test_equilibrium_result_dataset_can_serialize_to_netcdf(load_database):
    """
    The xarray Dataset returned by equilibrium should serializable to a netcdf file.
    """
    dbf = load_database()
    fname = 'eq_result_netcdf_test.nc'
    eq = equilibrium(dbf, ['AL', 'VA'], 'FCC_A1', {v.T: 1200, v.P: 101325, v.N: 1})
    eq.to_netcdf(fname)
    os.remove(fname)  # cleanup


@select_database("alnifcc4sl.tdb")
def test_equilibrium_raises_with_no_active_phases_passed(load_database):
    """Passing inactive phases to equilibrium raises a ConditionError."""
    # the only phases passed are the disordered phases, which are inactive
    dbf = load_database()
    with pytest.raises(ConditionError):
        equilibrium(dbf, ['AL', 'NI', 'VA'], ['FCC_A1', 'BCC_A2'], {v.T: 300, v.P: 101325, v.N: 1})


@select_database("alfe.tdb")
def test_equilibrium_raises_when_no_phases_can_be_active(load_database):
    """Equliibrium raises when the components passed cannot give any active phases"""
    # all phases contain AL and/or FE in a sublattice, so no phases can be active
    dbf = load_database()
    with pytest.raises(ConditionError):
        equilibrium(dbf, ['VA'], list(dbf.phases.keys()), {v.T: 300, v.P: 101325, v.N: 1})


# Defer test until inclusion of NP conditions, so test can be rewritten properly
# As is, the "correct" test temperature is very sensitive to platform-specific numerical settings
@pytest.mark.skip("Skip until NP conditions are complete.")
@select_database("pbsn.tdb")
def test_dataset_can_hold_maximum_phases_allowed_by_gibbs_phase_rule(load_database):
    """Creating datasets from equilibrium results should work when there are the maximum number of phases that can exist by Gibbs phase rule."""
    dbf = load_database()
    comps = ['PB', 'SN', 'VA']
    phases = list(dbf.phases.keys())
    # "Exact" invariant temperature is very sensitive to solver convergence criteria
    eq_res = equilibrium(dbf, comps, phases, {v.P: 101325, v.N: 1, v.T: 454.56201, v.X('SN'): 0.738})
    assert eq_res.vertex.size == 3  # C+1
    assert np.sum(~np.isnan(eq_res.NP.values)) == 3
    assert np.sum(eq_res.Phase.values != '') == 3


@pytest.mark.solver
def test_eq_ideal_chempot_cond():
    TDB = """
     ELEMENT A    GRAPHITE                   12.011     1054.0      5.7423 !
     ELEMENT B   BCC_A2                     55.847     4489.0     27.2797 !
     ELEMENT C   BCC_A2                     55.847     4489.0     27.2797 !
     TYPE_DEFINITION % SEQ * !
     PHASE TEST % 1 1 !
     CONSTITUENT TEST : A,B,C: !
    """
    my_phases = ['TEST']
    comps = ['A', 'B', 'C']
    comps = sorted(comps)
    conds = dict({v.T: 1000, v.P: 101325, v.N: 1})
    conds[v.MU('C')] = -1000
    conds[v.X('A')] = 0.01
    eq = equilibrium(Database(TDB), comps, my_phases, conds, verbose=True)
    np.testing.assert_allclose(eq.GM.values.squeeze(), -3219.570565)
    np.testing.assert_allclose(eq.MU.values.squeeze(), [-38289.687511, -18873.23674,  -1000.])
    np.testing.assert_allclose(eq.X.isel(vertex=0).values.squeeze(), [0.01,  0.103321,  0.886679], atol=1e-4)


@pytest.mark.solver
@select_database("issue43.tdb")
def test_eq_tricky_chempot_cond(load_database):
    """
    Chemical potential condition with difficult convergence for chemical potentials.
    """
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'NI', 'CR', 'VA'], ['FCC_A1', 'GAMMA_PRIME'],
                     {v.MU('AL'): -135620.9960449, v.MU('CR'): -47269.29002414, v.T: 1273, v.P: 101325, v.N: 1},
                     verbose=True)
    chempots = np.array([-135620.9960449, -47269.29002414, -92304.23688281])
    print(np.nansum(np.squeeze(eq.NP * eq.X), axis=-2))
    assert_allclose(eq.GM.values, -83242.872102)
    assert_allclose(np.nansum(np.squeeze(eq.NP * eq.X), axis=-2), [0.19624727,  0.38996739,  0.41378534])
    assert_allclose(np.squeeze(eq.MU.values), chempots)


@pytest.mark.solver
@select_database("alfe.tdb")
def test_eq_magnetic_chempot_cond(load_database):
    """
    Chemical potential condition with an ill-conditioned Hessian due to magnetism (Tc->0).
    This is difficult to reproduce so we only include some known examples here.
    """
    dbf = load_database()
    # This set of conditions is known to trigger the issue
    eq = equilibrium(dbf, ['AL', 'FE', 'VA'], ['FCC_A1', 'AL13FE4'],
                     {v.MU('FE'): -123110, v.T: 300, v.P: 1e5, v.N: 1}, verbose=True)
    # Checked in Thermo-Calc 2017b
    assert_allclose(np.squeeze(eq.GM.values), -35427.064, atol=0.1)
    assert_allclose(np.squeeze(eq.MU.values), [-8490.6849, -123110], atol=0.1)


@select_database("cumg_parameters.tdb")
def test_eq_calculation_with_parameters(load_database):
    dbf = load_database()
    parameters = {'VV0000': -33134.699474175846, 'VV0001': 7734.114029426941, 'VV0002': -13498.542175596054,
                  'VV0003': -26555.048975092268, 'VV0004': 20777.637577083482, 'VV0005': 41915.70425630003,
                  'VV0006': -34525.21964215504, 'VV0007': 95457.14639216446, 'VV0008': 21139.578967453144,
                  'VV0009': 19047.833726419598, 'VV0010': 20468.91829601273, 'VV0011': 19601.617855958328,
                  'VV0012': -4546.9325861738, 'VV0013': -1640.6354331231278, 'VV0014': -35682.950005357634}
    eq = equilibrium(dbf, ['CU', 'MG'], ['HCP_A3'],
                     {v.X('CU'): 0.0001052, v.P: 101325.0, v.T: 743.15, v.N: 1},
                     parameters=parameters, verbose=True)
    assert_allclose(eq.GM.values, -30374.196034, atol=0.1)


@pytest.mark.solver
@select_database("alni_dupin_2001.tdb")
def test_eq_alni_low_temp(load_database):
    """
    Low temperature Al-Ni keeps correct stable set at equilibrium.
    """
    dbf = load_database()
    comps = ['AL', 'NI', 'VA']
    phases = sorted(dbf.phases.keys())
    eq = equilibrium(dbf, comps, phases, {v.P: 101325, v.T: 300, v.N: 1, v.X('AL'): 0.4})
    # Verified in TC: https://github.com/pycalphad/pycalphad/pull/329#discussion_r637241358
    assert_allclose(eq.GM.values, -63736.3048)
    assert_allclose(eq.MU.values.flatten(), [-116098.937755,  -28827.882809])
    assert set(np.squeeze(eq.Phase.values)) == {'BCC_B2', 'AL3NI5', ''}
    bcc_idx = np.nonzero(np.squeeze(eq.Phase.values) == 'BCC_B2')[0][0]
    al3ni5_idx = np.nonzero(np.squeeze(eq.Phase.values) == 'AL3NI5')[0][0]
    assert_allclose(np.squeeze(eq.X.sel(vertex=bcc_idx).values), [0.488104, 0.511896], atol=1e-6)
    assert_allclose(np.squeeze(eq.X.sel(vertex=al3ni5_idx).values), [0.375, 0.625], atol=1e-6)


@pytest.mark.solver
@select_database("alni_dupin_2001.tdb")
def test_eq_alni_high_temp(load_database):
    """
    Avoid 'jitter' in high-temperature phase equilibria with dilute site fractions.
    """
    dbf = load_database()
    comps = ['AL', 'NI', 'VA']
    phases = sorted(dbf.phases.keys())
    eq = equilibrium(dbf, comps, phases, {v.P: 101325, v.T: 1600, v.N: 1, v.X('AL'): 0.65})
    # if MIN_SITE_FRACTION is set to 1e-16: -131048.695
    assert_allclose(eq.GM.values, -131081.998)
    # if MIN_SITE_FRACTION is set to 1e-16: [-106515.007322, -176611.259853]
    assert_allclose(eq.MU.values.flatten(), [-106284.8589, -177133.82819])
    assert set(np.squeeze(eq.Phase.values)) == {'BCC_B2', 'LIQUID', ''}
    bcc_idx = np.nonzero(np.squeeze(eq.Phase.values) == 'BCC_B2')[0][0]
    liq_idx = np.nonzero(np.squeeze(eq.Phase.values) == 'LIQUID')[0][0]
    assert_allclose(np.squeeze(eq.X.sel(vertex=bcc_idx).values), [0.563528, 0.436472], atol=1e-6)
    assert_allclose(np.squeeze(eq.X.sel(vertex=liq_idx).values), [0.695314, 0.304686], atol=1e-6)


@pytest.mark.solver
@select_database("alfe.tdb")
def test_eq_issue259(load_database):
    """
    Chemical potential condition for phase with internal degrees of freedom.
    """
    dbf = load_database()
    comps = ['AL', 'FE', 'VA']
    eq = equilibrium(dbf, comps, ['B2_BCC'], {v.P: 101325, v.N: 1, v.T: 1013, v.MU('AL'): -95906})
    assert_allclose(eq.GM.values, -65786.260)
    assert_allclose(eq.MU.values.flatten(), [-95906., -52877.592122])

@pytest.mark.solver
@select_database("mc_fecocrnbti.tdb")
def test_eq_needs_metastable_starting(load_database):
    """
    Complex multi-component system with many phases near the starting hyperplane.
    """
    dbf = load_database()
    phases = list(set(dbf.phases.keys()) - {'GP_MAT'})
    mass_fracs = {v.W('CR'): 28./100, v.W('FE'): 21./100, v.W('NB'): 1./100, v.W('TI'): 1.3/100}
    conds = v.get_mole_fractions(mass_fracs, 'CO', dbf)
    conds[v.T] = 960
    conds[v.P] = 1e5
    conds[v.N] = 1
    eq = equilibrium(dbf, ['CO', 'CR', 'FE', 'NB', 'TI', 'VA'], phases, conds)
    assert set(np.squeeze(eq.Phase.values)) == {'SIGMA', 'BCC_A2', 'MU_PHASE', 'FCC_A1', 'LAVES_PHASE', ''}
    assert_allclose(eq.GM.values, -46868.31620088)


def test_eq_associate():
    """
    Associate model where the number of elements is different from the number of components (gh-367).
    """
    ASSOC_TDB = """
    ELEMENT A BLANK 0.0 0.0 0.0 !
    ELEMENT Q BLANK 0.0 0.0 0.0 !
    SPECIES COMPA A1.0Q1.0 !
    SPECIES COMPB Q2.0 !
    SPECIES COMPC A1.0 !
    SPECIES COMPD A1.5 !
    TYPE_DEFINITION % SEQ * !
    DEFINE_SYSTEM_DEFAULT ELEMENT 2 !

    PHASE PHASEA %  1 1.0 !
    CONSTITUENT PHASEA :Q: !

    PHASE PHASEB %  1 1.0 !
    CONSTITUENT PHASEB :Q: !

    PHASE PHASEC %  1 1.0 !
    CONSTITUENT PHASEC :Q: !

    PHASE PHASED %  1 1.0 !
    CONSTITUENT PHASED :Q: !

    PHASE PHASEE %  1 1.0 !
    CONSTITUENT PHASEE :A: !

    PHASE PHASEF %  1 1.0 !
    CONSTITUENT PHASEF :COMPB,COMPC: !

    PHASE PHASEG %  1 1.0 !
    CONSTITUENT PHASEG :COMPA,COMPD: !
    """
    dbf = Database(ASSOC_TDB)
    phases = list(set(dbf.phases.keys()))
    conds = {v.X('Q'): 0.3, v.T: 500, v.P: 1e5, v.N: 1}
    eq = equilibrium(dbf, ['A', 'Q'], phases, conds)
    assert_allclose(eq.GM.values, -1736.981311)

@select_database("Ocadiz-Flores.dat")
def test_MQMQA_energy_K_F_NI(load_database):
    dbf = load_database()
    comps = ['K', 'F', 'NI']
    pts = np.asarray([[0.16011913, 0.62837421, 0.21150666]])
    calc_res = calculate(dbf, comps, 'LIQUID2', T=1450, N=1, P=101325, points=pts)
    assert np.isclose(calc_res.GM.values.squeeze(), -332679.167, 1e-5)
    assert np.all(np.isclose(calc_res.X.values.squeeze(), [0.58334, 0.250, 0.16667], 1e-3))

@select_database("Ocadiz-Flores.dat")
def test_MQMQA_equilibrium_K_F_NI(load_database):
    dbf = load_database()
    comps = ['K', 'F', 'NI']  # other pure element component names that you want
    phases = ['F2(G)', 'KF_S1(S)', 'NIF2_S1(S)', 'NIK2F4_S1(S)', 'LIQUID2', 'NIKF3_S1(S)']
    conds = {v.N: 1, v.P: 101325, v.T: 1450, v.X('NI'): 0.16667, v.X('F'): 0.58334}
    eq = equilibrium(dbf , comps, phases, conds)
    print(eq.Phase.values.squeeze())
    print(eq.NP.values.squeeze())
    print("Y", eq.Y.values.squeeze())
    assert np.isclose(eq.GM, -332679.167, 1e-5)  # value from Thermochimica
    Y_quad_KKFF = eq.Y.values[0][0][0][0][0][1][0]
    Y_quad_KNIFF = eq.Y.values[0][0][0][0][0][1][1]
    assert np.isclose(Y_quad_KKFF, 0.160136063, atol=1e-4)
    assert np.isclose(Y_quad_KNIFF, 0.628377052, atol=1e-4)


@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_equilibrium_ideal(load_database):
    dbf_0 = load_database()
    comps = ['CU', 'NI', 'VA']
    eq = equilibrium(dbf_0, comps, ['IDEALLIQUID'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('NI'): 0.5})
    assert np.isclose(eq.GM.values.squeeze(), -2.07631E+04)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['IDEALLIQUID', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.25, 0.5, 0.25])  # Thermochimica result


@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_equilibrium_mixed_quad_energy(load_database):
    """Assign a quadruplet energy"""
    dbf_1 = load_database()
    comps = ['CU', 'NI', 'VA']
    eq = equilibrium(dbf_1, comps, ['L_SUBG_0'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('NI'): 0.5})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -7.96774E+04)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['L_SUBG_0', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [2.3560E-02, 0.95288, 2.3560E-02])  # Thermochimica result


@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_equilibrium_binary_G_mixing(load_database):
    """Binary mixing with mixing code `G`"""
    dbf_2 = load_database()
    comps = ['CU', 'NI', 'VA']
    eq = equilibrium(dbf_2, comps, ['L_SUBG_1'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('NI'): 0.5})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -2.26381E+04)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['L_SUBG_1', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.25, 0.5, 0.25])  # Thermochimica result


@select_database("Be-F-Li.dat")
def test_MQMQA_equilibrium_species_of_different_moles(load_database):
    """Liquid with Be2 dimer cations (gh-496)."""
    from pycalphad.models.model_mqmqa import ModelMQMQA
    dbf = load_database()
    comps = ['F', 'LI', 'BE', 'VA']
    eq = equilibrium(dbf, comps, ['MSFL'], {v.N: 1, v.P: 101325, v.T: 1200, v.X('LI'): 0.2, v.X('BE'): 0.2})
    assert np.all(eq.Phase.squeeze() == ['MSFL', '', '', ''])
    assert np.isclose(eq.GM.values.squeeze(), -3.7574285295477702E+05, rtol=0, atol=1e-2)
    mod = ModelMQMQA(dbf, comps, 'MSFL')
    sp = {s.name: s for s in mod.cations + mod.anions}
    LI, BE, BE2, F = sp['LI+1'], sp['BE+2'], sp['BE2+4'], sp['F-1']
    expected = {mod._X_ijkl(LI, LI, F, F): 9.8365626895813602E-02, mod._X_ijkl(BE, BE, F, F): 5.4836494340423978E-05,
                mod._X_ijkl(BE2, BE2, F, F): 2.1381368735661857E-01, mod._X_ijkl(BE, LI, F, F): 2.6582723167128827E-02,
                mod._X_ijkl(BE2, LI, F, F): 6.5433482905491736E-01, mod._X_ijkl(BE, BE2, F, F): 6.8482970311813636E-03}
    assert_allclose(eq.Y.values.squeeze()[0, :len(mod.site_fractions)], [expected[y] for y in mod.site_fractions], atol=1e-5)


def test_MQMQA_equilibrium_binary_B_mixing():
    """Binary mixing with mixing code `B`, in L_SUBG_1 of MQMQA-tern-tests.dat with its G parameter changed to B."""
    text = files(pycalphad.tests.databases).joinpath("MQMQA-tern-tests.dat").read_text()
    head, tail = text.split("L_SUBG_1", 1)
    dbf = Database.from_string(head + "L_SUBG_1" + tail.replace(" G   1   2   3   3   1   0   0   0",
                                                                " B   1   2   3   3   1   0   0   0", 1), fmt="dat")
    eq = equilibrium(dbf, ['CU', 'NI', 'VA'], ['L_SUBG_1'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('NI'): 0.5})
    assert np.all(eq.Phase.squeeze() == ['L_SUBG_1', '', ''])
    assert np.isclose(eq.GM.values.squeeze(), -2.45131E+04)


@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_equilibrium_binary_Q_mixing(load_database):
    """Binary mixing with mixing code `Q`"""
    dbf_3 = load_database()
    comps = ['CU', 'NI', 'VA']
    eq = equilibrium(dbf_3, comps, ['L_SUBG_2'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('NI'): 0.5})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -2.45743E+04)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['L_SUBG_2', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.23368, 0.53263, 0.23368], atol=1e-5)  # Thermochimica result

@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_equilibrium_multiple_binary_excess_terms(load_database):
    """Multiple excess terms"""
    dbf = load_database()
    comps = ['CU', 'NI', 'VA']
    eq = equilibrium(dbf, comps, ['MULTI_XS_0'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('NI'): 0.5})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -2.46671E+04)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['MULTI_XS_0', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.14841, 0.70318, 0.14841], atol=1e-5)  # Thermochimica result


@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_equilibrium_multiple_binary_excess_terms_25(load_database):
    """Multiple excess terms"""
    dbf = load_database()
    comps = ['CU', 'NI', 'VA']
    eq = equilibrium(dbf, comps, ['MULTI_XS_0'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('NI'): 0.25})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -1.62650E+04)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['MULTI_XS_0', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.51871, 0.46258, 1.8708E-02], atol=1e-5)  # Thermochimica result

@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_equilibrium_binary_excess_different_chemical_groups(load_database):
    """Binary excess terms with different chemical groups"""
    dbf = load_database()
    comps = ['CU', 'NI', 'VA']
    eq = equilibrium(dbf, comps, ['XS_DIFF_CG'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('NI'): 0.5})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -9.29581E+03)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['XS_DIFF_CG', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.12442, 0.50078, 0.37481], atol=1e-5)  # Thermochimica result

@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_equilibrium_binary_excess_same_chemical_groups(load_database):
    """Binary excess terms with the same chemical group"""
    dbf = load_database()
    comps = ['CU', 'NI', 'VA']
    eq = equilibrium(dbf, comps, ['XS_SAME_CG'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('NI'): 0.5})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -9.29581E+03)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['XS_SAME_CG', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.12442, 0.50078, 0.37481], atol=1e-5)  # Thermochimica result


@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_ternary_equilibrium_ideal(load_database):
    """Ternary ideal"""
    dbf = load_database()
    comps = ['CU', 'MG', 'NI', 'VA']
    eq = equilibrium(dbf, comps, ['TERN_IDEAL'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('MG'): 0.2, v.X('NI'): 0.3})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -2.65610E+04)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['TERN_IDEAL', '', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.25000, 0.20000, 0.30000, 4.0000E-02, 0.12000, 9.0000E-02], atol=1e-5)  # Thermochimica result


@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_ternary_equilibrium_xs_symm_111(load_database):
    """Ternary with all the same chemical groups (1, 1, and 1)"""
    dbf = load_database()
    comps = ['CU', 'MG', 'NI', 'VA']
    eq = equilibrium(dbf, comps, ['TERN_XS_111'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('MG'): 0.2, v.X('NI'): 0.3})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -8.59879E+03)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['TERN_XS_111', '', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.25023, 0.19915, 0.30039, 4.0755E-02, 0.11934, 9.0136E-02], atol=1e-5)  # Thermochimica result


@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_ternary_equilibrium_xs_symm_121(load_database):
    """Ternary with all the same chemical groups (1, 2, and 1)"""
    dbf = load_database()
    comps = ['CU', 'MG', 'NI', 'VA']
    eq = equilibrium(dbf, comps, ['TERN_XS_121'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('MG'): 0.2, v.X('NI'): 0.3})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -8.59002E+03)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['TERN_XS_121', '', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.25002, 0.19960, 0.30037, 4.0600E-02, 0.11920, 9.0216E-02], atol=1e-5)  # Thermochimica result


@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_ternary_equilibrium_xs_symm_122(load_database):
    """Ternary with all the same chemical groups (1, 2, and 2)"""
    dbf = load_database()
    comps = ['CU', 'MG', 'NI', 'VA']
    eq = equilibrium(dbf, comps, ['TERN_XS_122'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('MG'): 0.2, v.X('NI'): 0.3})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -8.67416E+03)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['TERN_XS_122', '', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.25113, 0.20046, 0.29728, 3.9637E-02, 0.12027, 9.1229E-02], atol=1e-5)  # Thermochimica result


@select_database("MQMQA-tern-tests.dat")
def test_MQMQA_ternary_equilibrium_xs_symm_123(load_database):
    """Ternary with all the same chemical groups (1, 2, and 3). Note that the results is the same as the (111) case."""
    dbf = load_database()
    comps = ['CU', 'MG', 'NI', 'VA']
    eq = equilibrium(dbf, comps, ['TERN_XS_123'], {v.P: 101325, v.T: 1000, v.N: 1, v.X('MG'): 0.2, v.X('NI'): 0.3})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert np.isclose(eq.GM.values.squeeze(), -8.59879E+03)  # Thermochimica result
    assert np.all(eq.Phase.squeeze() == ['TERN_XS_123', '', '', ''])
    assert np.allclose(eq.Y.values.squeeze()[0, :], [0.25023, 0.19915, 0.30039, 4.0755E-02, 0.11934, 9.0136E-02], atol=1e-5)  # Thermochimica result

@pytest.mark.solver
@pytest.mark.filterwarnings("ignore:Type definitions using IF/THEN logic is not supported:UserWarning")
@select_database("Al-Fe-O_Lindwall2015.tdb")
def test_eq_charge_halite(load_database):
    """Halite (with charged species) is correctly calculated and charged balanced in equilibrium"""
    alfeo = load_database()
    comps = ['FE', 'AL', 'O', 'VA']
    phases = ['HALITE']
    conds = {v.P: 101325, v.N: 1, v.T: 500, v.X('FE'): 0.2, v.MU('O'): -200000}
    res = equilibrium(alfeo, comps, phases, conds, verbose=True)
    assert_allclose(res.GM.values, -248202.28)


@pytest.mark.solver
@pytest.mark.filterwarnings("ignore:Type definitions using IF/THEN logic is not supported:UserWarning")
@select_database("Al-Fe-O_Lindwall2015.tdb")
def test_eq_charge_alfeo(load_database):
    """Phases with charged species are correctly calculated and charged balanced in equilibrium"""
    alfeo = load_database()
    comps = ['AL', 'FE', 'O', 'VA']
    phases = list(alfeo.phases.keys())
    conds = {v.P: 101325, v.N: 1, v.T: 500, v.X('FE'): 0.2, v.X('O'): 0.6}
    res = equilibrium(alfeo, comps, phases, conds, verbose=True)
    # Values below checked with Thermo-Calc
    assert np.allclose(res.NP.values.squeeze()[:2], [0.48578826, 0.51421174])
    assert np.allclose(res.GM.values.flat[0], -258045.42)


@pytest.mark.solver
@select_database("al2o3_nd2o3_zro2.tdb")
def test_eq_charge_ndzro(load_database):
    """Nd-Zr-O system (with charged species) are correctly calculated and charged balanced in equilibrium"""
    dbf = load_database()
    comps = ['ND', 'ZR', 'O', 'VA']
    phases = ['ND2O3_A', 'PYRO']
    conds = {v.P: 101325, v.N: 1, v.T: 1400, v.X('ND'): 0.25, v.X('O'): 0.625}
    # Higher point density is required for convergence. Lower point densities
    # Can result in either no phases, or only FLUO phase (incorrect)
    res = equilibrium(dbf, comps, phases, conds, verbose=True)
    # Values below checked with Thermo-Calc
    assert np.isclose(-432325.423784, res.GM.values.squeeze())
    assert np.all(res.Phase.values.squeeze() == np.array(['ND2O3_A', 'PYRO', '', '']))
    assert np.allclose(res.NP.values.squeeze()[:2], [0.30164254, 0.69835646])
    # site fractions of ND2O3_A
    Y_ND2O3_A = res.Y.values.squeeze()[0, :5]
    Y_PYRO = res.Y.values.squeeze()[1, :]
    SPEC_CHG_ND2O3_A = np.array([3, 4, -2, -2, 0])  # (ND+3,ZR+4):(O-2):(O-2,VA)
    SITE_RATIO_ND2O3_A = np.array([2, 2, 3, 1, 1])  # 2:3:1
    SPEC_CHG_PYRO = np.array([3, 4, 3, 4, -2, 0, -2, -2, 0])  # (ND+3,ZR+4):(ND+3,ZR+4):(O-2,VA):(O-2):(O-2,VA)
    SITE_RATIO_PYRO = np.array([2, 2, 2, 2, 6, 6, 1, 1, 1])  # 2:2:6:1:1
    CHG_ND2O3_A = np.dot(Y_ND2O3_A*SPEC_CHG_ND2O3_A, SITE_RATIO_ND2O3_A)
    CHG_PYRO = np.dot(Y_PYRO*SPEC_CHG_PYRO, SITE_RATIO_PYRO)
    print('CHARGE ND2O3_A', CHG_ND2O3_A)
    print('CHARGE PYRO', CHG_PYRO)
    assert np.isclose(CHG_ND2O3_A, 0)
    assert np.isclose(CHG_PYRO, 0)
    assert np.allclose(Y_ND2O3_A, [9.79497936e-01, 2.05020639e-02, 1.00000000e+00, 2.05020639e-02, 9.79497936e-01],
                       rtol=5e-4)
    assert np.allclose(Y_PYRO, [9.99970071e-01, 2.99288042e-05, 3.83395063e-02, 9.61660494e-01, 9.93381787e-01,
                                6.61821340e-03, 1.00000000e+00, 1.39970285e-03, 9.98600297e-01], rtol=5e-4)

@pytest.mark.filterwarnings("ignore:No valid points found for phase HALITE*:UserWarning")  # Filter out an expected warning so we don't fail the test
@pytest.mark.solver
def test_issue_503_suspend_pure_vacancy_configuration():
    "equilibrium suspends a phase with a pure-vacancy endmember as the only feasible configuration (gh-503)"
    tdb = """
 ELEMENT /-   ELECTRON_GAS              0.0000E+00  0.0000E+00  0.0000E+00!
 ELEMENT VA   VACUUM                    0.0000E+00  0.0000E+00  0.0000E+00!
 ELEMENT O    1/2_MOLE_O2(G)            1.5999E+01  4.3410E+03  1.0252E+02!
 ELEMENT V    BCC_A2                    5.0941E+01  4.5070E+03  3.0890E+01!

 SPECIES O-2                         O1/-2!
 SPECIES O2                          O2!
 SPECIES O3                          O3!
 SPECIES V+2                         V1/+2!
 SPECIES V+3                         V1/+3!

 PHASE GAS:G %  1  1.0  !
    CONSTITUENT GAS:G :O,O2,O3 :  !

 PHASE HALITE %  2 1   1 !
    CONSTITUENT HALITE :V,V+2,V+3,VA : O-2,VA :  !
"""
    dbf = Database(tdb)
    result = equilibrium(dbf, ['O', 'VA'], ['GAS', 'HALITE'], {v.T: 1000, v.P: 1e5, v.N: 1})
    print(result)
    assert np.all(np.isclose(result.NP.squeeze(), [1.0, np.nan], equal_nan=True))
    assert np.all(result.Phase.squeeze() == ["GAS", ""])

@pytest.mark.solver
@select_database("crtiv_ghosh.tdb")
def test_ternary_three_phase_dilute(load_database):
    components = ["CR", "TI", "V"]
    dbf = load_database()
    phases = sorted(dbf.phases.keys())
    conditions = {v.N: 1.0, v.P: 101325.0, v.T: 500.0}

    eq_res = equilibrium(dbf, components+["VA"], set(phases), {v.X("CR"): 0.20, v.X("TI"): 0.20, **conditions}, verbose=True, to_xarray=False)
    print(eq_res.Phase)
    assert np.all(np.isclose(eq_res.MU.squeeze(), [-26103.482, -16869.033, -19606.779]))
    # Sorting is pretty hacky, but gets the job done
    assert np.all(np.isclose(sorted(eq_res.NP.squeeze()[:3]), [8.9018E-02, 1.6608E-01, 7.4490E-01]))
    assert sorted(eq_res.Phase.squeeze()[:3]) == ["BCC_A2", "HCP_A3", "LAVES_C15"]

@pytest.mark.solver
@select_database("gibbs_phase_rule.tdb")
def test_issue_468_gibbs_phase_rule(load_database):
    components = ['FE','C','VA']
    dbf = load_database()
    phases = ['LIQUID', 'FCC_A1', 'BCC_A2', 'GRAPHITE', 'CEMENTITE', 'DIAMOND_A4']
    eq = equilibrium(dbf, components, phases, {v.N:1, v.P:1e5, v.T:1080, v.X('C'):0.0053}, verbose=True)
    assert sorted(eq.Phase.values.squeeze()) == ["", "BCC_A2", "GRAPHITE"]
    assert np.allclose(np.sort(eq.NP.values.squeeze()), [0.00015170798706395827, 0.999848292010574, np.nan], atol=1e-7, equal_nan=True)

@pytest.mark.solver
@select_database("COST507.tdb")
def test_issue589_global_min(load_database):
    dbf = load_database()
    phases = dbf.phases
    res = equilibrium(
        dbf=dbf,
        comps=["AL", "C", "CR", "FE", "CU", "VA"],
        phases=["FCC_A1"],
        conditions={v.N: 1, v.P: 1e5, v.T: 1173.5,
                      v.X('AL'): 0.2,
                      v.X('C'): 0.24648903489788575,
                      v.X('CR'): 0.28915224916163424,
                      v.X('CU'): 0.1370080709560772,
            },
        verbose=True)
    print("Equilibrium Phase", res.Phase.values.squeeze())
    print("Equilibrium NP", res.NP.values.squeeze())
    print("Equilibrium GM", res.GM.values.squeeze())
    assert res.Phase.values.squeeze().tolist() == ["FCC_A1", "FCC_A1", "FCC_A1", '', '', '']
    # Confirmed by turning point density up to 1e7
    assert_allclose(res.GM.values.squeeze(), np.array([-39263.10130208]))
    assert_allclose(res.MU.values.squeeze(), np.array([-73190.455829,  55931.596253, -59900.399453, -79250.493316, -80354.857076]))


@select_database("CoV-20Wan.tdb")
def test_equilibrium_never_disorder(load_database):
    dbf = load_database()
    comps = ["CO", "V", "VA"]
    phases = list(dbf.phases.keys())
    conditions = {v.N: 1, v.P: 1e5, v.T: 1250.0, v.X('V'): 0.60}
    res = equilibrium(dbf, comps, phases, conditions, verbose=True)
    print("Equilibrium Phase", res.Phase.values.squeeze())
    print("Equilibrium NP", res.NP.values.squeeze())
    print("Equilibrium GM", res.GM.values.squeeze())
    print("Equilibrium Y", res.Y.values.squeeze())
    assert res.Phase.values.squeeze().tolist() == ["SIGMA_D8B", "", ""]
    # Values checked in Thermo-Calc
    assert_allclose(res.GM.values.squeeze(), np.array([-80134.504]))
    assert_allclose(res.MU.values.squeeze(), np.array([-84691.297, -77096.642]), rtol=1e-6)
    assert_allclose(res.Y.values.squeeze()[0,:6], np.array([0.99942828, 5.7172171E-4, 1.2760143E-2, 0.98723986, 0.12216729, 0.87783271,]), rtol=2e-5)

@select_database("2026-Dixon-Na-K-Cl-I.dat")
def test_MQMQA_reciprocal_interaction_parameter_Dixon(load_database):
    """The reciprocal interaction parameter presented in Eq. 15 by Dixon et al. (2026) can now be read by PyCalphad"""
    dbf = load_database()
    comps = ['NA','K','CL','I']
    eq = equilibrium(dbf, comps, ['MSCL'], {v.P: 101325, v.T: 800, v.N: 1, v.X('CL'):0.25, v.X('NA'):0.25, v.X('K'):0.25})
    print('GM', eq.GM.values.squeeze())
    print('Y', eq.Y.values.squeeze())
    print('Phase', eq.Phase.values.squeeze())
    assert_allclose(eq.GM.values.squeeze(), -229356.0, atol=1)

@select_database("FeTiVO.dat")
def test_DAT_SUBL_constituents_without_electrons_are_not_charged(load_database):
    """SUBL constituents without electrons in their endmember records, such as TI[4+] of FeTiVO.dat, are not charged."""
    dbf = load_database()
    conds = {v.T: 1500, v.P: 101325, v.N: 1, v.X("TI"): 0.25, v.X("V"): 0.1}
    eq = equilibrium(dbf, ["TI", "V", "O", "VA"], ["RUTILESOLN"], conds)
    assert_allclose(eq.GM.item(), -356281.318, atol=1e-2)

@select_database("Equilipy_CaO-Al2O3-SiO2_functions.dat")
def test_DAT_functions_format_with_QKTOM_and_SUBQ_phases(load_database):
    """A CaO-Al2O3-SiO2 database in the functions format, with a QKTOM monoxide and a SUBQ slag."""
    dbf = load_database()
    mod = Model(dbf, ["CA", "AL", "O"], "MONOXIDE")
    y = {sf.species.name: sf for sf in mod.site_fractions}
    assert_allclose(float(mod.GM.subs({v.T: 1800, y["CAO"]: 0.9, y["(AL2O3):2"]: 0.1})), -394501.0833981856, rtol=1e-12)
    conds = {v.T: 1873.15, v.P: 101325, v.N: 1, v.X("AL"): 0.25, v.X("SI"): 0.125}
    eq = equilibrium(dbf, ["AL", "SI", "O", "VA"], ["SLAG-LIQ"], conds)
    assert_allclose(eq.GM.item() * 4, -1539360.4, atol=0.2)  # per mole of AlSi0.5O2.5


@pytest.mark.solver
@select_database("TiO-17Yan.tdb")
def test_charged_stoichiometric_phases_converge(load_database):
    """Two-phase equilibrium between stoichiometric charged compounds converges (gh-712)"""
    # The charge balance constraint of a stoichiometric ionic compound is a linear
    # combination of its site fraction balance constraints. Adding it made the phase
    # matrix singular, so the minimizer inverted it into garbage and never converged.
    dbf = load_database()
    comps = ["TI", "O", "VA"]
    conds = {v.P: 1e5, v.N: 1, v.T: 620.0, v.X("O"): 0.41}

    eq = equilibrium(dbf, comps, ["TI3O2", "TIO_ALPHA"], conds)

    assert np.all(np.isfinite(eq.GM.values))
    assert_allclose(eq.GM.values, -241451.22198839)
    stable_amounts = eq.NP.values.squeeze()
    assert_allclose(np.sort(stable_amounts[~np.isnan(stable_amounts)]), [0.1, 0.9], atol=1e-8)
    assert_allclose(eq.MU.values.squeeze(), [-486633.66127366, -71070.20485795])


@pytest.mark.solver
@select_database("ionic_liquid_metal_minimal.tdb")
def test_eq_ionic_liquid_mixed_valence_metal_converges(load_database):
    """Metal-only 2SL ionic liquid with mixed-valence cations converges.

    The (HF+4, NB+2)(VA) ionic liquid in this database is mathematically
    identical to the substitutional LIQUID_SUBS phase in the same database.
    The Lagrangian for the phase matrix becomes non-linear because formula moles
    of the ionic liquid have site ratios P and Q that depend on the site
    fractions. Prior to the fix, site fractions in metastable composition sets
    could oscillate leading to a convergence failure.
    """
    dbf = load_database()
    comps = ["HF", "NB", "VA"]
    for x_nb in [0.3, 0.5, 0.7]:
        conds = {v.P: 101325, v.T: 2500.0, v.N: 1, v.X("NB"): x_nb}
        eq_ionic = equilibrium(dbf, comps, ["LIQUID"], conds)
        eq_subst = equilibrium(dbf, comps, ["LIQUID_SUBS"], conds)
        gm_subst = eq_subst.GM.values.squeeze()
        assert np.all(np.isfinite(gm_subst))
        # the ionic liquid must converge to the identical substitutional result
        assert np.all(np.isfinite(eq_ionic.GM.values)), f"NaN at X(NB)={x_nb}"
        assert_allclose(eq_ionic.GM.values.squeeze(), gm_subst, atol=1e-3)
        assert_allclose(eq_ionic.MU.values.squeeze(), eq_subst.MU.values.squeeze(), atol=1e-2)
    # regression value for the equimolar point
    conds = {v.P: 101325, v.T: 2500.0, v.N: 1, v.X("NB"): 0.5}
    eq_ionic = equilibrium(dbf, comps, ["LIQUID"], conds)
    assert_allclose(eq_ionic.GM.values.squeeze(), -196219.7955, atol=1e-3)


@pytest.mark.solver
@select_database("KLiNdCl.tdb")
def test_eq_ionic_liquid_salt_with_anions_converges(load_database):
    """KCl-NdCl3 2SL ionic liquid converges.

    As P and Q vary with composition, formula moles are non-linear in the
    site fractions and can fail to converge (NaN) or crash with ZeroDivisionError
    """
    dbf = load_database()
    # on the KCl-NdCl3 join: X(K) = x/(4-2x), X(CL) = (3-2x)/(4-2x)
    comps = ["K", "ND", "CL", "VA"]
    # x(KCl)=0.5: crashed with ZeroDivisionError
    x = 0.5
    conds = {v.P: 101325, v.T: 1100.0, v.N: 1,
             v.X("K"): x / (4 - 2 * x), v.X("CL"): (3 - 2 * x) / (4 - 2 * x)}
    eq = equilibrium(dbf, comps, ["IONIC_LIQUID"], conds)
    assert np.all(np.isfinite(eq.GM.values)), "x(KCl)=0.5 salt liquid did not converge"
    assert_allclose(eq.GM.values.squeeze(), -315530.117, atol=0.1)
    # x(KCl)=0.7: crashed with ZeroDivisionError
    x = 0.7
    conds = {v.P: 101325, v.T: 900.0, v.N: 1,
             v.X("K"): x / (4 - 2 * x), v.X("CL"): (3 - 2 * x) / (4 - 2 * x)}
    eq = equilibrium(dbf, comps, ["IONIC_LIQUID"], conds)
    assert np.all(np.isfinite(eq.GM.values)), "x(KCl)=0.7 salt liquid did not converge"
    assert_allclose(eq.GM.values.squeeze(), -290558.751, atol=0.1)


@pytest.mark.solver
@select_database("C_A_S_Fe_O_M.tdb")
def test_eq_issue652_dilute_species_converges(load_database):
    """Slag equilibria with dilute species (N) converge (gh-652).

    Very small amounts of some species make the phase matrices poorly
    conditioned, so noise from inverting them enters the solver steps and
    convergence can hinge on that noise satisfying ALLOWED_DELTA_PHASE_AMT.
    """
    dbf = load_database()
    comps = ["L", "Q", "A", "FE", "O", "N", "VA"]
    phases = ["AC2S", "ACRIS", "APC2S", "AQUARTZ", "BC2S", "BCRIS", "BQUARTZ",
              "C12A7", "C2AS", "C2F", "C3A", "CA", "CA2", "CA6", "CAO", "CAS2",
              "GC2S", "MC3S", "MULLITE", "PCS", "RC3S", "RC3S2", "TC3S", "WCS",
              "FERRITE", "CF", "CF2", "BCC_A2", "FCC_A1", "HALITE", "CORUNDUM",
              "SPINEL", "LIQUID", "GAS"]
    # expected energies determined from testing at pdens = 100_000
    all_expGM_conds = [
        (-893721.739167, {v.X("L"): 0.6762553264673202, v.X("Q"): 0.20638875675869772, v.X("A"): 0.0333274011650397, v.X("FE"): 0.028668770864977013, v.X("N"): 0.006178294223249905, v.T: 1900.0, v.P: 101325, v.N: 1}),
        # The liquid is not in the starting point here. The solution without liquid is about 1080 J/mol above.
        (-876516.456539, {v.X("L"): 0.6737139382404836, v.X("Q"): 0.20561314149024873, v.X("A"): 0.03320215577082691, v.X("FE"): 0.03006424499589477, v.X("N"): 0.006155076004351841, v.T: 1800.0, v.P: 101325, v.N: 1}),
        (-891388.48767, {v.X("L"): 0.6737139382404836, v.X("Q"): 0.20561314149024873, v.X("A"): 0.03320215577082691, v.X("FE"): 0.03006424499589477, v.X("N"): 0.006155076004351841, v.T: 1900.0, v.P: 101325, v.N: 1}),
    ]
    expected_energies = []
    actual_energies = []
    for (expected_energy, conds) in all_expGM_conds:
        eq = equilibrium(dbf, comps, phases, conds)
        expected_energies.append(expected_energy)
        actual_energies.append(eq.GM.values.squeeze())
    assert_allclose(actual_energies, expected_energies)


@pytest.mark.solver
@select_database("COST507.tdb")
def test_eq_issue641_trace_composition_conditions_converge(load_database):
    """Equilibrium with trace composition conditions converges (gh-641).

    Point from the AA6005 alloy Scheil solidification path where Ti has
    depleted to X(TI)~3.5e-10. Guards the composition residual convergence
    criteria: tolerances must scale with the magnitude of each prescribed
    composition, or convergence is unattainable at trace conditions (an
    absolute tolerance derived from min|rhs| falls below the solver's
    floating point noise floor). Expected values checked with Thermo-Calc.
    Failures are sensitive to PYTHONHASHSEED, because set/dict ordering
    changes the starting composition sets and the numerical noise path.
    """
    dbf = load_database()
    comps = ["AL", "CR", "CU", "FE", "MG", "MN", "SI", "TI", "ZN", "VA"]
    phases = list(dbf.phases.keys())
    conds = {
        v.N: 1, v.P: 101325, v.T: 864.3471074380166,
        v.X("CR"): 7.723742795983076e-07,
        v.X("CU"): 0.010545262150718276,
        v.X("FE"): 0.0022208033531704585,
        v.X("MG"): 0.04811934722735042,
        v.X("MN"): 0.0012220211670977072,
        v.X("SI"): 0.06683377134719204,
        v.X("TI"): 3.4849373248879975e-10,
        v.X("ZN"): 0.0003600924591985512,
    }
    eq = equilibrium(dbf, comps, phases, conds)
    stable_phases = set(np.unique(eq.Phase.values.squeeze())) - {""}
    assert stable_phases == {"LIQUID", "FCC_A1", "ALFESI_BETA", "ALMNSI_ALPHA"}
    # component (alphabetical) order: AL, CR, CU, FE, MG, MN, SI, TI, ZN
    expected_chempots = [-33919.533, -150735.76, -101571.65, -138093.12, -64870.783, -127532.8, -32012.164, -258465.82, -96667.985]
    assert_allclose(eq.MU.values.squeeze(), expected_chempots, rtol=1e-5)


@pytest.mark.solver
@select_database("COST507.tdb")
def test_eq_issue641_unstable_compset_jitter_does_not_block_convergence(load_database):
    """Convergence is not blocked by site fraction noise in unstable phases (gh-641).

    Point from the AA6005 alloy Scheil solidification path, deeper into
    solidification than test_eq_issue641_trace_composition_conditions_converge.
    Guards the scope of the largest_y_change convergence criterion: unstable
    (zero phase amount) composition sets are advanced so that they track the
    current hyperplane, but a metastable phase mixing on trace components
    (here CRSI2, with X(CR)~7e-8 prescribed) has site fractions that jitter
    ~1e-5 per iteration chasing noise in the trace chemical potentials, so
    including it in the criterion prevents convergence long after the actual
    solution is converged. Expected values checked with Thermo-Calc.
    Failures are sensitive to PYTHONHASHSEED, because set/dict ordering
    changes the starting composition sets and the numerical noise path.
    MU(CR) is checked to 5 J/mol as a workaround for a solver limitation: it
    can differ from the stable phases' own Cr chemical potential by ~3 J/mol
    (every other MU matches to 2e-3 J/mol), because at this dilution an
    error that size moves y(CR) by <1e-9, below the absolute largest_y_change
    tolerance.
    """
    dbf = load_database()
    comps = ["AL", "CR", "CU", "FE", "MG", "MN", "SI", "TI", "ZN", "VA"]
    phases = list(dbf.phases.keys())
    conds = {
        v.N: 1, v.P: 101325, v.T: 840.11174886,
        v.X("CR"): 7.11127487e-08,
        v.X("CU"): 0.0167186,
        v.X("FE"): 0.00083973,
        v.X("MG"): 0.06076564,
        v.X("MN"): 0.00065837,
        v.X("SI"): 0.09677693,
        v.X("TI"): 1.88395242e-10,
        v.X("ZN"): 0.00048991,
    }
    eq = equilibrium(dbf, comps, phases, conds)
    stable_phases = set(np.unique(eq.Phase.values.squeeze())) - {""}
    assert stable_phases == {"LIQUID", "FCC_A1", "ALFESI_BETA", "ALMNSI_ALPHA", "MG2SI"}
    # component (alphabetical) order: AL, CR, CU, FE, MG, MN, SI, TI, ZN
    expected_chempots = [-32552.373, -161719.44, -95882.234, -141119.8, -62706.455, -129909.47, -26732.757, -261540.58, -90886.89]
    chempots = eq.MU.values.squeeze()
    assert_allclose(chempots[1], expected_chempots[1], atol=5.0)
    assert_allclose(np.delete(chempots, 1), np.delete(expected_chempots, 1), rtol=1e-5)


@pytest.mark.solver
@select_database("crtiv_ghosh.tdb")
def test_eq_underdetermined_multicomponent_condition_row(load_database):
    """Underdetermined compositions correctly converge

    The combination W(i) and MU(i) conditions leave mole fractions underdetermined by the conditions.
    Designed to test solver behavior for mass residual on undetermined condition rows.
    """
    dbf = load_database()
    comps = ["CR", "TI", "V", "VA"]
    phases = list(dbf.phases.keys())
    # Reference: single-phase BCC_A2 equilibrium prescribed by mole fractions
    ref_conds = {v.N: 1, v.P: 101325, v.T: 1500, v.X("TI"): 0.2, v.X("V"): 0.3}
    ref = equilibrium(dbf, comps, phases, ref_conds)
    mu_v = float(ref.MU.sel(component="V").values.squeeze())
    w_ti = v.get_mass_fractions({v.X("TI"): 0.2, v.X("V"): 0.3}, "CR", dbf)[v.W("TI")]
    # The same state prescribed by W(TI) and MU(V)
    conds = {v.N: 1, v.P: 101325, v.T: 1500, v.W("TI"): w_ti, v.MU("V"): mu_v}
    eq = equilibrium(dbf, comps, phases, conds)
    assert_allclose(eq.GM.values.flat[0], ref.GM.values.flat[0], rtol=1e-8)
    # component order: CR, TI, V
    assert_allclose(eq.X.values.squeeze()[0], [0.5, 0.2, 0.3], atol=1e-7)


@pytest.mark.solver
@select_database("COST507.tdb")
def test_eq_mass_residual_rtol_not_too_loose(load_database):
    """Point that is sensitive to mass residual tolerance."""
    dbf = load_database()
    comps = ["AL", "CU", "MG", "SI", "ZN", "VA"]
    phases = list(dbf.phases.keys())
    conds = {
        v.N: 1, v.P: 101325, v.T: 500.0,
        v.X("CU"): 0.08505275349420967,
        v.X("MG"): 0.2916654140864986,
        v.X("SI"): 0.5356749005415306,
        v.X("ZN"): 0.06342988258993769,
    }
    eq = equilibrium(dbf, comps, phases, conds)
    stable_phases = set(np.unique(eq.Phase.values.squeeze())) - {""}
    assert stable_phases == {"ALCU_DELTA", "CUMGSI_TAU", "DIAMOND_A4", "HCP_A3", "MG2SI"}
    assert_allclose(eq.GM.values.squeeze(), -25977.4458, atol=0.1)
    # component (alphabetical) order: AL, CU, MG, SI, ZN
    expected_chempots = [-32829.503, -41561.663, -48234.831, -10614.715, -29864.835]
    assert_allclose(eq.MU.values.squeeze(), expected_chempots, rtol=1e-5)


@pytest.mark.solver
@select_database("COST507.tdb")
def test_eq_mass_residual_rtol_not_too_tight(load_database):
    """Point that converges with MASS_RESIDUAL_RTOL=1e-6 but fails (NaN) at 1e-8."""
    dbf = load_database()
    comps = ["AL", "CU", "MG", "SI", "ZN", "VA"]
    phases = list(dbf.phases.keys())
    conds = {
        v.N: 1, v.P: 101325, v.T: 600.0,
        v.X("CU"): 0.32666666666666666,
        v.X("MG"): 0.006666666666666672,
        v.X("SI"): 0.006666666666666672,
        v.X("ZN"): 0.006666666666666672,
    }
    eq = equilibrium(dbf, comps, phases, conds)
    stable_phases = set(np.unique(eq.Phase.values.squeeze())) - {""}
    assert stable_phases == {"ALCU_THETA", "BCC_B2", "DIAMOND_A4", "MG2SI"}
    # component (alphabetical) order: AL, CU, MG, SI, ZN
    expected_chempots = [-21937.529, -62341.746, -52538.422, -13847.333, -32543.343]
    assert_allclose(eq.MU.values.squeeze(), expected_chempots, rtol=1e-5)


@pytest.mark.solver
@select_database("COST507.tdb")
def test_eq_phase_entering_at_phase_rule_limit_replaces_phase_by_mass_balance(load_database):
    "A phase entering at the Gibbs phase rule limit replaces the stable phase the mass balance removes first."
    dbf = load_database()
    comps = ["AL", "CU", "MG", "SI", "ZN", "VA"]
    phases = ["ALCU_ETA", "BCC_B2", "DIAMOND_A4", "FCC_A1", "LAVES_C14", "MG2SI", "MG2ZN11"]
    conds = {v.N: 1, v.P: 101325, v.T: 550, v.X("CU"): 0.029, v.X("MG"): 0.063, v.X("SI"): 0.527, v.X("ZN"): 0.187}
    # BCC_B2 enters with five phases stable; removing FCC_A1 instead of ALCU_ETA cascaded to a failed solve (NaN)
    eq = equilibrium(dbf, comps, phases, conds)
    assert set(eq.Phase.values.ravel()) - {""} == {"BCC_B2", "DIAMOND_A4", "FCC_A1", "MG2SI", "MG2ZN11"}
    assert_allclose(eq.GM.values.squeeze(), -19922.228, atol=0.01)


@select_database("halite_tivo.tdb")
def test_eq_charged_phase_negative_phase_amount_zero_division(load_database):
    """A lone stable ionic compset driven to a tiny negative amount must not crash the minimizer.

    In advance_state, the allowable phase-amount step assumed every free stable
    composition set had a positive amount; once one sat at or slipped below
    MIN_PHASE_AMOUNT the allowable step could go negative, walking phase
    amounts backward and leaving the only stable compset with a tiny negative
    amount. LocalEquilibriumState.recompute then skipped it (phase_amt > 0), giving
    system_amount == 0 exactly and nan mole fractions, and
    write_row_fixed_mole_fraction raised ZeroDivisionError dividing by the
    system amount.
    """
    dbf = load_database()
    comps = ["TI", "V", "O", "VA"]
    conds = {v.T: 873.15, v.P: 101325, v.N: 1, v.X("O"): 0.25, v.X("TI"): 0.375}
    wks = Workspace(dbf, comps, ["HALITE_B1"], conditions=conds)
    composition_sets = wks.get_composition_sets()
    assert len(composition_sets) > 0
    assert all(cs.phase_record.phase_name == "HALITE_B1" for cs in composition_sets)
    # The overall composition (phase-fraction weighted) must satisfy the conditions
    assert_allclose(wks.get(v.X("O")), 0.25, atol=1e-8)
    assert_allclose(wks.get(v.X("TI")), 0.375, atol=1e-8)


def test_eq_more_than_25_unknowns():
    "Equilibrium with 26 unknowns (13 components, 13 stable phases), above reference LAPACK's SMLSIZ crossover in dgelsd"
    comps = list("ABCDEFGHIJKLM")
    TDB = "".join(f"ELEMENT {c} BLANK 0 0 0 !\nPHASE PURE_{c} % 1 1 !\nCONSTITUENT PURE_{c} :{c}: !\n"
                  f"PARAMETER G(PURE_{c},{c};0) 1 {-1000*(i+1)}; 6000 N !\n" for i, c in enumerate(comps))
    dbf = Database(TDB)
    conds = {v.T: 1000, v.P: 101325, v.N: 1, **{v.X(c): 1/13 for c in comps[1:]}}
    eq = equilibrium(dbf, comps, list(dbf.phases), conds)
    assert_allclose(eq.NP.values.squeeze()[:13], 1/13)
    assert_allclose(eq.MU.values.squeeze(), -1000*np.arange(1, 14))


@pytest.mark.solver
@select_database("alcocrni.tdb")
def test_eq_l12_fcc_gamma_and_gamma_prime_issue746(load_database):
    "Al-Cr-Ni L12_FCC at 1273 K is disordered gamma and ordered gamma prime, not one partially ordered phase (gh-746)."
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'CR', 'NI', 'VA'], ['L12_FCC'],
                     {v.T: 1273, v.P: 101325, v.N: 1, v.X('AL'): 0.155, v.X('CR'): 0.155})
    # GM from a sampling density of 5000 points per phase
    assert_allclose(eq.GM.values.squeeze(), -87529.119, atol=0.01)
    assert sum(phase == 'L12_FCC' for phase in eq.Phase.values.squeeze()) == 2


@pytest.mark.solver
@select_database("NiTi-22Sun.tdb")
def test_solver_ordered_b2_from_partially_ordered_configuration(load_database):
    "Ni-Ti BCC_B2 below its ordering temperature orders from a start with slight order on sublattice 1 (gh-670)."
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 300, v.X("NI"): 0.51}
    prf = PhaseRecordFactory(dbf, ["NI", "TI", "VA"], conds, instantiate_models(dbf, ["NI", "TI", "VA"], ["BCC_B2"]))
    compset = CompositionSet(prf["BCC_B2"])
    # (NI, TI) on each of the two equivalent sublattices, then VA, with 0.05 more Ni on the first sublattice than in
    # disorder
    compset.update(np.array([0.56, 0.44, 0.46, 0.54, 1.0]), 1.0, np.array([101325.0, 300.0]))
    assert local_equilibrium([compset], equilibrium_problem(conds, compset.phase_record)).converged
    # The order parameter is the only freedom at fixed composition. G is largest when disordered and smallest at full
    # order.
    assert_allclose(compset.energy, -43131.3475, atol=1e-3)


@pytest.mark.solver
@pytest.mark.filterwarnings("ignore:Type definitions using IF/THEN logic is not supported:UserWarning")
@select_database("Al-Fe-O_Lindwall2015.tdb")
def test_eq_metastable_composition_set_at_bound_does_not_stall_stable_ones(load_database):
    "Al-Fe-O at 2400 K. A metastable IONIC_LIQ set at the site fraction bound does not stall the stable sets."
    dbf = load_database()
    eq = equilibrium(dbf, ['AL', 'FE', 'O', 'VA'], ['GAS', 'IONIC_LIQ'],
                     {v.N: 1, v.P: 101325, v.T: 2400, v.X('AL'): 0.2, v.X('O'): 0.6})
    # Same GM and phases as with all Al-Fe-O phases
    assert_allclose(eq.GM.values.squeeze(), -366417.873, atol=0.01)
    assert set(eq.Phase.values.ravel()) - {''} == {'GAS', 'IONIC_LIQ'}


@pytest.mark.solver
@select_database("alni_dupin_2001.tdb")
def test_eq_lattice_of_vacancies_is_not_a_phase(load_database):
    "A candidate does not slide into the pure vacancy endmember of BCC_B2, where G(VA:VA) = 0 has no lower bound."
    dbf = load_database()
    conds = {v.T: 1500, v.P: 101325, v.N: 1, v.X("AL"): 0.03}
    eq = equilibrium(dbf, ["AL", "NI", "VA"], ["BCC_B2", "FCC_L12"], conds)
    assert set(np.unique(eq.Phase.values.squeeze())) - {""} == {"FCC_L12"}
    assert_allclose(eq.GM.values.squeeze(), -86947.3454, atol=1e-3)


@pytest.mark.solver
@select_database("alni_dupin_2001.tdb")
def test_eq_solver_does_not_step_into_the_lattice_of_vacancies(load_database):
    "Pure Ni at 3000 K has no equilibrium, because GM of BCC_B2 has no lower bound where G(VA:VA) = 0."
    dbf = load_database()
    eq = equilibrium(dbf, ["NI", "VA"], ["BCC_B2", "LIQUID"], {v.T: 3000, v.P: 101325, v.N: 1})
    assert np.isnan(eq.GM.values.squeeze())


@pytest.mark.solver
@select_database("alcrni.tdb")
def test_eq_lattice_of_vacancies_with_a_positive_energy_is_a_phase(load_database):
    "With G(VA:VA) = 300 J/mol, B2 of pure Cr at 3000 K has a minimum of 1.26 % atoms per site, below the liquid."
    dbf = load_database()
    eq = equilibrium(dbf, ["CR", "VA"], ["B2", "LIQUID"], {v.T: 3000, v.P: 101325, v.N: 1})
    assert eq.Phase.values.squeeze()[0] == "B2"
    # The minimum of GM of B2 over its two site fractions of Cr
    assert_allclose(eq.GM.values.squeeze(), -214939.65623, atol=1e-4)
    assert_allclose(eq.Y.values.squeeze()[0, [0, 2]], 0.0125820, atol=1e-6)


@pytest.mark.solver
@pytest.mark.filterwarnings("ignore:The order-disorder model for:UserWarning")
@select_database("Al-Fe_sundman2009.tdb")
def test_eq_two_models_of_one_phase_at_one_composition(load_database):
    "Of two composition sets at one composition and 3e-5 J/mol apart, the lower composition set gets the amount."
    dbf = load_database()
    conds = {v.T: 1100, v.P: 101325, v.N: 1, v.X("FE"): 0.82}
    eq = equilibrium(dbf, ["AL", "FE", "VA"], ["BCC_A2", "A2_VA"], conds)
    assert set(np.unique(eq.Phase.values.squeeze())) - {""} == {"A2_VA"}
    assert_allclose(eq.GM.values.squeeze(), -65604.5867, atol=1e-3)
    # Which of the two composition sets leaves does not depend on the sign of a rounding error
    eq = equilibrium(dbf, ["AL", "FE", "VA"], ["BCC_A2", "A2_VA"], {**conds, v.T: 1200, v.X("FE"): (0.02, 0.99, 0.02)})
    assert set(np.unique(eq.Phase.values.squeeze())) - {""} == {"A2_VA"}
    assert not np.any(np.isnan(eq.GM.values))


@pytest.mark.solver
@select_database("femns.tdb")
def test_eq_ionic_liquid_with_few_cations_converges(load_database):
    "Negative curvature of the size of a 1e-8 defect concentration is followed at its own scale (sulfur-rich liquid)."
    dbf = load_database()
    conds = {v.T: 800, v.P: 101325, v.N: 1, v.X("MN"): 0.04, v.X("S"): 0.6}
    eq = equilibrium(dbf, ["FE", "MN", "S", "VA"], ["IONIC_LIQ"], conds)
    assert_allclose(eq.GM.values.squeeze(), -79208.507, atol=1e-2)
    assert_allclose(np.sort(eq.NP.values.squeeze()[:3]), [0.08615, 0.11108, 0.80277], atol=1e-5)


@pytest.mark.solver
@pytest.mark.filterwarnings("ignore:Type definitions using IF/THEN logic is not supported:UserWarning")
@select_database("Al-Fe-O_Lindwall2015.tdb")
def test_eq_oxide_melt_flat_cation_sublattice_converges(load_database):
    """
    In an Al2O3-Fe2O3 melt, steps along the nearly empty cation sublattice without an energy decrease do not stop
    convergence.
    """
    dbf = load_database()
    # Whether such a step occurs depends on rounding. Temperatures a millikelvin apart test several roundings.
    conds = {v.T: 2550 + 1e-3 * np.arange(-3, 4), v.P: 101325, v.N: 1, v.X("AL"): 0.22, v.X("O"): 0.6}
    eq = equilibrium(dbf, ["AL", "FE", "O", "VA"], ["IONIC_LIQ"], conds)
    assert_allclose(eq.GM.values.squeeze()[3], -381889.0016, atol=1e-3)
    assert_allclose(np.diff(eq.GM.values.squeeze()), -0.08128, atol=1e-5)
    assert_allclose(eq.NP.values.squeeze()[:, 0], 1, atol=1e-10)


@pytest.mark.solver
@select_database("cumg.tdb")
def test_eq_stoichiometric_phase_at_a_composition_given_to_ten_digits(load_database):
    """
    CuMg2 at X(CU) = 0.3333333333 is CuMg2 alone, not with 1e-10 of the neighbour that the rounding points to, also
    at 780 K, where the neighbour is the liquid.
    """
    dbf = load_database()
    conds = {v.T: [400, 780], v.P: 101325, v.N: 1, v.X("CU"): 0.3333333333}
    eq = equilibrium(dbf, ["CU", "MG", "VA"], list(dbf.phases.keys()), conds)
    assert set(np.unique(eq.Phase.values.squeeze())) - {""} == {"CUMG2"}
    assert_allclose(eq.NP.values.squeeze()[:, 0], 1.0, atol=1e-9)


@pytest.mark.solver
@select_database("cfe_broshe.tdb")
def test_eq_trace_element_in_a_phase_of_its_own(load_database):
    "Graphite dissolves no iron, so graphite with X(FE) = 1e-8 has 1e-8 of BCC_A2, which holds the iron."
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 300, v.X("FE"): 1e-8}
    eq = equilibrium(dbf, ["C", "FE", "VA"], ["BCC_A2", "GRAPHITE"], conds)
    assert list(eq.Phase.values.squeeze()[:2]) == ["GRAPHITE", "BCC_A2"]
    assert_allclose(eq.NP.values.squeeze()[:2], [1 - 1e-8, 1e-8], rtol=1e-6)


@pytest.mark.solver
@pytest.mark.filterwarnings("ignore:Type definitions using IF/THEN logic is not supported:UserWarning")
@select_database("Al-Fe-O_Lindwall2015.tdb")
def test_eq_configuration_fixed_without_absent_component_keeps_its_potentials(load_database):
    """
    Corundum without iron is Al2O3 with no freedom. Its undetermined chemical potentials are the least, not rounding
    error.
    """
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 1000, v.X('AL'): 0.4, v.X('O'): 0.6}
    eq = equilibrium(dbf, ['AL', 'FE', 'O', 'VA'], ['CORUNDUM'], conds)
    assert_allclose(eq.GM.values.squeeze(), -355587.5536, atol=1e-3)
    # Of the hyperplanes through one composition, the hyperplane with the least chemical potentials is G x / (x.x)
    x = np.array([0.4, 0.6])
    assert_allclose(eq.MU.sel(component=['AL', 'O']).values.squeeze(), -355587.5536 * x / (x @ x), atol=1e-2)


@pytest.mark.solver
@pytest.mark.filterwarnings("ignore:The order-disorder model for:UserWarning")
@select_database("alcfe_b2.tdb")
def test_solver_two_orderings_at_one_composition_do_not_share_the_amount(load_database):
    "The two orderings of B2 have one composition, and the result has one of them, not B2 + B2."
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 1000, v.X("AL"): 0.4}
    prf = PhaseRecordFactory(dbf, ["AL", "FE", "VA"], conds, instantiate_models(dbf, ["AL", "FE", "VA"], ["B2_BCC"]))
    statevars = np.array([101325.0, 1000.0])
    compsets = [CompositionSet(prf["B2_BCC"]), CompositionSet(prf["B2_BCC"])]
    # (AL, FE, VA) on each of the two equivalent sublattices, then VA
    compsets[0].update(np.array([0.78, 0.22, 1e-12, 0.02, 0.98, 1e-12, 1.0]), 0.2, statevars)
    compsets[1].update(np.array([0.02, 0.98, 1e-12, 0.78, 0.22, 1e-12, 1.0]), 0.8, statevars)
    assert local_equilibrium(compsets, equilibrium_problem(conds, compsets[0].phase_record)).converged
    assert_allclose(sorted(compset.NP for compset in compsets), [0.0, 1.0], atol=1e-10)


@pytest.mark.solver
@select_database("femns.tdb")
def test_eq_ionic_liquid_of_a_neutral_species_without_its_cations(load_database):
    "Without iron, the ionic liquid is sulfur alone, where Fe+2 fills the cation sublattice and P = 0."
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 1500, v.X("S"): 1}
    eq = equilibrium(dbf, ["FE", "S", "VA"], ["IONIC_LIQ"], conds)
    assert_allclose(eq.GM.values.squeeze(), float(dbf.symbols["GSSLIQ"].subs({v.T: 1500.0})), atol=1e-6)


@pytest.mark.solver
@select_database("halite_tivo.tdb")
def test_eq_cations_without_anions_stay_at_the_lower_limit(load_database):
    "Halite without oxygen has no anion to balance its cations, so it is (Ti,V,Va)(Va)."
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 1500, v.X("V"): 0.4}
    eq = equilibrium(dbf, ["TI", "V", "VA"], ["HALITE_B1"], conds)
    # The minimum of GM of (Ti,V,Va)(Va) over the vacancy fraction of the first sublattice
    assert_allclose(eq.GM.values.squeeze(), -81397.30082, atol=1e-4)


@pytest.mark.solver
@select_database("halite_tivo.tdb")
def test_eq_cations_without_anions_from_configurations_next_to_the_equilibrium(load_database):
    """
    Halite without oxygen reaches the same equilibrium with a configuration of Ti+3 and V+2 above the lower limit in the
    starting grid. A refinement does not move a cation above the lower limit against the charge balance.
    """
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 1500, v.X("V"): 0.4}
    wks = Workspace(dbf, ["TI", "V", "VA"], ["HALITE_B1"], conds)
    # Ti, Ti+2, Ti+3, V, Va, V+2, V+3 : Va
    near = np.squeeze(wks.eq.Y)[0, :8].copy()
    near[[2, 5]] = 1e-12
    near[:7] /= near[:7].sum()
    grid = np.concatenate([sample_phase_record(wks.phase_record_factory["HALITE_B1"]), [near]])
    seeded = Workspace(dbf, ["TI", "V", "VA"], ["HALITE_B1"], conds, calc_opts={"points": {"HALITE_B1": grid}})
    assert_allclose(seeded.get("GM"), wks.get("GM"), atol=1e-6)


@pytest.mark.solver
@select_database("halite_tivo.tdb")
def test_eq_steps_that_make_up_for_held_constituents_are_not_steps(load_database):
    """
    In halite with Ti+2 and Ti+3 at the lower limit, V+3 and O-2 at 2e-5 do not keep a step that makes up for the charge
    of the held Ti.
    """
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 800, v.X("TI"): 0.11, v.X("V"): 0.88}
    eq = equilibrium(dbf, ["TI", "V", "O", "VA"], ["HALITE_B1"], conds)
    assert_allclose(eq.GM.values.squeeze(), -31987.872, atol=1e-3)
    assert_allclose(np.sort(eq.NP.values.squeeze()[:2]), [0.0529156, 0.9470844], atol=1e-6)


@pytest.mark.solver
@select_database("2026-Dixon-Na-K-Cl-I.dat")
def test_eq_constituents_at_the_lower_limit_that_should_rise(load_database):
    """
    In molten NaCl with 5e-7 of K and I, quadruplets of K and I increase from the lower limit next to quadruplets that
    decrease.
    """
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 1800, v.X("I"): 5e-7, v.X("K"): 5e-7, v.X("NA"): 0.4999995}
    eq = equilibrium(dbf, ["CL", "I", "K", "NA"], ["MSCL"], conds)
    assert_allclose(eq.GM.values.squeeze(), -329155.6322, atol=1e-3)


@pytest.mark.solver
@select_database("2026-Dixon-Na-K-Cl-I.dat")
def test_eq_quadruplets_of_absent_components(load_database):
    "For molten NaCl in Na-K-Cl-I, the starting point and the solver leave out the quadruplets of the absent K and I."
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 1200, v.X("I"): 0, v.X("K"): 0, v.X("NA"): 0.5}
    eq = equilibrium(dbf, ["CL", "I", "K", "NA"], ["MSCL"], conds)
    assert_allclose(eq.GM.values.squeeze(), -271497.3442, atol=1e-3)
    # Of the hyperplanes through one composition, the hyperplane with the least chemical potentials
    assert_allclose(eq.MU.sel(component=["CL", "NA"]).values.squeeze(), [-271497.3442, -271497.3442], atol=1e-2)


@pytest.mark.solver
@select_database("pbsn.tdb")
def test_solver_melting_point_at_a_jump_of_the_energies(load_database):
    "Pb melts at the breakpoint of its functions (600.65 K), where solid and liquid jump past each other by 1e-3 J/mol."
    dbf = load_database()
    prf = PhaseRecordFactory(dbf, ["PB", "VA"], {v.N, v.P, v.T}, instantiate_models(dbf, ["PB", "VA"], ["FCC_A1", "LIQUID"]))
    for start in (597.0, 605.0):
        compsets = [CompositionSet(prf["FCC_A1"]), CompositionSet(prf["LIQUID"])]
        compsets[0].update(np.ones(prf["FCC_A1"].phase_dof), 1.0, np.array([101325.0, start]))
        compsets[1].update(np.ones(prf["LIQUID"].phase_dof), 0.0, np.array([101325.0, start]))
        compsets[1].fixed = True
        assert local_equilibrium(compsets, equilibrium_problem({v.N: 1, v.P: 101325}, prf)).converged
        assert_allclose(compsets[0].dof[1], 600.65, rtol=1e-8)


@pytest.mark.solver
@select_database("Al-Cu-Y.tdb")
def test_solver_fixed_phase_is_not_on_the_hyperplane_by_what_it_does_not_have(load_database):
    """
    Liquid and H_AL3Y with L_AL3Y at zero amount end on the Al-Y edge near 917 K. Below that, no chemical potential of
    Cu gives such a state.
    """
    dbf = load_database()
    comps = ["AL", "CU", "Y", "VA"]
    prf = PhaseRecordFactory(dbf, comps, {v.N, v.P, v.T}, instantiate_models(dbf, comps, ["LIQUID", "H_AL3Y", "L_AL3Y"]))
    for T, converges in ((918.7, True), (905.0, False)):
        statevars = np.array([101325.0, T])
        compsets = [CompositionSet(prf[name]) for name in ("L_AL3Y", "LIQUID", "H_AL3Y")]
        compsets[0].update(np.array([0.9999, 1e-4, 1.0]), 0.0, statevars)
        compsets[0].fixed = True
        compsets[1].update(np.array([0.968, 1e-3, 0.031]), 0.69, statevars)
        compsets[2].update(np.array([1.0, 1.0]), 0.31, statevars)
        result = local_equilibrium(compsets, equilibrium_problem({v.N: 1, v.P: 101325, v.T: T, v.X("Y"): 0.1},
                                                                 compsets[0].phase_record))
        assert result.converged == converges
        if converges:
            assert_allclose(result.chemical_potentials, [-37091.107, -134122.560, -230377.031], atol=1e-2)


@pytest.mark.solver
@select_database("TiO-17Yan.tdb")
def test_eq_constituents_at_the_lower_limit_with_a_large_determined_potential(load_database):
    """
    At 1 K, rutile sets MU(TI) to -6.6e7 J/mol. The constituents of Ti at the lower limit of the liquid then add about 1e-6
    J/mol to its energy, but rutile determines that potential, so the equilibrium converges.
    """
    dbf = load_database()
    eq = equilibrium(dbf, ["O", "TI", "VA"], ["ION", "RUTILE_C4"], {v.T: 1, v.P: 101325, v.N: 1, v.X("O"): 0.999655199909423})
    assert_allclose(eq.GM.values.squeeze(), -67351.38385, atol=1e-4)
    assert_allclose(eq.MU.values.squeeze(), [-44488.8381, -66351158.5384], atol=1e-3)


@pytest.mark.solver
@select_database("Ocadiz-Flores.dat")
def test_eq_phase_of_an_absent_element_is_no_candidate(load_database):
    """
    Without K, solid K is not part of the equilibrium, also where its energy at 1 K and 1e9 Pa is far below the fixed
    chemical potential of an absent element.
    """
    dbf = load_database()
    eq = equilibrium(dbf, ["K", "NI"], ["K_SOLID(S)", "NI(S)"], {v.T: 1, v.P: 1e9, v.N: 1, v.X("K"): 0})
    assert [phase for phase in eq.Phase.values.squeeze() if phase] == ["NI(S)"]
    assert_allclose(eq.GM.values.squeeze(), 0.0, atol=1e-6)


@pytest.mark.solver
@select_database("alcocrni.tdb")
def test_eq_energy_of_an_absent_element_does_not_change_the_equilibrium(load_database):
    "A constant of -1e8 J/mol added to the energy of the absent Ni in BCC_B2 leaves the two BCC_B2 of Al-Co-Cr."
    dbf = load_database()
    comps = ["AL", "CO", "CR", "NI", "VA"]
    models = instantiate_models(dbf, comps, ["BCC_B2"])
    models["BCC_B2"].models["shift"] = -1e8 * models["BCC_B2"].moles("NI", per_formula_unit=True)
    conds = {v.T: 1500, v.P: 101325, v.N: 1, v.X("CO"): 0.3, v.X("CR"): 0.3, v.X("NI"): 0}
    eq = equilibrium(dbf, comps, ["BCC_B2"], conds, model=models)
    assert list(eq.Phase.values.squeeze()[:2]) == ["BCC_B2", "BCC_B2"]
    assert_allclose(eq.GM.values.squeeze(), -107054.4331, atol=1e-3)
    assert_allclose(eq.MU.values.squeeze()[:3], [-115698.6576, -126722.7585, -75860.475], atol=1e-3)


@pytest.mark.solver
@select_database("halite_tivo.tdb")
def test_eq_cation_at_the_lower_limit_with_its_anion_held(load_database):
    """
    In O-V at 10 K and in O-Ti-V at 1 K, a cation of the metal halite is at the lower limit only through the held O-2
    of its charge balance. Each equilibrium is two halites.
    """
    dbf = load_database()
    eq = equilibrium(dbf, ["O", "V", "VA"], ["HALITE_B1"], {v.T: 10, v.P: 101325, v.N: 1, v.X("V"): 0.7166447964789676})
    assert_allclose(eq.GM.values.squeeze(), -101319.8987, atol=1e-3)
    assert_allclose(eq.MU.values.squeeze(), [-376039.8965, 7302.0312], atol=1e-3)
    eq = equilibrium(dbf, ["O", "TI", "V", "VA"], ["HALITE_B1"],
                     {v.T: 1, v.P: 101325, v.N: 1, v.X("O"): 0.059874380581836244, v.X("TI"): 0.5917995673698316})
    assert_allclose(eq.GM.values.squeeze(), 29995.9701, atol=1e-3)
    assert_allclose(eq.MU.values.squeeze(), [-600199.384, 70705.5179, 69156.5887], atol=1e-3)


@pytest.mark.solver
@select_database("KLiNdCl.tdb")
def test_solver_starts_from_the_chemical_potentials_of_its_composition_sets(load_database):
    """
    A step along the K2NdCl5 liquidus stays on its branch. The gradients of the liquid and the compound give the
    hyperplane of four components.
    """
    dbf = load_database()
    state = {v.T: 800, v.P: 1e5, v.N: 1}
    wks = Workspace(dbf, ["CL", "K", "LI", "ND", "VA"], ["IONIC_LIQUID", "K2NDCL5"],
                    {**state, v.X("K"): 0.175, v.X("LI"): 0.084, v.X("ND"): 0.1205})
    liquid, compound = sorted(wks.get_composition_sets(), key=lambda compset: compset.phase_record.phase_name)
    assert_allclose(liquid.X, [0.61960, 0.15994, 0.10087, 0.11960], atol=1e-5)
    # A step of a map along the liquidus, with the compound at zero amount and more lithium in the liquid
    compound.fixed = True
    compound.NP, liquid.NP = 0.0, 1.0
    result = local_equilibrium([compound, liquid], equilibrium_problem(
        {**state, v.MU("CL"): -200000, v.X("LI"): liquid.X[2] + 0.01}, liquid.phase_record))
    assert result.converged
    # The liquidus has this much lithium at two compositions. The other one has X(ND) = 0.068.
    assert_allclose(liquid.X, [0.61318, 0.16277, 0.11087, 0.11318], atol=1e-5)
    assert_allclose(result.chemical_potentials, [-200000, -334107.923, -277522.651, -610744.673], atol=1e-2)


@select_database("crtiv_ghosh.tdb")
def test_eq_composition_on_an_edge_is_the_subsystem(load_database):
    "A mole fraction of one, or a dependent component left with nothing, gives the equilibrium of the subsystem (gh-279)."
    dbf = load_database()
    phases = ["BCC_A2", "LIQUID"]
    state = {v.T: 1500, v.P: 101325, v.N: 1}
    unary = equilibrium(dbf, ["CR", "VA"], phases, state)
    corner = equilibrium(dbf, ["CR", "TI", "V", "VA"], phases, {**state, v.X("CR"): 1, v.X("TI"): 0})
    assert_allclose(corner.GM.values.squeeze(), unary.GM.values.squeeze(), rtol=1e-12)
    # The constituents of the absent components, at the lower limit of the site fractions, are within the tolerance
    assert_allclose(corner.MU.sel(component="CR").values.squeeze(), unary.MU.values.squeeze(), atol=1e-6)
    binary = equilibrium(dbf, ["CR", "TI", "VA"], phases, {**state, v.X("TI"): 0.5})
    edge = equilibrium(dbf, ["CR", "TI", "V", "VA"], phases, {**state, v.X("CR"): 0.5, v.X("TI"): 0.5})
    assert_allclose(edge.GM.values.squeeze(), binary.GM.values.squeeze(), rtol=1e-12)
    assert_allclose(edge.MU.sel(component=["CR", "TI"]).values.squeeze(), binary.MU.values.squeeze(), atol=1e-6)


@select_database("alcrni.tdb")
def test_eq_orderings_on_equivalent_sublattices_are_one_state(load_database):
    "Mirror images of the B2 in the equilibrium do not end the search for other B2, and the NiAl with more Ni is found."
    eq = equilibrium(load_database(), ["AL", "CR", "NI", "VA"], ["B2", "LIQUID"],
                     {v.T: 1300, v.P: 101325, v.N: 1, v.X("CR"): 0.04, v.X("NI"): 0.32})
    assert_allclose(eq.GM.values.squeeze(), -105923.6936, atol=1e-3)


@select_database("alcrni.tdb")
def test_eq_images_of_one_configuration_are_one_composition_set(load_database):
    "Grid points of the starting point that go to one B2 configuration and to its mirror image start one composition set."
    eq = equilibrium(load_database(), ["AL", "CR", "NI", "VA"], ["B2"],
                     {v.T: 1300, v.P: 101325, v.N: 1, v.X("AL"): 0.36, v.X("CR"): 0.25})
    # NiAl and the Cr-rich B2
    assert [phase for phase in eq.Phase.values.squeeze() if phase] == ["B2", "B2"]
    assert_allclose(eq.NP.values.squeeze()[:2], [0.767868, 0.232132], atol=1e-6)
    assert_allclose(eq.GM.values.squeeze(), -102925.9011, atol=1e-3)


@select_database("TiN-08And-A.tdb")
def test_eq_starts_at_the_images_of_a_state_are_not_other_starts(load_database):
    """
    For titanium nitride with six equivalent nitrogen sublattices, the images of a state in the equilibrium do not use
    up the starts.
    """
    eq = equilibrium(load_database(), ["N", "TI", "VA"], ["FCC_7SL", "TI2N_C4"], {v.T: 1085.1, v.P: 1e5, v.N: 1, v.X("TI"): 0.59})
    assert_allclose(eq.GM.values.squeeze(), -183794.2238, atol=1e-3)


@select_database("Cr-Fe-Ni_shallow_bcc.tdb")
def test_eq_start_in_a_basin_less_than_half_a_site_fraction_away(load_database):
    """
    The candidate search starts in the basin of a Cr-rich BCC_A2 whose grid points are 0.4 in a site fraction from the
    best grid point.
    """
    eq = equilibrium(load_database(), ["CR", "FE", "NI", "VA"], ["BCC_A2"],
                     {v.T: 1300, v.P: 101325, v.N: 1, v.X("FE"): 0.11, v.X("NI"): 0.39})
    assert_allclose(np.sort(eq.NP.values.squeeze()[:2]), [0.005326, 0.994674], atol=1e-6)
    assert_allclose(eq.GM.values.squeeze(), -66355.6707, atol=1e-4)


@select_database("PbSe-12Liu.tdb")
def test_eq_dilute_state_next_to_an_endmember(load_database):
    "The Se-rich liquid next to the Se endmember is found."
    eq = equilibrium(load_database(), ["PB", "SE", "VA"], ["LIQUID", "PBSE_B1"],
                     {v.T: 946.71, v.P: 1e5, v.N: 1, v.X("SE"): 0.7354})
    assert_allclose(np.sort(eq.X.sel(component="SE").values.squeeze()[:2]), [0.5, 0.97207], atol=1e-5)
    assert_allclose(eq.GM.values.squeeze(), -82325.5950, atol=1e-3)


@pytest.mark.solver
@select_database("Al-Cu-Y.tdb")
def test_eq_fraction_that_the_formula_fixes_says_nothing_about_the_potentials(load_database):
    """
    For (Al,Cu)3Y at X(Y) = 0.25, no configuration changes X(Y), and the row of X(Y) does not move the chemical
    potentials.
    """
    eq = equilibrium(load_database(), ["AL", "CU", "Y", "VA"], ["L_AL3Y"],
                     {v.T: 800, v.P: 101325, v.N: 1, v.X("CU"): [0.3, 0.305], v.X("Y"): 0.25})
    potentials = eq.MU.values.reshape(2, 3)
    # The exchange of Al and Cu determines one difference, the energy one sum
    assert_allclose(potentials[:, 1] - potentials[:, 0], [19730.0488, 20634.3154], atol=1e-3)
    assert_allclose(eq.GM.values.squeeze(), [-81845.3278, -81744.4165], atol=1e-3)
    # The conditions do not determine the chemical potentials along (1, 1, -3), so that part of the chemical potentials
    # is zero
    assert_allclose(potentials @ [1, 1, -3], 0, atol=1e-3)


@pytest.mark.solver
@select_database("crtiv_ghosh.tdb")
def test_eq_prescribed_potential_with_the_largest_fraction(load_database):
    "MU(CR) and X(TI) = 0.6 at 1300 K are the BCC_A2 at X(CR) = 0.2 that has that MU(CR), not NaN."
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 1300, v.X("TI"): 0.6, v.MU("CR"): -67574.78996604}
    eq = equilibrium(dbf, ["CR", "TI", "V", "VA"], list(dbf.phases.keys()), conds)
    assert_allclose(eq.GM.values.squeeze(), -71596.25386946, atol=1e-6)
    assert_allclose(eq.X.values.squeeze()[0, 0], 0.2, atol=1e-8)


@pytest.mark.solver
@select_database("AlTe-19Shi.tdb")
def test_eq_phase_amounts_add_up_to_the_moles_of_the_system(load_database):
    "The amounts of the phases add up to N to rounding error."
    eq = equilibrium(load_database(), ["AL", "TE", "VA"], ["LIQUID"], {v.T: 1300, v.P: 101325, v.N: 1, v.X("TE"): 0.42})
    assert_allclose(np.nansum(eq.NP.values), 1, rtol=0, atol=4 * np.finfo(float).eps)


NBNI_DELTA_NBNI8_TDB = """
ELEMENT NB BCC_A2 92.906 5220.0 36.27 !
ELEMENT NI FCC_A1 58.69 4787.0 29.796 !
ELEMENT VA VACUUM 0.0 0.0 0.0 !
FUNCTION GHSERNB 298.15 -3.5011E-7*T**3 + 0.000203475*T**2 - 26.4711*T*LN(T) + 142.045475*T - 8519.353 + 93399*T**(-1);
    2750.0 Y -41.77*T*LN(T) + 271.720843*T - 37669.3 + 1.52824E+32*T**(-9); 6000.0 N !
FUNCTION GHSERNI 273.0 -0.0048407*T**2 - 22.096*T*LN(T) + 117.854*T - 5179.159;
    1728.0 Y -43.1*T*LN(T) + 279.135*T - 27840.655 + 1.12754E+31*T**(-9); 6000.0 N !
TYPE_DEFINITION % SEQ * !
DEFINE_SYSTEM_DEFAULT ELEMENT 2 !
DEFAULT_COMMAND DEFINE_SYSTEM_ELEMENT VA !
PHASE DELTA % 3 1.0 1.0 2.0 !
CONSTITUENT DELTA :NB,NI:NB,NI:NB,NI: !
PHASE NBNI8 % 2 1.0 8.0 !
CONSTITUENT NBNI8 :NB:NI: !
PARAMETER G(DELTA,NB:NB:NB;0) 298.15 4*GHSERNB# + 75531.9589; 6000.0 N !
PARAMETER G(DELTA,NI:NI:NI;0) 298.15 4*GHSERNI# + 9108.14077; 6000.0 N !
PARAMETER G(DELTA,NB:NB:NI;0) 298.15 2*GHSERNB# + 2*GHSERNI# - 51972.3634; 6000.0 N !
PARAMETER G(DELTA,NB:NI:NB;0) 298.15 3*GHSERNB# + GHSERNI# + 44073.1739; 6000.0 N !
PARAMETER G(DELTA,NB:NI:NI;0) 298.15 8.15289*T*LN(T) - 47.2511071*T - 111189.0 + GHSERNB# + 3*GHSERNI#; 6000.0 N !
PARAMETER G(DELTA,NI:NB:NB;0) 298.15 3*GHSERNB# + GHSERNI# + 44215.9711; 6000.0 N !
PARAMETER G(DELTA,NI:NB:NI;0) 298.15 0.1474*T*LN(T) + 8.8536863815839*T - 129712.630565805 + GHSERNB# + 3*GHSERNI#; 6000.0 N !
PARAMETER G(DELTA,NI:NI:NB;0) 298.15 2*GHSERNB# + 2*GHSERNI# - 51972.3634; 6000.0 N !
PARAMETER G(DELTA,NB:NB,NI:NI;0) 298.15 -10000; 6000.0 N !
PARAMETER G(DELTA,NB,NI:NB:NI;0) 298.15 -10000; 6000.0 N !
PARAMETER G(DELTA,NB,NI:NI:NI;0) 298.15 -5000; 6000.0 N !
PARAMETER G(DELTA,NI:NB,NI:NI;0) 298.15 -5000; 6000.0 N !
PARAMETER G(NBNI8,NB:NI;0) 298.15 23.195821*T - 162557.48 + GHSERNB# + 8*GHSERNI#; 6000.0 N !
"""


@pytest.mark.solver
def test_eq_issue766_near_stoichiometric_chemical_potentials():
    "Nb-Ni at the ideal compositions of line compound NbNi8 and near-stoichiometric Ni3Nb (DELTA) (gh-766)."
    # DELTA and NBNI8 of Sun et al., Calphad 82 (2023) 102563
    wks = Workspace(Database(NBNI_DELTA_NBNI8_TDB), ["NB", "NI", "VA"], ["DELTA", "NBNI8"],
                    {v.N: 1, v.P: 101325, v.T: 425, v.X("NB"): [1/9, 0.25]})
    assert_allclose(wks.get(v.NP("NBNI8")), [1, np.nan])
    assert_allclose(wks.get(v.NP("DELTA")), [np.nan, 1])
    assert_allclose(wks.get("GM"), [-30122.569, -44994.236484], atol=1e-3)
    # The chemical potentials of NBNI8 alone are not determined. Those of DELTA are set by its antisites (~1e-12);
    # expected values from the analytic dilute antisite equilibrium, in which one antisite (3e-15) is below the 1e-14
    # site fraction floor, which costs ~15 J/mol
    assert_allclose([wks.get(v.MU("NB"))[1], wks.get(v.MU("NI"))[1]], [-72186.949, -35929.999], atol=50.0)


@pytest.mark.solver
@select_database("TiO-17Yan.tdb")
def test_eq_dilute_oxygen_in_bcc_titanium(load_database):
    "BCC titanium with 5 ppm oxygen at 1273.15 K."
    wks = Workspace(load_database(), ["O", "TI", "VA"], ["BCC_A2"], {v.N: 1, v.P: 1e5, v.T: 1273.15, v.X("O"): 5e-6})
    assert_allclose(wks.get("GM"), -64211.338, atol=1e-3)


ALFESI_COST507_TDB = """
ELEMENT VA VACUUM 0 0 0 !
ELEMENT AL FCC_A1 26.982 4577.3 28.322 !
ELEMENT FE BCC_A2 55.847 4489 27.28 !
ELEMENT SI DIAMOND_A4 28.085 3217.5 18.82 !
FUNCTION GHSERAL 298.15 -7976.15+137.093038*T-24.3671976*T*LOG(T)-1.884662E-3*T**2-0.877664E-6*T**3+74092*T**(-1);
    700.00 Y -11276.24+223.048446*T-38.5844296*T*LOG(T)+18.531982E-3*T**2-5.764227E-6*T**3+74092*T**(-1);
    933.47 Y -11278.378+188.684153*T-31.748192*T*LOG(T)-1230.524E25*T**(-9); 2900.00 N !
FUNCTION GHSERFE 298.15 1225.7+124.134*T-23.5143*T*LOG(T)-4.39752E-3*T**2-0.058927E-6*T**3+77359*T**(-1);
    1811.00 Y -25383.581+299.31255*T-46*T*LOG(T)+2296.03E28*T**(-9); 6000.00 N !
FUNCTION GHSERSI 298.15 -8162.609+137.236859*T-22.8317533*T*LOG(T)-1.912904E-3*T**2-0.003552E-6*T**3+176667*T**(-1);
    1687.00 Y -9457.642+167.281367*T-27.196*T*LOG(T)-420.369E28*T**(-9); 3600.00 N !
TYPE_DEFINITION % SEQ * !
TYPE_DEFINITION F GES AMEND_PHASE_DESCRIPTION FCC_A1 MAGNETIC -3 0.280 !
PHASE FCC_A1 %F 2 1 1 !
CONSTITUENT FCC_A1 :AL,FE,SI:VA: !
PHASE DIAMOND_A4 % 1 1 !
CONSTITUENT DIAMOND_A4 :AL,SI: !
PHASE ALFESI_BETA % 3 14 3 3 !
CONSTITUENT ALFESI_BETA :AL:FE:SI: !
PARAMETER G(FCC_A1,AL:VA;0) 298.15 GHSERAL; 6000 N !
PARAMETER G(FCC_A1,FE:VA;0) 298.15 -236.7+132.416*T-24.6643*T*LOG(T)-3.75752E-3*T**2-0.058927E-6*T**3+77359*T**(-1);
    1811.00 Y -27097.396+300.25256*T-46*T*LOG(T)+2788.54E28*T**(-9); 6000.00 N !
PARAMETER TC(FCC_A1,FE:VA;0) 298.15 -201; 6000 N !
PARAMETER BMAGN(FCC_A1,FE:VA;0) 298.15 -2.1; 6000 N !
PARAMETER G(FCC_A1,SI:VA;0) 298.15 51000-21.8*T+GHSERSI; 6000 N !
PARAMETER G(FCC_A1,AL,FE:VA;0) 298.15 -76066.1+18.6758*T; 6000 N !
PARAMETER G(FCC_A1,AL,FE:VA;1) 298.15 21167.4+1.3398*T; 6000 N !
PARAMETER G(FCC_A1,AL,SI:VA;0) 298.15 -3143.78+0.39297*T; 6000 N !
PARAMETER G(FCC_A1,FE,SI:VA;0) 298.15 -125247.7+41.166*T; 6000 N !
PARAMETER G(FCC_A1,FE,SI:VA;1) 298.15 -142707.6; 6000 N !
PARAMETER G(FCC_A1,FE,SI:VA;2) 298.15 89907.3; 6000 N !
PARAMETER G(DIAMOND_A4,AL;0) 298.15 30*T+GHSERAL; 6000 N !
PARAMETER G(DIAMOND_A4,SI;0) 298.15 GHSERSI; 6000 N !
PARAMETER G(DIAMOND_A4,AL,SI;0) 298.15 113246.16-47.55509*T; 6000 N !
PARAMETER G(ALFESI_BETA,AL:FE:SI;0) 298.15 -391310.9+55.847561*T+14*GHSERAL+3*GHSERFE+3*GHSERSI; 6000 N !
"""


@pytest.mark.solver
def test_eq_dilute_iron_carried_by_a_line_compound():
    "Al-Si with dilute Fe, almost all of it in the line compound ALFESI_BETA, at 700 K."
    # FCC_A1, DIAMOND_A4 and ALFESI_BETA of COST507
    wks = Workspace(Database(ALFESI_COST507_TDB), ["AL", "FE", "SI", "VA"], ["ALFESI_BETA", "DIAMOND_A4", "FCC_A1"],
                    {v.N: 1, v.P: 101325, v.T: 700, v.X("SI"): 0.19, v.X("FE"): [1e-4, 1e-5]})
    assert_allclose(wks.get("GM"), [-23496.0764, -23485.7990], atol=1e-3)


@select_database("COST507.tdb")
def test_eq_cost507_quinary_five_phase_equilibrium(load_database):
    "Al-Cu-Mg-Si-Zn at 550 K: five-phase equilibrium, where the first solve from the starting point does not converge."
    dbf = load_database()
    phases = ["ALCU_DELTA", "ALCU_ZETA", "BCC_B2", "DIAMOND_A4", "GAMMA_D83", "HCP_A3", "MG2SI"]
    conds = {v.N: 1, v.P: 101325, v.T: 550.0, v.X("CU"): 0.30127131394180595, v.X("MG"): 0.1670765134883564,
             v.X("SI"): 0.2630414006900153, v.X("ZN"): 0.06069273405911062}
    eq = equilibrium(dbf, ["AL", "CU", "MG", "SI", "ZN", "VA"], phases, conds)
    assert set(np.unique(eq.Phase.values.squeeze())) - {""} == {"ALCU_DELTA", "ALCU_ZETA", "DIAMOND_A4", "HCP_A3", "MG2SI"}
    assert_allclose(eq.GM.values.squeeze(), -34101.0872, atol=1e-3)
    # component order: AL, CU, MG, SI, ZN; no phase of the database has a positive driving force against these
    assert_allclose(eq.MU.values.squeeze(), [-32676.447, -45418.318, -50329.821, -12176.942, -33148.237], rtol=1e-5)


@pytest.mark.solver


@select_database("TaNbTi-ion.tdb")
def test_eq_ionic_liquid_dilute_cation_solid_liquid_two_phase(load_database):
    "BCC + ionic liquid in Ta-Nb-Ti with the TaO-22Geb Ta description: TA+5 in ION is ~1e-8 in the metallic liquid."
    dbf = load_database()
    eq = equilibrium(dbf, ["NB", "TA", "TI", "VA"], ["BCC_A2", "ION"],
                     {v.T: 2300, v.P: 101325, v.N: 1, v.X("NB"): 0.2, v.X("TI"): 0.6})
    # Expected values from the same database without TA+5 in ION
    assert set(np.unique(eq.Phase.values.squeeze())) - {""} == {"BCC_A2", "ION"}
    assert_allclose(eq.GM.values.squeeze(), -172623.6158, atol=1e-2)
    amounts = {str(p): float(n) for p, n in zip(eq.Phase.values.squeeze(), eq.NP.values.squeeze()) if p}
    assert_allclose([amounts["BCC_A2"], amounts["ION"]], [0.19581, 0.80419], atol=1e-4)
    # component order: NB, TA, TI
    assert_allclose(eq.MU.values.squeeze(), [-179676.07, -190160.362, -164427.216], rtol=1e-5)


# Reference values: global minimum checked against every ordering arrangement (A1, L12, L10, B2, A2) of every phase,
# relaxed at fixed composition. The invariants are B2_BCC+LIQUID+L12 at 1645.6 K and LIQUID+L12+A1 at 1647.3 K.

@pytest.mark.solver
@select_database("AlNi-22Yan.tdb")
def test_eq_alni_ordered_and_disordered_fcc_between_invariants(load_database):
    "Al-Ni between the B2_BCC+LIQUID+L12 and LIQUID+L12+A1 invariants: ordered (L12) + disordered (A1) FCC_4SL (gh-762)."
    dbf = load_database()
    wks = Workspace(dbf, ['AL', 'NI', 'VA'], ['B2_BCC', 'FCC_4SL', 'LIQUID'],
                    {v.N: 1, v.P: 101325, v.T: 1646.5, v.X('NI'): 0.765})
    assert_allclose(wks.get('GM'), -123984.8372, atol=0.05)
    assert_allclose([wks.get(v.MU('AL')), wks.get(v.MU('NI'))], [-199439.1875, -100806.0498], atol=0.1)
    assert_allclose([wks.get(v.NP('B2_BCC')), wks.get(v.NP('LIQUID'))], np.nan)
    # one entry per FCC_4SL composition set, compared in order of increasing X(NI): L12, then A1
    x_ni = np.ravel(wks.get(v.X('FCC_4SL', 'NI')))
    order = np.argsort(x_ni)
    assert_allclose(np.ravel(wks.get(v.NP('FCC_4SL')))[order], [0.845269, 0.154731], atol=1e-4)
    assert_allclose(x_ni[order], [0.761402, 0.784653], atol=1e-4)
    # sorted Ni site fractions of the four sublattices: L12 has one Al-rich sublattice, A1 none
    y_ni = np.array([np.ravel(wks.get(v.Y('FCC_4SL', s, 'NI'))) for s in range(4)]).T[order]
    assert_allclose(np.sort(y_ni, axis=1), [[0.142064, 0.967849, 0.967849, 0.967849], [0.784653] * 4], atol=1e-4)


@pytest.mark.solver
@select_database("AlNi-22Yan.tdb")
def test_eq_alni_b2_and_ordered_fcc_below_invariants(load_database):
    "Al-Ni below the B2_BCC+LIQUID+L12 invariant: B2_BCC + ordered (L12) FCC_4SL (gh-762)."
    dbf = load_database()
    wks = Workspace(dbf, ['AL', 'NI', 'VA'], ['B2_BCC', 'FCC_4SL', 'LIQUID'],
                    {v.N: 1, v.P: 101325, v.T: 1640, v.X('NI'): 0.735})
    assert_allclose(wks.get('GM'), -126354.1293, atol=0.05)
    assert_allclose([wks.get(v.MU('AL')), wks.get(v.MU('NI'))], [-196028.1238, -101233.5733], atol=0.1)
    assert_allclose(wks.get(v.NP('LIQUID')), np.nan)
    assert_allclose([wks.get(v.NP('B2_BCC')), wks.get(v.NP('FCC_4SL'))], [0.501801, 0.498199], atol=1e-4)
    assert_allclose([wks.get(v.X('B2_BCC', 'NI')), wks.get(v.X('FCC_4SL', 'NI'))], [0.716620, 0.753513], atol=1e-4)
    # sorted Ni site fractions: B2 has a Ni-rich and an Al-rich sublattice, L12 one Al-rich sublattice
    assert_allclose(np.sort([wks.get(v.Y('B2_BCC', s, 'NI')) for s in range(2)]), [0.435702, 0.997516], atol=1e-4)
    assert_allclose(np.sort([wks.get(v.Y('FCC_4SL', s, 'NI')) for s in range(4)]),
                    [0.110135, 0.967973, 0.967973, 0.967973], atol=1e-4)


@pytest.mark.solver


@pytest.mark.solver
@select_database("TiO-17Yan.tdb")
def test_eq_oxygen_bisection_from_bcc_titanium(load_database):
    "Bisection on oxygen from BCC titanium at 1273.15 K: HCP_A3 is the first other phase, at X(O)=0.019505."
    wks = Workspace(load_database(), ["O", "TI", "VA"], ["BCC_A2", "HCP_A3", "TIO_ALPHA", "TI3O2"],
                    {v.N: 1, v.P: 1e5, v.T: 1273.15, v.X("O"): 0})

    def phases_other_than_bcc(x_o):
        wks.conditions[v.X("O")] = x_o
        phases = {str(p) for p in np.ravel(wks.eq.Phase) if p}
        assert len(phases) > 0
        return phases - {"BCC_A2"}

    assert phases_other_than_bcc(0) == set()
    lo, hi = 0, 0.3
    while hi - lo > 1e-5:
        if phases_other_than_bcc((lo + hi) / 2):
            hi = (lo + hi) / 2
        else:
            lo = (lo + hi) / 2
    assert phases_other_than_bcc(hi) == {"HCP_A3"}
    # boundary from the driving force of HCP_A3 against BCC_A2 alone
    assert_allclose(hi, 0.019505, atol=2e-5)
