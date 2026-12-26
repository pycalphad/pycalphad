from numpy.testing import assert_allclose
import numpy as np
from pycalphad import Database, Model, Workspace, variables as v
from pycalphad.core.conditions import ConditionError
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.property_framework import as_property, ComputableProperty, JanssonDerivative, T0, IsolatedPhase, DormantPhase
from pycalphad.property_framework.units import Q_, unit_conversion_context
from pycalphad.tests.fixtures import load_database, select_database
import pytest
from collections import Counter

@pytest.mark.solver
@select_database("alzn_mey.tdb")
def test_workspace_creation(load_database):
    dbf = load_database()
    Workspace() # test empty workspace creation
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.T: (300, 1000, 10), v.X('ZN'): 0.3})
    wks2 = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1', 'HCP_A3', 'LIQUID'],
                     {v.N: 1, v.P: 1e5, v.T: (300, 1000, 10), v.X('ZN'): 0.3})
    assert_allclose(wks.eq.GM, wks2.eq.GM)

@select_database("alzn_mey.tdb")
def test_workspace_dependency_init_order(load_database):
    dbf = load_database()
    attrcounter = Counter()
    class TestWorkspace(Workspace):
        def __setattr__(self, attr, val):
            attrcounter[attr] += 1
            super().__setattr__(attr, val)
    twks = TestWorkspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                         conditions={v.N: 1, v.P: 1e5, v.T: (300, 1000, 10), v.X('ZN'): 0.3})
    del attrcounter['_suspend_dependency_updates']
    firstcase = set(attrcounter.values())
    models = twks.models
    phase_record_factory = twks.phase_record_factory
    attrcounter.clear()
    twks = TestWorkspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                         conditions={v.N: 1, v.P: 1e5, v.T: (300, 1000, 10), v.X('ZN'): 0.3},
                         models=models, phase_record_factory=phase_record_factory)
    del attrcounter['_suspend_dependency_updates']
    secondcase = set(attrcounter.values())
    assert len(firstcase) == 1 and next(iter(firstcase)) == 1
    assert len(secondcase) == 1 and next(iter(secondcase)) == 1

@select_database("alzn_mey.tdb")
def test_workspace_with_the_phase_record_factory_of_more_phases_calculates_only_its_phases(load_database):
    "A Workspace calculates only its phases, also with the phase record factory of a Workspace of more phases."
    dbf = load_database()
    conditions = {v.N: 1, v.P: 1e5, v.T: 400, v.X('ZN'): 0.3}
    wks = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1', 'HCP_A3', 'LIQUID'], conditions)
    fcc = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1'], conditions, models=wks.models,
                    phase_record_factory=wks.phase_record_factory)
    assert set(np.squeeze(wks.eq.Phase)) - {''} == {'FCC_A1', 'HCP_A3'}
    assert set(np.squeeze(fcc.eq.Phase)) - {''} == {'FCC_A1'}

@select_database("alzn_mey.tdb")
def test_workspace_conditions_change_clear_result(load_database):
    dbf = load_database()
    wks = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1', 'HCP_A3', 'LIQUID'],
                    {v.N: 1, v.P: 1e5, v.T: (300, 1000, 100), v.X('ZN'): 0.3})
    assert wks._eq is None
    # Attribute access will trigger calculation
    assert wks.eq is not None
    assert wks._eq is wks.eq
    assert len(wks.eq.coords['T']) == 7
    # Conditions change should clear previous result
    wks.conditions[v.T] = 600
    # Check private member so that calculation is not triggered again
    assert wks._eq is None
    # New calculation result will have different shape
    assert len(wks.eq.coords['T']) == 1

@select_database("alzn_mey.tdb")
def test_workspace_conditions_specify_units(load_database):
    dbf = load_database()
    wks = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1', 'HCP_A3', 'LIQUID'],
                    {v.N: 1, v.P: 1e5, v.T['degC']: (0, 100, 1), v.X('ZN'): 0.3})
    assert_allclose(wks.conditions[v.T], np.arange(0., 100., 1.) + 273.15)
    wks.conditions[v.T['degC']] = (10, 300, 5)
    assert_allclose(wks.conditions[v.T], np.arange(10., 300., 5.) + 273.15)
    assert_allclose(wks.get(v.T), np.arange(10., 300., 5.) + 273.15)
    assert_allclose(wks.get(v.T['degC']), np.arange(10., 300., 5.))

@select_database("alzn_mey.tdb")
def test_meta_property_creation(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.T: (300, 1000, 10), v.X('ZN'): 0.3})
    my_tzero = T0('FCC_A1', 'HCP_A3', wks=wks)
    assert isinstance(my_tzero, ComputableProperty)

@select_database("alzn_mey.tdb")
def test_tzero_property(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.T: 600, v.X('ZN'): (0.01,1-0.01,0.01)})
    my_tzero = T0('FCC_A1', 'HCP_A3', wks=wks)
    my_tzero.maximum_value = 1700 # ZN reference state in this database is not valid beyond this temperature
    assert isinstance(my_tzero, ComputableProperty)
    assert my_tzero.property_to_optimize == v.T
    t0_values = wks.get(my_tzero)
    assert_allclose(np.nanmax(t0_values), 1686.814152)
    wks.conditions[v.X('ZN')] = 0.3
    my_tzero.property_to_optimize = v.X('ZN')
    my_tzero.minimum_value = 0.0
    my_tzero.maximum_value = 1.0
    t0_composition = wks.get(my_tzero)
    assert_allclose(t0_composition, 0.86119, atol=my_tzero.residual_tol)

@select_database("alzn_mey.tdb")
def test_isolated_phase_with_suspended_parent(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1'],
                    conditions={v.N: 1, v.P: 1e5, v.T: 600, v.X('ZN'): 0.3})
    # liquid is not entered in the parent workspace
    iph = IsolatedPhase('LIQUID', wks=wks)
    energy = wks.get(iph('GM'))
    assert not np.any(np.isnan(energy))

@select_database("alzn_mey.tdb")
def test_jansson_derivative_binary_temperature(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.T: 300, v.X('ZN'): 0.3})
    x, y_dot = wks.get('T', 'MU(AL).T')
    # Checked by finite difference
    assert_allclose(y_dot, -28.775364)


@select_database("alzn_mey.tdb")
def test_jansson_derivatives_of_the_chemical_potential_of_an_absent_element_are_nan(load_database):
    "The chemical potential of the absent ZN is -inf, so it has no derivatives, and that of AL has derivatives."
    wks = Workspace(load_database(), ['AL', 'ZN', 'VA'], ['FCC_A1', 'LIQUID'], {v.N: 1, v.P: 1e5, v.T: 600, v.X('ZN'): 0})
    assert np.isneginf(np.squeeze(wks.get('MU(ZN)')))
    assert np.all(np.isnan(wks.get('MU(ZN).T', 'MU(ZN).N')))
    assert np.isfinite(np.squeeze(wks.get('MU(AL).T')))


@pytest.mark.solver
@pytest.mark.parametrize("N", [1.0, 2.0, 5.0])
@select_database("alzn_mey.tdb")
def test_non_unity_N_conditions_workspace(load_database, N):
    """Workspace point calculations with N != 1 return intensive molar properties and extensive amounts."""
    dbf = load_database()
    wks = Workspace(dbf, ["AL", "VA"], ["FCC_A1"], {v.N: N, v.P: 1.0e5, v.T: 300.0})
    expected_GM = -8496.605669599447  # J/mol-atom, computed by hand
    GM = np.squeeze(wks.get('GM'))
    G = np.squeeze(wks.get('G'))
    NP = np.squeeze(wks.get('NP(FCC_A1)'))
    MU_AL = np.squeeze(wks.get('MU(AL)'))
    assert_allclose(GM, expected_GM, atol=1e-5)  # intensive, independent of N
    assert_allclose(MU_AL, expected_GM, atol=1e-5)
    assert_allclose(NP, N)  # extensive; 1 mole of f.u. per mole of atoms in FCC_A1
    assert_allclose(G, expected_GM * N, rtol=1e-10)  # extensive
    # The stored equilibrium dataset GM is intensive and consistent with the property framework
    assert_allclose(np.squeeze(wks.eq.GM), GM, rtol=1e-10)
    # Jansson derivatives of intensive properties are intensive: dGM/dT == -SM
    dGM_dT = np.squeeze(wks.get('GM.T'))
    SM = np.squeeze(wks.get('SM'))
    assert_allclose(dGM_dT, -SM, rtol=1e-6)


@pytest.mark.solver
@select_database("alzn_mey.tdb")
def test_non_unity_N_conditions_workspace_two_phase(load_database):
    """Two-phase equilibrium at N=2: intensive properties match N=1; extensive amounts scale with N."""
    dbf = load_database()
    components = ['AL', 'ZN', 'VA']
    phases = ['FCC_A1', 'HCP_A3', 'LIQUID']
    conds = {v.P: 101325, v.T: 500, v.X('ZN'): 0.7}
    wks_1 = Workspace(dbf, components, phases, {v.N: 1.0, **conds})
    wks_2 = Workspace(dbf, components, phases, {v.N: 2.0, **conds})
    # Intensive properties are independent of N
    for prop in ['GM', 'X(ZN)', 'MU(ZN)', 'GM.T']:
        assert_allclose(np.squeeze(wks_2.get(prop)), np.squeeze(wks_1.get(prop)), rtol=1e-6,
                        err_msg=f'{prop} should be independent of N')
    # Extensive properties scale linearly with N
    assert_allclose(np.squeeze(wks_2.get('G')), 2.0 * np.squeeze(wks_1.get('G')), rtol=1e-6)
    # Stored phase amounts sum to N
    assert_allclose(np.nansum(wks_1.eq.NP), 1.0, atol=1e-8)
    assert_allclose(np.nansum(wks_2.eq.NP), 2.0, atol=1e-8)


@select_database("alnipt.tdb")
def test_jansson_derivative_with_invalid_mass_conditions(load_database):
    """
    CPF values including Jansson derivatives computed for conditions that are invalid should produce NaN.
    """
    dbf = load_database()
    wks = Workspace(dbf, ["AL", "NI", "PT"], ["LIQUID"], {v.T: 298.15, v.P: 101325, v.N: 1, v.X("AL"): 0.6, v.X("PT"): 0.6})
    T = wks.get("T")
    assert np.isnan(T)
    GM = wks.get("GM")
    assert np.isnan(GM)
    dGM_dT = wks.get("GM.T")
    assert np.isnan(dGM_dT)

@select_database("alzn_mey.tdb")
def test_condition_zero_length(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.X('ZN'): 0.3})
    # Note that 100 < 300; this expands to a zero-length array
    with pytest.raises(ConditionError):
        wks.conditions[v.T] = (300, 100, 10)

@select_database("alzn_mey.tdb")
def test_get_composition_sets(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.T: 300, v.X('ZN'): 0.3})
    compsets = wks.get_composition_sets()
    assert len(compsets) == 2
    assert all(isinstance(c, CompositionSet) for c in compsets)

    wks.conditions[v.T] = (300, 1000, 10)
    # this function only works for point calculations
    with pytest.raises(ConditionError):
        wks.get_composition_sets()

@select_database("alzn_mey.tdb")
def test_condition_nonexistent_component(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.T: 300})
    with pytest.raises(ConditionError):
        wks.conditions[v.X('FE')] = 0.3
    with pytest.raises(ConditionError):
        wks.conditions[v.W('FE')] = 0.3
    with pytest.raises(ConditionError):
        wks.conditions[v.Y('FCC_A1', 0, 'FE')] = 0.3
    with pytest.raises(ConditionError):
        wks.conditions[v.X('AL')/v.X('FE')] = 0.3

@select_database("alzn_mey.tdb")
def test_jansson_derivative_binary_composition(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.T: 600, v.X('ZN'): 0.1})
    x, y_dot = wks.get('X(ZN)', 'MU(AL).X(ZN)')
    # Checked by finite difference
    assert_allclose(y_dot, -2806.93592)

@select_database("cumg.tdb")
def test_jansson_derivative_multiple_atoms_per_formula_unit(load_database):
    "Derivatives involving phase amounts are per mole of atoms; CU2MG has three atoms per formula unit"
    dbf = load_database()
    conditions = {v.N: 1, v.P: 101325, v.T: 700, v.X('MG'): 0.2}
    wks = Workspace(dbf, ['CU', 'MG', 'VA'], ['FCC_A1', 'CU2MG'], conditions)
    derivatives = wks.get('NP(CU2MG).T', 'HM.T')
    # Central finite difference. Much smaller steps are dominated by the solver's convergence tolerance.
    step = 0.1
    values = [Workspace(dbf, ['CU', 'MG', 'VA'], ['FCC_A1', 'CU2MG'], {**conditions, v.T: 700 + dT})
              .get('NP(CU2MG)', 'HM') for dT in (-step, step)]
    finite_differences = (np.array(values[1], dtype=float) - np.array(values[0], dtype=float)) / (2 * step)
    assert_allclose(np.array(derivatives, dtype=float), finite_differences, rtol=1e-5)

@select_database("alzn_mey.tdb")
def test_mass_fraction_binary_condition(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.T: 300, v.W('AL'): 0.1})
    results = wks.get('W(AL)', 'W(ZN)', 'W(FCC_A1,AL)', 'W(HCP_A3,AL)', 'W(LIQUID,AL)',
                      'W(FCC_A1,ZN)', 'W(HCP_A3,ZN)', 'W(LIQUID,ZN)')
    truth = [0.1, 0.9, 0.98650697, 6.64406221e-05, np.nan, 0.01349303, 0.99993356, np.nan]
    np.testing.assert_almost_equal(results, truth, decimal=5)

@select_database("alzn_mey.tdb")
def test_mass_fraction_binary_dilute(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.T: 300, v.W('AL'): 0})
    result = wks.get('W(AL)')
    np.testing.assert_almost_equal(result, 0)

@select_database("alzn_mey.tdb")
def test_lincomb_binary_condition(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.T: 300, v.P: 1e5, v.N: 1, 0.5*v.X('ZN') - 7*v.X('AL'): 0.1})
    result = 0.5 * wks.get('X(ZN)') - 7 * wks.get('X(AL)')
    np.testing.assert_almost_equal(result, 0.1, decimal=8)
    result2 = wks.get(0.5*v.X('ZN') - 7*v.X('AL'))
    np.testing.assert_almost_equal(result2, result, decimal=8)

@select_database("alzn_mey.tdb")
def test_lincomb_binary_condition_rhs_negative(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.T: 300, v.P: 1e5, v.N: 1, v.X('ZN') - v.X('AL'): -0.5})
    result = wks.get('X(ZN)') - wks.get('X(AL)')
    np.testing.assert_almost_equal(result, -0.5, decimal=8)
    result2 = wks.get(v.X('ZN') - v.X('AL'))
    np.testing.assert_almost_equal(result2, result, decimal=8)
    del wks.conditions[v.X('ZN') - v.X('AL')]
    wks.conditions[v.X('ZN') - v.X('AL')] = -1.5
    result3 = wks.get(v.X('ZN') - v.X('AL'))
    assert np.isnan(result3)


@select_database("alzn_mey.tdb")
def test_lincomb_ratio_binary_condition(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.T: 300, v.P: 1e5, v.N: 1, v.X('AL')/v.X('ZN'): [0.25, 1, 1.5]})
    result = wks.get('X(AL)') / wks.get('X(ZN)')
    np.testing.assert_almost_equal(result, [0.25, 1, 1.5], decimal=8)
    # The value of the condition is the ratio too
    np.testing.assert_almost_equal(wks.get(v.X('AL')/v.X('ZN')), [0.25, 1, 1.5], decimal=8)

@select_database("alcrni.tdb")
def test_lincomb_ratio_ternary_condition(load_database):
    "The denominator's column is found by element: here elements that sort before Ni are not all in the ratio"
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'CR', 'NI', 'VA'], phases=['LIQUID'],
                    conditions={v.T: 2500, v.P: 1e5, v.N: 1, v.X('AL'): 0.1, v.X('CR')/v.X('NI'): [0.25, 0.5, 1]})
    result = wks.get('X(CR)') / wks.get('X(NI)')
    np.testing.assert_almost_equal(result, [0.25, 0.5, 1], decimal=8)

@select_database("alzn_mey.tdb")
def test_lincomb_phaselocal_condition(load_database):
    "Phase-local mole fractions are rejected in linear combination conditions."
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'HCP_A3', 'LIQUID'],
                    conditions={v.N: 1, v.P: 1e5, v.T: 300})
    with pytest.raises(ConditionError):
        wks.conditions[v.X('LIQUID', 'AL')/v.X('LIQUID', 'ZN')] = 0.5
    with pytest.raises(ConditionError):
        wks.conditions[v.X('LIQUID', 'ZN') - v.X('AL')] = 0.1

@select_database("alzn_mey.tdb")
def test_phaselocal_binary_sitefrac_condition(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'LIQUID'],
                    conditions={v.X('ZN'): 0.1, v.T: (890, 1000, 20), v.P: 1e5,
                                v.Y('LIQUID', 0, 'ZN'): 0.3, v.N: 1})
    result = wks.get('Y(LIQUID,0,ZN)')[0]
    np.testing.assert_almost_equal(result, np.full_like(result, 0.3), decimal=8)

@select_database("alzn_mey.tdb")
def test_phaselocal_binary_molefrac_condition(load_database):
    dbf = load_database()
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1', 'LIQUID'],
                    conditions={v.X('ZN'): 0.1, v.T: (890, 1000, 20), v.P: 1e5,
                                v.X('LIQUID', 'ZN'): 0.3, v.N: 1})
    result = wks.get('X(LIQUID,ZN)')[0]
    np.testing.assert_almost_equal(result, np.full_like(result, 0.3), decimal=8)

@select_database("alzn_mey.tdb")
def test_miscibility_gap_cpf_specifier(load_database):
    dbf = load_database()
    # these conditions should be at an fcc miscibility gap
    wks = Workspace(database=dbf, components=['AL', 'ZN', 'VA'], phases=['FCC_A1'],
                    conditions={v.X('ZN'): 0.3, v.T: 580, v.P: 1e5, v.N: 1})
    # should return two values: one for each fcc composition set
    result_one = wks.get('X(FCC_A1,ZN)')
    # phase wildcard should return both composition sets
    # note that all other phases are suspended, or else we'd get the metastable ones too
    result_two = wks.get('X(*,ZN)')
    fcc_1 = wks.get('X(FCC_A1#1,ZN)')
    fcc_2 = wks.get('X(FCC_A1#2,ZN)')
    np.testing.assert_almost_equal(result_one, [0.181492, 0.538458], decimal=6)
    np.testing.assert_equal(result_one, result_two)
    np.testing.assert_equal(result_one, np.r_[fcc_1, fcc_2])
    # this composition set doesn't exist
    fcc_3 = wks.get('X(FCC_A1#3,ZN)')
    assert np.isnan(fcc_3)

@select_database("cumg.tdb")
def test_component_wildcards(load_database):
    """Wildcards of properties that depend on components should expand without phase constituent Species like vacancies"""
    dbf = load_database()
    components = ["CU", "MG", "VA"]
    phases = list(dbf.phases.keys())
    wks = Workspace(dbf, components, phases, {v.N:1, v.P:1e5, v.T:300, v.X("MG"): 0.25})
    # expansions for component properties
    X_fracs = wks.get("X(*)")
    np.testing.assert_almost_equal([0.75, 0.25], X_fracs)
    chempots = wks.get("MU(*)")
    np.testing.assert_almost_equal([-9949.7314137, -43634.7588925], chempots)
    # site fraction expansions _should_ have species
    Y_fracs = wks.get("Y(FCC_A1,0,*)")  # FCC CU,MG
    np.testing.assert_almost_equal([0.998168, 0.001832], Y_fracs)
    Y_fracs = wks.get("Y(FCC_A1,*,*)")  # FCC CU,MG,VA
    np.testing.assert_almost_equal([0.998168, 0.001832, 1.0], Y_fracs)
    # change phases to simplify phase expansion
    wks.phases = ["FCC_A1", "LIQUID", "CU2MG"]
    Y_fracs = wks.get("Y(*,*,*)")
    np.testing.assert_almost_equal([
        1.0, 1.6126622e-12, 1.1836675e-06, 9.9999882e-01,  # CU2MG CU,MG:CU,MG
        0.998168, 0.001832, 1.0,                           # FCC_A1 CU,MG:VA
        np.nan, np.nan,                                           # LIQUID CU,MG
        ], Y_fracs)

@pytest.mark.solver
@select_database("cumg.tdb")
def test_site_fraction_conditions(load_database):
    "No numerical errors from site fraction conditions near limits."
    components = ["CU", "MG"]
    dbf = load_database()
    phases = ['LIQUID']
    wks = Workspace(dbf, components, phases, {v.N:1, v.P:1e5, v.T:1080})
    wks.conditions.update({v.Y('LIQUID', 0, 'MG'): 0, v.X('MG'): 0})
    gm, phase_amt = wks.get('GM(*)', 'NP(*)') # should have only one phase
    np.testing.assert_almost_equal(gm, [-48941.69179286])
    np.testing.assert_almost_equal(phase_amt, np.array([1.0]), decimal=10)
    wks.conditions.update({v.Y('LIQUID', 0, 'MG'): 1, v.X('MG'): 1})
    gm, phase_amt = wks.get('GM(*)', 'NP(*)') # should have only one phase
    np.testing.assert_almost_equal(gm, [-53295.58545637])
    np.testing.assert_almost_equal(phase_amt, np.array([1.0]), decimal=10)

@select_database("cumg.tdb")
def test_jansson_derivative_chempot_condition(load_database):
    components = ["CU", "MG"]
    dbf = load_database()
    phases = ['LIQUID']
    wks = Workspace(dbf, components, phases, {v.N:1, v.P:1e5, v.T:1080})
    wks.conditions[v.X('MG')] = 0.3
    chempot1, result1 = wks.get('MU(CU)', 'MU(CU).X(MG)')
    wks.conditions[v.X('MG')] = wks.conditions[v.X('MG')] + 1e-6
    chempot2 = wks.get('MU(CU)')
    np.testing.assert_almost_equal(result1, (chempot2 - chempot1) / 1e-6, decimal=1)

    del wks.conditions[v.X('MG')]
    wks.conditions[v.MU('CU')] = chempot1
    molefrac1, result2 = wks.get('X(MG)', 'X(MG).MU(CU)')
    wks.conditions[v.MU('CU')] = chempot1 + 1.0
    molefrac2 = wks.get('X(MG)')
    np.testing.assert_almost_equal(molefrac1, 0.3)
    np.testing.assert_almost_equal(result2, (molefrac2 - molefrac1) / 1.0, decimal=2)

@pytest.mark.filterwarnings("ignore:No valid points found for phase SPINEL*:UserWarning")  # Filter out an expected warning so we don't fail the test
def test_issue_503_suspend_phase_infeasible_internal_constraints():
    "Phases that cannot satisfy internal constraints are correctly suspended (gh-503)"
    TDB = """
    ELEMENT /-   ELECTRON_GAS              0.0000E+00  0.0000E+00  0.0000E+00!
    ELEMENT VA   VACUUM                    0.0000E+00  0.0000E+00  0.0000E+00!
    ELEMENT O    1/2_MOLE_O2(G)            1.5999E+01  4.3410E+03  1.0252E+02!
    ELEMENT ZR   BLANK                     0.0000E+00  0.0000E+00  0.0000E+00!
    SPECIES O-2                         O1/-2!
    SPECIES ZR+4                        ZR1/+4!
    PHASE SPINEL %  4 1 2 2 4 !
    CONSTITUENT SPINEL : ZR+4 : VA : VA : O-2 :  !
    PHASE GAS:G %  1  1.0  !
    CONSTITUENT GAS:G :O,ZR :  !
    """
    # SPINEL phase cannot charge balance, so even though it contains ZR, O, and VA, it must be suspended.
    # It is filtered out of the active phases, like a phase with an inactive sublattice.
    wks = Workspace(TDB, ['O', 'ZR', 'VA'], ['SPINEL', 'GAS'], {v.P: 1e5, v.N: 1, v.X('O'): 0.5, v.T: 1000})
    wks.verbose = True
    assert wks.phases == ['GAS']
    print(wks.get_dict('X(*,*)'))
    print(wks.get_dict('NP(*)'))
    np.testing.assert_almost_equal(wks.get('NP(GAS)'), 1.0)


@select_database("cumg.tdb")
def test_workspace_convergence_failures(load_database):
    """Convergence failures should propagate NaNs through to computed properties"""
    dbf = load_database()
    components = ["CU", "MG", "VA"]
    # The compound CUMG2 alone cannot have X(MG) = 0.5
    phases = ["CUMG2"]
    wks = Workspace(dbf, components, phases, {v.N:1, v.P:1e5, v.T:300, v.X("MG"): 0.5})
    assert len(wks.get_composition_sets()) == 0  # convergence failures should have no stable composition sets
    assert np.isnan(wks.get("X(MG)"))
    assert np.isnan(wks.get("X(CUMG2,MG)"))
    assert np.isnan(wks.get("Y(CUMG2,0,MG)"))
    assert np.isnan(wks.get("GM"))
    assert np.isnan(wks.get(IsolatedPhase("CUMG2", wks=wks)("GM")))
    assert np.isnan(wks.get(DormantPhase("CUMG2", wks=wks)("GM")))
    assert np.isnan(wks.get("MU(CU)"))
    chempots = wks.get("MU(*)")
    assert np.asarray(chempots).shape == (2,)
    assert np.all(np.isnan(chempots))
    assert np.isnan(wks.get("MU(CU).X(MG)"))
    assert np.isnan(wks.get("NP(*)"))


@select_database("al2o3_nd2o3_zro2.tdb")
def test_components_are_updated_when_database_changes(load_database):
    dbf = load_database()
    phases = list(set(dbf.phases.keys()) - {"I_LIQUID"})
    wks = Workspace(dbf, phases=phases)
    # by default: all pure elements
    assert set(wks.components) == set({v.Component("AL"), v.Component("ND"), v.Component("ZR"), v.Component("O"), v.Component("VA")})
    wks.database = Database()
    assert set(wks.components) == set()
    wks.database = dbf
    assert set(wks.components) == set({v.Component("AL"), v.Component("ND"), v.Component("ZR"), v.Component("O"), v.Component("VA")})


@select_database("al2o3_nd2o3_zro2.tdb")
def test_constituents_are_updated_when_components_change(load_database):
    dbf = load_database()
    # NOTE: I_LIQUID is currently broken in this database (no vacancies in I2SL
    # constituents), so we remove that from the phases list. We should be able
    # to rely on the default constructor once that is fixed.
    phases = list(set(dbf.phases.keys()) - {"I_LIQUID"})
    wks = Workspace(dbf, phases=phases)
    # by default: all pure elements
    assert set(wks.components) == set({v.Component("AL"), v.Component("ND"), v.Component("ZR"), v.Component("O"), v.Component("VA")})
    all_expected_species = {
        v.Species('AL'),
        v.Species('AL+3', charge=3),
        v.Species('ALO3/2', {"AL": 1, "O": 1.5}),
        v.Species('ND'),
        v.Species('ND+3', charge=3),
        v.Species('O'),
        v.Species('O-2', charge=-2),
        v.Species('O2', {"O": 2}),
        v.Species('VA'),
        v.Species('ZR'),
        v.Species('ZR+4', charge=4)
    }

    assert set(wks.constituents) == all_expected_species

    # Remove Zr
    wks.components = ["AL", "ND", "O", "VA"]
    assert set(wks.components) == set({v.Component("AL"), v.Component("ND"), v.Component("O"), v.Component("VA")})
    noZR_expected_species = {
        v.Species('AL'),
        v.Species('AL+3', charge=3),
        v.Species('ALO3/2', {"AL": 1, "O": 1.5}),
        v.Species('ND'),
        v.Species('ND+3', charge=3),
        v.Species('O'),
        v.Species('O-2', charge=-2),
        v.Species('O2', {"O": 2}),
        v.Species('VA'),
    }
    assert set(wks.constituents) == noZR_expected_species


@select_database("crtiv_ghosh.tdb")
def test_multicomponent_jansson_derivative_dependent_component(load_database):
    "Jansson derivatives with respect to an independent composition should have only one dependent component."
    dbf = load_database()
    conds = {v.T: 2000.0, v.P: 101325, v.X("TI"): 0.2, v.X("V"): 0.3, v.N: 1}
    wks = Workspace(dbf, ["CR", "TI", "V", "VA"], ["LIQUID"], conditions=conds)

    dGM_dXTi = wks.get("GM.X(TI)")
    # With Cr as the dependent component,
    # dGM / dX(Ti) = MU(Ti) - MU(Cr)
    np.testing.assert_allclose(dGM_dXTi, wks.get("MU(TI)") - wks.get("MU(CR)"))
    np.testing.assert_allclose(dGM_dXTi, -26856.725962)


@pytest.mark.solver
@select_database("Cr-Fe-Ni_shallow_bcc.tdb")
def test_shallow_ternary_with_isolated_phase(load_database):
    """
    Test that a global min and isolated phase are computed correctly for a shallow miscibility gap.

    This test was built from a out-of-band reported bug discoverd via running ESPEI.
    The BCC energy is very shallow near the Cr-Fe edge with a very shallow miscibility
    gap. The difference between the isolated phase energy and the global min energy is
    only about 1.15 J/mol, so this is a tricky system that can be sensitive to starting
    points and phase changes within the minimizer.
    """
    # When this test was added, the main failure mode is that composition sets were too
    # aggressively removed, leading to finding the metastable solution inside the
    # miscibility gap. Since the stable set of phases is about a J below, composition
    # sets that have driving force are not picked up with low point densities and we
    # fail to converge after only one global minimization iteration.
    dbf = load_database()
    comps = ['CR', 'FE', 'NI', 'VA']
    phases = ['BCC_A2']
    conditions = {v.T: 1170, v.P:101325, v.N: 1, v.X('CR'): 0.638, v.X('NI'): 0.062}
    wks = Workspace(dbf, phases=phases, components=comps, conditions=conditions, verbose=True)

    # Values confirmed by turning point density up to 1e7
    global_GM = wks.get("GM")
    global_MU = np.asarray(wks.get("MU(*)"))
    # Composition Sets solution:
    # CompositionSet(BCC_A2, [0.5504, 0.36119, 0.08841], NP=0.40359, GM=-55404.75228)
    # CompositionSet(BCC_A2, [0.69728, 0.25859, 0.04413], NP=0.59641, GM=-52834.04102)
    assert_allclose(global_GM, -53871.55575966857)
    assert_allclose(global_MU, np.array([-47947.48767057, -62817.25958317, -71546.46372217]))
    # TODO: test isolated phase MU? Might need https://github.com/pycalphad/pycalphad/pull/595
    isolated_GM = wks.get(IsolatedPhase('BCC_A2',wks=wks)("GM"))
    # TODO: switch notation to IsolatedPhase('BCC_A2',wks=wks)("MU(*)") when possible
    isoalted_MU = np.asarray([wks.get(IsolatedPhase('BCC_A2',wks=wks)(x)) for x in ["MU(CR)", "MU(FE)", "MU(NI)"]])
    assert_allclose(isolated_GM, -53870.40280079158)
    # assert_allclose(isoalted_MU, ???)


@select_database("cfe_broshe.tdb")
def test_unit_conversion(load_database):
    dbf = load_database()
    conds = {v.P: 101325, v.T: (1530, 1570, 10), v.N: 1, v.W("C"): 0.02}
    wks = Workspace(dbf, ["FE", "C", "VA"], ["LIQUID", "FCC_A1"], conditions=conds)

    # Test that it did not raise any exception (gh-609)
    wks.get(v.T, as_property("enthalpy")["J/g"])


@select_database("alzn_mey.tdb")
def test_get_dict_phase_specific_unit_conversion_uses_phase_molar_mass(load_database):
    """get_dict should use the phase-specific molar mass for unit conversion,
    not the mixture-averaged molar mass, when converting phase-specific
    properties like GM(FCC_A1) from J/mol to J/g."""
    dbf = load_database()
    # Pick conditions in the FCC_A1 + HCP_A3 two-phase region
    components = ['AL', 'ZN', 'VA']
    phases = ['FCC_A1', 'HCP_A3', 'LIQUID']
    conditions = {v.N: 1, v.P: 101325, v.T: 500, v.X('ZN'): 0.4}
    wks = Workspace(dbf, components, phases, conditions)

    gm_fcc_mass = as_property('GM(FCC_A1)')['J/g']

    print(wks.get_dict('GM(FCC_A1)', "X(FCC_A1,*)"))
    # Get the result from get_dict
    result = wks.get_dict(gm_fcc_mass)
    get_dict_value = float(np.squeeze(list(result.values())[0]))

    # Manually compute the expected answer using only FCC_A1's composition set for the molar mass context
    composition_sets = wks.get_composition_sets()
    assert len(composition_sets) == 2, f"Expected FCC_A1 and HCP_A3 to be stable, got {wks.get_dict('NP(*)')}"
    fcc_compsets = [cs for cs in composition_sets if cs.phase_record.phase_name == 'FCC_A1']
    assert len(fcc_compsets) == 1, "Expected FCC_A1 to be stable at these conditions"
    raw_value = np.squeeze(as_property('GM(FCC_A1)').compute_property(composition_sets, wks.conditions, np.squeeze(wks.eq.MU)))
    phase_context = unit_conversion_context(fcc_compsets, gm_fcc_mass)
    expected = Q_(raw_value, 'J/mol').to('J/g', phase_context).magnitude.item()

    assert_allclose(get_dict_value, expected)


@select_database("alzn_mey.tdb")
def test_per_component_moles_conditions_workspace(load_database):
    """Component-amount conditions N(i) via the Workspace API match X + total N,
    and the total system size N scales with the sum of component amounts."""
    dbf = load_database()
    comps = ['AL', 'ZN', 'VA']
    phases = ['FCC_A1']

    wks_ref = Workspace(dbf, comps, phases, {v.X('AL'): 0.3, v.N: 1.0, v.P: 1e5, v.T: 600.0})
    wks_amt = Workspace(dbf, comps, phases, {v.Moles('AL'): 0.3, v.Moles('ZN'): 0.7, v.P: 1e5, v.T: 600.0})

    # Intensive quantities (composition, molar Gibbs energy) match the X + N specification
    assert_allclose(np.squeeze(wks_amt.get('X(AL)')), np.squeeze(wks_ref.get('X(AL)')), atol=1e-6)
    assert_allclose(np.squeeze(wks_amt.get('X(AL)')), 0.3, atol=1e-5)
    assert_allclose(np.squeeze(wks_amt.get('GM')), np.squeeze(wks_ref.get('GM')), atol=1e-4)
    # Total system amount and per-component amounts are recovered from the solution state
    assert_allclose(np.squeeze(wks_amt.get(v.N)), 1.0, atol=1e-6)
    assert_allclose(np.squeeze(wks_amt.get(v.Moles('AL'))), 0.3, atol=1e-6)
    assert_allclose(np.squeeze(wks_amt.get(v.Moles('ZN'))), 0.7, atol=1e-6)

    # Non-unity scale: doubling the component amounts doubles N but keeps X and GM intensive
    wks_2x = Workspace(dbf, comps, phases, {v.Moles('AL'): 0.6, v.Moles('ZN'): 1.4, v.P: 1e5, v.T: 600.0})
    assert_allclose(np.squeeze(wks_2x.get(v.N)), 2.0, atol=1e-6)
    assert_allclose(np.squeeze(wks_2x.get('X(AL)')), 0.3, atol=1e-5)
    assert_allclose(np.squeeze(wks_2x.get('GM')), np.squeeze(wks_ref.get('GM')), atol=1e-4)


@select_database("alzn_mey.tdb")
def test_mass_conditions_workspace(load_database):
    "Mass of the system and of components (B, B(i)) give the equilibrium of the moles they amount to (gh-696)."
    dbf = load_database()
    comps = ['AL', 'ZN', 'VA']
    phases = ['FCC_A1', 'HCP_A3', 'LIQUID']
    state = {v.P: 1e5, v.T: 600.0}
    mass = {el: dbf.refstates[el]['mass'] for el in ('AL', 'ZN')}
    system_mass = 0.7 * mass['AL'] + 0.3 * mass['ZN']
    ref = Workspace(dbf, comps, phases, {**state, v.N: 1.0, v.X('ZN'): 0.3})
    assert_allclose(np.squeeze(ref.get(v.B)), system_mass)
    assert_allclose(np.squeeze(ref.get(v.Mass('AL'))), 0.7 * mass['AL'])
    for conditions, scale in (({v.B: system_mass, v.X('ZN'): 0.3}, 1),
                              ({v.Mass('AL'): 0.7 * mass['AL'], v.Mass('ZN'): 0.3 * mass['ZN']}, 1),
                              ({v.Mass('AL'): 0.7 * mass['AL'], v.Moles('ZN'): 0.3}, 1),
                              ({v.B: 3 * system_mass, v.W('ZN'): 0.3 * mass['ZN'] / system_mass}, 3)):
        wks = Workspace(dbf, comps, phases, {**state, **conditions})
        assert_allclose(np.squeeze(wks.get('GM')), np.squeeze(ref.get('GM')), rtol=1e-10)
        assert_allclose(np.squeeze(wks.get(v.N)), scale, rtol=1e-7)
        assert_allclose(np.squeeze(wks.get(v.B)), scale * system_mass, rtol=1e-7)
        assert_allclose(np.squeeze(wks.eq.NP), scale * np.squeeze(ref.eq.NP), rtol=1e-6)
    with pytest.raises(ConditionError):
        Workspace(dbf, comps, phases, {**state, v.B: -1.0, v.X('ZN'): 0.3})


@select_database("alzn_mey.tdb")
def test_intensive_only_conditions_raises(load_database):
    """Specifying only intensive conditions (no extensive system-size condition) raises."""
    dbf = load_database()
    wks = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1'], {v.X('AL'): 0.3, v.P: 1e5, v.T: 600.0})
    with pytest.raises(ConditionError):
        wks.get('GM')


@select_database("alzn_mey.tdb")
def test_starting_amounts_add_up_to_the_moles_of_the_system(load_database):
    """
    The problem has the moles of the system (N) of the conditions, not one mole, so the amounts of the starting hull add
    up to N and the solve starts at its end.
    """
    dbf = load_database()
    wks = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1', 'HCP_A3', 'LIQUID'], {v.T: 600, v.P: 1e5, v.N: 2, v.X('ZN'): 0.3})
    assert equilibrium_problem(wks.conditions, wks.phase_record_factory).system_amount == 2
    assert_allclose(sum(compset.NP for compset in wks.get_composition_sets()), 2)


@select_database("alzn_mey.tdb")
def test_jansson_derivatives_with_the_moles_of_a_component_prescribed(load_database):
    """
    With N(AL) prescribed, the moles of the system change with X(ZN), and the derivatives of molar properties, fractions
    and amounts equal the finite differences.
    """
    dbf = load_database()
    properties = [as_property('GM'), v.X('AL'), v.W('AL'), v.N, v.B, v.NP('FCC_A1')]
    for fraction, value in ((v.X('ZN'), 0.3), (v.W('ZN'), 0.5)):
        def values(props, step=0.0):
            conds = {v.T: 600, v.P: 1e5, v.Moles('AL'): 0.7, fraction: value + step}
            return np.squeeze(Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1', 'HCP_A3', 'LIQUID'], conds).get(*props))
        finite_differences = (values(properties, 1e-5) - values(properties, -1e-5)) / 2e-5
        assert_allclose(values([JanssonDerivative(prop, fraction) for prop in properties]), finite_differences, rtol=1e-5)


@select_database("alzn_mey.tdb")
def test_vacancy_mole_amount_condition_raises(load_database):
    """N(VA) is meaningless (vacancies have no mole amount) and must be rejected clearly."""
    dbf = load_database()
    with pytest.raises(ConditionError):
        Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1'],
                  {v.P: 1e5, v.T: 600.0, v.Moles('VA'): 0.5, v.X('AL'): 0.3})


@select_database("alzn_mey.tdb")
def test_phase_local_moles_condition_raises(load_database):
    """Phase-local moles (e.g. v.Moles('FCC_A1','AL')) are not supported as conditions."""
    dbf = load_database()
    with pytest.raises(ConditionError):
        Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1'],
                  {v.P: 1e5, v.T: 600.0, v.N: 1.0, v.X('ZN'): 0.3,
                   v.Moles('FCC_A1', 'AL'): 0.1})


@select_database("alzn_mey.tdb")
def test_empty_starting_point_does_not_crash(load_database):
    """An infeasible/degenerate starting point must not raise IndexError (returns a value)."""
    dbf = load_database()
    wks = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1'],
                    {v.P: 1e5, v.T: 600.0, v.X('AL'): 0.5, v.Moles('AL'): 0.3})
    # The calculation does not raise IndexError
    gm = np.squeeze(wks.get('GM'))
    assert gm is not None  # the call completed without crashing


@select_database("alzn_mey.tdb")
def test_fraction_and_amount_same_component(load_database):
    """X(i) and N(i) on the same component (no total N) is feasible: total N = N(i)/X(i)."""
    # if this is failing, check that we didn't break the starting point
    dbf = load_database()
    wks = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1'],
                    {v.P: 1e5, v.T: 600.0, v.X('AL'): 0.5, v.Moles('AL'): 0.3})
    assert_allclose(np.squeeze(wks.get('X(AL)')), 0.5, atol=1e-5)
    assert_allclose(np.squeeze(wks.get(v.N)), 0.6, atol=1e-6)   # 0.3 / 0.5


@select_database("alzn_mey.tdb")
def test_chempot_plus_component_amount_feasible(load_database):
    """MU + N(i) is well-posed and converges when the potential is feasible for the component."""
    dbf = load_database()
    C = ['AL', 'ZN', 'VA']
    # Feasible interior potential: the equilibrium MU(ZN) at X(AL)=0.3
    wref = Workspace(dbf, C, ['FCC_A1'], {v.P: 1e5, v.T: 600.0, v.X('AL'): 0.3, v.N: 1.0})
    mu_zn = float(np.squeeze(wref.get('MU(ZN)')))
    wks = Workspace(dbf, C, ['FCC_A1'], {v.P: 1e5, v.T: 600.0, v.MU('ZN'): mu_zn, v.Moles('AL'): 0.3})
    assert_allclose(np.squeeze(wks.get('X(AL)')), 0.3, atol=1e-4)
    assert_allclose(np.squeeze(wks.get(v.N)), 1.0, atol=1e-4)


@select_database("alzn_mey.tdb")
def test_chempot_plus_component_amount_infeasible_is_nan(load_database):
    """An infeasible potential (drives X(component)->0) yields NaN, not a crash."""
    dbf = load_database()
    # MU(ZN)=-15000 makes FCC nearly pure ZN, so N(AL)=0.3 needs an infinite amount
    wks = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1'],
                    {v.P: 1e5, v.T: 600.0, v.MU('ZN'): -15000.0, v.Moles('AL'): 0.3})
    assert np.all(np.isnan(np.atleast_1d(np.squeeze(wks.get('GM')))))


@select_database("alzn_mey.tdb")
def test_workspace_with_a_state_variable_other_than_temperature_and_pressure(load_database):
    """
    A Model with an extra energy GE per mole of atoms, an independent potential as in kawin, gives phase records with
    the state variables in the order of their names, and the equilibrium follows GE.
    """
    GE = v.IndependentPotential('GE')

    class ExtraEnergy(Model):
        @property
        def GM(self):
            return super().GM + GE

        @property
        def G(self):
            return self.GM * self._site_ratio_normalization

    dbf = load_database()
    conditions = {v.N: 1, v.P: 101325, v.T: 500, v.X('ZN'): 0.6}
    plain = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1', 'HCP_A3'], conditions)
    extra = Workspace(dbf, ['AL', 'ZN', 'VA'], ['FCC_A1', 'HCP_A3'], {**conditions, GE: [0, 2000]},
                      models={'HCP_A3': ExtraEnergy})
    assert extra.phase_record_factory.state_variables == [GE, v.P, v.T]
    assert_allclose(extra.get('GM')[0], plain.get('GM'), rtol=1e-12)
    # 2000 J/mol more for HCP_A3 leaves the FCC_A1 miscibility gap
    assert_allclose(extra.get('NP(HCP_A3)'), [0.571725, np.nan], atol=1e-6)

