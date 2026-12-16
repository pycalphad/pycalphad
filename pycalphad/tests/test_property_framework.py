from pycalphad import Database
from pycalphad.core.workspace import Workspace
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.equilibrium_system import Equilibrium
from pycalphad.property_framework.types import JanssonDerivativeDeltas
from pycalphad.core.composition_set import CompositionSet
from pycalphad.property_framework import as_property, JanssonDerivative, \
    ModelComputedProperty, T0, IsolatedPhase, DormantPhase, ReferenceState
import pycalphad.property_framework.metaproperties as metaproperties
import pycalphad.variables as v
from pycalphad.tests.fixtures import select_database, load_database
import pytest
import numpy as np
import numpy.testing

# Closed-form system: ideal LIQUID, A2B line compound, ideal interstitial IS with 1+y(B) atoms per formula unit
AB_TDB = """
ELEMENT /-   ELECTRON_GAS 0 0 0 !
ELEMENT VA   VACUUM 0 0 0 !
ELEMENT A    FCC_A1 10 0 0 !
ELEMENT B    FCC_A1 20 0 0 !
TYPE_DEFINITION % SEQ * !
PHASE LIQUID % 1 1 !
CONSTITUENT LIQUID :A,B: !
PARAMETER G(LIQUID,A;0) 1 0; 6000 N !
PARAMETER G(LIQUID,B;0) 1 0; 6000 N !
PHASE A2B % 2 2 1 !
CONSTITUENT A2B :A:B: !
PARAMETER G(A2B,A:B;0) 1 -40000+10*T; 6000 N !
PHASE IS % 2 1 1 !
CONSTITUENT IS :A:B,VA: !
PARAMETER G(IS,A:VA;0) 1 1000-2*T; 6000 N !
PARAMETER G(IS,A:B;0) 1 -20000+4*T; 6000 N !
"""

# Symmetric regular FCC_A1 with a miscibility gap below L/(2R)
GAP_TDB = """
ELEMENT /-   ELECTRON_GAS 0 0 0 !
ELEMENT VA   VACUUM 0 0 0 !
ELEMENT AL   FCC_A1 27 0 0 !
ELEMENT ZN   HCP_A3 65 0 0 !
TYPE_DEFINITION % SEQ * !
PHASE FCC_A1 % 1 1 !
CONSTITUENT FCC_A1 :AL,ZN: !
PARAMETER G(FCC_A1,AL;0) 1 0; 6000 N !
PARAMETER G(FCC_A1,ZN;0) 1 0; 6000 N !
PARAMETER L(FCC_A1,AL,ZN;0) 1 20000; 6000 N !
"""

def test_as_property_creation():
    assert as_property('T') == v.T
    assert as_property('X(ZN)') == v.X('ZN')
    assert as_property('X(FCC_A1#1,ZN)') == v.X('FCC_A1#1', 'ZN')

def test_as_property_creation_of_amounts():
    "N and B are of the system, and of a component with arguments (gh-696)."
    assert as_property('N') is v.N and as_property('Moles') is v.N
    assert as_property('B') is v.B and as_property('Mass') is v.B
    assert as_property('N(AL)') == v.Moles('AL') and as_property('N(LIQUID,AL)') == v.Moles('LIQUID', 'AL')
    assert as_property('B(AL)') == v.Mass('AL') and as_property('Mass(LIQUID,AL)') == v.Mass('LIQUID', 'AL')
    assert as_property('B(AL).X(ZN)') == JanssonDerivative(v.Mass('AL'), v.X('ZN'))

def test_as_property_jansson_derivative_creation():
    assert as_property('HM.T') == JanssonDerivative(ModelComputedProperty('HM'), v.T)
    assert as_property('HM.T') == JanssonDerivative('HM', 'T')
    assert as_property('MU(AL).X(ZN)') == JanssonDerivative(v.MU('AL'), v.X('ZN'))
    assert as_property('NP(LIQUID).T') == JanssonDerivative(v.NP('LIQUID'), v.T)
    assert ModelComputedProperty('SM') != ModelComputedProperty('HM')

def test_nonconditionable_derivative_fails():
    # can't set Gibbs energy as condition, so this should raise
    with pytest.raises(TypeError):
        JanssonDerivative(v.T, ModelComputedProperty('GM'))
    # phase compositions can't replace a system condition
    with pytest.raises(TypeError):
        JanssonDerivative('HM', 'X(LIQUID,B)')

def test_property_units():
    model_prop = ModelComputedProperty('test')
    model_prop.implementation_units = 'J/mol'
    model_prop.display_units = 'kJ/mol'
    assert model_prop['J/mol'].display_units == 'J/mol'
    assert v.T['degC'].display_units == 'degC'
    assert v.T.display_units != 'degC'
    assert v.T['degC'] == v.T

def test_property_repr():
    repr(as_property(0.5*v.X('ZN') - 7*v.X('AL'))) == '0.5*X(ZN)-7*X(AL)'

def test_property_repr_roundtrip():
    "eval(repr(prop)) == prop for model properties and Jansson derivatives (gh-607)."
    namespace = {'ModelComputedProperty': ModelComputedProperty, 'JanssonDerivative': JanssonDerivative, 'T': v.T}
    assert repr(as_property('HM(LIQUID).T')['kJ/mol/K']) == \
        "JanssonDerivative(ModelComputedProperty('HM', 'LIQUID'), T)['kJ/mol/K']"
    for prop in [as_property('GM'), as_property('GM(FCC_A1#2)'), as_property('HM')['kJ/mol'],
                 as_property('HM.T'), as_property('HM(LIQUID).T')['kJ/mol/K'],
                 JanssonDerivative(as_property('HM')['kJ/mol'], v.T)]:
        assert eval(repr(prop), namespace) == prop

@select_database("alzn_mey.tdb")
def test_cpf_phase_energy_curves(load_database):
    wks2 = Workspace(load_database(), ['AL', 'ZN'],
                    ['FCC_A1', 'HCP_A3', 'LIQUID'],
                    {v.X('ZN'):(0,1,0.02), v.T: 600, v.P:101325, v.N: 1})

    props = []
    for phase_name in wks2.phases:
        # Workaround for poor starting point selection in IsolatedPhase
        metastable_wks = wks2.copy()
        metastable_wks.phases = [phase_name]
        prop = IsolatedPhase(phase_name, metastable_wks)(f'GM({phase_name})')
        prop.display_name = phase_name
        props.append(prop)
    result = {}
    for prop, value in wks2.get_dict(*props).items():
        result[prop.display_name] = value
    np.testing.assert_almost_equal(np.nanmax(result['FCC_A1']), -20002.975665, decimal=5)
    np.testing.assert_almost_equal(np.nanmin(result['FCC_A1']), -26718.58552, decimal=5)
    np.testing.assert_almost_equal(np.nanmax(result['HCP_A3']), -15601.975666, decimal=5)
    np.testing.assert_almost_equal(np.nanmin(result['HCP_A3']), -28027.206646, decimal=5)
    np.testing.assert_almost_equal(np.nanmax(result['LIQUID']), -16099.679946, decimal=5)
    np.testing.assert_almost_equal(np.nanmin(result['LIQUID']), -27195.787525, decimal=5)

@select_database("alzn_mey.tdb")
def test_cpf_driving_force(load_database):
    wks3 = Workspace(load_database(), ['AL', 'ZN'],
                ['FCC_A1', 'HCP_A3', 'LIQUID'],
                {v.X('ZN'):(0,1,0.02), v.T: 600, v.P:101325, v.N: 1})
    metastable_liq_wks = wks3.copy()
    metastable_liq_wks.phases = ['LIQUID']
    liq_driving_force = DormantPhase('LIQUID', metastable_liq_wks).driving_force
    liq_driving_force.display_name = 'Liquid Driving Force'
    result = wks3.get(liq_driving_force)
    np.testing.assert_almost_equal(np.nanmax(result), -610.932599, decimal=5)
    np.testing.assert_almost_equal(np.nanmin(result), -3903.295718, decimal=5)

@select_database("NiTi-22Sun.tdb")
def test_dormant_phase_driving_force_from_partially_ordered_configuration(load_database):
    "DormantPhase of BCC_B2 from slight order, at the chemical potentials of disordered BCC_A2, goes to full order."
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: 600, v.X('NI'): 0.5}
    compset = CompositionSet(Workspace(dbf, ['NI', 'TI', 'VA'], ['BCC_B2'], conds).phase_record_factory['BCC_B2'])
    # (NI, TI) on each of the two equivalent sublattices, then VA, with 0.05 more Ni on the first sublattice than in
    # disorder
    compset.update(np.array([0.55, 0.45, 0.45, 0.55, 1.0]), 1.0, np.array([101325.0, 600.0]))
    wks = Workspace(dbf, ['NI', 'TI', 'VA'], ['BCC_A2'], conds)
    # Not 0 J/mol, the driving force of the disordered configuration (BCC_A2 itself)
    np.testing.assert_allclose(wks.get(DormantPhase(compset, None).driving_force), 12919.997, atol=0.01)

@select_database("alzn_mey.tdb")
def test_cpf_tzero(load_database):
    wks4 = Workspace(load_database(), ['AL', 'ZN'],
                    ['FCC_A1', 'HCP_A3', 'LIQUID'],
                    {v.X('ZN'):(0,1,0.02), v.T: 300, v.P:101325, v.N: 1})
    tzero = T0('FCC_A1', 'HCP_A3', wks4)
    tzero.maximum_value = 1700 # ZN reference state in this database is not valid beyond this temperature
    result = wks4.get(tzero)
    np.testing.assert_almost_equal(np.nanmax(result), 1673.2643290, decimal=5)
    np.testing.assert_almost_equal(np.nanmin(result), 621.72616, decimal=5)

@select_database("nbre_liu.tdb")
def test_cpf_reference_state(load_database):
    # linspace is better than arange here because we want precise control of both endpoints
    # small deviations in the endpoint will push the reference state around, for large step sizes
    x_re = np.linspace(0, 1, num=10, endpoint=True)
    wks = Workspace(load_database(), ["NB", "RE", "VA"], ["LIQUID_RENB"],
                    {v.P: 101325, v.N: 1, v.T: 2800, v.X("RE"): x_re})

    ref = ReferenceState([("LIQUID_RENB", {v.X("RE"): 0}),
                        ("LIQUID_RENB", {v.X("RE"): 1})
                        ], wks)
    hm_mix = ref('HM')
    hm_mix_t = JanssonDerivative(hm_mix, v.T)
    # Check that order of operations does not matter for this case
    hm_mix_t_2 = ref(JanssonDerivative('HM', v.T))

    ref_hm, ref_hm_t, ref_hm_t_2 = wks.get(hm_mix, hm_mix_t, hm_mix_t_2)
    ser_hm, ser_hm_t = wks.get('HM', 'HM.T')
    np.testing.assert_almost_equal(np.nanmax(ref_hm), 0, decimal=5)
    np.testing.assert_almost_equal(ref_hm, ser_hm - ser_hm[0]*(1-x_re) - ser_hm[-1]*x_re, decimal=5)
    np.testing.assert_almost_equal(ref_hm_t, ser_hm_t - ser_hm_t[0]*(1-x_re) - ser_hm_t[-1]*x_re, decimal=5)
    np.testing.assert_almost_equal(ref_hm_t, ref_hm_t_2)

@select_database("alzn_mey.tdb")
def test_cpf_calculation(load_database):
    wks4 = Workspace(load_database(), ['AL', 'ZN'],
                    ['LIQUID'],
                    {v.X('ZN'): 0.3, v.T: 700, v.P:101325, v.N: 1})

    results = wks4.get('HM.T', 'MU(AL).X(ZN)')
    desired = np.array([29.63807, -3460.0878])
    np.testing.assert_array_almost_equal(np.squeeze(results), desired, decimal=5)
    results_units = wks4.get(as_property('HM.T')['mJ/K/mol'], as_property('MU(AL).X(ZN)')['mJ/mol'])
    np.testing.assert_array_almost_equal(np.squeeze(results_units), 1000. * desired, decimal=1)

    wks4.phases = ['FCC_A1', 'LIQUID', 'HCP_A3']
    wks4.conditions[v.X('ZN')] = 0.7

    results = wks4.get('X(LIQUID, AL).T')
    np.testing.assert_array_almost_equal(np.squeeze(results), 0.00249, decimal=5)
    results = wks4.get('NP(*).T')
    np.testing.assert_array_almost_equal(np.squeeze(results), [-0.01147, float('nan'), 0.01147], decimal=5)
    molefracs = wks4.get('X(*)')
    np.testing.assert_almost_equal(molefracs, [0.3, 0.7])
    fcc_phase_compositions = wks4.get('X(FCC_A1,*)')
    np.testing.assert_almost_equal(fcc_phase_compositions, [0.4983366, 0.5016634])
    hcp_phase_compositions = wks4.get('X(HCP_A3,*)')
    np.testing.assert_almost_equal(hcp_phase_compositions, [float('nan'), float('nan')])
    liq_phase_compositions = wks4.get('X(LIQUID,*)')
    np.testing.assert_almost_equal(liq_phase_compositions, [0.2118856, 0.7881144])
    all_phase_compositions = wks4.get('X(*,*)')
    np.testing.assert_equal(all_phase_compositions, np.r_[fcc_phase_compositions, hcp_phase_compositions, liq_phase_compositions])

@select_database("alnipt.tdb")
def test_jansson_derivative_zero_and_undefined(load_database):
    "Jansson derivatives for cases related to phase boundary following"
    # Helper function for getting Jansson derivative "delta" information
    def compute_deltas(comp_sets, conds, chem_pots, var, condition_to_drop):
        #Remove condition
        drop_val = conds[condition_to_drop]
        del conds[condition_to_drop]

        # Get deltas (denominator of derivative)
        problem = equilibrium_problem(conds, comp_sets[0].phase_record)
        sensitivities = Equilibrium(list(comp_sets), problem, chem_pots, True).sensitivities()
        delta_chemical_potentials, delta_statevars, delta_phase_amounts, delta_sitefracs = \
            sensitivities.of_condition(str(var))
        deltas = JanssonDerivativeDeltas(delta_chemical_potentials=delta_chemical_potentials, delta_statevars=delta_statevars,
                                         delta_phase_amounts=delta_phase_amounts, delta_sitefracs=delta_sitefracs,
                                         delta_parameters=None)

        #Restore condition
        conds[condition_to_drop] = drop_val
        return deltas

    dbf = load_database()
    comps = ["AL", "PT", "VA"]
    temp = 1250.
    conds = {v.T: temp, v.P: 101325, v.X("AL"): 0.8, v.N: 1}

    wks = Workspace(dbf, comps, conditions=conds)

    cs_liq = CompositionSet(wks.phase_record_factory['LIQUID'])
    cs_liq.update(np.array([8.97729829e-01, 1.02270171e-01]), 0.0, np.array([1e5, temp]))
    cs_liq.fixed = True

    cs_stoich = CompositionSet(wks.phase_record_factory['PT8AL21'])
    cs_stoich.update(np.array([1., 1.]), 1.0, np.array([1e5, temp]))
    cs_stoich.fixed = False

    comp_sets = [cs_liq, cs_stoich]
    chem_pots = np.array([-64069.50246157, -299709.44925698])

    # Delta with v.X('AL')
    #   Since PT8AL21 is stoichiometric, everything should be undefined here since
    #   it would be impossible move the global composition while still having the NP(PT8AL21) = 1
    x_deltas = compute_deltas(comp_sets, conds, chem_pots, v.X('AL'), v.T)
    # No change meets the conditions, so every change is NaN, also that of the fixed P
    assert np.all(np.isnan(x_deltas.delta_statevars))
    assert np.all(np.isnan(x_deltas.delta_chemical_potentials))
    dtdx = v.T.jansson_derivative(comp_sets, conds, chem_pots, x_deltas)
    assert np.isnan(dtdx)

    # Delta with v.T
    #   Since we're tracing along the PT8AL21 phase boundary, which is a stoichiometric phase
    #     The delta composition for PT8AL21 should be 0, but it can change for the liquid phase
    #     But because the liquid phase is fixed at 0, the overall change in v.X('AL') should also be 0
    T_deltas = compute_deltas(comp_sets, conds, chem_pots, v.T, v.X('AL'))
    np.testing.assert_allclose(T_deltas.delta_statevars[1], 1., atol=1e-8)
    # Since we trace along PT8AL21, then X('PT8AL21', 'AL').T = X('AL').T = 0
    dxdt_phase = v.X('PT8AL21', 'AL').jansson_derivative(comp_sets, conds, chem_pots, T_deltas)
    dxdt = v.X('AL').jansson_derivative(comp_sets, conds, chem_pots, T_deltas)
    assert dxdt_phase == 0.
    assert dxdt == 0.

    # If we switch the free phase to LIQUID, then X('LIQUID', 'AL').T = X('AL').T != 0
    cs_liq.NP = 1.
    cs_liq.fixed = False
    cs_stoich.NP = 0.
    cs_stoich.fixed = True
    T_deltas = compute_deltas(comp_sets, conds, chem_pots, v.T, v.X('AL'))
    dxdt_phase = v.X('LIQUID', 'AL').jansson_derivative(comp_sets, conds, chem_pots, T_deltas)
    dxdt = v.X('AL').jansson_derivative(comp_sets, conds, chem_pots, T_deltas)
    np.testing.assert_allclose(dxdt_phase, dxdt)
    np.testing.assert_allclose(dxdt_phase, -0.00034853908, rtol=1e-8)


@select_database("pbsn.tdb")
def test_chemical_potentials_for_isolated_phases(load_database):
    """IsolatedPhase chemical potentials should correspond to the constrained, metastable composition set"""
    dbf = load_database()
    temperature = 100 # K
    wks = Workspace(dbf, phases=["BCT_A5"], components=["PB", "SN", "VA"], conditions={v.T: temperature, v.P:101325, v.N: 1, v.X("SN"): 0.6})

    isolated_GM = wks.get(IsolatedPhase("BCT_A5",wks=wks)("GM"))
    # TODO: use X(*) and MU(*) when supported
    isolated_X = np.asarray([wks.get(IsolatedPhase("BCT_A5",wks=wks)(x)) for x in ["X(PB)", "X(SN)"]])
    isolated_chempots = np.asarray([wks.get(IsolatedPhase("BCT_A5",wks=wks)(x)) for x in ["MU(PB)", "MU(SN)"]])
    np.testing.assert_allclose(isolated_chempots, np.asarray([-2992.70848448, -5280.02439881]))
    np.testing.assert_allclose(isolated_GM, np.dot(isolated_chempots, isolated_X))

def test_jansson_derivative_with_respect_to_chemical_potential():
    "Derivatives with respect to MU(A), which is not the last component"
    T, y = 600, 0.2
    R = float(v.R)
    # IS: MU(A) = G(IS,A:VA) + RT ln(1-y), X(B) = y/(1+y)
    mu_a = 1000 - 2 * T + R * T * np.log(1 - y)
    wks = Workspace(Database(AB_TDB), ['A', 'B', 'VA'], ['IS'], {v.N: 1, v.P: 101325, v.T: T, v.MU('A'): mu_a})
    # MU(B).MU(A) from Gibbs-Duhem
    np.testing.assert_allclose(np.squeeze(wks.get('MU(A).MU(A)', 'MU(B).MU(A)', 'X(B).MU(A)')),
                               [1, -1 / y, -(1 - y) / (R * T * (1 + y)**2)], rtol=1e-8)

def test_jansson_derivative_of_phase_property():
    "Phase-specific Jansson derivatives follow that phase and are NaN when it is absent"
    T = 600
    wks = Workspace(Database(AB_TDB), ['A', 'B', 'VA'], ['LIQUID', 'A2B', 'IS'],
                    {v.N: 1, v.P: 101325, v.T: T, v.X('B'): 0.25})
    # IS + A2B: y(1-y) = K from 2 MU(A) + MU(B) = G(A2B)
    R = float(v.R)
    K = np.exp((-21000 + 8 * T) / (R * T))
    y = (1 - np.sqrt(1 - 4 * K)) / 2
    dy_dT = 21000 * K / (R * T**2 * (1 - 2 * y))
    # HM(IS) = (1000 (1-y) - 20000 y) / (1+y)
    np.testing.assert_allclose(wks.get('HM(IS).T'), -22000 / (1 + y)**2 * dy_dT, rtol=1e-8)
    assert np.isnan(wks.get('HM(LIQUID)'))
    assert np.isnan(wks.get('HM(LIQUID).T'))

def test_jansson_derivative_of_composition_set_property():
    "Composition-set-specific Jansson derivatives follow that set and are NaN when it is absent"
    R, L, x, x0 = float(v.R), 20000, 0.1, 0.3
    # Gap at x and 1-x: RT ln((1-x)/x) = L(1-2x)
    T = L * (1 - 2 * x) / (R * np.log((1 - x) / x))
    dx_dT = R * np.log((1 - x) / x)**2 / (L * ((1 - 2 * x) / (x * (1 - x)) - 2 * np.log((1 - x) / x)))
    conds = {v.N: 1, v.P: 101325, v.T: T, v.X('ZN'): x0}
    wks = Workspace(Database(GAP_TDB), ['AL', 'ZN', 'VA'], ['FCC_A1'], conds)
    # +1 on the ZN-poor set
    sign = np.sign(0.5 - np.squeeze(wks.get('X(FCC_A1#1,ZN)', 'X(FCC_A1#2,ZN)')))
    np.testing.assert_allclose(np.squeeze(wks.get('X(FCC_A1#1,ZN).T', 'X(FCC_A1#2,ZN).T')), sign * dx_dT, rtol=1e-8)
    # Lever rule
    np.testing.assert_allclose(np.squeeze(wks.get('NP(FCC_A1#1).T', 'NP(FCC_A1#2).T')),
                               sign * (1 - 2 * x0) / (1 - 2 * x)**2 * dx_dT, rtol=1e-8)
    # HM = L x(1-x)
    np.testing.assert_allclose(np.squeeze(wks.get('HM(FCC_A1#1).T', 'HM(FCC_A1#2).T')),
                               L * (1 - 2 * x) * dx_dT, rtol=1e-8)
    wks = Workspace(Database(GAP_TDB), ['AL', 'ZN', 'VA'], ['FCC_A1'], {**conds, v.X('ZN'): x / 2})
    assert np.all(np.isnan(wks.get('X(FCC_A1#2,ZN).T', 'NP(FCC_A1#2).T', 'HM(FCC_A1#2).T')))


@select_database("cumg.tdb")
def test_isolated_phase_of_line_compound_away_from_its_composition(load_database):
    "IsolatedPhase of a line compound that cannot satisfy composition conditions is NaN"
    wks = Workspace(load_database(), ["CU", "MG", "VA"], ["CUMG2"], {v.N: 1, v.P: 101325, v.T: 600, v.X("MG"): 0.25})
    compset = CompositionSet(wks.phase_record_factory["CUMG2"])
    compset.update(np.array([1.0, 1.0]), 1.0, np.array([101325.0, 600.0]))
    assert np.all(np.isnan(wks.get(*[IsolatedPhase(compset, wks)(p) for p in ["GM(CUMG2)", "MU(MG)", "X(CUMG2,MG)"]])))


@select_database("NiTi-22Sun.tdb")
def test_isolated_phase_heat_capacity_inside_composition_spinodal(load_database):
    "IsolatedPhase HM.T of ordered BCC_B2 inside its composition spinodal equals the finite difference of HM."
    wks = Workspace(load_database(), ['NI', 'TI', 'VA'], ['BCC_B2'],
                    {v.N: 1, v.P: 101325, v.T: [1099.9, 1100, 1100.1], v.X('NI'): 0.3})
    isolated_b2 = IsolatedPhase('BCC_B2', wks)
    hm, cpm = np.ravel(wks.get(isolated_b2('HM'))), np.ravel(wks.get(isolated_b2('HM.T')))
    # BCC_B2 has negative curvature at fixed chemical potentials here. Newton steps need the curvature correction, and
    # derivatives need the exact phase matrix.
    np.testing.assert_allclose(cpm[1], (hm[2] - hm[0]) / 0.2, rtol=1e-4)


@select_database("NiTi-22Sun.tdb")
def test_isolated_phase_from_the_disordered_configuration(load_database):
    "IsolatedPhase BCC_B2 from the disordered configuration below its ordering temperature is ordered (gh-670)."
    dbf = load_database()
    wks = Workspace(dbf, ["NI", "TI", "VA"], ["BCC_B2"], {v.N: 1, v.P: 101325, v.T: 300, v.X("NI"): 0.51})
    compset = CompositionSet(wks.phase_record_factory["BCC_B2"])
    # The disordered configuration is a saddle point of G at fixed composition, where the Newton step is zero
    compset.update(np.array([0.51, 0.49, 0.51, 0.49, 1.0]), 1.0, np.array([101325.0, 300.0]))
    numpy.testing.assert_allclose(wks.get(IsolatedPhase(compset, wks)("GM(BCC_B2)")), -43131.3475, atol=1e-2)

