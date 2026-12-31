"""
The energy test module verifies that the Model class produces the
correct abstract syntax tree for the energy.
"""

import pytest
from importlib.resources import files
from symengine import S
from tinydb import where
from pycalphad import Database, Model, ReferenceState
from pycalphad.tests.fixtures import select_database, load_database
import pycalphad.tests.databases
from pycalphad.core.errors import DofError
import pycalphad.variables as v
import numpy as np
from pycalphad.models.model_mqmqa import ModelMQMQA


def make_callable(model, variables, mode=None):
    energy = lambda *vs: model.subs(dict(zip(variables, vs))).n(real=True)
    return energy


def test_sympify_safety():
    "Parsing malformed strings throws exceptions instead of executing code."
    from pycalphad.io.tdb import _sympify_string
    teststr = "().__class__.__base__.__subclasses__()[216]('ls')"
    with pytest.raises(ValueError):
        _sympify_string(teststr)


def calculate_output(model, variables, output, mode='sympy'):
    """
    Calculate the value of the energy at a point.

    Parameters
    ----------
    model, Model
        Energy model for a phase.

    variables, dict
        Dictionary of all input variables.

    output : str
        String of the property to calculate, e.g. 'ast'

    mode, ['numpy', 'sympy'], optional
        Optimization method for the abstract syntax tree.
    """
    # Generate a callable function
    # Normally we would use model.subs(variables) here, but we want to ensure
    # our optimization functions are working.
    prop = make_callable(getattr(model, output), list(variables.keys()), mode=mode)
    # Unpack all the values in the dict and use them to call the function
    return prop(*[float(x) for x in variables.values()])


def check_output(model, variables, output, known_value, mode='sympy', rtol=1e-5, atol=1e-8):
    "Check that our calculated quantity matches the known value."
    desired = calculate_output(model, variables, output, mode)
    known_value = np.array(known_value, dtype=np.complex128)
    desired = np.array(desired, dtype=np.complex128)
    # atol defaults to zero here, but it cannot be zero if desired is zero
    # we set it to a reasonably small number for energies and derivatives (in Joules)
    # An example where expected = 0, but known != 0 is for ideal mix xlogx terms
    # This 1e-8 value is also used in hyperplane, motivating the use here.
    np.testing.assert_allclose(known_value, desired, rtol=rtol, atol=atol)


def check_energy(model, variables, known_value, mode='sympy', rtol=1e-5, atol=1e-8):
    "Check that our calculated energy matches the known value."
    check_output(model, variables, 'GM', known_value, mode=mode, rtol=rtol, atol=atol)

# PURE COMPONENT TESTS
@select_database("alcrni.tdb")
def test_pure_sympy(load_database):
    "Pure component end-members in sympy mode."
    dbf = load_database()
    check_energy(Model(dbf, ['AL'], 'LIQUID'), \
            {v.T: 2000, v.SiteFraction('LIQUID', 0, 'AL'): 1}, \
        -1.28565e5, mode='sympy')
    check_energy(Model(dbf, ['AL'], 'B2'), \
            {v.T: 1400, v.SiteFraction('B2', 0, 'AL'): 1,
             v.SiteFraction('B2', 1, 'AL'): 1}, \
        -6.57639e4, mode='sympy')
    check_energy(Model(dbf, ['AL'], 'L12_FCC'), \
            {v.T: 800, v.SiteFraction('L12_FCC', 0, 'AL'): 1,
             v.SiteFraction('L12_FCC', 1, 'AL'): 1}, \
        -3.01732e4, mode='sympy')


@select_database("alcrni.tdb")
def test_degenerate_ordered(load_database):
    "Degenerate sublattice configuration has same energy as disordered phase."
    dbf = load_database()
    mod_l12 = Model(dbf, ['CR', 'NI'], 'L12_FCC')
    mod_a1 = Model(dbf, ['CR', 'NI'], 'FCC_A1')
    l12_subs = {v.T: 500, v.SiteFraction('L12_FCC', 0, 'CR'): 0.33,
                v.SiteFraction('L12_FCC', 0, 'NI'): 0.67,
                v.SiteFraction('L12_FCC', 1, 'CR'): 0.33,
                v.SiteFraction('L12_FCC', 1, 'NI'): 0.67}
    a1_subs = {v.T: 500, v.SiteFraction('FCC_A1', 0, 'CR'): 0.33,
               v.SiteFraction('FCC_A1', 0, 'NI'): 0.67}
    l12_energy = mod_l12.energy.xreplace(l12_subs).n(real=True)
    a1_energy = mod_a1.energy.xreplace(a1_subs).n(real=True)
    np.testing.assert_almost_equal(l12_energy, a1_energy)


@select_database("alcrni.tdb")
def test_disordering_substitutions_give_disordered_phase(load_database):
    "Ordered phase with its disordering substitutions has the energy of the disordered phase."
    dbf = load_database()
    mod_l12 = Model(dbf, ['CR', 'NI'], 'L12_FCC')
    mod_a1 = Model(dbf, ['CR', 'NI'], 'FCC_A1')
    l12_subs = {v.T: 500, v.SiteFraction('L12_FCC', 0, 'CR'): 0.2,
                v.SiteFraction('L12_FCC', 0, 'NI'): 0.8,
                v.SiteFraction('L12_FCC', 1, 'CR'): 0.6,
                v.SiteFraction('L12_FCC', 1, 'NI'): 0.4}
    # x(CR) = 0.75*0.2 + 0.25*0.6
    a1_subs = {v.T: 500, v.SiteFraction('FCC_A1', 0, 'CR'): 0.3,
               v.SiteFraction('FCC_A1', 0, 'NI'): 0.7}
    l12_energy = mod_l12.energy.xreplace(mod_l12.disordering_substitutions).xreplace(l12_subs).n(real=True)
    a1_energy = mod_a1.energy.xreplace(a1_subs).n(real=True)
    np.testing.assert_almost_equal(l12_energy, a1_energy)
    assert mod_a1.disordering_substitutions == {}


@select_database("alfe.tdb")
def test_function_nested_in_parameter_is_extrapolated(load_database):
    "Functions nested in a parameter extrapolate with it outside its temperature range (gh-772)."
    dbf = load_database()
    # G(HCP_A3,FE:VA;0) adds GHSERFE in both of its ranges, which also span 298.15-6000 K
    mod = Model(dbf, ['FE', 'VA'], 'HCP_A3')
    endmember = {v.SiteFraction('HCP_A3', 0, 'FE'): 1, v.SiteFraction('HCP_A3', 1, 'VA'): 1}
    check_energy(mod, {v.T: 250, **endmember}, -2270.902)
    check_energy(mod, {v.T: 6500, **endmember}, -674775.07)


# BINARY TESTS
@select_database("alcrni.tdb")
def test_binary_magnetic(load_database):
    "Two-component phase with IHJ magnetic model."
    dbf = load_database()
    # disordered case
    check_energy(Model(dbf, ['CR', 'NI'], 'L12_FCC'), \
            {v.T: 500, v.SiteFraction('L12_FCC', 0, 'CR'): 0.33,
             v.SiteFraction('L12_FCC', 0, 'NI'): 0.67,
             v.SiteFraction('L12_FCC', 1, 'CR'): 0.33,
             v.SiteFraction('L12_FCC', 1, 'NI'): 0.67}, \
        -1.68840e4, mode='sympy')


@select_database("alcrni.tdb")
def test_binary_magnetic_reimported(load_database):
    "Export and re-import a TDB before the calculation."
    dbf = load_database()
    dbf_imported = Database.from_string(dbf.to_string(fmt='tdb'), fmt='tdb')
    check_energy(Model(dbf_imported, ['CR', 'NI'], 'L12_FCC'),
                {v.T: 500, v.SiteFraction('L12_FCC', 0, 'CR'): 0.33,
                v.SiteFraction('L12_FCC', 0, 'NI'): 0.67,
                v.SiteFraction('L12_FCC', 1, 'CR'): 0.33,
                v.SiteFraction('L12_FCC', 1, 'NI'): 0.67},
                -1.68840e4, mode='sympy')


@select_database("alcrni.tdb")
def test_binary_magnetic_ordering(load_database):
    "Two-component phase with IHJ magnetic model and ordering."
    dbf = load_database()
    # ordered case
    check_energy(Model(dbf, ['CR', 'NI'], 'L12_FCC'), \
            {v.T: 300, v.SiteFraction('L12_FCC', 0, 'CR'): 4.86783e-2,
             v.SiteFraction('L12_FCC', 0, 'NI'): 9.51322e-1,
             v.SiteFraction('L12_FCC', 1, 'CR'): 9.33965e-1,
             v.SiteFraction('L12_FCC', 1, 'NI'): 6.60348e-2}, \
        -9.23953e3, mode='sympy')


@select_database("alcrni.tdb")
def test_binary_dilute(load_database):
    "Dilute binary solution phase."
    dbf = load_database()
    check_energy(Model(dbf, ['CR', 'NI'], 'LIQUID'), \
            {v.T: 300, v.SiteFraction('LIQUID', 0, 'CR'): 1e-12,
             v.SiteFraction('LIQUID', 0, 'NI'): 1.0-1e-12}, \
        5.52773e3, mode='sympy')


@select_database("femn.tdb")
def test_binary_xiong_twostate_einstein(load_database):
    "Phase with Xiong magnetic, two-state and Einstein energy contributions."
    femn_dbf = load_database()
    mod = Model(femn_dbf, ['FE', 'MN', 'VA'], 'LIQUID')
    check_energy(mod, {v.T: 10, v.SiteFraction('LIQUID', 0, 'FE'): 1,
                                v.SiteFraction('LIQUID', 0, 'MN'): 0,
                                v.SiteFraction('LIQUID', 1, 'VA'): 1},
                 10158.591, mode='sympy')
    check_energy(mod, {v.T: 300, v.SiteFraction('LIQUID', 0, 'FE'): 0.3,
                       v.SiteFraction('LIQUID', 0, 'MN'): 0.7,
                       v.SiteFraction('LIQUID', 1, 'VA'): 1},
                 4200.8435, mode='sympy')
    check_energy(mod, {v.T: 1500, v.SiteFraction('LIQUID', 0, 'FE'): 0.8,
                       v.SiteFraction('LIQUID', 0, 'MN'): 0.2,
                       v.SiteFraction('LIQUID', 1, 'VA'): 1},
                 -86332.217, mode='sympy')


@pytest.mark.parametrize("phase_name, x_ni, temperature, expected", [
    ("BCC_A2", 0.3, 1600, 0.0),  # BMAGN < -1, TC < 0, NT < 0
    ("BCC_A2", 0.01, 100, 0.0),  # -1 < BMAGN < 0, NT > 0
    ("FCC_A1", 1.0, 630, -61.998),  # just below TC, Xiong et al. (2012) Eq. 13
])
@select_database("CrNi-21Hao-3g.tdb")
def test_xiong_magnetic_energy(load_database, phase_name, x_ni, temperature, expected):
    "Xiong magnetic energy is zero for non-positive BMAGN and follows Xiong et al. (2012) Eq. 13."
    class MagneticModel(Model):
        contributions = [('mag', 'magnetic_energy')]
    dbf = load_database()
    check_energy(MagneticModel(dbf, ['CR', 'NI', 'VA'], phase_name),
                 {v.T: temperature, v.SiteFraction(phase_name, 0, 'CR'): 1 - x_ni,
                  v.SiteFraction(phase_name, 0, 'NI'): x_ni, v.SiteFraction(phase_name, 1, 'VA'): 1},
                 expected, mode='sympy')


@pytest.mark.parametrize("element", ["FE", "CR"])
@select_database("crfe_bcc_magnetic.tdb")
def test_ihj_magnetic_energy_is_continuous_at_critical_temperature(load_database, element):
    "IHJ magnetic energy is continuous at the Curie (Fe) and Neel (Cr) temperatures (gh-809)."
    class MagneticModel(Model):
        contributions = [('mag', 'magnetic_energy')]
    dbf = load_database()
    mod = MagneticModel(dbf, [element, 'VA'], 'BCC_A2')
    endmember = {v.SiteFraction('BCC_A2', 0, element): 1, v.SiteFraction('BCC_A2', 1, 'VA'): 1}
    critical_temperature = float(mod.TC.xreplace(endmember))
    energy_below = calculate_output(mod, {v.T: np.nextafter(critical_temperature, 0), **endmember}, 'GM')
    check_energy(mod, {v.T: critical_temperature, **endmember}, energy_below)


@pytest.mark.parametrize("phase_name, element, critical_temperature", [
    ("FCC_A1", "NI", 633.0),
    ("BCC_A2", "CR", 311.5),
])
@select_database("CrNi-21Hao-3g.tdb")
def test_xiong_magnetic_heat_capacity_at_critical_temperature(load_database, phase_name, element, critical_temperature):
    "Xiong magnetic heat capacity at the Curie (Ni) and Neel (Cr) temperatures is the value above them (gh-809)."
    class MagneticModel(Model):
        contributions = [('mag', 'magnetic_energy')]
    dbf = load_database()
    mod = MagneticModel(dbf, [element, 'VA'], phase_name)
    endmember = {v.SiteFraction(phase_name, 0, element): 1, v.SiteFraction(phase_name, 1, 'VA'): 1}
    heat_capacity_above = calculate_output(mod, {v.T: np.nextafter(critical_temperature, np.inf), **endmember}, 'CPM')
    check_output(mod, {v.T: critical_temperature, **endmember}, 'CPM', heat_capacity_above)


# TERNARY TESTS
@select_database("alcrni.tdb")
def test_ternary_rkm_solution(load_database):
    "Solution phase with ternary interaction parameters."
    dbf = load_database()
    check_energy(Model(dbf, ['AL', 'CR', 'NI'], 'LIQUID'), \
            {v.T: 1500, v.SiteFraction('LIQUID', 0, 'AL'): 0.44,
             v.SiteFraction('LIQUID', 0, 'CR'): 0.20,
             v.SiteFraction('LIQUID', 0, 'NI'): 0.36}, \
        -1.16529e5, mode='sympy')


@select_database("alcrni.tdb")
def test_ternary_symmetric_param(load_database):
    "Generate the other two ternary parameters if only the zeroth is specified."
    dbf = load_database()
    check_energy(Model(dbf, ['AL', 'CR', 'NI'], 'FCC_A1'), \
            {v.T: 300, v.SiteFraction('FCC_A1', 0, 'AL'): 1.97135e-1,
             v.SiteFraction('FCC_A1', 0, 'CR'): 1.43243e-2,
             v.SiteFraction('FCC_A1', 0, 'NI'): 7.88541e-1},
                 -37433.794, mode='sympy')


@select_database("alcrni.tdb")
def test_ternary_ordered_magnetic(load_database):
    "Ternary ordered solution phase with IHJ magnetic model."
    dbf = load_database()
    # ordered case
    check_energy(Model(dbf, ['AL', 'CR', 'NI'], 'L12_FCC'), \
            {v.T: 300, v.SiteFraction('L12_FCC', 0, 'AL'): 5.42883e-8,
             v.SiteFraction('L12_FCC', 0, 'CR'): 2.07934e-6,
             v.SiteFraction('L12_FCC', 0, 'NI'): 9.99998e-1,
             v.SiteFraction('L12_FCC', 1, 'AL'): 7.49998e-1,
             v.SiteFraction('L12_FCC', 1, 'CR'): 2.50002e-1,
             v.SiteFraction('L12_FCC', 1, 'NI'): 4.55313e-10}, \
        -40717.204, mode='sympy')


# QUATERNARY TESTS
@select_database("alcrni.tdb")
def test_quaternary(load_database):
    "Quaternary ordered solution phase."
    dbf = load_database()
    check_energy(Model(dbf, ['AL', 'CR', 'NI', 'VA'], 'B2'), \
            {v.T: 500, v.SiteFraction('B2', 0, 'AL'): 4.03399e-9,
             v.SiteFraction('B2', 0, 'CR'): 2.65798e-4,
             v.SiteFraction('B2', 0, 'NI'): 9.99734e-1,
             v.SiteFraction('B2', 0, 'VA'): 2.68374e-9,
             v.SiteFraction('B2', 1, 'AL'): 3.75801e-1,
             v.SiteFraction('B2', 1, 'CR'): 1.20732e-1,
             v.SiteFraction('B2', 1, 'NI'): 5.03467e-1,
             v.SiteFraction('B2', 1, 'VA'): 1e-12}, \
        -42368.27, mode='sympy')


# SPECIAL CASES
@select_database("alcrni.tdb")
def test_case_sensitivity(load_database):
    "Case sensitivity of component and phase names."
    dbf = load_database()
    check_energy(Model(dbf, ['Cr', 'nI'], 'Liquid'), \
            {v.T: 300, v.SiteFraction('LIQUID', 0, 'CR'): 1e-12,
             v.SiteFraction('liquid', 0, 'ni'): 1}, \
        5.52773e3, mode='sympy')


@select_database("alcrni.tdb")
def test_zero_site_fraction(load_database):
    "Energy of a binary solution phase where one site fraction is zero."
    dbf = load_database()
    check_energy(Model(dbf, ['CR', 'NI'], 'LIQUID'), \
            {v.T: 300, v.SiteFraction('LIQUID', 0, 'CR'): 0,
             v.SiteFraction('LIQUID', 0, 'NI'): 1}, \
        5.52773e3, mode='sympy')


@pytest.mark.filterwarnings("ignore:shift_reference_state*:DeprecationWarning")
@select_database("femn.tdb")
def test_reference_energy_of_unary_twostate_einstein_magnetic_is_zero(load_database):
    """The referenced energy for the pure elements in a unary Model with twostate and Einstein contributions referenced to that phase is zero."""
    dbf = load_database()
    m = Model(dbf, ['FE', 'VA'], 'LIQUID')
    statevars = {v.T: 298.15, v.SiteFraction('LIQUID', 0, 'FE'): 1, v.SiteFraction('LIQUID', 1, 'VA'): 1}
    refstates = [ReferenceState(v.Species('FE'), 'LIQUID')]
    m.shift_reference_state(refstates, dbf)
    check_output(m, statevars, 'GMR', 0.0)


@pytest.mark.filterwarnings("ignore:shift_reference_state*:DeprecationWarning")
@select_database("femn.tdb")
def test_underspecified_refstate_raises(load_database):
    """A Model cannot be shifted to a new reference state unless references for all pure elements are specified."""
    dbf = load_database()
    m = Model(dbf, ['FE', 'MN', 'VA'], 'LIQUID')
    refstates = [ReferenceState(v.Species('FE'), 'LIQUID')]
    with pytest.raises(DofError):
        m.shift_reference_state(refstates, dbf)


@pytest.mark.filterwarnings("ignore:shift_reference_state*:DeprecationWarning")
@select_database("femn.tdb")
def test_reference_energy_of_binary_twostate_einstein_is_zero(load_database):
    """The referenced energy for the pure elements in a binary Model with twostate and Einstein contributions referenced to that phase is zero."""
    dbf = load_database()
    m = Model(dbf, ['FE', 'MN', 'VA'], 'LIQUID')
    refstates = [ReferenceState(v.Species('FE'), 'LIQUID'), ReferenceState(v.Species('MN'), 'LIQUID')]
    m.shift_reference_state(refstates, dbf)

    statevars_FE = {v.T: 298.15,
             v.SiteFraction('LIQUID', 0, 'FE'): 1, v.SiteFraction('LIQUID', 0, 'MN'): 0,
             v.SiteFraction('LIQUID', 1, 'VA'): 1}
    check_output(m, statevars_FE, 'GMR', 0.0)

    statevars_CR = {v.T: 298.15,
             v.SiteFraction('LIQUID', 0, 'FE'): 0, v.SiteFraction('LIQUID', 0, 'MN'): 1,
             v.SiteFraction('LIQUID', 1, 'VA'): 1}
    check_output(m, statevars_CR, 'GMR', 0.0)


@pytest.mark.filterwarnings("ignore:shift_reference_state*:DeprecationWarning")
@select_database("crfe_bcc_magnetic.tdb")
def test_magnetic_reference_energy_is_zero(load_database):
    """The referenced energy binary magnetic Model is zero."""
    dbf = load_database()
    m = Model(dbf, ['CR', 'FE', 'VA'], 'BCC_A2')
    refstates = [ReferenceState('CR', 'BCC_A2'), ReferenceState('FE', 'BCC_A2')]
    m.shift_reference_state(refstates, dbf)

    statevars_FE = {v.T: 300,
             v.SiteFraction('BCC_A2', 0, 'CR'): 0, v.SiteFraction('BCC_A2', 0, 'FE'): 1,
             v.SiteFraction('BCC_A2', 1, 'VA'): 1}
    check_output(m, statevars_FE, 'GMR', 0.0)

    statevars_CR = {v.T: 300,
             v.SiteFraction('BCC_A2', 0, 'CR'): 1, v.SiteFraction('BCC_A2', 0, 'FE'): 0,
             v.SiteFraction('BCC_A2', 1, 'VA'): 1}
    check_output(m, statevars_CR, 'GMR', 0.0)


@pytest.mark.filterwarnings("ignore:shift_reference_state*:DeprecationWarning")
def test_non_zero_reference_mixing_enthalpy_for_va_interaction():
    """The referenced mixing enthalpy for a Model with a VA interaction parameter is non-zero."""

    VA_INTERACTION_TDB = """
    ELEMENT AL   FCC_A1                    26.981539   4577.296    28.3215!
    ELEMENT VA   BLANK                     0.0 0.0 0.0 !

    PHASE FCC_A1  %  2 1 1 !
    CONSTITUENT FCC_A1  :AL,VA:VA:  !
    PARAMETER G(FCC_A1,AL:VA;0)      0.01   100;       6000 N !
    PARAMETER G(FCC_A1,VA:VA;0)      0.01   500;       6000 N !
    PARAMETER G(FCC_A1,AL,VA:VA;0)      0.01   4000;       6000 N !

    """
    VA_INTERACTION_DBF = Database(VA_INTERACTION_TDB)
    m = Model(VA_INTERACTION_DBF, ['AL', 'VA'], 'FCC_A1')
    refstates = [ReferenceState('AL', 'FCC_A1')]
    m.shift_reference_state(refstates, VA_INTERACTION_DBF)

    statevars_pure = {v.T: 300,
         v.SiteFraction('FCC_A1', 0, 'AL'): 1, v.SiteFraction('FCC_A1', 0, 'VA'): 0,
         v.SiteFraction('FCC_A1', 1, 'VA'): 1}
    check_output(m, statevars_pure, 'GMR', 0.0)

    statevars_mix = {v.T: 300,
        v.SiteFraction('FCC_A1', 0, 'AL'): 0.5, v.SiteFraction('FCC_A1', 0, 'VA'): 0.5,
        v.SiteFraction('FCC_A1', 1, 'VA'): 1}
    # 4000.0 * 0.5=2000 +500 # (Y0VA doesn't contribute), but the VA endmember does (not referenced)
    check_output(m, statevars_mix, 'HMR', 2500.0)

    statevars_mix = {v.T: 300,
        v.SiteFraction('FCC_A1', 0, 'AL'): 0.5, v.SiteFraction('FCC_A1', 0, 'VA'): 0.5,
        v.SiteFraction('FCC_A1', 1, 'VA'): 1}
    # 4000.0 * 0.5 (Y0VA doesn't contribute)
    check_output(m, statevars_mix, 'HM_MIX', 2000.0)


@pytest.mark.filterwarnings("ignore:shift_reference_state*:DeprecationWarning")
@select_database("alfe.tdb")
def test_reference_energy_for_different_phase(load_database):
    """The referenced energy a different phase should be correct."""
    dbf = load_database()
    m = Model(dbf, ['AL', 'FE', 'VA'], 'AL2FE')
    # formation reference states
    refstates = [ReferenceState('AL', 'FCC_A1'), ReferenceState('FE', 'BCC_A2')]
    m.shift_reference_state(refstates, dbf)

    statevars = {v.T: 300, v.SiteFraction('AL2FE', 0, 'AL'): 1, v.SiteFraction('AL2FE', 1, 'FE'): 1}
    check_output(m, statevars, 'GMR', -28732.525)  # Checked in Thermo-Calc


@select_database("cumg.tdb")
def test_endmember_mixing_energy_is_zero(load_database):
    """The mixing energy for an endmember in a multi-sublattice model should be zero."""
    dbf = load_database()
    m = Model(dbf, ['CU', 'MG', 'VA'], 'CU2MG')
    statevars = {
                    v.T: 300,
                    v.SiteFraction('CU2MG', 0, 'CU'): 1, v.SiteFraction('CU2MG', 0, 'MG'): 0,
                    v.SiteFraction('CU2MG', 1, 'CU'): 0, v.SiteFraction('CU2MG', 1, 'MG'): 1,
                }
    check_output(m, statevars, 'GM_MIX', 0.0)


@select_database("crfe_bcc_magnetic.tdb")
def test_magnetic_endmember_mixing_energy_is_zero(load_database):
    """The mixing energy for an endmember with a magnetic contribution should be zero."""
    dbf = load_database()
    m = Model(dbf, ['CR', 'FE', 'VA'], 'BCC_A2')
    statevars = {
                    v.T: 300,
                    v.SiteFraction('BCC_A2', 0, 'CR'): 0, v.SiteFraction('BCC_A2', 0, 'FE'): 1,
                    v.SiteFraction('BCC_A2', 1, 'VA'): 1}
    check_output(m, statevars, 'GM_MIX', 0.0)


@pytest.mark.filterwarnings("ignore:B2_BCC is the ordered phase of a partitioned model*:UserWarning")
@select_database("alfe.tdb")
def test_order_disorder_mixing_energy_is_nan(load_database):
    """The endmember-referenced mixing energy is undefined and the energy should be NaN."""
    dbf = load_database()
    m = Model(dbf, ['AL', 'FE', 'VA'], 'B2_BCC')
    statevars = {
                    v.T: 300,
                    v.SiteFraction('B2_BCC', 0, 'AL'): 1, v.SiteFraction('B2_BCC', 0, 'FE'): 0,
                    v.SiteFraction('B2_BCC', 1, 'AL'): 0, v.SiteFraction('B2_BCC', 1, 'FE'): 1,
                    v.SiteFraction('B2_BCC', 2, 'VA'): 1}
    check_output(m, statevars, 'GM_MIX', np.nan)


@select_database("cumg.tdb")
def test_changing_model_ast_also_changes_mixing_energy(load_database):
    """If a models contribution is modified, the mixing energy should update accordingly."""
    dbf = load_database()
    m = Model(dbf, ['CU', 'MG', 'VA'], 'CU2MG')
    # Model contributions are per mole of formula units; CU2MG has 3 moles of
    # atoms per mole of formula units, so 3000 J/mol-formula is 1000 J/mol-atom
    m.models['mag'] = 3000
    statevars = {
                    v.T: 300,
                    v.SiteFraction('CU2MG', 0, 'CU'): 1, v.SiteFraction('CU2MG', 0, 'MG'): 0,
                    v.SiteFraction('CU2MG', 1, 'CU'): 0, v.SiteFraction('CU2MG', 1, 'MG'): 1,
                }
    check_output(m, statevars, 'GM_MIX', 1000)

    m.endmember_reference_model.models['mag'] = 3000
    check_output(m, statevars, 'GM_MIX', 0)


@pytest.mark.filterwarnings("ignore:shift_reference_state*:DeprecationWarning")
def test_shift_reference_state_model_contribs_take_effect():
    """Shift reference state with contrib_mods set adds contributions to the pure elements."""
    TDB = """
     ELEMENT A    GRAPHITE                   12.011     1054.0      5.7423 !
     ELEMENT B   BCC_A2                     55.847     4489.0     27.2797 !
     TYPE_DEFINITION % SEQ * !
     PHASE TEST % 1 1 !
     CONSTITUENT TEST : A,B: !
    """
    dbf = Database(TDB)
    comps = ['A', 'B']
    phase = 'TEST'
    m = Model(dbf, comps, phase)
    refstates = [ReferenceState('A', phase), ReferenceState('B', phase)]
    m.shift_reference_state(refstates, dbf)

    statevars =  {
        v.T: 298.15, v.P: 101325,
        v.SiteFraction(phase, 0, 'A'): 0.5, v.SiteFraction(phase, 0, 'B'): 0.5,
        }

    # ideal mixing should be present for GMR
    idmix_val = 2*0.5*np.log(0.5)*v.R*298.15
    check_output(m, statevars, 'GMR', idmix_val)

    # shifting the reference state, adding an excess contribution
    # should see that addition in the output
    m.shift_reference_state(refstates, dbf, contrib_mods={'xsmix': S(1000.0)})
    # each pure element contribution is has xsmix changed from 0 to 1
    # At x=0.5, the reference xsmix energy is added to by 0.5*1000.0, which is
    # then subtracted out of the GM energy
    check_output(m, statevars, 'GMR', idmix_val-1000.0)


@pytest.mark.filterwarnings("ignore:shift_reference_state*:DeprecationWarning")
def test_reference_states_with_species():
    """Reference states apply to phases without pure element constituents and can be phases of species."""
    TDB = """
     ELEMENT CU   FCC_A1                     63.546     5004.1     33.15 !
     ELEMENT O    1/2_MOLE_O2(G)             15.999     4341.0    102.52 !
     SPECIES CU2O CU2O1 !
     SPECIES O2 O2 !
     TYPE_DEFINITION % SEQ * !
     PHASE FCC_A1 % 1 1 !
     CONSTITUENT FCC_A1 :CU: !
     PHASE GAS % 1 1 !
     CONSTITUENT GAS :O2: !
     PHASE CUPRITE % 1 1 !
     CONSTITUENT CUPRITE :CU2O: !
     PARAMETER G(FCC_A1,CU;0) 1 -1000+5*T; 6000 N !
     PARAMETER G(GAS,O2;0) 1 -4000+10*T; 6000 N !
     PARAMETER G(CUPRITE,CU2O;0) 1 -30000+7*T; 6000 N !
    """
    dbf = Database(TDB)
    m = Model(dbf, ['CU', 'O'], 'CUPRITE')
    m.shift_reference_state([ReferenceState('CU', 'FCC_A1'), ReferenceState('O', 'GAS')], dbf)
    # per mole of atoms: -30000/3 - 2/3*(-1000) - 1/3*(-4000/2)
    check_output(m, {v.T: 300, v.SiteFraction('CUPRITE', 0, 'CU2O'): 1}, 'HMR', -26000/3)


@pytest.mark.filterwarnings("ignore:shift_reference_state*:DeprecationWarning")
def test_reference_state_uses_most_stable_endmember():
    """A reference phase with several endmembers of the element uses the most stable one at the fixed temperature."""
    TDB = """
     ELEMENT CU   FCC_A1                     63.546     5004.1     33.15 !
     ELEMENT O    1/2_MOLE_O2(G)             15.999     4341.0    102.52 !
     SPECIES CU2O CU2O1 !
     SPECIES O2 O2 !
     TYPE_DEFINITION % SEQ * !
     PHASE FCC_A1 % 1 1 !
     CONSTITUENT FCC_A1 :CU: !
     PHASE GAS % 1 1 !
     CONSTITUENT GAS :O,O2: !
     PHASE CUPRITE % 1 1 !
     CONSTITUENT CUPRITE :CU2O: !
     PARAMETER G(FCC_A1,CU;0) 1 -1000+5*T; 6000 N !
     PARAMETER G(GAS,O;0) 1 -40*T; 6000 N !
     PARAMETER G(GAS,O2;0) 1 -20000-20*T; 6000 N !
     PARAMETER G(CUPRITE,CU2O;0) 1 -30000+7*T; 6000 N !
    """
    dbf = Database(TDB)
    statevars = {v.T: 300, v.SiteFraction('CUPRITE', 0, 'CU2O'): 1}
    # O2 is the most stable per mole of atoms at 298.15 K: -30000/3 - 2/3*(-1000) - 1/3*(-20000/2)
    m = Model(dbf, ['CU', 'O'], 'CUPRITE')
    m.shift_reference_state([ReferenceState('CU', 'FCC_A1'), ReferenceState('O', 'GAS')], dbf)
    check_output(m, statevars, 'HMR', -6000)
    # (-30000+7*300)/3 - 2/3*(-1000+5*300) - 1/3*(-20000-20*300)/2
    check_output(m, statevars, 'GMR', -5300)
    # O is the most stable at 2000 K: -30000/3 - 2/3*(-1000)
    m = Model(dbf, ['CU', 'O'], 'CUPRITE')
    m.shift_reference_state([ReferenceState('CU', 'FCC_A1'), ReferenceState('O', 'GAS', {v.T: 2000})], dbf)
    check_output(m, statevars, 'HMR', -28000/3)


@pytest.mark.filterwarnings("ignore:shift_reference_state*:DeprecationWarning")
def test_reference_state_ignores_vacancy_endmember():
    """The pure vacancy endmember of a reference phase is not a candidate reference endmember."""
    TDB = """
     ELEMENT VA   VACUUM                      0.0        0.0       0.0 !
     ELEMENT ZN   HCP_ZN                     65.38    5656.8    41.631 !
     TYPE_DEFINITION % SEQ * !
     PHASE HCP % 2 1 1 !
     CONSTITUENT HCP :VA,ZN:VA: !
     PHASE LIQUID % 1 1 !
     CONSTITUENT LIQUID :ZN: !
     PARAMETER G(HCP,ZN:VA;0) 1 -2000+3*T; 6000 N !
     PARAMETER G(HCP,VA:VA;0) 1 500; 6000 N !
     PARAMETER G(LIQUID,ZN;0) 1 1000+2*T; 6000 N !
    """
    dbf = Database(TDB)
    m = Model(dbf, ['ZN', 'VA'], 'LIQUID')
    m.shift_reference_state([ReferenceState('ZN', 'HCP')], dbf)
    # 1000 - (-2000)
    check_output(m, {v.T: 300, v.SiteFraction('LIQUID', 0, 'ZN'): 1}, 'HMR', 3000)


@select_database("femns.tdb")
def test_ionic_liquid_energy_anion_sublattice(load_database):
    """Test that having anions, vacancies, and neutral species in the anion sublattice of a two sublattice ionic liquid produces the correct Gibbs energy"""
    dbf = load_database()
    # Uses the sublattice model (FE+2)(S-2, VA, S)
    mod = Model(dbf, ['FE', 'S', 'VA'], 'IONIC_LIQ')

    # Same potentials for all test cases here
    potentials = {v.P: 101325, v.T: 1600}

    # All values checked by Thermo-Calc using set-start-constitution and show gm(ionic_liq)
    # gm(ionic_liq) is per mole of atoms, matching Model.GM

    # Test the three endmembers produce the corect energy
    em_FE_Sneg2 = {
        v.Y('IONIC_LIQ', 0, v.Species('FE+2', {'FE': 1.0}, charge=2)): 1.0,
        v.Y('IONIC_LIQ', 1, v.Species('S-2', {'S': 1.0}, charge=-2)): 1.0,
        v.Y('IONIC_LIQ', 1, v.Species('VA')): 1e-12,
        v.Y('IONIC_LIQ', 1, v.Species('S', {'S': 1.0})): 1e-12,
    }
    out = np.array(mod.GM.subs({**potentials, **em_FE_Sneg2}).n(real=True), dtype=np.complex128)
    assert np.isclose(out, -148395.0, atol=0.1)

    em_FE_VA = {
        v.Y('IONIC_LIQ', 0, v.Species('FE+2', {'FE': 1.0}, charge=2)): 1.0,
        v.Y('IONIC_LIQ', 1, v.Species('S-2', {'S': 1.0}, charge=-2)): 1e-12,
        v.Y('IONIC_LIQ', 1, v.Species('VA')): 1.0,
        v.Y('IONIC_LIQ', 1, v.Species('S', {'S': 1.0})): 1e-12,
    }
    out = np.array(mod.GM.subs({**potentials, **em_FE_VA}).n(real=True), dtype=np.complex128)
    assert np.isclose(out, -87735.077, atol=0.1)

    em_FE_S = {
        v.Y('IONIC_LIQ', 0, v.Species('FE+2', {'FE': 1.0}, charge=2)): 1.0,
        v.Y('IONIC_LIQ', 1, v.Species('S-2', {'S': 1.0}, charge=-2)): 1e-12,
        v.Y('IONIC_LIQ', 1, v.Species('VA')): 1e-12,
        v.Y('IONIC_LIQ', 1, v.Species('S', {'S': 1.0})): 1.0,
    }
    out = np.array(mod.GM.subs({**potentials, **em_FE_S}).n(real=True), dtype=np.complex128)
    assert np.isclose(out, -102463.52, atol=0.1)

    # Test some ficticious "nice" mixing cases
    mix_equal = {
        v.Y('IONIC_LIQ', 0, v.Species('FE+2', {'FE': 1.0}, charge=2)): 1.0,
        v.Y('IONIC_LIQ', 1, v.Species('S-2', {'S': 1.0}, charge=-2)): 0.33333333,
        v.Y('IONIC_LIQ', 1, v.Species('VA')): 0.33333333,
        v.Y('IONIC_LIQ', 1, v.Species('S', {'S': 1.0})): 0.33333333,
    }
    out = np.array(mod.GM.subs({**potentials, **mix_equal}).n(real=True), dtype=np.complex128)
    assert np.isclose(out, -130358.2, atol=0.1)

    mix_unequal = {
        v.Y('IONIC_LIQ', 0, v.Species('FE+2', {'FE': 1.0}, charge=2)): 1.0,
        v.Y('IONIC_LIQ', 1, v.Species('S-2', {'S': 1.0}, charge=-2)): 0.5,
        v.Y('IONIC_LIQ', 1, v.Species('VA')): 0.25,
        v.Y('IONIC_LIQ', 1, v.Species('S', {'S': 1.0})): 0.25,
    }
    out = np.array(mod.GM.subs({**potentials, **mix_unequal}).n(real=True), dtype=np.complex128)
    assert np.isclose(out, -138484.11, atol=0.1)

    # Test the energies for the two equilibrium internal DOF for the conditions
    eq_sf_1 = {
        v.Y('IONIC_LIQ', 0, v.Species('FE+2', {'FE': 1.0}, charge=2)): 1.0,
        v.Y('IONIC_LIQ', 1, v.Species('S', {'S': 1.0})): 3.98906E-01,
        v.Y('IONIC_LIQ', 1, v.Species('VA')): 1.00545E-04,
        v.Y('IONIC_LIQ', 1, v.Species('S-2', {'S': 1.0}, charge=-2)): 6.00994E-01,
    }
    out = np.array(mod.GM.subs({**potentials, **eq_sf_1}).n(real=True), dtype=np.complex128)
    assert np.isclose(out, -141545.37, atol=0.1)

    eq_sf_2 = {
        v.Y('IONIC_LIQ', 0, v.Species('FE+2', charge=2)): 1.0,
        v.Y('IONIC_LIQ', 1, v.Species('S-2', charge=-2)): 1.53788E-02,
        v.Y('IONIC_LIQ', 1, v.Species('VA')): 1.45273E-04,
        v.Y('IONIC_LIQ', 1, v.Species('S')): 9.84476E-01,
    }
    out = np.array(mod.GM.subs({**potentials, **eq_sf_2}).n(real=True), dtype=np.complex128)
    assert np.isclose(out, -104229.18, atol=0.1)


@pytest.mark.filterwarnings("ignore:Type definitions using IF/THEN logic is not supported:UserWarning")
@select_database("Al-Fe-O_Lindwall2015.tdb")
def test_ionic_liquid_vacancy_neutral_interaction(load_database):
    """Test that a cation:vacancy,neutral interaction in a two sublattice ionic liquid produces the correct Gibbs energy"""
    dbf = load_database()
    # Uses the sublattice model (AL+3)(O-2, VA, ALO3/2)
    mod = Model(dbf, ['AL', 'O', 'VA'], 'IONIC_LIQ')
    dof = {
        v.T: 2000, v.P: 101325,
        v.Y('IONIC_LIQ', 0, v.Species('AL+3', {'AL': 1.0}, charge=3)): 1.0,
        v.Y('IONIC_LIQ', 1, v.Species('O-2', {'O': 1.0}, charge=-2)): 1e-12,
        v.Y('IONIC_LIQ', 1, v.Species('VA')): 0.5,
        v.Y('IONIC_LIQ', 1, v.Species('ALO3/2', {'AL': 1.0, 'O': 1.5})): 0.5,
    }
    check_energy(mod, dof, -299252.28)  # Thermo-Calc checked


@pytest.mark.filterwarnings("ignore:Type definitions using IF/THEN logic is not supported:UserWarning")
@select_database("Al-Fe-O_Lindwall2015.tdb")
def test_ionic_liquid_cation_cation_vacancy_interaction(load_database):
    """Test that a cation,cation:vacancy interaction in a two sublattice ionic liquid produces the correct Gibbs energy"""
    dbf = load_database()
    # Uses the sublattice model (AL+3, FE+2)(O-2, VA, ALO3/2, FEO3/2)
    mod = Model(dbf, ['AL', 'FE', 'O', 'VA'], 'IONIC_LIQ')
    dof = {
        v.T: 2000, v.P: 101325,
        v.Y('IONIC_LIQ', 0, v.Species('AL+3', {'AL': 1.0}, charge=3)): 0.25,
        v.Y('IONIC_LIQ', 0, v.Species('FE+2', {'FE': 1.0}, charge=2)): 0.75,
        v.Y('IONIC_LIQ', 1, v.Species('O-2', {'O': 1.0}, charge=-2)): 0.5,
        v.Y('IONIC_LIQ', 1, v.Species('VA')): 0.5,
        v.Y('IONIC_LIQ', 1, v.Species('ALO3/2', {'AL': 1.0, 'O': 1.5})): 1e-12,
        v.Y('IONIC_LIQ', 1, v.Species('FEO3/2', {'FE': 1.0, 'O': 1.5})): 1e-12,
    }
    check_energy(mod, dof, -229223.95)  # Thermo-Calc checked


@select_database("TiO-17Yan.tdb")
def test_ionic_liquid_neutral_neutral_interaction(load_database):
    """Test that a neutral,neutral interaction in a two sublattice ionic liquid produces the correct Gibbs energy"""
    dbf = load_database()
    # Uses the sublattice model (TI+2)(O-2, VA, O, TIO1.5, TIO2)
    mod = Model(dbf, ['TI', 'O', 'VA'], 'ION')
    dof = {
        v.T: 2500, v.P: 101325,
        v.Y('ION', 0, v.Species('TI+2', {'TI': 1.0}, charge=2)): 1.0,
        v.Y('ION', 1, v.Species('O-2', {'O': 1.0}, charge=-2)): 1e-12,
        v.Y('ION', 1, v.Species('VA')): 1e-12,
        v.Y('ION', 1, v.Species('O', {'O': 1.0})): 1e-12,
        v.Y('ION', 1, v.Species('TIO1.5', {'TI': 1.0, 'O': 1.5})): 0.25,
        v.Y('ION', 1, v.Species('TIO2', {'TI': 1.0, 'O': 2.0})): 0.75,
    }
    check_energy(mod, dof, -436963.06)  # Thermo-Calc checked


@pytest.mark.parametrize("phase_name", [
    "CAT_NEU",
    "CAT_CAT_CAT",
    "CAT_CAT_NEU",
    "CAT_NEU_NEU",
    "NEU_NEU_NEU",
    "CAT_CAT_CAT_DEP",
    "CAT_CAT_NEU_DEP",
    "CAT_NEU_NEU_DEP",
])
@select_database("ionic_liquid_no_anion_interactions.tdb")
def test_ionic_liquid_no_anion_interactions(load_database, phase_name):
    """Test that interactions without anions in a two sublattice ionic liquid match the equivalent regular solution"""
    dbf = load_database()
    comps = ['AL', 'CA', 'NA', 'C', 'N', 'SI', 'VA']
    # Each phase uses the sublattice model (AL+3, CA+2, NA+1)(VA, C, N, SI) with one kind of interaction
    mod = Model(dbf, comps, phase_name)
    dof = {
        v.T: 1000, v.P: 101325,
        v.Y(phase_name, 0, v.Species('AL+3', {'AL': 1.0}, charge=3)): 0.2,
        v.Y(phase_name, 0, v.Species('CA+2', {'CA': 1.0}, charge=2)): 0.3,
        v.Y(phase_name, 0, v.Species('NA+1', {'NA': 1.0}, charge=1)): 0.5,
        v.Y(phase_name, 1, v.Species('VA')): 0.4,
        v.Y(phase_name, 1, v.Species('C', {'C': 1.0})): 0.3,
        v.Y(phase_name, 1, v.Species('N', {'N': 1.0})): 0.2,
        v.Y(phase_name, 1, v.Species('SI', {'SI': 1.0})): 0.1,
    }
    # Regular solution (AL, CA, NA, C, N, SI) with x(cation) = y(cation)*y(VA)
    rs_phase_name = phase_name + '_RS'
    rs_mod = Model(dbf, comps, rs_phase_name)
    rs_dof = {
        v.T: 1000, v.P: 101325,
        v.Y(rs_phase_name, 0, v.Species('AL')): 0.2 * 0.4,
        v.Y(rs_phase_name, 0, v.Species('CA')): 0.3 * 0.4,
        v.Y(rs_phase_name, 0, v.Species('NA')): 0.5 * 0.4,
        v.Y(rs_phase_name, 0, v.Species('C')): 0.3,
        v.Y(rs_phase_name, 0, v.Species('N')): 0.2,
        v.Y(rs_phase_name, 0, v.Species('SI')): 0.1,
    }
    check_energy(mod, dof, calculate_output(rs_mod, rs_dof, 'GM'))


@pytest.mark.parametrize("phase_name, expected", [
    ("WILD_VA_NEU", -12110.923),
    ("WILD_ANI_VA", -12271.209),
    ("WILD_VA_NEU_NEU_DEP", -12992.009),
    ("WILD_ANI_VA_NEU_DEP", -13011.437),
])
@select_database("ionic_liquid_cation_wildcard_interactions.tdb")
def test_ionic_liquid_cation_wildcard_interactions(load_database, phase_name, expected):
    """Test that interactions with a wildcard for the cations in a two sublattice ionic liquid produce the correct Gibbs energy"""
    dbf = load_database()
    # Each phase uses the sublattice model (AL+3, CA+2, NA+1)(O-2, VA, C, SI) with one kind of interaction
    mod = Model(dbf, ['AL', 'CA', 'NA', 'O', 'C', 'SI', 'VA'], phase_name)
    dof = {
        v.T: 1000, v.P: 101325,
        v.Y(phase_name, 0, v.Species('AL+3', {'AL': 1.0}, charge=3)): 0.2,
        v.Y(phase_name, 0, v.Species('CA+2', {'CA': 1.0}, charge=2)): 0.3,
        v.Y(phase_name, 0, v.Species('NA+1', {'NA': 1.0}, charge=1)): 0.5,
        v.Y(phase_name, 1, v.Species('O-2', {'O': 1.0}, charge=-2)): 0.2,
        v.Y(phase_name, 1, v.Species('VA')): 0.4,
        v.Y(phase_name, 1, v.Species('C', {'C': 1.0})): 0.3,
        v.Y(phase_name, 1, v.Species('SI', {'SI': 1.0})): 0.1,
    }
    check_energy(mod, dof, expected)  # Thermo-Calc checked


def test_order_disorder_interstitial_sublattice():
    """Test that non-vacancy elements are supported on interstitial sublattices"""

    TDB_OrderDisorder_VA_VA = """
    ELEMENT VA   VACUUM   0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT A    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT B    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT C    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !

    DEFINE_SYSTEM_DEFAULT ELEMENT 2 !
    DEFAULT_COMMAND DEF_SYS_ELEMENT VA !

    TYPE_DEFINITION % SEQ *!
    TYPE_DEFINITION & GES A_P_D DISORD MAGNETIC  -1.0    4.00000E-01 !
    TYPE_DEFINITION ( GES A_P_D ORDERED MAGNETIC  -1.0    4.00000E-01 !
    TYPE_DEFINITION ' GES A_P_D ORDERED DIS_PART DISORD ,,,!

    PHASE DISORD  %&  2 1   3 !
    PHASE ORDERED %('  3 0.5  0.5  3  !

    CONSTITUENT DISORD  : A,B,VA : VA :  !
    CONSTITUENT ORDERED  : A,B,VA : A,B,VA : VA :  !

    PARAMETER G(DISORD,A:VA;0)  298.15  -10000; 6000 N !
    PARAMETER G(DISORD,B:VA;0)  298.15  -10000; 6000 N !

    """

    TDB_OrderDisorder_VA_VA_C = """
    $ Compared to TDB_OrderDisorder_VA_VA, this database only
    $ differs in the fact that the VA sublattice contains C

    ELEMENT VA   VACUUM   0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT A    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT B    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT C    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !

    DEFINE_SYSTEM_DEFAULT ELEMENT 2 !
    DEFAULT_COMMAND DEF_SYS_ELEMENT VA !

    TYPE_DEFINITION % SEQ *!
    TYPE_DEFINITION & GES A_P_D DISORD MAGNETIC  -1.0    4.00000E-01 !
    TYPE_DEFINITION ( GES A_P_D ORDERED MAGNETIC  -1.0    4.00000E-01 !
    TYPE_DEFINITION ' GES A_P_D ORDERED DIS_PART DISORD ,,,!

    PHASE DISORD  %&  2 1   3 !
    PHASE ORDERED %('  3 0.5  0.5  3  !

    CONSTITUENT DISORD  : A,B,VA : C,VA :  !
    CONSTITUENT ORDERED  : A,B,VA : A,B,VA : C,VA :  !

    PARAMETER G(DISORD,A:VA;0)  298.15  -10000; 6000 N !
    PARAMETER G(DISORD,B:VA;0)  298.15  -10000; 6000 N !

    """

    TDB_OrderDisorder_VA_C = """
    $ Compared to TDB_OrderDisorder_VA_VA_C, this database only
    $ differs in the fact that the disorderd sublattices do not contain VA

    ELEMENT VA   VACUUM   0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT A    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT B    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT C    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !

    DEFINE_SYSTEM_DEFAULT ELEMENT 2 !
    DEFAULT_COMMAND DEF_SYS_ELEMENT VA !

    TYPE_DEFINITION % SEQ *!
    TYPE_DEFINITION & GES A_P_D DISORD MAGNETIC  -1.0    4.00000E-01 !
    TYPE_DEFINITION ( GES A_P_D ORDERED MAGNETIC  -1.0    4.00000E-01 !
    TYPE_DEFINITION ' GES A_P_D ORDERED DIS_PART DISORD ,,,!

    PHASE DISORD  %&  2 1   3 !
    PHASE ORDERED %('  3 0.5  0.5  3  !

    CONSTITUENT DISORD  : A,B : C,VA :  !
    CONSTITUENT ORDERED  : A,B : A,B : C,VA :  !

    PARAMETER G(DISORD,A:VA;0)  298.15  -10000; 6000 N !
    PARAMETER G(DISORD,B:VA;0)  298.15  -10000; 6000 N !

    """

    TDB_OrderDisorder_VA_B = """
    $ This database contains B in both substitutional and interstitial sublattices

    ELEMENT VA   VACUUM   0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT A    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT B    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !
    ELEMENT C    DISORD     0.0000E+00  0.0000E+00  0.0000E+00 !

    DEFINE_SYSTEM_DEFAULT ELEMENT 2 !
    DEFAULT_COMMAND DEF_SYS_ELEMENT VA !

    TYPE_DEFINITION % SEQ *!
    TYPE_DEFINITION & GES A_P_D DISORD MAGNETIC  -1.0    4.00000E-01 !
    TYPE_DEFINITION ( GES A_P_D ORDERED MAGNETIC  -1.0    4.00000E-01 !
    TYPE_DEFINITION ' GES A_P_D ORDERED DIS_PART DISORD ,,,!

    PHASE DISORD  %&  2 1   3 !
    PHASE ORDERED %('  3 0.5  0.5  3  !

    CONSTITUENT DISORD  : A,B : B,VA :  !
    CONSTITUENT ORDERED  : A,B : A,B : B,VA :  !

    PARAMETER G(DISORD,A:VA;0)  298.15  -10000; 6000 N !
    PARAMETER G(DISORD,B:VA;0)  298.15  -10000; 6000 N !
    PARAMETER G(DISORD,A:B;0)  298.15  -20000; 6000 N !
    PARAMETER G(DISORD,B:B;0)  298.15  -20000; 6000 N !

    PARAMETER G(ORDERED,A:B:B;0)  298.15  -1000; 6000 N !
    PARAMETER G(ORDERED,A:B:VA;0)  298.15  -2000; 6000 N !

    """

    db_VA_VA = Database(TDB_OrderDisorder_VA_VA)
    db_VA_C = Database(TDB_OrderDisorder_VA_C)
    db_VA_VA_C = Database(TDB_OrderDisorder_VA_VA_C)

    mod_VA_VA = Model(db_VA_VA, ["A", "B", "VA"], "ORDERED")
    mod_VA_C = Model(db_VA_C, ["A", "B", "VA"], "ORDERED")
    mod_VA_VA_C = Model(db_VA_VA_C, ["A", "B", "VA"], "ORDERED")

    # Site fractions for pure A
    subs_dict = {
        v.Y('ORDERED', 0, v.Species('A')): 1.0,
        v.Y('ORDERED', 0, v.Species('B')): 0.0,
        v.Y('ORDERED', 0, v.Species('VA')): 0.0,
        v.Y('ORDERED', 1, v.Species('A')): 1.0,
        v.Y('ORDERED', 1, v.Species('B')): 0.0,
        v.Y('ORDERED', 1, v.Species('VA')): 0.0,
        v.Y('ORDERED', 2, v.Species('VA')): 1.0,
        v.T: 300.0,
    }

    check_energy(mod_VA_VA, subs_dict, -10000, mode='sympy')
    check_energy(mod_VA_C, subs_dict, -10000, mode='sympy')
    check_energy(mod_VA_VA_C, subs_dict, -10000, mode='sympy')

    db_VA_B = Database(TDB_OrderDisorder_VA_B)
    mod_VA_B = Model(db_VA_B, ["A", "B", "VA"], "ORDERED")

    # A-B disordered substitutional
    disord_subs_dict = {
        v.Y('ORDERED', 0, v.Species('A')): 0.5,
        v.Y('ORDERED', 0, v.Species('B')): 0.5,
        v.Y('ORDERED', 1, v.Species('A')): 0.5,
        v.Y('ORDERED', 1, v.Species('B')): 0.5,
        v.Y('ORDERED', 2, v.Species('B')): 0.25,
        v.Y('ORDERED', 2, v.Species('VA')): 0.75,
        v.T: 300.0,
    }
    # Thermo-Calc energy via set-start-constitution
    check_energy(mod_VA_B, disord_subs_dict, -10535.395, mode='sympy')

    # A-B ordered substitutional
    ord_subs_dict = {
        v.Y('ORDERED', 0, v.Species('A')): 1.0,
        v.Y('ORDERED', 0, v.Species('B')): 0.0,
        v.Y('ORDERED', 1, v.Species('A')): 0.0,
        v.Y('ORDERED', 1, v.Species('B')): 1.0,
        v.Y('ORDERED', 2, v.Species('B')): 0.25,
        v.Y('ORDERED', 2, v.Species('VA')): 0.75,
        v.T: 300.0,
    }
    # Thermo-Calc energy via set-start-constitution
    check_energy(mod_VA_B, ord_subs_dict, -10297.421, mode='sympy')


@select_database("alcfe_b2.tdb")
def test_order_disorder_magnetic_ordering(load_database):
    """Test partitioned order-disorder models with magnetic ordering contributions"""
    dbf = load_database()
    mod = Model(dbf, ['AL', 'C', 'FE', 'VA'], 'B2_BCC')
    subs_dict = {
        v.Y('B2_BCC', 0, v.Species('AL')): 0.23632422,
        v.Y('B2_BCC', 0, v.Species('FE')): 0.09387751,
        v.Y('B2_BCC', 0, v.Species('VA')): 0.66979827,
        v.Y('B2_BCC', 1, v.Species('AL')): 0.40269437,
        v.Y('B2_BCC', 1, v.Species('FE')): 0.55906662,
        v.Y('B2_BCC', 1, v.Species('VA')): 0.03823901,
        v.Y('B2_BCC', 2, v.Species('C')): 0.12888967,
        v.Y('B2_BCC', 2, v.Species('VA')): 0.87111033,
        v.T: 300.0,
    }
    check_output(mod, subs_dict, 'TC', 318.65374, mode='sympy')
    check_output(mod, subs_dict, 'BMAG', 0.81435207, mode='sympy')
    check_energy(mod, subs_dict, 34659.484, mode='sympy')


def test_DAT_magnetic_stoichiometric_phase():
    """A magnetic stoichiometric phase of a DAT file has its magnetic energy (bcc Fe of Viitala.dat, not a dummy)."""
    text = files(pycalphad.tests.databases).joinpath("Viitala.dat").read_text()
    dbf = Database.from_string(text.replace(" Fe_bcc(s)               #\n", " Fe_bcc(s)\n"), fmt="dat")
    mod = Model(dbf, ["FE"], "FE_BCC(S)")
    for T, GM in ((800, -29906.589), (1200, -56619.573)):
        check_energy(mod, {v.T: T, mod.site_fractions[0]: 1}, GM, rtol=0, atol=1e-2)


def test_DAT_heat_capacity_description():
    """A heat capacity (H298, S298, Cp) record with a transformation, here the melting of Si at 1685 K."""
    text = """ Si
    1    1    0    1
 Si
    28.0860
   6   1   2   3   4   5   6
   1   1
 Si
  7 2   1.0
 0.00000000      18.819600
  1685.0000      22.823720     0.38576480E-02 0.00000000     -353966.40
  50208.000
  3492.0000      27.196000     0.00000000     0.00000000     0.00000000
"""
    mod = Model(Database.from_string(text, fmt="dat"), ["SI"], "SI")
    for T, GM in ((1000, -30390.48480857969), (2000, -97700.08469347254)):
        check_energy(mod, {v.T: T, mod.site_fractions[0]: 1}, GM, rtol=1e-12)


@select_database("Kaye_Pd-Ru-Tc-Mo.dat")
def test_DAT_gas_species_have_a_standard_state_at_1_bar(load_database):
    """The species of the gas phase of a DAT file have the energy G(T) + RT ln(P / 1 bar)."""
    mod = Model(load_database(), ["MO", "PD", "RU"], "GAS_IDEAL")
    y = {sf.species.name: sf for sf in mod.site_fractions}
    T, GM_1bar, atoms_per_formula_unit = 2500, 42140.275, 0.4 + 2*0.2 + 0.3 + 0.1
    for P in (1e5, 101325, 1e6):
        GM = GM_1bar + float(v.R)*T*np.log(P/1e5)/atoms_per_formula_unit
        check_energy(mod, {v.T: T, v.P: P, y["MO"]: 0.4, y["MO2"]: 0.2, y["PD"]: 0.3, y["RU"]: 0.1}, GM,
                     rtol=0, atol=1e-2)


@select_database("Equilipy_AlFeSi_99Liu_v84.dat")
def test_DAT_functions_format(load_database):
    """A DAT file of the functions format (L and F in the title), with species that are sums of functions."""
    mod = Model(load_database(), ["AL", "FE", "SI"], "LIQUID")
    y = {sf.species.name: sf for sf in mod.site_fractions}
    for T, x, GM in ((1800, (0.4, 0.3, 0.3), -130261.66838397465), (1200, (0.85, 0.05, 0.1), -64169.54416161416)):
        check_energy(mod, {v.T: T, y["AL"]: x[0], y["FE"]: x[1], y["SI"]: x[2]}, GM, rtol=1e-12)


@select_database("Equilipy_CaO-Al2O3-SiO2.dat")
def test_DAT_QKTO_species_with_a_colon_in_its_name(load_database):
    """A QKTO species whose name has a colon, (AL2O3):2, is one constituent with its own Gibbs energy."""
    mod = Model(load_database(), ["CA", "AL", "O"], "CUBIC")
    y = {sf.species.name: sf for sf in mod.site_fractions}
    check_energy(mod, {v.T: 1800, y["CAO"]: 0.8, y["(AL2O3):2"]: 0.2}, -382839.958, rtol=0, atol=1e-2)


@select_database("Al-Fe-O_Lindwall2015.dat")
def test_DAT_SUBI_ionic_liquid(load_database):
    """The Al-Fe-O_Lindwall2015.dat ionic liquid has the same energies as Al-Fe-O_Lindwall2015.tdb (gh-418)."""
    dbf = load_database()
    mod = Model(dbf, ["AL", "FE", "O", "VA"], "IONIC_LIQ")
    y = {sf.species.name: sf for sf in mod.site_fractions}
    check_energy(mod, {v.T: 2000, v.P: 101325, y["AL+3"]: 0.25, y["FE+2"]: 0.75, y["O-2"]: 0.5, y["VA"]: 0.5,
                       y["AL1O1.5"]: 1e-12, y["FE1O1.5"]: 1e-12}, -229223.95, rtol=0, atol=0.1)
    mod = Model(dbf, ["AL", "O", "VA"], "IONIC_LIQ")
    y = {sf.species.name: sf for sf in mod.site_fractions}
    check_energy(mod, {v.T: 2000, v.P: 101325, y["AL+3"]: 1.0, y["O-2"]: 1e-12, y["VA"]: 0.5, y["AL1O1.5"]: 0.5},
                 -299252.28, rtol=0, atol=0.1)


@select_database("Viitala.dat")
def test_MQMQA_site_fraction_energy(load_database):
    dbf = load_database()
    ZN =  v.Species("ZN+2", constituents={"ZN": 1.0}, charge=2)
    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    CU1 = v.Species("CU+1", constituents={"CU": 1.0}, charge=1)
    CU2 = v.Species("CU+2", constituents={"CU": 1.0}, charge=2)
    CL =  v.Species("CL-1", constituents={"CL": 1.0}, charge=-1)

    mod = ModelMQMQA(dbf, ["CU", "ZN", "FE", "CL"], "LIQUIDSOLN")

    subs_dict ={mod._X_ijkl(CU1,CU1,CL,CL): 3.6411159329213960E-002,
                mod._X_ijkl(FE3,FE3,CL,CL): 0.19187702069719115,
                mod._X_ijkl(FE2,FE2,CL,CL): 6.6706457325108374E-004,
                mod._X_ijkl(CU2,CU2,CL,CL): 7.4480630453876051E-004,
                mod._X_ijkl(ZN,ZN,CL,CL): 6.3597725840616029E-002,
                mod._X_ijkl(CU1,FE3,CL,CL): 0.26054793342102595,
                mod._X_ijkl(CU1,CU2,CL,CL): 1.1687135533100841E-002,
                mod._X_ijkl(CU2,FE3,CL,CL): 2.3762278972894308E-002,
                mod._X_ijkl(CU1,FE2,CL,CL): 1.1060387601365204E-002,
                mod._X_ijkl(FE2,FE3,CL,CL): 2.5177769772622496E-002,
                mod._X_ijkl(CU1,ZN,CL,CL): 9.3472468895210881E-002,
                mod._X_ijkl(CU2,FE2,CL,CL): 1.6621696354116697E-003,
                mod._X_ijkl(FE3,ZN,CL,CL): 0.25634822067819923,
                mod._X_ijkl(CU2,ZN,CL,CL): 1.1808559140386612E-002,
                mod._X_ijkl(FE2,ZN,CL,CL): 1.1175299604972171E-002,
                v.T: 800
                }

    check_energy(mod, subs_dict, -147866.81252565808, mode="sympy", rtol=0, atol=1e-3)
    assert np.isclose(float(mod.moles("CU").subs(subs_dict)), 0.07692307692,1e-5)
    assert np.isclose(float(mod.moles("CL").subs(subs_dict)), 0.6923076923,1e-5)
    assert np.isclose(float(mod.moles("ZN").subs(subs_dict)), 0.07692307692,1e-5)
    assert np.isclose(float(mod.moles("FE").subs(subs_dict)), 0.15384615384,1e-5)


@select_database("Viitala.dat")
def test_MQMQA_quadruplet_species_have_the_elements_of_their_ions(load_database):
    "The Species of an MQMQA quadruplet has the elements of its four ions as constituents, not the names of the ions."
    dbf = load_database()
    mod = ModelMQMQA(dbf, ["CU", "ZN", "FE", "CL"], "LIQUIDSOLN")
    constituents = {str(species): dict(species.constituents) for species in mod.constituents[0]}
    assert constituents["CU+1FE+3CL-1CL-1"] == {"CU": 1.0, "FE": 1.0, "CL": 2.0}
    assert all(set(elements) <= {"CU", "ZN", "FE", "CL"} for elements in constituents.values())


@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_endmember_is_extrapolated(load_database):
    "MQMQA endmember energies extrapolate above their last temperature range (gh-816)."
    dbf = load_database()
    # The Gibbs energy of the SB+3/O-2 endmember of SLAG-LIQ has temperature ranges up to 1729 K
    mod = Model(dbf, ["SB", "O"], "SLAG-LIQ")
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    check_energy(mod, {v.T: 1873, mod._X_ijkl(SB3, SB3, O, O): 1}, -247488.48)


@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_1000K(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["FE", "SB", "O", "S"], "SLAG-LIQ")

    assert FE2 in mod.cations
    assert FE3 in mod.cations
    assert SB3 in mod.cations
    assert O in mod.anions
    assert S in mod.anions

    subs_dict = {  # Thermochimica site fractions
        mod._X_ijkl(FE2,FE2,O,O): 1.1862E-32,
        mod._X_ijkl(FE3,FE3,O,O): 5.5017E-03,
        mod._X_ijkl(SB3,SB3,O,O): 0.26528   ,
        mod._X_ijkl(FE2,FE3,O,O): 6.6681E-17,
        mod._X_ijkl(FE2,SB3,O,O): 1.3130E-16,
        mod._X_ijkl(FE3,SB3,O,O): 7.6407E-02,
        mod._X_ijkl(FE2,FE2,S,S): 3.1247E-29,
        mod._X_ijkl(FE3,FE3,S,S): 0.26528   ,
        mod._X_ijkl(SB3,SB3,S,S): 5.5017E-03,
        mod._X_ijkl(FE2,FE3,S,S): 6.7388E-15,
        mod._X_ijkl(FE2,SB3,S,S): 9.7047E-16,
        mod._X_ijkl(FE3,SB3,S,S): 7.6407E-02,
        mod._X_ijkl(FE2,FE2,O,S): 8.8748E-31,
        mod._X_ijkl(FE3,FE3,O,S): 7.6407E-02,
        mod._X_ijkl(SB3,SB3,O,S): 7.6407E-02,
        mod._X_ijkl(FE2,FE3,O,S): 1.1446E-15,
        mod._X_ijkl(FE2,SB3,O,S): 6.0950E-16,
        mod._X_ijkl(FE3,SB3,O,S): 0.15281   ,
        v.T: 1000.0,
    }

    check_energy(mod, subs_dict, -131831.08376621327, mode="sympy", rtol=0, atol=0.05)
    assert np.isclose(float(mod.moles("FE").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("SB").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("O").subs(subs_dict)), 0.3, 1e-5)
    assert np.isclose(float(mod.moles("S").subs(subs_dict)), 0.3, 1e-5)

@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_1000K_FACTSAGE(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["FE", "SB", "O", "S"], "SLAG-LIQ")

    assert FE2 in mod.cations
    assert FE3 in mod.cations
    assert SB3 in mod.cations
    assert O in mod.anions
    assert S in mod.anions

    subs_dict = {  # FactSage site fractions (Fe2 quadruplet fractions not printed, I assumed 1e-30)
        mod._X_ijkl(FE2,FE2,O,O): 1e-30,
        mod._X_ijkl(FE3,FE3,O,O): 5.5018E-03,
        mod._X_ijkl(SB3,SB3,O,O): 0.26528,
        mod._X_ijkl(FE2,FE3,O,O): 1e-30,
        mod._X_ijkl(FE2,SB3,O,O): 1e-30,
        mod._X_ijkl(FE3,SB3,O,O): 7.6407E-02,
        mod._X_ijkl(FE2,FE2,S,S): 1e-30,
        mod._X_ijkl(FE3,FE3,S,S): 0.26528,
        mod._X_ijkl(SB3,SB3,S,S): 5.5018E-03,
        mod._X_ijkl(FE2,FE3,S,S): 1e-30,
        mod._X_ijkl(FE2,SB3,S,S): 1e-30,
        mod._X_ijkl(FE3,SB3,S,S): 7.6407E-02,
        mod._X_ijkl(FE2,FE2,O,S): 1e-30,
        mod._X_ijkl(FE3,FE3,O,S): 7.6407E-02,
        mod._X_ijkl(SB3,SB3,O,S): 7.6407E-02,
        mod._X_ijkl(FE2,FE3,O,S): 1e-30,
        mod._X_ijkl(FE2,SB3,O,S): 1e-30,
        mod._X_ijkl(FE3,SB3,O,S): 0.15281,
        v.T: 1000.0,
    }
    print(mod.GM.subs(subs_dict))
    check_energy(mod, subs_dict, -131831.0, mode="sympy", rtol=0, atol=0.5)
    assert np.isclose(float(mod.moles("FE").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("SB").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("O").subs(subs_dict)), 0.3, 1e-5)
    assert np.isclose(float(mod.moles("S").subs(subs_dict)), 0.3, 1e-5)


@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_400K(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["FE", "SB", "O", "S"], "SLAG-LIQ")

    assert FE2 in mod.cations
    assert FE3 in mod.cations
    assert SB3 in mod.cations
    assert O in mod.anions
    assert S in mod.anions

    subs_dict = {  # Thermochimica site fractions
        mod._X_ijkl(FE2,FE2,O,O): 1.1225E-39,
        mod._X_ijkl(FE3,FE3,O,O): 2.9334E-05,
        mod._X_ijkl(SB3,SB3,O,O): 0.47751   ,
        mod._X_ijkl(FE2,FE3,O,O): 1.2682E-20,
        mod._X_ijkl(FE2,SB3,O,O): 6.9281E-20,
        mod._X_ijkl(FE3,SB3,O,O): 7.4853E-03,
        mod._X_ijkl(FE2,FE2,S,S): 4.2377E-28,
        mod._X_ijkl(FE3,FE3,S,S): 0.47751   ,
        mod._X_ijkl(SB3,SB3,S,S): 2.9334E-05,
        mod._X_ijkl(FE2,FE3,S,S): 4.2568E-14,
        mod._X_ijkl(FE2,SB3,S,S): 3.3364E-16,
        mod._X_ijkl(FE3,SB3,S,S): 7.4853E-03,
        mod._X_ijkl(FE2,FE2,O,S): 2.0947E-35,
        mod._X_ijkl(FE3,FE3,O,S): 7.4853E-03,
        mod._X_ijkl(SB3,SB3,O,S): 7.4853E-03,
        mod._X_ijkl(FE2,FE3,O,S): 5.7263E-18,
        mod._X_ijkl(FE2,SB3,O,S): 1.1849E-18,
        mod._X_ijkl(FE3,SB3,O,S): 1.4971E-02,
        v.T: 400.0,
    }

    check_energy(mod, subs_dict, -96074.0362577415, mode="sympy", rtol=0, atol=0.05)
    assert np.isclose(float(mod.moles("FE").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("SB").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("O").subs(subs_dict)), 0.3, 1e-5)
    assert np.isclose(float(mod.moles("S").subs(subs_dict)), 0.3, 1e-5)


@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_Sb_O_S_400K(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["SB", "O", "S"], "SLAG-LIQ")

    assert FE2 not in mod.cations
    assert FE3 not in mod.cations
    assert SB3 in mod.cations
    assert O in mod.anions
    assert S in mod.anions

    subs_dict = {  # Thermochimica site fractions
        mod._X_ijkl(SB3,SB3,O,O): 0.25,
        mod._X_ijkl(SB3,SB3,S,S): 0.25,
        mod._X_ijkl(SB3,SB3,O,S): 0.5,
        v.T: 400.0,
    }

    check_energy(mod, subs_dict, -80497.81927905652, mode="sympy", rtol=0, atol=1e-3)
    assert np.isclose(float(mod.moles("SB").subs(subs_dict)), 0.4, 1e-5)
    assert np.isclose(float(mod.moles("O").subs(subs_dict)), 0.3, 1e-5)
    assert np.isclose(float(mod.moles("S").subs(subs_dict)), 0.3, 1e-5)

@select_database("KF-NIF2_switched.dat")
def test_DAT_coordination_numbers_are_order_invariant(load_database):
    """Coordination number parameters should have the coordinations sorted in the correct order.

    This test confirms that if database cation ordering is not alphabetical in
    the source database (in particular, for coordination numbers), the energy
    will be correctly computed.
    """
    dbf = load_database()

    F = v.Species('F-1',constituents={'F':1.0}, charge=-1)
    K = v.Species('K+1',constituents={'K':1.0}, charge=1)
    NI = v.Species('NI+2',constituents={'NI':1.0}, charge=2)
    mod = ModelMQMQA(dbf, ["K", "NI", "F"], "LIQUID2")

    assert K in mod.cations
    assert NI  in mod.cations
    assert F in mod.anions

    subs_dict={mod._X_ijkl(NI,NI,F,F):0.36820754040431064,
              mod._X_ijkl(K,NI,F,F):0.52716983838275622,
              mod._X_ijkl(K,K,F,F):0.10462262121293306,
              v.T: 1600}

    check_energy(mod, subs_dict, -335720.42659295164, mode="sympy", rtol=0, atol=1e-3)
    assert np.isclose(float(mod.moles("K").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("NI").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("F").subs(subs_dict)), 0.6, 1e-5)

@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_Sb_O_S_1000K(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["SB", "O", "S"], "SLAG-LIQ")

    assert FE2 not in mod.cations
    assert FE3 not in mod.cations
    assert SB3 in mod.cations
    assert O in mod.anions
    assert S in mod.anions

    subs_dict = {  # Thermochimica site fractions
        mod._X_ijkl(SB3,SB3,O,O): 0.25,
        mod._X_ijkl(SB3,SB3,S,S): 0.25,
        mod._X_ijkl(SB3,SB3,O,S): 0.5,
        v.T: 1000.0,
    }

    check_energy(mod, subs_dict, -118391.48437701706, mode="sympy", rtol=0, atol=1e-3)
    assert np.isclose(float(mod.moles("SB").subs(subs_dict)), 0.4, 1e-5)
    assert np.isclose(float(mod.moles("O").subs(subs_dict)), 0.3, 1e-5)
    assert np.isclose(float(mod.moles("S").subs(subs_dict)), 0.3, 1e-5)


@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_Fe_O_S(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["FE", "O", "S"], "SLAG-LIQ")

    assert FE2 in mod.cations
    assert FE3 in mod.cations
    assert SB3 not in mod.cations
    assert O in mod.anions
    assert S in mod.anions

    subs_dict = {  # Thermochimica site fractions
        mod._X_ijkl(FE2,FE2,O,O): 1.2662E-30,
        mod._X_ijkl(FE3,FE3,O,O): 0.25000   ,
        mod._X_ijkl(FE2,FE3,O,O): 4.6228E-15,
        mod._X_ijkl(FE2,FE2,S,S): 1.1655E-28,
        mod._X_ijkl(FE3,FE3,S,S): 0.25000   ,
        mod._X_ijkl(FE2,FE3,S,S): 1.2576E-14,
        mod._X_ijkl(FE2,FE2,O,S): 1.7709E-29,
        mod._X_ijkl(FE3,FE3,O,S): 0.50000   ,
        mod._X_ijkl(FE2,FE3,O,S): 1.3019E-14,
        v.T: 1000.0,
    }

    check_energy(mod, subs_dict, -137904.79685056745, mode="sympy", rtol=0, atol=1e-3)
    assert np.isclose(float(mod.moles("FE").subs(subs_dict)), 0.4, 1e-5)
    assert np.isclose(float(mod.moles("O").subs(subs_dict)), 0.3, 1e-5)
    assert np.isclose(float(mod.moles("S").subs(subs_dict)), 0.3, 1e-5)

@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_Fe_O_S_2(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["FE", "O", "S"], "SLAG-LIQ")

    assert FE2 in mod.cations
    assert FE3 in mod.cations
    assert SB3 not in mod.cations
    assert O in mod.anions
    assert S in mod.anions

    subs_dict = {  # Thermochimica site fractions
        mod._X_ijkl(FE2,FE2,O,O): 5.0999E-03,
        mod._X_ijkl(FE3,FE3,O,O): 0.16282   ,
        mod._X_ijkl(FE2,FE3,O,O): 0.14021   ,
        mod._X_ijkl(FE2,FE2,S,S): 0.16575   ,
        mod._X_ijkl(FE3,FE3,S,S): 2.1897E-02,
        mod._X_ijkl(FE2,FE3,S,S): 0.12049   ,
        mod._X_ijkl(FE2,FE2,O,S): 4.2382E-02,
        mod._X_ijkl(FE3,FE3,O,S): 0.11942   ,
        mod._X_ijkl(FE2,FE3,O,S): 0.22193   ,
        v.T: 1000.0,
    }

    check_energy(mod, subs_dict, -139361.37026143455, mode="sympy", rtol=0, atol=0.05)
    assert np.isclose(float(mod.moles("FE").subs(subs_dict)), 0.45, 1e-5)
    assert np.isclose(float(mod.moles("O").subs(subs_dict)), 0.275, 1e-5)
    assert np.isclose(float(mod.moles("S").subs(subs_dict)), 0.275, 1e-5)


@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_Fe3_Sb_S(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["FE", "SB", "S"], "SLAG-LIQ")

    assert FE2 in mod.cations
    assert FE3 in mod.cations
    assert SB3 in mod.cations
    assert O not in mod.anions
    assert S in mod.anions

    subs_dict = {  # Thermochimica site fractions
        mod._X_ijkl(FE2,FE2,S,S): 3.8675E-29,
        mod._X_ijkl(FE3,FE3,S,S): 0.25000   ,
        mod._X_ijkl(SB3,SB3,S,S): 0.25000   ,
        mod._X_ijkl(FE2,FE3,S,S): 7.2682E-15,
        mod._X_ijkl(FE2,SB3,S,S): 7.2682E-15,
        mod._X_ijkl(FE3,SB3,S,S): 0.50000   ,
        v.T: 1000.0,
    }

    check_energy(mod, subs_dict, -67668.66668189518, mode="sympy", rtol=0, atol=1e-3)
    assert np.isclose(float(mod.moles("FE").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("SB").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("S").subs(subs_dict)), 0.6, 1e-5)


@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_Fe3_Sb_O(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["FE", "SB", "O"], "SLAG-LIQ")

    assert FE2 in mod.cations
    assert FE3 in mod.cations
    assert SB3 in mod.cations
    assert O in mod.anions
    assert S not in mod.anions

    subs_dict = {  # Thermochimica site fractions
        mod._X_ijkl(FE2,FE2,O,O): 3.6575E-29,
        mod._X_ijkl(FE3,FE3,O,O): 0.25000   ,
        mod._X_ijkl(SB3,SB3,O,O): 0.25000   ,
        mod._X_ijkl(FE2,FE3,O,O): 3.2565E-14,
        mod._X_ijkl(FE2,SB3,O,O): 9.2343E-15,
        mod._X_ijkl(FE3,SB3,O,O): 0.50000   ,
        v.T: 1000.00,
    }

    check_energy(mod, subs_dict, -186322.34565258535, mode="sympy", rtol=0, atol=1e-3)
    assert np.isclose(float(mod.moles("FE").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("SB").subs(subs_dict)), 0.2, 1e-5)
    assert np.isclose(float(mod.moles("O").subs(subs_dict)), 0.6, 1e-5)


@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_Fe2_Fe3_Sb_S(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["FE", "SB", "S"], "SLAG-LIQ")

    assert FE2 in mod.cations
    assert FE3 in mod.cations
    assert SB3 in mod.cations
    assert O not in mod.anions
    assert S in mod.anions

    subs_dict = {  # Thermochimica site fractions
        mod._X_ijkl(FE2,FE2,S,S): 8.6505E-02,
        mod._X_ijkl(FE3,FE3,S,S): 0.12457   ,
        mod._X_ijkl(SB3,SB3,S,S): 0.12457   ,
        mod._X_ijkl(FE2,FE3,S,S): 0.20761   ,
        mod._X_ijkl(FE2,SB3,S,S): 0.20761   ,
        mod._X_ijkl(FE3,SB3,S,S): 0.24913   ,
        v.T: 1000.0,
    }

    check_energy(mod, subs_dict, -78290.94927074689, mode="sympy", rtol=0, atol=0.05)
    assert np.isclose(float(mod.moles("FE").subs(subs_dict)), 3.0000E-01, 1e-5)
    assert np.isclose(float(mod.moles("SB").subs(subs_dict)), 0.13333333, 1e-5)
    assert np.isclose(float(mod.moles("S").subs(subs_dict)), 0.56666667, 1e-5)

@select_database("Shishin_Fe-Sb-O-S_slag.dat")
def test_MQMQA_SUBQ_Q_mixing_Fe2_Fe3_Sb_O(load_database):
    dbf = load_database()

    FE2 = v.Species("FE+2", constituents={"FE": 1.0}, charge=2)
    FE3 = v.Species("FE+3", constituents={"FE": 1.0}, charge=3)
    SB3 = v.Species("SB+3", constituents={"SB": 1.0}, charge=3)
    O = v.Species("O-2", constituents={"O": 1.0}, charge=-2)
    S = v.Species("S-2", constituents={"S": 1.0}, charge=-2)
    mod = ModelMQMQA(dbf, ["FE", "SB", "O"], "SLAG-LIQ")

    assert FE2 in mod.cations
    assert FE3 in mod.cations
    assert SB3 in mod.cations
    assert O in mod.anions
    assert S not in mod.anions

    subs_dict = {  # Thermochimica site fractions
        mod._X_ijkl(FE2,FE2,O,O): 5.6596E-02,
        mod._X_ijkl(FE3,FE3,O,O): 9.1011E-02,
        mod._X_ijkl(SB3,SB3,O,O): 0.14645   ,
        mod._X_ijkl(FE2,FE3,O,O): 0.29296   ,
        mod._X_ijkl(FE2,SB3,O,O): 0.18208   ,
        mod._X_ijkl(FE3,SB3,O,O): 0.23090   ,
        v.T: 1000.00,
    }

    check_energy(mod, subs_dict, -183603.35342218526, mode="sympy", rtol=0, atol=0.05)
    assert np.isclose(float(mod.moles("FE").subs(subs_dict)), 3.0000E-01, 1e-5)
    assert np.isclose(float(mod.moles("SB").subs(subs_dict)), 0.13333333, 1e-5)
    assert np.isclose(float(mod.moles("O").subs(subs_dict)), 0.56666667, 1e-5)


def _dat_text(name):
    return files(pycalphad.tests.databases).joinpath(name).read_text()


def _quadruplet_fractions(mod, fractions):
    """Site fractions of an MQMQA model from quadruplet fractions keyed by constituent names."""
    species = {s.name: s for s in mod.cations + mod.anions}
    return {mod._X_ijkl(*(species[name] for name in quadruplet)): y for quadruplet, y in fractions.items()}


def _excess_record(code, constituents, exponents, additional=(0, 0), L=-30000.0, metadata=(0.0,) * 12):
    """An MQMQA excess parameter record of a DAT file, with the line giving its number of constituents."""
    return (f"   {4 if code == 'R' else 3}\n {code}   {'   '.join(map(str, constituents))}   {'   '.join(map(str, exponents))}\n"
            f" {'   '.join(map(str, metadata[:6]))}\n {'   '.join(map(str, metadata[6:]))}\n"
            f"   {additional[0]}   {additional[1]} {L}     0.00000000     0.00000000     0.00000000\n 0.00000000     0.00000000\n")


def _clalna(*records, overrides=()):
    """ClAlNa.dat with excess records and chemical group overrides added to its liquid (Na 1, Al 2, Al2 3 // Cl 4, Va 5)."""
    end = (f"  -{len(overrides)}\n" + "".join(o + "\n" for o in overrides)) if overrides else "   0\n"
    return _dat_text("ClAlNa.dat").replace("   0\n Na_solid(s)\n", "".join(records) + end + " Na_solid(s)\n")


# Al, Al2 // Cl, Va liquid of ClAlNa.dat at 1000 K and x(Al) = 0.4
CLALNA_AL_CL_VA = {
    ("AL2+6", "AL2+6", "CL-1", "CL-1"): 0.1531264125954036, ("AL2+6", "AL2+6", "CL-1", "VA-1"): 0.2748488128710614,
    ("AL2+6", "AL2+6", "VA-1", "VA-1"): 0.12333252744618751, ("AL2+6", "AL+3", "CL-1", "CL-1"): 0.07226746499783841,
    ("AL2+6", "AL+3", "CL-1", "VA-1"): 0.18825199931140227, ("AL2+6", "AL+3", "VA-1", "VA-1"): 0.11937337899397767,
    ("AL+3", "AL+3", "CL-1", "CL-1"): 0.008526593130779194, ("AL+3", "AL+3", "CL-1", "VA-1"): 0.03138747945258989,
    ("AL+3", "AL+3", "VA-1", "VA-1"): 0.02888533120076006,
}


def test_MQMQA_dimer_and_vacancy_constituents():
    """Al2 dimers and vacancies in the Al-Cl liquid, where Al has Z = 4.8 towards Cl and 6 towards Va."""
    mod = ModelMQMQA(Database.from_string(_dat_text("ClAlNa.dat"), fmt="dat"), ["AL", "CL", "VA"], "MSSOLN")
    subs = {**_quadruplet_fractions(mod, CLALNA_AL_CL_VA), v.T: 1000.0}
    check_energy(mod, subs, -197986.28720757554, mode="sympy", rtol=0, atol=1e-2)
    assert np.isclose(float(mod.moles("AL").subs(subs)), 0.4, rtol=0, atol=1e-8)
    assert np.isclose(float(mod.moles("CL").subs(subs)), 0.6, rtol=0, atol=1e-8)


def test_MQMQA_records_with_decreasing_indices_or_non_neutral_pure_quadruplet_coordinations():
    """A record for quadruplet 3 2 4 4 and a non-neutral anion coordination number of pure AlCl3 have no effect."""
    text = (_dat_text("ClAlNa.dat").replace(" SUBQ\n   6   8\n", " SUBQ\n   6   9\n")
            .replace("   2   3   4   4  4.8000000      6.0000000      1.2307692      1.2307692\n",
                     "   2   3   4   4  4.8000000      6.0000000      1.2307692      1.2307692\n   3   2   4   4  3.0   3.0   1.0   1.0\n")
            .replace("   2   2   4   4  4.8000000      4.8000000      1.6000000      1.6000000", "   2   2   4   4  4.8   4.8   2.4   2.4"))
    with pytest.warns(UserWarning, match="Ignoring the record for quadruplet 3 2 4 4"), pytest.warns(UserWarning, match="anion coordination number 2.4"):
        dbf = Database.from_string(text, fmt="dat")
    mod = ModelMQMQA(dbf, ["AL", "CL", "VA"], "MSSOLN")
    check_energy(mod, {**_quadruplet_fractions(mod, CLALNA_AL_CL_VA), v.T: 1000.0}, -197986.28720757554, mode="sympy", rtol=0, atol=1e-2)


def test_MQMQA_pair_records_out_of_pair_index_order():
    """Pair records fill the pair-index columns in file order, not by their names. With the KF and NiF2 records
    swapped, KF fills the column of the 2+ cation, and the atom amounts come from the pair records."""
    text = _dat_text("KF-NIF2_switched.dat")
    i, j, k = (text.index(s) for s in ("\n NiF2\n", "\n KF\n", "\n   2   1\n Ni "))
    with pytest.warns(UserWarning, match="not charge-balanced|is named"):
        dbf = Database.from_string(text[:i] + text[j:k] + text[i:j] + text[k:], fmt="dat")
    mod = ModelMQMQA(dbf, ["F", "K", "NI"], "LIQUID2")
    y = {("K+2", "K+2", "F-1", "F-1"): 0.9208982009144802, ("K+2", "NI+1", "F-1", "F-1"): 0.07821999502864961,
         ("NI+1", "NI+1", "F-1", "F-1"): 0.0008818040568703783}
    subs = {**_quadruplet_fractions(mod, y), v.T: 1600.0}
    check_energy(mod, subs, -374074.21498763724, mode="sympy", rtol=0, atol=1e-2)
    assert np.isclose(float(mod.moles("K").subs(subs)), 0.445, rtol=0, atol=1e-8)


def test_MQMQA_SUBG_pair_entropy_uses_zeta():
    """The zeta of a SUBG phase weights the pair entropy of a reciprocal liquid."""
    text = _dat_text("ClAlNa.dat").replace("\n  2.40000\n", "\n").replace("\n SUBQ\n", "\n SUBG\n  2.40000\n", 1)
    mod = ModelMQMQA(Database.from_string(text, fmt="dat"), ["AL", "CL", "VA"], "MSSOLN")
    y = {("AL2+6", "AL2+6", "CL-1", "CL-1"): 0.16369355996077478, ("AL2+6", "AL2+6", "CL-1", "VA-1"): 0.26483775272547216,
         ("AL2+6", "AL2+6", "VA-1", "VA-1"): 0.10711941765681836, ("AL2+6", "AL+3", "CL-1", "CL-1"): 0.06314374028581494,
         ("AL2+6", "AL+3", "CL-1", "VA-1"): 0.18667386675804826, ("AL2+6", "AL+3", "VA-1", "VA-1"): 0.13431480259058656,
         ("AL+3", "AL+3", "CL-1", "CL-1"): 0.006089323119084963, ("AL+3", "AL+3", "CL-1", "VA-1"): 0.032023904831890514,
         ("AL+3", "AL+3", "VA-1", "VA-1"): 0.04210363207150967}
    check_energy(mod, {**_quadruplet_fractions(mod, y), v.T: 1000.0}, -198015.15624958085, mode="sympy", rtol=0, atol=1e-2)


def test_MQMQA_reciprocal_excess_parameters():
    """Reciprocal excess parameters with and without additional constituents."""
    text = _clalna(_excess_record("R", (2, 3, 4, 5), (0, 0, 0, 0), L=-20000.0), _excess_record("R", (2, 3, 4, 5), (0, 1, 0, 0), L=50000.0),
                   _excess_record("R", (2, 3, 4, 5), (2, 0, 0, 0), (2, 4), L=-30000.0))
    mod = ModelMQMQA(Database.from_string(text, fmt="dat"), ["AL", "CL", "VA"], "MSSOLN")
    y = {("AL2+6", "AL2+6", "CL-1", "CL-1"): 0.01328594981395459, ("AL2+6", "AL2+6", "CL-1", "VA-1"): 0.028866431962994352,
         ("AL2+6", "AL2+6", "VA-1", "VA-1"): 0.015679550689688265, ("AL2+6", "AL+3", "CL-1", "CL-1"): 0.023258579678482737,
         ("AL2+6", "AL+3", "CL-1", "VA-1"): 0.7743088137778448, ("AL2+6", "AL+3", "VA-1", "VA-1"): 0.05116172851755638,
         ("AL+3", "AL+3", "CL-1", "CL-1"): 0.010481699104415624, ("AL+3", "AL+3", "CL-1", "VA-1"): 0.041222592881323336,
         ("AL+3", "AL+3", "VA-1", "VA-1"): 0.04173465357373989}
    check_energy(mod, {**_quadruplet_fractions(mod, y), v.T: 1000.0}, -205693.1541753028, mode="sympy", rtol=0, atol=1e-2)


def test_MQMQA_bragg_williams_excess_parameters_in_a_reciprocal_phase():
    """Bragg-Williams excess parameters on both sublattices of a reciprocal liquid."""
    text = _clalna(_excess_record("B", (2, 3, 4, 4), (1, 2, 0, 0), L=-15000.0), _excess_record("B", (2, 2, 4, 5), (1, 0, 0, 0), L=-25000.0))
    mod = ModelMQMQA(Database.from_string(text, fmt="dat"), ["AL", "CL", "VA"], "MSSOLN")
    y = {("AL2+6", "AL2+6", "CL-1", "CL-1"): 0.06356296279311208, ("AL2+6", "AL2+6", "CL-1", "VA-1"): 0.1312876329294594,
         ("AL2+6", "AL2+6", "VA-1", "VA-1"): 0.06779279081248503, ("AL2+6", "AL+3", "CL-1", "CL-1"): 0.11281866712344026,
         ("AL2+6", "AL+3", "CL-1", "VA-1"): 0.2514052896283938, ("AL2+6", "AL+3", "VA-1", "VA-1"): 0.1366966587489339,
         ("AL+3", "AL+3", "CL-1", "CL-1"): 0.05006080241031911, ("AL+3", "AL+3", "CL-1", "VA-1"): 0.11746677517030904,
         ("AL+3", "AL+3", "VA-1", "VA-1"): 0.06890842038354743}
    check_energy(mod, {**_quadruplet_fractions(mod, y), v.T: 1000.0}, -198913.05714307562, mode="sympy", rtol=0, atol=1e-2)


def test_MQMQA_excess_metadata_terms():
    """The 12 numbers after an excess parameter header are pressure and temperature terms."""
    metadata = (2000.0, 1, 2.0, 1, 0.3, 1, -5.0, 1, 1e-3, 2, -50.0, 99)
    text = _clalna(_excess_record("Q", (2, 3, 4, 4), (1, 0, 0, 0), L=-20000.0, metadata=metadata))
    mod = ModelMQMQA(Database.from_string(text, fmt="dat"), ["AL", "CL", "VA"], "MSSOLN")
    y = {("AL2+6", "AL2+6", "CL-1", "CL-1"): 0.20504330789380318, ("AL2+6", "AL2+6", "CL-1", "VA-1"): 0.3688221924730344,
         ("AL2+6", "AL2+6", "VA-1", "VA-1"): 0.16585497358814816, ("AL2+6", "AL+3", "CL-1", "CL-1"): 0.034008290289287924,
         ("AL2+6", "AL+3", "CL-1", "VA-1"): 0.11188476637424159, ("AL2+6", "AL+3", "VA-1", "VA-1"): 0.09000461315697206,
         ("AL+3", "AL+3", "CL-1", "CL-1"): 0.0020834484754367155, ("AL+3", "AL+3", "CL-1", "VA-1"): 0.010087694054031308,
         ("AL+3", "AL+3", "VA-1", "VA-1"): 0.01221071369504453}
    check_energy(mod, {**_quadruplet_fractions(mod, y), v.T: 1000.0, v.P: 1e6}, -197801.40010138307, mode="sympy", rtol=0, atol=1e-2)


def test_MQMQA_chemical_group_overrides():
    """Chemical group overrides apply to the binaries around their common ion only."""
    text = _clalna(_excess_record("Q", (1, 2, 4, 4), (0, 0, 2, 0), (3, 0), L=-40000.0),
                   overrides=["    1    2    3T1       1    2K        1    3K        2    3    5",
                              "    1    2    3K        1    2K        1    3K        2    3    4"])
    mod = ModelMQMQA(Database.from_string(text, fmt="dat"), ["AL", "CL", "NA", "VA"], "MSSOLN")
    y = {("AL2+6", "AL2+6", "CL-1", "CL-1"): 1.2095986493511076e-05, ("AL2+6", "AL2+6", "CL-1", "VA-1"): 0.002496569704318405,
         ("AL2+6", "AL2+6", "VA-1", "VA-1"): 0.12882083432930805, ("AL2+6", "AL+3", "CL-1", "CL-1"): 0.000154288261332422,
         ("AL2+6", "AL+3", "CL-1", "VA-1"): 0.007189053454290136, ("AL2+6", "AL+3", "VA-1", "VA-1"): 0.08884434244213545,
         ("AL2+6", "NA+1", "CL-1", "CL-1"): 0.021501908633424886, ("AL2+6", "NA+1", "CL-1", "VA-1"): 0.01552186224253098,
         ("AL2+6", "NA+1", "VA-1", "VA-1"): 0.0028012421081259533, ("AL+3", "AL+3", "CL-1", "CL-1"): 0.0005446488632051068,
         ("AL+3", "AL+3", "CL-1", "VA-1"): 0.005776902321339549, ("AL+3", "AL+3", "VA-1", "VA-1"): 0.01531840176527181,
         ("AL+3", "NA+1", "CL-1", "CL-1"): 0.2333911547874556, ("AL+3", "NA+1", "CL-1", "VA-1"): 0.0268408609077711,
         ("AL+3", "NA+1", "VA-1", "VA-1"): 0.0009659715154517144, ("NA+1", "NA+1", "CL-1", "CL-1"): 0.44460057059089675,
         ("NA+1", "NA+1", "CL-1", "VA-1"): 0.005204063654482905, ("NA+1", "NA+1", "VA-1", "VA-1"): 1.5228432165480638e-05}
    check_energy(mod, {**_quadruplet_fractions(mod, y), v.T: 1000.0}, -215859.56362542952, mode="sympy", rtol=0, atol=1e-2)


def test_MQMQA_ternary_terms_with_an_additional_constituent_on_the_other_sublattice():
    """Ternary terms with the additional constituent on the other sublattice, Va for Al-Al2 and Al2 for Cl-Va."""
    text = _clalna(_excess_record("Q", (2, 3, 4, 4), (1, 0, 2, 0), (5, 0), L=-40000.0),
                   _excess_record("G", (2, 2, 4, 5), (1, 0, 2, 0), (3, 0), L=-30000.0))
    mod = ModelMQMQA(Database.from_string(text, fmt="dat"), ["AL", "CL", "VA"], "MSSOLN")
    y = {("AL2+6", "AL2+6", "CL-1", "CL-1"): 0.08556852145025388, ("AL2+6", "AL2+6", "CL-1", "VA-1"): 0.17863203559860746,
         ("AL2+6", "AL2+6", "VA-1", "VA-1"): 0.0932276367561591, ("AL2+6", "AL+3", "CL-1", "CL-1"): 0.12008130343633015,
         ("AL2+6", "AL+3", "CL-1", "VA-1"): 0.2523880636623434, ("AL2+6", "AL+3", "VA-1", "VA-1"): 0.13091137912719106,
         ("AL+3", "AL+3", "CL-1", "CL-1"): 0.025730710332084225, ("AL+3", "AL+3", "CL-1", "VA-1"): 0.06750351274485514,
         ("AL+3", "AL+3", "VA-1", "VA-1"): 0.04595683689217556}
    check_energy(mod, {**_quadruplet_fractions(mod, y), v.T: 1000.0}, -198378.02435444124, mode="sympy", rtol=0, atol=1e-2)


@pytest.mark.parametrize("phase, y, GM", [
    # inactive additional constituent Si
    ("SLAG-LIQ", {("CU+1", "CU+1", "O-2", "O-2"): 0.15890139291510746, ("CU+1", "SN+2", "O-2", "O-2"): 0.3220566497275436,
                  ("CU+1", "SN+4", "O-2", "O-2"): 0.02680723110890894, ("SN+2", "SN+2", "O-2", "O-2"): 0.1631837262892038,
                  ("SN+2", "SN+4", "O-2", "O-2"): 0.24046478658293877, ("SN+4", "SN+4", "O-2", "O-2"): 0.08858621337629757},
     -187590.37001402563),
    # Toop extrapolation
    ("LIQ(MATTE_METAL)", {("CU2+", "CU2+", "VA-1", "VA-1"): 3.0334280881014535e-08, ("CU2+", "CU+1", "VA-1", "VA-1"): 8.540912672966676e-06,
                          ("CU2+", "O+1", "VA-1", "VA-1"): 9.367659179019004e-05, ("CU2+", "SN+1", "VA-1", "VA-1"): 2.9660216454413593e-06,
                          ("CU+1", "CU+1", "VA-1", "VA-1"): 0.4931031950215094, ("CU+1", "O+1", "VA-1", "VA-1"): 0.06335350504992181,
                          ("CU+1", "SN+1", "VA-1", "VA-1"): 0.3424820755981508, ("O+1", "O+1", "VA-1", "VA-1"): 5.97389404573194e-07,
                          ("O+1", "SN+1", "VA-1", "VA-1"): 0.09680579696125419, ("SN+1", "SN+1", "VA-1", "VA-1"): 0.0041496161193698465},
     -119039.94275780633),
])
def test_MQMQA_Starykh_2021_liquids_Cu_Sn_O(phase, y, GM):
    """Liquids of Starykh et al. (2021) in Cu-Sn-O, with B parameters."""
    mod = ModelMQMQA(Database.from_string(_dat_text("Starykh_Cu-O-Si-Sn.dat"), fmt="dat"), ["CU", "SN", "O", "VA"], phase)
    check_energy(mod, {**_quadruplet_fractions(mod, y), v.T: 1500.0}, GM, mode="sympy", rtol=0, atol=1e-2)


def test_MQMQA_Piao_2013_slag_Al_Si_O():
    """Al2O3-SiO2 slag of Piao et al. (2013), with ternary terms naming a pair member and the inactive Ca."""
    mod = ModelMQMQA(Database.from_string(_dat_text("Piao_Al-Ca-O-S-Si.dat"), fmt="dat"), ["AL", "SI", "O", "VA"], "SLAG")
    y = {("AL+3", "AL+3", "O-2", "O-2"): 0.3003142309906303, ("AL+3", "SI+4", "O-2", "O-2"): 0.3993715380187405,
         ("SI+4", "SI+4", "O-2", "O-2"): 0.3003142309906293}
    check_energy(mod, {**_quadruplet_fractions(mod, y), v.T: 2000.0}, -390418.4555824499, mode="sympy", rtol=0, atol=1e-2)


@pytest.mark.parametrize("code, exponents, additional", [
    ("H", (0, 0, 0, 0), (0, 0)),
    ("Q", (1, 0, 1, 0), (1, 5)),  # two additional constituents
    ("Q", (1, 0, 0, 1), (0, 0)),  # a nonzero fourth exponent
])
def test_MQMQA_unsupported_excess_parameters_raise_when_building_the_phase(code, exponents, additional):
    """Excess parameters without an established meaning raise when the phase is built."""
    dbf = Database.from_string(_clalna(_excess_record(code, (2, 3, 4, 4), exponents, additional)), fmt="dat")
    with pytest.raises(NotImplementedError):
        ModelMQMQA(dbf, ["AL", "CL", "VA"], "MSSOLN")


def test_MQMQA_pair_coefficients_3_to_5_in_a_reciprocal_phase():
    """Pair coefficients 3-5 are a pair energy A + B*T + C*T*ln(T), here on AlCl3 and on Al2Cl6 with its own zeta."""
    alcl3 = "  1.0      3.00000         0.00     0.00     0.00\n  2.40000\n Al "
    al2cl6 = "  1.0      6.00000         0.00     0.00     0.00\n  2.40000\n Al2 "
    text = (_dat_text("ClAlNa.dat").replace(alcl3, "  1.0      3.00000         -3000.0     1.0     0.00\n  2.40000\n Al ")
            .replace(al2cl6, "  1.0      6.00000         0.00     0.00     0.5\n  2.00000\n Al2 "))
    mod = ModelMQMQA(Database.from_string(text, fmt="dat"), ["AL", "CL", "VA"], "MSSOLN")
    y = {("AL2+6", "AL2+6", "CL-1", "CL-1"): 0.1638354096312302, ("AL2+6", "AL2+6", "CL-1", "VA-1"): 0.2454455230579172,
         ("AL2+6", "AL2+6", "VA-1", "VA-1"): 0.09192686874708074, ("AL2+6", "AL+3", "CL-1", "CL-1"): 0.062299380489212096,
         ("AL2+6", "AL+3", "CL-1", "VA-1"): 0.1924187953440931, ("AL2+6", "AL+3", "VA-1", "VA-1"): 0.1445928535410627,
         ("AL+3", "AL+3", "CL-1", "CL-1"): 0.005922426655930919, ("AL+3", "AL+3", "CL-1", "VA-1"): 0.036700792349536306,
         ("AL+3", "AL+3", "VA-1", "VA-1"): 0.05685795018393677}
    check_energy(mod, {**_quadruplet_fractions(mod, y), v.T: 1000.0}, -198116.6795339552, mode="sympy", rtol=0, atol=1e-2)


def test_DAT_single_species_SUBL_phase():
    """A SUBL phase with a single species has no excess list (Piao et al. 2013)."""
    dbf = Database.from_string(_dat_text("Piao_Al-Ca-O-S-Si.dat"), fmt="dat")
    assert "AL2O3_CORUNDUM(ALPHA(S4)" in dbf.phases
    check_energy(Model(dbf, ["CA", "S"], "Q"), {v.T: 1000.0, v.Y("Q", 0, "CA"): 1.0, v.Y("Q", 1, "S"): 1.0}, -279709.3315, mode="sympy", rtol=0, atol=1e-3)


@select_database("Kaye_Pd-Ru-Tc-Mo.dat")
def test_QKTO_binary_mixing(load_database):
    dbf = load_database()
    RU = v.Species("RU")
    PD = v.Species("PD")

    mod = Model(dbf, [ "RU", "PD"], "LIQN")

    assert RU in mod.constituents[0]
    assert PD in mod.constituents[0]

    subs_dict = {  # Thermochimica site fractions
        v.Y("LIQN", 0, RU): 0.40,
        v.Y("LIQN", 0, PD): 0.60,
        v.T: 2500.00,
    }

    assert np.isclose(float(mod.moles("PD").subs(subs_dict)), 0.60, 1e-5)
    assert np.isclose(float(mod.moles("RU").subs(subs_dict)), 0.40, 1e-5)
    check_energy(mod, subs_dict, -1.89736E+05, mode="sympy")  # Thermochimica energy


@select_database("Kaye_Pd-Ru-Tc-Mo.dat")
def test_QKTO_multicomponent_extrapolation_binary_mixing(load_database):
    """Test extrapolation into multi-component from only binary excess parameters"""
    dbf = load_database()
    PD = v.Species("PD")
    RU = v.Species("RU")
    TC = v.Species("TC")
    MO = v.Species("MO")

    mod = Model(dbf, ["PD", "RU", "TC", "MO"], "LIQN")

    assert PD in mod.constituents[0]
    assert RU in mod.constituents[0]
    assert TC in mod.constituents[0]
    assert MO in mod.constituents[0]

    subs_dict = {  # Thermochimica site fractions
        v.Y("LIQN", 0, MO): 0.025,
        v.Y("LIQN", 0, TC): 0.5,
        v.Y("LIQN", 0, RU): 0.4,
        v.Y("LIQN", 0, PD): 0.075,
        v.T: 2500.00,
    }

    check_energy(mod, subs_dict, -1.85308E+05, mode="sympy")  # Thermochimica energy
    assert np.isclose(float(mod.moles("MO").subs(subs_dict)), 0.025, 1e-5)
    assert np.isclose(float(mod.moles("TC").subs(subs_dict)), 0.50, 1e-5)
    assert np.isclose(float(mod.moles("RU").subs(subs_dict)), 0.40, 1e-5)
    assert np.isclose(float(mod.moles("PD").subs(subs_dict)), 0.075, 1e-5)


@select_database("Kaye_Pd-Ru-Tc-Mo.dat")
def test_QKTO_multicomponent_extrapolation(load_database):
    """Test extrapolation into multi-component from binary and ternary excess parameters"""
    dbf = load_database()
    PD = v.Species("PD")
    RU = v.Species("RU")
    TC = v.Species("TC")
    MO = v.Species("MO")

    mod = Model(dbf, ["PD", "RU", "TC", "MO"], "HCPN")

    assert PD in mod.constituents[0]
    assert RU in mod.constituents[0]
    assert TC in mod.constituents[0]
    assert MO in mod.constituents[0]

    subs_dict = {  # Thermochimica site fractions
        v.Y("HCPN", 0, MO): 0.025,
        v.Y("HCPN", 0, TC): 0.500,
        v.Y("HCPN", 0, RU): 0.400,
        v.Y("HCPN", 0, PD): 0.075,
        v.T: 1500.00,
    }

    check_energy(mod, subs_dict, -90169.957, mode="sympy")  # Thermochimica energy
    assert np.isclose(float(mod.moles("MO").subs(subs_dict)), 0.025, 1e-5)
    assert np.isclose(float(mod.moles("TC").subs(subs_dict)), 0.500, 1e-5)
    assert np.isclose(float(mod.moles("RU").subs(subs_dict)), 0.400, 1e-5)
    assert np.isclose(float(mod.moles("PD").subs(subs_dict)), 0.075, 1e-5)


@select_database("Kaye_Pd-Ru-Tc-Mo.dat")
def test_QKTO_kohler_extrapolation_at_a_corner(load_database):
    "Liquid Mo with Pd and Tc at the lower limit has the energy G(LIQN, MO) at 1000 K, also where y(MO) rounds to one."
    dbf = load_database()
    mod = Model(dbf, ["MO", "PD", "TC"], "LIQN")
    subs_dict = {v.Y("LIQN", 0, "MO"): 1.0, v.Y("LIQN", 0, "PD"): 1e-14, v.Y("LIQN", 0, "TC"): 1e-14, v.T: 1000.0}
    check_energy(mod, subs_dict, -14589.489075, mode="sympy", rtol=0, atol=1e-6)


def _qkto_excess_of_one_pair(pair, chemical_groups):
    "The excess energy of LIQN of Mo, Pd and Tc at 1000 K with the Kohler-Toop parameters of one pair only."
    # A database of its own, because the parameters and chemical groups change
    dbf = Database(files(pycalphad.tests.databases).joinpath("Kaye_Pd-Ru-Tc-Mo.dat"))
    pair = tuple(v.Species(name) for name in pair)
    dbf._parameters.remove((where("phase_name") == "LIQN") & (where("parameter_type") == "QKT") &
                           (where("constituent_array") != (pair,)))
    dbf.phases["LIQN"].model_hints["chemical_groups"].update({v.Species(k): g for k, g in chemical_groups.items()})
    xs = Model(dbf, ["MO", "PD", "TC"], "LIQN").models["xsmix"]
    def excess(y_mo, y_pd, y_tc):
        subs = {v.Y("LIQN", 0, "MO"): y_mo, v.Y("LIQN", 0, "PD"): y_pd, v.Y("LIQN", 0, "TC"): y_tc, v.T: 1000.0}
        return float(xs.subs(subs))
    return excess


@pytest.mark.parametrize("chemical_groups", [{"TC": 2}, {"PD": 2, "TC": 3}])
def test_QKTO_kohler_type_species_of_another_chemical_group(chemical_groups):
    "With Tc in a third chemical group, the Mo-Pd term is the binary term at y(MO)/(y(MO) + y(PD)) times (1 - y(TC))**2."
    excess = _qkto_excess_of_one_pair(("MO", "PD"), chemical_groups)
    assert excess(0.4 / 0.7, 0.3 / 0.7, 0) != 0
    assert np.isclose(excess(0.4, 0.3, 0.3), 0.7**2 * excess(0.4 / 0.7, 0.3 / 0.7, 0), rtol=1e-12)


def test_QKTO_toop_type_species_of_the_chemical_group_of_one_species():
    "With Pd in the group of Mo and Tc in another, the Mo-Tc term is the binary term at y(TC), times y(MO)/(1 - y(TC))."
    excess = _qkto_excess_of_one_pair(("MO", "TC"), {"TC": 2})
    assert excess(0.7, 0, 0.3) != 0
    assert np.isclose(excess(0.4, 0.3, 0.3), 0.4 / 0.7 * excess(0.7, 0, 0.3), rtol=1e-12)


def test_higher_order_reciprocal_parameter():
    test_tdb = """
    ELEMENT VA   VACUUM                    0.0000E+00  0.0000E+00  0.0000E+00!
    ELEMENT C    GRAPHITE                  1.2011E+01  1.0540E+03  5.7423E+00!
    ELEMENT MO   BCC_A2                    9.5940E+01  4.5890E+03  2.8560E+01!
    ELEMENT NB   BCC_A2                    9.2906E+01  5.2200E+03  3.6270E+01!
    ELEMENT AL   BCC_A2                    9.2906E+01  5.2200E+03  3.6270E+01!
    ELEMENT CR   BCC_A2                    0.0000E+00  0.0000E+00  0.0000E+00!
    ELEMENT TA   BCC_A2                    0.0000E+00  0.0000E+00  0.0000E+00!

    PHASE FCC_A1 % 2 1 1 !
    CONSTITUENT FCC_A1 : MO,NB : C,VA : !

    PARAMETER G(FCC_A1,MO,NB:C,VA;0) 298.15 -300000; 6000 N !
    PARAMETER G(FCC_A1,MO,NB:C,VA;1) 298.15 -200000; 6000 N !
    PARAMETER G(FCC_A1,MO,NB:C,VA;2) 298.15 -100000; 6000 N !

    PHASE FCC_A1_NO_VA % 2 1 1 !
    CONSTITUENT FCC_A1_NO_VA : C,AL : MO,NB : !

    PARAMETER G(FCC_A1_NO_VA,C,AL:MO,NB;0) 298.15 -300000; 6000 N !
    PARAMETER G(FCC_A1_NO_VA,C,AL:MO,NB;1) 298.15 -200000; 6000 N !
    PARAMETER G(FCC_A1_NO_VA,C,AL:MO,NB;2) 298.15 -100000; 6000 N !

    PHASE PHASE_THREE % 3 1 1 1 !
    CONSTITUENT PHASE_THREE : MO,NB : CR,TA : C,VA : !
    PARAMETER G(PHASE_THREE,MO,NB:CR,TA:C,VA;0) 298.15 -200000; 6000 N !

    PHASE PHASE_THREE_MIX % 3 1 1 1 !
    CONSTITUENT PHASE_THREE_MIX : MO,NB : CR,TA : C,VA : !
    PARAMETER G(PHASE_THREE_MIX,MO,NB:CR:C,VA;0) 298.15 -300000; 6000 N !
    PARAMETER G(PHASE_THREE_MIX,MO,NB:CR:C,VA;1) 298.15 -200000; 6000 N !
    PARAMETER G(PHASE_THREE_MIX,MO,NB:CR:C,VA;2) 298.15 -100000; 6000 N !
    PARAMETER G(PHASE_THREE_MIX,MO,NB:TA:C,VA;0) 298.15 -600000; 6000 N !
    PARAMETER G(PHASE_THREE_MIX,MO,NB:TA:C,VA;1) 298.15 -500000; 6000 N !
    PARAMETER G(PHASE_THREE_MIX,MO,NB:TA:C,VA;2) 298.15 -400000; 6000 N !
    """
    # tests that model is for yMo*yNb*yC*yVa*(-300000 + -200000*(yMo-yNb) + -100000*(yC-yVa))
    dbf = Database(test_tdb)
    sMO = v.Species("MO")
    sNB = v.Species("NB")
    sC = v.Species("C")
    sVA = v.Species("VA")
    sAL = v.Species("AL")
    sCR = v.Species("CR")
    sTA = v.Species("TA")

    yMO, yNB, yC, yVA = 0.3, 0.7, 0.8, 0.2
    T = 1773.15

    mod = Model(dbf, ["MO", "NB", "C", "VA"], "FCC_A1")
    subs_dict = {
        v.Y("FCC_A1", 0, sMO): yMO,
        v.Y("FCC_A1", 0, sNB): yNB,
        v.Y("FCC_A1", 1, sC): yC,
        v.Y("FCC_A1", 1, sVA): yVA,
        v.T: T
    }
    check_output(mod, subs_dict, 'GM', -16195.14703, mode='sympy')

    # Since Thermo-Calc seems to flip the composition-dependent reciprocal parameters
    # This is a test on a phase with no VA to check if the order of the reciprocal
    # parameters was dependent on whether a sublattice has VA or not
    yMO, yNB, yC, yAL = 0.75, 0.25, 0.1, 0.9
    T = 1000

    mod = Model(dbf, ["MO", "NB", "C", "AL"], "FCC_A1_NO_VA")
    subs_dict = {
        v.Y("FCC_A1_NO_VA", 0, sAL): yAL,
        v.Y("FCC_A1_NO_VA", 0, sC): yC,
        v.Y("FCC_A1_NO_VA", 1, sMO): yMO,
        v.Y("FCC_A1_NO_VA", 1, sNB): yNB,
        v.T: T
    }
    check_output(mod, subs_dict, 'GM', -7739.223, mode='sympy')

    # Test mixing for phases with three sublattices
    # NOTE: TC will throw a parsing error for PARAMETER G(PHASE_THREE,MO,NB:CR,TA:C,VA;0)
    #       with a message: Only 2 interacting constituents on 2 sublattices are supported for reciprocal parameters
    #       However, it will still give the same value as here
    #       For higher order parameters such as PARAMETER G(PHASE_THREE,MO,NB:CR,TA:C,VA;1), equilibrium in TC will
    #       fail is a message: Illegal composition dependency, but this behavior is addressed in
    #       test_model.py::test_error_raised_for_higher_order_reciprocal_parameter
    yMO, yNB, yCR, yTA, yC, yVA = 0.3, 0.7, 0.2, 0.8, 0.4, 0.6
    T = 1000

    mod = Model(dbf, ["MO", "NB", "CR", "TA", "C", "VA"], "PHASE_THREE")
    subs_dict = {
        v.Y("PHASE_THREE", 0, sMO): yMO,
        v.Y("PHASE_THREE", 0, sNB): yNB,
        v.Y("PHASE_THREE", 1, sCR): yCR,
        v.Y("PHASE_THREE", 1, sTA): yTA,
        v.Y("PHASE_THREE", 2, sC): yC,
        v.Y("PHASE_THREE", 2, sVA): yVA,
        v.T: T
    }
    check_output(mod, subs_dict, 'GM', -6853.4168, mode='sympy')

    # Test mixing for phases with three sublattices where reciprocal parameter is on sublattice 0 and 2
    yMO, yNB, yCR, yTA, yC, yVA = 0.3, 0.7, 0.2, 0.8, 0.4, 0.6
    T = 1000

    mod = Model(dbf, ["MO", "NB", "CR", "TA", "C", "VA"], "PHASE_THREE_MIX")
    subs_dict = {
        v.Y("PHASE_THREE_MIX", 0, sMO): yMO,
        v.Y("PHASE_THREE_MIX", 0, sNB): yNB,
        v.Y("PHASE_THREE_MIX", 1, sCR): yCR,
        v.Y("PHASE_THREE_MIX", 1, sTA): yTA,
        v.Y("PHASE_THREE_MIX", 2, sC): yC,
        v.Y("PHASE_THREE_MIX", 2, sVA): yVA,
        v.T: T
    }
    check_output(mod, subs_dict, 'GM', -12817.416, mode='sympy')


ORDER_TEST_TDB = """
ELEMENT AL BLANK 0 0 0 !
ELEMENT CO BLANK 0 0 0 !
ELEMENT CR BLANK 0 0 0 !
ELEMENT FE BLANK 0 0 0 !
PHASE ORDER3 % 2 1 1 !
CONSTITUENT ORDER3 :AL,CO,CR,FE:AL,CO,CR,FE: !
PARAMETER G(ORDER3,AL,CO,CR:AL,CO;0) 298.15 100000; 6000 N !
PHASE ORDER4 % 2 1 1 !
CONSTITUENT ORDER4 :AL,CO,CR,FE:AL,CO,CR,FE: !
PARAMETER G(ORDER4,AL,CO,CR:AL,CO,CR;0) 298.15 1000000; 6000 N !
PHASE ORDER3_DEGREE1 % 2 1 1 !
CONSTITUENT ORDER3_DEGREE1 :AL,CO,CR,FE:AL,CO,CR,FE: !
PARAMETER G(ORDER3_DEGREE1,AL,CO,CR:AL,CO;1) 298.15 100000; 6000 N !
PHASE TERNARY_DEGREE0 % 1 1 !
CONSTITUENT TERNARY_DEGREE0 :AL,CO,CR,FE: !
PARAMETER G(TERNARY_DEGREE0,AL,CO,CR;0) 298.15 100000; 6000 N !
PHASE TERNARY_DEGREES012 % 1 1 !
CONSTITUENT TERNARY_DEGREES012 :AL,CO,CR,FE: !
PARAMETER G(TERNARY_DEGREES012,AL,CO,CR;0) 298.15 100000; 6000 N !
PARAMETER L(TERNARY_DEGREES012,AL,CO,CR;1) 298.15 200000; 6000 N !
PARAMETER L(TERNARY_DEGREES012,AL,CO,CR;2) 298.15 300000; 6000 N !
PHASE MOBILITY % 1 1 !
CONSTITUENT MOBILITY :AL,CO,CR,FE: !
PARAMETER MQ(MOBILITY&AL,AL,CO,CR;0) 298.15 100000; 6000 N !
PARAMETER MQ(MOBILITY&CO,AL,CO,CR;0) 298.15 200000; 6000 N !
"""


def test_constituent_arrays_beyond_second_order():
    """A constituent array of order 3 or 4 is composition independent, and a degree above 0 raises (gh-179)."""
    dbf = Database(ORDER_TEST_TDB)
    y = {"AL": (0.1, 0.5), "CO": (0.2, 0.2), "CR": (0.4, 0.2), "FE": (0.3, 0.1)}
    # L0 times the site fractions of the array (Lukas, Fries and Sundman, Eq. 5.37), per formula unit of 2 atoms,
    # is 100000*(0.1*0.2*0.4)*(0.5*0.2) = 80 for order 3 and 1000000*(0.1*0.2*0.4)*(0.5*0.2*0.2) = 160 for order 4
    for phase_name, gm in (("ORDER3", 40), ("ORDER4", 80)):
        mod = Model(dbf, ["AL", "CO", "CR", "FE"], phase_name)
        mod.models["idmix"] = 0
        subs_dict = {v.Y(phase_name, subl, el): ys[subl] for el, ys in y.items() for subl in range(2)}
        subs_dict[v.T] = 1000
        check_output(mod, subs_dict, "GM", gm)
    with pytest.raises(ValueError):
        Model(dbf, ["AL", "CO", "CR", "FE"], "ORDER3_DEGREE1")


def test_ternary_parameter_degrees():
    """Ternary degrees 0, 1 and 2 give v_A*L0 + v_B*L1 + v_C*L2, and degree 0 alone is composition independent (gh-179)."""
    dbf = Database(ORDER_TEST_TDB)
    y = {"AL": 0.1, "CO": 0.2, "CR": 0.4, "FE": 0.3}
    # Only degree 0 gives L0*y_A*y_B*y_C = 100000*(0.1*0.2*0.4) = 800 (Lukas, Fries and Sundman, Section 9.7).
    # v_i = y_i + (1 - 0.1 - 0.2 - 0.4)/3 gives v = (0.2, 0.3, 0.5) for AL, CO, CR (Eq. 5.69). The G and L parameters
    # are the degrees of one array, so (0.1*0.2*0.4)*(100000*0.2 + 200000*0.3 + 300000*0.5) = 1840 (Eq. 5.68).
    for phase_name, gm in (("TERNARY_DEGREE0", 800), ("TERNARY_DEGREES012", 1840)):
        mod = Model(dbf, ["AL", "CO", "CR", "FE"], phase_name)
        mod.models["idmix"] = 0
        subs_dict = {v.Y(phase_name, 0, el): yi for el, yi in y.items()}
        subs_dict[v.T] = 1000
        check_output(mod, subs_dict, "GM", gm)
    # MQ for CO is not a degree of MQ for AL, so MQ for AL has only degree 0 and is composition independent
    mod = Model(dbf, ["AL", "CO", "CR", "FE"], "MOBILITY")
    query = (where("phase_name") == "MOBILITY") & (where("parameter_type") == "MQ") & \
            (where("diffusing_species") == v.Species("AL"))
    mq = mod.redlich_kister_sum(dbf.phases["MOBILITY"], dbf.search, query)
    assert float(mq.xreplace({v.Y("MOBILITY", 0, el): yi for el, yi in y.items()})) == pytest.approx(800)



@select_database("CoV-20Wan.tdb")
def test_never_disorder_model(load_database):
    """Test energy for a simple never disorder model (no disordered interaction parameters)"""
    dbf = load_database()
    m = Model(dbf, ['CO', 'V', 'VA'], 'SIGMA_D8B')

    statevars = {
                    v.T: 1250.0,
                    v.SiteFraction('SIGMA_D8B', 0, 'CO'): 1, v.SiteFraction('SIGMA_D8B', 0, 'V'): 0,
                    v.SiteFraction('SIGMA_D8B', 1, 'CO'): 0, v.SiteFraction('SIGMA_D8B', 1, 'V'): 1,
                    v.SiteFraction('SIGMA_D8B', 2, 'CO'): 1, v.SiteFraction('SIGMA_D8B', 2, 'V'): 0,
                }
    # Values checked in Thermo-Calc
    check_output(m, statevars, 'GM', -61190.088)

    statevars = {
                    v.T: 1250.0,
                    v.SiteFraction('SIGMA_D8B', 0, 'CO'): 0.5, v.SiteFraction('SIGMA_D8B', 0, 'V'): 0.5,
                    v.SiteFraction('SIGMA_D8B', 1, 'CO'): 0.5, v.SiteFraction('SIGMA_D8B', 1, 'V'): 0.5,
                    v.SiteFraction('SIGMA_D8B', 2, 'CO'): 0.5, v.SiteFraction('SIGMA_D8B', 2, 'V'): 0.5,
                }
    # Values checked in Thermo-Calc
    check_output(m, statevars, 'GM', -73928.245)

@select_database("WC-22He-3g.tdb")
def test_general_einstein_model_multiple_theta(load_database):
    """General Einstein model with several Einstein temperatures (LNTHETAn/THETAFn) matches Thermo-Calc."""
    dbf = load_database()
    mod = Model(dbf, ['W', 'C'], 'MC_SHP')
    dof = {v.T: 300, v.P: 101325, v.SiteFraction('MC_SHP', 0, 'W'): 1, v.SiteFraction('MC_SHP', 1, 'C'): 1}
    check_energy(mod, dof, -24881.965)  # Thermo-Calc checked


@select_database("CoW-25Per.tdb")
def test_never_disorder_magnetic_disordered_part(load_database):
    """Never-disorder MU_D85 (13 sites) gets the magnetic energy of its 1-site disordered part (gh-318)."""
    mod = Model(load_database(), ['CO', 'W'], 'MU_D85')
    y_co = [0.98, 0.9, 0.95, 0.85, 0.99]
    dof = {v.T: 800.0, **{v.Y('MU_D85', i, v.Species(sp)): (y if sp == 'CO' else 1 - y)
                          for i, y in enumerate(y_co) for sp in ('CO', 'W')}}
    # Values checked in Thermo-Calc
    check_output(mod, dof, 'TC', 1358.1473)
    check_energy(mod, dof, -24257.164)


@select_database("GaNi-25Hao-3g.tdb")
def test_partitioned_einstein_energy_from_disordered_part(load_database):
    """Ordered BCC_4SL gets the LNTHETA1/THETAF1 Einstein energy of its disordered part (gh-318)."""
    mod = Model(load_database(), ['GA', 'NI', 'VA'], 'BCC_4SL')
    y_ni = [0.9, 0.9, 0.1, 0.1]
    dof = {v.T: 300.0, v.Y('BCC_4SL', 4, v.Species('VA')): 1.0,
           **{v.Y('BCC_4SL', i, v.Species(sp)): (y if sp == 'NI' else 1 - y) for i, y in enumerate(y_ni) for sp in ('NI', 'GA')}}
    check_energy(mod, dof, -48006.798)


def test_kohler_toop_parameters_of_disordered_part():
    "Kohler-Toop (QKT) parameters of the disordered part count in the ordered phase of a partitioned model."
    dbf = Database()
    dbf.elements = {'A', 'B'}
    dbf.species = {v.Species('A'), v.Species('B')}
    hints = {'ordered_phase': 'ORD', 'disordered_phase': 'DIS'}
    dbf.add_phase('DIS', {**hints, 'chemical_groups': {v.Species('A'): 1, v.Species('B'): 1}}, [1])
    dbf.add_phase_constituents('DIS', [['A', 'B']])
    dbf.add_phase('ORD', dict(hints), [0.5, 0.5])
    dbf.add_phase_constituents('ORD', [['A', 'B'], ['A', 'B']])
    # Binary Kohler-Toop term with exponents (1, 0): x_A*x_B*Q*(1 + x_A - x_B)/2 = Q*x_A**2*x_B
    dbf.add_parameter('QKT', 'DIS', [['A', 'B']], None, -10000, exponents=[1, 0])
    # Fully ordered A:B has x_A = x_B = 1/2, so the excess energy is -10000*(1/2)**2*(1/2) = -1250
    ordered = {v.Y('ORD', 0, 'A'): 1, v.Y('ORD', 0, 'B'): 0, v.Y('ORD', 1, 'A'): 0, v.Y('ORD', 1, 'B'): 1}
    assert np.isclose(float(Model(dbf, ['A', 'B'], 'ORD').models['xsmix'].xreplace(ordered)), -1250)
    disordered = {v.Y('DIS', 0, 'A'): 0.5, v.Y('DIS', 0, 'B'): 0.5}
    assert np.isclose(float(Model(dbf, ['A', 'B'], 'DIS').models['xsmix'].xreplace(disordered)), -1250)
