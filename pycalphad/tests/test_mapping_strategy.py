import copy
from importlib.resources import files

import numpy as np
import matplotlib.pyplot as plt
import pytest

from pycalphad import binplot, ternplot, Database, Model, Workspace, variables as v
from pycalphad.tests.fixtures import select_database, load_database
from pycalphad.core.utils import instantiate_models, get_state_variables
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.composition_set import CompositionSet
from pycalphad.property_framework import as_property
from pycalphad.property_framework.units import Q_, unit_conversion_context, to_display_units

from pycalphad.mapping import StepStrategy, IsoplethStrategy, TielineStrategy, BinaryStrategy, TernaryStrategy, LiquidusStrategy, plot_step, plot_isopleth, plot_ternary
from pycalphad.mapping.starting_points import point_from_equilibrium
from pycalphad.mapping.zpf_equilibrium import find_global_min_point
from pycalphad.mapping.primitives import Point, Node, Direction, ZPFLine, ZPFState, _get_phase_specific_variable
from pycalphad.mapping.plotting import get_label

import pycalphad.tests.databases

"""
These tests goes through the full binary, ternary, step and isopleth process to check if all the intended phase regions show up

For specific edge cases, it would be better to initialize a strategy near the edge case and step into it rather than doing the full map

NOTES:
    The isopleth test does not cover the invariant node exit finding with the current database
    Some order-disorder and ionic liquid models run into a ValueError: buffer source array is read-only when trying
        update a composition set. The databases here avoids these cases, but we'll need to address this
    The current tests will not check if mapping created more phase regions than expected
"""

# Toy A-B-C with a liquid miscibility gap (A-B) and fcc miscibility gaps (A-B, A-C, B-C)
MISCIBILITY_GAPS_TDB = """
    ELEMENT A BLANK 0 0 0 !
    ELEMENT B BLANK 0 0 0 !
    ELEMENT C BLANK 0 0 0 !
    PHASE LIQUID % 1 1 !
    CONSTITUENT LIQUID :A,B,C: !
    PARAMETER L(LIQUID,A,B;0) 1 26000; 6000 N !
    PARAMETER L(LIQUID,A,C;0) 1 -6000; 6000 N !
    PARAMETER L(LIQUID,B,C;0) 1 -4000; 6000 N !
    PHASE FCC_A1 % 1 1 !
    CONSTITUENT FCC_A1 :A,B,C: !
    PARAMETER G(FCC_A1,A;0) 1 -10000+10*T; 6000 N !
    PARAMETER G(FCC_A1,B;0) 1 -9000+10*T; 6000 N !
    PARAMETER G(FCC_A1,C;0) 1 -12000+10*T; 6000 N !
    PARAMETER L(FCC_A1,A,B;0) 1 30000; 6000 N !
    PARAMETER L(FCC_A1,A,C;0) 1 24000; 6000 N !
    PARAMETER L(FCC_A1,B,C;0) 1 22000; 6000 N !
    """

@select_database("alcocrni.tdb")
def test_binary_strategy(load_database):
    dbf = load_database()

    ax, strategy = binplot(dbf, ["CR", "NI", "VA"], ['BCC_A2', 'FCC_A1', 'LIQUID'], conditions={v.T: (1500, 2200, 50), v.X("CR"): (0, 1, 0.05), v.P: 101325, v.N: 1}, return_strategy=True)
    #plt.show()

    # Two-phase regions intended to show up in the Cr-Ni system
    desired_zpf_sets = [{"BCC_A2", "FCC_A1"}, {"BCC_A2", "LIQUID"}, {"FCC_A1", "LIQUID"}]
    desired_node_sets = [{"BCC_A2", "FCC_A1", "LIQUID"}]

    # All two-phase regions and invariants from mapping
    # NOTE: phase regions that start at terminal phases may have duplicates
    mapping_sets = [set(zpf_line.stable_phases_with_multiplicity) for zpf_line in strategy.zpf_lines]
    node_sets = [set(node.stable_phases_with_multiplicity) for node in strategy.node_queue.nodes]

    # Make sure that the phase regions from mapping contains all the desired regions
    # NOTE: this will not test for extra phase regions that mapping may produce
    for dzs in desired_zpf_sets:
        assert dzs in mapping_sets

    for dnz in desired_node_sets:
        assert dnz in node_sets

    num_nodes = len(strategy.node_queue.nodes)
    # Attempting to add node in single phase region will not add a new node
    strategy.add_nodes_from_conditions({v.T: 1600, v.P: 101325, v.N: 1, v.X('CR'): 0.3})
    new_num_nodes = len(strategy.node_queue.nodes)
    assert new_num_nodes == num_nodes

    # Attempt to add node in two phase region. 2 will be created for positive and negative direction
    strategy.add_nodes_from_conditions({v.T: 1600, v.P: 101325, v.N: 1, v.X('CR'): 0.6})
    new_num_nodes = len(strategy.node_queue.nodes)
    assert new_num_nodes == num_nodes + 2

@select_database("crtiv_ghosh.tdb")
def test_ternary_strategy(load_database):
    dbf = load_database()

    ax, strategy = ternplot(dbf, ["CR", "TI", "V", "VA"], ['BCC_A2', 'HCP_A3', 'LAVES_C15'], conds={v.X("V"): (0, 0.2, 0.05), v.X("TI"): (0, 1, 0.05), v.T: 923, v.P: 101325, v.N: 1}, return_strategy=True, label_nodes=True)
    #plt.show()
    desired_zpf_sets = [{"BCC_A2", "LAVES_C15"}, {"BCC_A2", "HCP_A3"}, {"HCP_A3", "LAVES_C15"}]
    desired_node_sets = [{"BCC_A2", "HCP_A3", "LAVES_C15"}]

    # All two- and three-phase regions from mapping
    # NOTE: phase regions that start at terminal phases may have duplicates
    mapping_sets = [set(zpf_line.stable_phases_with_multiplicity) for zpf_line in strategy.zpf_lines]
    node_sets = [set(node.stable_phases_with_multiplicity) for node in strategy.node_queue.nodes]

    # Make sure that the phase regions from mapping contains all the desired regions
    # NOTE: this will not test for extra phase regions that mapping may produce
    for dzs in desired_zpf_sets:
        assert dzs in mapping_sets

    for dnz in desired_node_sets:
        assert dnz in node_sets

    # Attempt to add node in single-phase region - no nodes added
    num_nodes = len(strategy.node_queue.nodes)
    strategy.add_nodes_from_conditions({v.T: 923, v.P: 101325, v.N: 1, v.X('CR'): 0.2, v.X('TI'): 0.2})
    new_num_nodes = len(strategy.node_queue.nodes)
    assert new_num_nodes == num_nodes

    # Attempt to add node in two-phase region - two nodes added for pos/neg direction
    strategy.add_nodes_from_conditions({v.T: 923, v.P: 101325, v.N: 1, v.X('CR'): 0.4, v.X('TI'): 0.4})
    new_num_nodes = len(strategy.node_queue.nodes)
    assert new_num_nodes == num_nodes + 2

    # Attempt to add node in three-phase region (force adding) - one node is added where directions are determined from the node
    num_nodes = len(strategy.node_queue.nodes)
    strategy.add_nodes_from_conditions({v.T: 923, v.P: 101325, v.N: 1, v.X('CR'): 0.129, v.X('TI'): 0.861}, force_add=True)
    new_num_nodes = len(strategy.node_queue.nodes)
    assert new_num_nodes == num_nodes + 1


@select_database("crtiv_ghosh.tdb")
def test_plot_ternary_without_tielines(load_database):
    dbf = load_database()
    comps = ["CR", "TI", "V", "VA"]
    phases = ["LIQUID"]
    conds = {
        v.X("V"): (0, 1, 0.2),
        v.X("TI"): (0, 1, 0.2),
        v.T: 2000,
        v.P: 101325,
        v.N: 1,
    }
    strategy = TielineStrategy(dbf, comps, phases, conds)

    assert strategy.get_tieline_data(v.X("V"), v.X("TI")) == []
    ax = plot_ternary(strategy)
    assert ax.name == "triangular"
    plt.close(ax.figure)


@select_database("alcocrni.tdb")
def test_step_strategy_through_single_phase(load_database):
    dbf = load_database()

    # Step strategy through single phase regions
    strategy = StepStrategy(dbf, ["CR", "NI", "VA"], ["BCC_A2", "FCC_A1", "LIQUID"], conditions={v.T: (1300, 2000, 10), v.X("CR"): 0.8, v.P: 101325, v.N: 1})
    strategy.do_map()

    # Just check that plot_step runs without failing
    plot_step(strategy)

    # Two-phase regions intended to show up in the Cr-Ni system
    desired_zpf_sets = [{"BCC_A2", "FCC_A1"}, {"BCC_A2"}, {"BCC_A2", "LIQUID"}, {"LIQUID"}]
    desired_node_sets = [{"BCC_A2", "FCC_A1"}, {"BCC_A2", "LIQUID"}]

    # All unique phase regions
    mapping_sets = [set(zpf_line.stable_phases_with_multiplicity) for zpf_line in strategy.zpf_lines]
    node_sets = [set(node.stable_phases_with_multiplicity) for node in strategy.node_queue.nodes]


    # Make sure that the phase regions from mapping contains all the desired regions
    # NOTE: this will not test for extra phase regions that mapping may produce
    for dzs in desired_zpf_sets:
        assert dzs in mapping_sets

    for dnz in desired_node_sets:
        assert dnz in node_sets

    # Test behavior of data outputs

    # For T vs. CPM, x and y refers to properties of the entire system -> phases = ['SYSTEM']
    data = strategy.get_data(v.T, 'CPM')
    assert len(data.data) == 1 and data.data[0].phase == 'SYSTEM'

    # v.X('CR') has phase wildcard '*' implicitly added, so phases = ['BCC_A2', 'FCC_A1', 'LIQUID']
    data = strategy.get_data(v.T, v.X('CR'))
    assert len(set(data.phases).symmetric_difference({'BCC_A2', 'FCC_A1', 'LIQUID'})) == 0

    # We force y to be global and x is already global, so phases = ['SYSTEM']
    data = strategy.get_data(v.T, v.X('CR'), global_y=True)
    assert len(data.data) == 1 and data.data[0].phase == 'SYSTEM'

    # x is phase specific, so both x and y are global -> phases = ['SYSTEM']
    data = strategy.get_data(v.X('BCC_A2', 'CR'), v.T)
    assert len(data.data) == 1 and data.data[0].phase == 'SYSTEM'

    # We force x to be global -> phases = ['SYSTEM']
    data = strategy.get_data(v.X('CR'), v.T, global_x=True)
    assert len(data.data) == 1 and data.data[0].phase == 'SYSTEM'

@select_database("pbsn.tdb")
def test_step_strategy_through_node(load_database):
    dbf = load_database()

    # Step strategy through single phase regions
    strategy = StepStrategy(dbf, ["PB", "SN", "VA"], None, conditions={v.T: (425, 550, 5), v.X("SN"): 0.5, v.P: 101325, v.N: 1})
    strategy.do_map()

    # Just check that plot_step runs without failing
    plot_step(strategy)

    # Two-phase regions intended to show up in the Pb-Sn system
    desired_zpf_sets = [{"BCT_A5", "FCC_A1"}, {"FCC_A1", "LIQUID"}, {"LIQUID"}]
    desired_node_sets = [{"BCT_A5", "FCC_A1", "LIQUID"}, {"FCC_A1", "LIQUID"}]

    # All unique phase regions
    mapping_sets = [set(zpf_line.stable_phases_with_multiplicity) for zpf_line in strategy.zpf_lines]
    node_sets = [set(node.stable_phases_with_multiplicity) for node in strategy.node_queue.nodes]


    # Make sure that the phase regions from mapping contains all the desired regions
    # NOTE: this will not test for extra phase regions that mapping may produce
    for dzs in desired_zpf_sets:
        assert dzs in mapping_sets

    for dnz in desired_node_sets:
        assert dnz in node_sets

@select_database("crtiv_ghosh.tdb")
def test_unary_strategy(load_database):
    """
    Tests that strategy works on unary system
    The strategy needs to maintain certain array shapes for site fractions, composition,
    chemical potentials, etc. when working with unaries, since squeezing arrays can remove
    a needed dimension from an array. More details are given in the _find_global_min_cs function
    in pycalphad.mapping.zpf_equilibrium
    """
    dbf = load_database()
    strategy = StepStrategy(dbf, ["CR", "VA"], ["BCC_A2", "LIQUID"], conditions={v.T: (2150, 2250, 10), v.P: 101325, v.N: 1})
    strategy.do_map()
    plot_step(strategy, v.T, 'CPM')

@select_database("crtiv_ghosh.tdb")
def test_isopleth_strategy(load_database):
    dbf = load_database()
    X_V = 0.2

    strategy = IsoplethStrategy(dbf, ["CR", "TI", "V", "VA"], ["BCC_A2", "LIQUID"], conditions={v.T: (1500, 2100, 40), v.X("TI"): (0, 0.2, 0.05), v.X("V"): X_V, v.P: 101325, v.N: 1})
    strategy.do_map()

    # Check that plot_isopleth runs without fail
    ax = plot_isopleth(strategy)
    #ax.figure.show()

    # Two-phase regions intended to show up in the Cr-Ti-V system
    desired_zpf_sets = [{"BCC_A2", "LIQUID"}]

    # All unique phase regions
    mapping_sets = [set(zpf_line.stable_phases_with_multiplicity) for zpf_line in strategy.zpf_lines]

    # Make sure that the phase regions from mapping contains all the desired regions
    # NOTE: this will not test for extra phase regions that mapping may produce
    for dzs in desired_zpf_sets:
        assert dzs in mapping_sets

    # Check plotting isopleth with different set of units
    # We test that the conversions work by just looking at the axes limits
    xlims_moles = ax.get_xlim()
    ylims_kelvin = ax.get_ylim()
    # Composition partially hard coded based on
    expected_xlims_mass = [v.get_mass_fractions({v.X("TI"): xl, v.X("V"): X_V}, "CR", dbf)[v.W("TI")] for xl in xlims_moles]
    expected_ylims_celsius = [yl - 273.15 for yl in ylims_kelvin]

    ax2 = plot_isopleth(strategy, x=v.W("TI"), y=v.T["degC"])
    #ax2.figure.show()
    np.testing.assert_allclose(ax2.get_xlim(), expected_xlims_mass)
    np.testing.assert_allclose(ax2.get_ylim(), expected_ylims_celsius)

    plt.close(ax.figure)
    plt.close(ax2.figure)

def test_isopleth_strategy_node_exit():
    """
    Creates simulated zpf lines and nodes in A-B-C system to test exit strategy for isopleths
    """
    TDB = """
    ELEMENT /-   ELECTRON_GAS              0 0 0!
    ELEMENT VA   VACUUM                    0 0 0!
    ELEMENT A   VACUUM                    0 0 0!
    ELEMENT B   VACUUM                    0 0 0!
    ELEMENT C   VACUUM                    0 0 0!

    PHASE ALPHA % 1 1 !
    CONSTITUENT ALPHA :A,B,C: !

    PHASE BETA % 1 1 !
    CONSTITUENT BETA :A,B,C: !

    PHASE GAMMA % 1 1 !
    CONSTITUENT GAMMA :A,B,C: !

    PHASE DELTA % 1 1 !
    CONSTITUENT DELTA :A,B,C: !
    """
    dbf = Database(TDB)
    phases = list(dbf.phases.keys())

    strategy = IsoplethStrategy(dbf, ['A', 'B', 'C', 'VA'], phases,
                                conditions={v.T: (500, 1000, 10), v.P: 101325, v.X('A'): 0.2, v.X('B'): (0, 0.8, 0.01)},
                                initialize=False)

    phase_comps = {
        'ALPHA': [0.9, 0.05, 0.05],
        'BETA': [0.05, 0.9, 0.05],
        'GAMMA': [0.05, 0.05, 0.9],
        'DELTA': [0.3, 0.3, 0.4],
    }
    comp_sets = []
    for p in phases:
        cs = CompositionSet(strategy.phase_records[p])
        cs.update(np.array(phase_comps[p], dtype=np.float64), 0.25, np.array([101325, 700], dtype=np.float64))
        comp_sets.append(cs)
    comp_sets[0].fixed = True
    comp_sets[1].fixed = True
    comp_sets[2].fixed = False
    comp_sets[3].fixed = False


    # Invariant node with 8 total exits
    conds = {v.T: 700, v.P: 101325, v.N: 1, v.X('A'): 0.2, v.X('B'): 0.4}
    node = Node(conds, [0, 0, 0], [comp_sets[0], comp_sets[1]], [comp_sets[2], comp_sets[3]], None)
    exits, exit_dirs = strategy._find_exits_from_node(node)
    assert len(exits) == 8

    # Drawing a line along v.X('A'): 0.2, v.X('B'): (0, 0.8, 0.01), these are the two-phase lines that it will intersect
    desired_free_phases = [{'ALPHA', 'BETA'}, {'ALPHA', 'GAMMA'}, {'BETA', 'DELTA'}, {'GAMMA', 'DELTA'}]
    for point in exits:
        assert set(point.free_phases) in desired_free_phases

    # Invariant node with 6 total exits
    strategy = IsoplethStrategy(dbf, ['A', 'B', 'C', 'VA'], phases,
                                conditions={v.T: (500, 1000, 10), v.P: 101325, v.X('A'): 0.5, v.X('B'): (0, 0.5, 0.01)},
                                initialize=False)
    conds = {v.T: 700, v.P: 101325, v.N: 1, v.X('A'): 0.5, v.X('B'): 0.2}
    node = Node(conds, [0, 0, 0], [comp_sets[0], comp_sets[1]], [comp_sets[2], comp_sets[3]], None)
    exits, exit_dirs = strategy._find_exits_from_node(node)
    # Drawing a line along v.X('A'): 0.5, v.X('B'): (0, 0.5, 0.01), these are the two-phase lines that it will intersect
    desired_free_phases = [{'ALPHA', 'BETA'}, {'ALPHA', 'GAMMA'}, {'ALPHA', 'DELTA'}]
    for point in exits:
        assert set(point.free_phases) in desired_free_phases

    # Non-invariant node with 3 exits
    # ZPF line with fixed ALPHA and free GAMMA
    parent = Point(conds, [0, 0, 0], [comp_sets[0]], [comp_sets[2]])
    # Node with fixed ALPHA, BETA and free GAMMA
    node = Node(conds, [0, 0, 0], [comp_sets[0], comp_sets[1]], [comp_sets[2]], parent)
    exits, exit_dirs = strategy._find_exits_from_node(node)
    assert len(exits) == 3
    desired_exits = [({'BETA'}, {'ALPHA', 'GAMMA'}), ({'ALPHA'}, {'BETA', 'GAMMA'}), ({'BETA'}, {'GAMMA'})]
    for point in exits:
        has_exit_type = False
        for de in desired_exits:
            if set(point.fixed_phases) == de[0] and set(point.free_phases) == de[1]:
                has_exit_type = True
        assert has_exit_type


@select_database("femns.tdb")
def test_global_min_check_writable_array(load_database):
    """
    The femns database was one that failed during the global min check during mapping
    This was due to the site fractions from calculate being read-only after squeezing
    which created a 'ValueError: buffer source array is read-only' error when updating
    the composition sets
    Fix was to create a new np array for the site fractions, and use the new array
    to update the composition sets

    This test just makes sures that find_global_min_point can run without crashing on the femns.tdb database
    """
    dbf = load_database()
    comps = ['FE', 'MN', 'S', 'VA']
    phases = list(dbf.phases.keys())
    conds = {v.T: 1000, v.P: 101325, v.X('FE'): 0.3, v.X('S'): 0.2, v.N: 1}
    models = instantiate_models(dbf, comps, phases)
    phase_records = PhaseRecordFactory(dbf, comps, {v.P, v.T}, models)

    point = point_from_equilibrium(dbf, comps, phases, conds)

    sys_info = {
        "dbf": dbf,
        "comps": comps,
        "phases": phases,
        "models": models,
        "phase_records": phase_records,
    }

    find_global_min_point(point, sys_info)

def test_strategy_adjust_composition_limits():
    """
    This tests that the strategy will adjust the condition limits
    to prevent the map from unnecessarily going to compositions summing to > 1

    The adjustment happens during initialization in MapStrategy so we just need to create a strategy
    and check the axis limits
    """
    TDB = """
    ELEMENT /-   ELECTRON_GAS              0 0 0!
    ELEMENT VA   VACUUM                    0 0 0!
    ELEMENT A   VACUUM                    0 0 0!
    ELEMENT B   VACUUM                    0 0 0!
    ELEMENT C   VACUUM                    0 0 0!
    ELEMENT D   VACUUM                    0 0 0!

    PHASE TEST_PH % 1 1 !
    CONSTITUENT TEST_PH :A,B,C,D: !
    """
    dbf = Database(TDB)

    # Stepping in B at A=0.1
    # v.X('B'): (0, 1, 0.01) -> v.X('B'): (0, 0.9, 0.01)
    comps = ['A', 'B', 'C']
    conds = {v.T: 1000, v.P: 101325, v.X('A'): 0.1, v.X('B'): (0, 1, 0.01)}
    strategy = StepStrategy(dbf, comps, None, conds, initialize=False)

    assert np.isclose(strategy.axis_lims[v.X('B')][0], 0)
    assert np.isclose(strategy.axis_lims[v.X('B')][1], 0.9)

    # Stepping in T at A=0.1
    # v.T should not change
    comps = ['A', 'B']
    conds = {v.T: (1, 2, 0.01), v.P: 101325, v.X('A'): 0.1}
    strategy = StepStrategy(dbf, comps, None, conds, initialize=False)

    assert np.isclose(strategy.axis_lims[v.T][0], 1)
    assert np.isclose(strategy.axis_lims[v.T][1], 2)

    # Isopleth in A-B-C-D at A=0.1, D=0.2
    # v.X('B'): (0, 1, 0.01) -> v.X('B'): (0, 0.7, 0.01)
    # v.X('C'): (0, 1, 0.01) -> v.X('C'): (0, 0.7, 0.01)
    comps = ['A', 'B', 'C', 'D']
    conds = {v.T: 1000, v.P: 101325, v.X('A'): 0.1, v.X('D'): 0.2, v.X('B'): (0, 1, 0.01), v.X('C'): (0, 1, 0.01)}
    strategy = IsoplethStrategy(dbf, comps, None, conds, initialize=False)

    assert np.isclose(strategy.axis_lims[v.X('B')][0], 0)
    assert np.isclose(strategy.axis_lims[v.X('B')][1], 0.7)
    assert np.isclose(strategy.axis_lims[v.X('C')][0], 0)
    assert np.isclose(strategy.axis_lims[v.X('C')][1], 0.7)

    # Isopleth in A-B-C-D at A=0.1, D=0.2 and non-zero minimum limits on B and C
    # v.X('B'): (0.15, 1, 0.01) -> v.X('B'): (0, 0.45, 0.01)
    # v.X('C'): (0.25, 1, 0.01) -> v.X('C'): (0, 0.55, 0.01)
    comps = ['A', 'B', 'C', 'D']
    conds = {v.T: 1000, v.P: 101325, v.X('A'): 0.1, v.X('D'): 0.2, v.X('B'): (0.15, 1, 0.01), v.X('C'): (0.25, 1, 0.01)}
    strategy = IsoplethStrategy(dbf, comps, None, conds, initialize=False)

    assert np.isclose(strategy.axis_lims[v.X('B')][0], 0.15)
    assert np.isclose(strategy.axis_lims[v.X('B')][1], 0.45)
    assert np.isclose(strategy.axis_lims[v.X('C')][0], 0.25)
    assert np.isclose(strategy.axis_lims[v.X('C')][1], 0.55)

@select_database("alzn_mey.tdb")
def test_phase_local_fraction_does_not_limit_the_bulk_composition_axis(load_database):
    "X(LIQUID, ZN) = 0.4 is a condition on the liquid, so the X(ZN) axis keeps its limits 0 and 1."
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: (500, 1000, 20), v.X('ZN'): (0, 1, 0.025), v.X('LIQUID', 'ZN'): 0.4}
    strategy = TielineStrategy(dbf, ['AL', 'ZN', 'VA'], list(dbf.phases), conds, initialize=False)
    assert strategy.axis_lims[v.X('ZN')] == (0, 1)


@select_database("CrFeNb_Jacob2016.tdb")
def test_line_of_the_gamma_loop_passes_its_lowest_temperature(load_database):
    """
    The BCC_A2 + FCC_A1 line of the Cr-Fe gamma loop goes from pure Fe at 1667.5 K to its lowest temperature near
    1127 K and back to pure Fe at 1184.8 K. Where the steps in T find no equilibrium, the line steps in X(FE).
    """
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: (1000, 1800, 20), v.X('FE'): (0, 1, 0.05)}
    strategy = TielineStrategy(dbf, ['CR', 'FE', 'VA'], ['BCC_A2', 'FCC_A1'], conds)
    strategy.do_map()
    assert [line.status for line in strategy.zpf_lines] == [ZPFState.REACHED_LIMIT]
    temperatures = strategy.zpf_lines[0].get_var_list(v.T)
    assert min(temperatures) < 1130 and max(temperatures) > 1667


@select_database("CrFeNb_Jacob2016.tdb")
def test_ternary_strategy_process_metastable_node(load_database):
    """
    Tests how TielineStrategy deals with nodes that are metastable

    This is done by purposely creating a known metastable node, which
    the TielineStrategy should be able to detect whether a node is metastable
    and perform the following:
        a) if node is metastable, do not add to node queue and step again with a smaller step
        b) if node is stable, add to node queue
    """
    # Create system
    dbf = load_database()
    comps = ['CR', 'FE', 'NB', 'VA']
    phases = list(dbf.phases.keys())
    map_conds = {v.T: 1323, v.P: 101325, v.N: 1, v.X('CR'): (0, 1, 0.01), v.X('FE'): (0, 1, 0.01)}

    strategy = TielineStrategy(dbf, comps, phases, map_conds, initialize=False)

    # Conditions where BCC_A2 and LAVES_C14 is stable
    # Add this point as a starting zpf line in the strategy
    #    Number of zpf lines = 1
    #    Number of nodes = 0
    eq_conds = {v.T: 1323, v.P: 101325, v.N: 1, v.X('CR'): 0.2, v.X('FE'): 0.2}
    point = point_from_equilibrium(strategy.dbf, strategy.components, strategy.phases, eq_conds, models=strategy.models, phase_record_factory=strategy.phase_records)
    strategy.zpf_lines.append(ZPFLine([], point.stable_phases))
    strategy.zpf_lines[0].axis_var = v.X('FE')
    strategy.zpf_lines[0].axis_direction = Direction.POSITIVE

    # Create node of BCC_A2, MU and LAVES_C15
    # At eq_conds, all three phases will be stable if LAVES_C14 is suspended
    metastable_phases = ['BCC_A2', 'MU_PHASE', 'LAVES_C15']
    models = instantiate_models(dbf, comps, metastable_phases)
    state_vars = get_state_variables(models, eq_conds)
    phase_record_factory = PhaseRecordFactory(dbf, comps, state_vars, models)
    metastable_point = point_from_equilibrium(dbf, comps, metastable_phases, eq_conds, models=models, phase_record_factory=phase_record_factory)
    metastable_node = Node(metastable_point.global_conditions, metastable_point.chemical_potentials, [], metastable_point.stable_composition_sets, None)

    # In _process_new_node, the metastable node fails the global min check, so the zpf line steps again with a smaller
    # step
    num_nodes = len(strategy.node_queue.nodes)
    delta = strategy.zpf_lines[0].current_delta
    strategy._process_new_node(strategy.zpf_lines[0], metastable_node)
    assert len(strategy.zpf_lines) == 1
    assert strategy.zpf_lines[0].status == ZPFState.NOT_FINISHED
    assert strategy.zpf_lines[0].current_delta < delta
    assert len(strategy.node_queue.nodes) == num_nodes

    # _process_new_node with correct/stable node
    # This will pass the _check_full_global_equilibrium test and the node will be added
    # to the node queue
    eq_conds = {v.T: 1323, v.P: 101325, v.N: 1, v.X('CR'): 0.1, v.X('FE'): 0.35}
    stable_point = point_from_equilibrium(strategy.dbf, strategy.components, strategy.phases, eq_conds, models=strategy.models, phase_record_factory=strategy.phase_records)
    stable_node = Node(stable_point.global_conditions, stable_point.chemical_potentials, [], stable_point.stable_composition_sets, None)

    strategy.zpf_lines.append(ZPFLine([], point.stable_phases))
    strategy.zpf_lines[-1].axis_var = v.X('FE')
    strategy.zpf_lines[-1].axis_direction = Direction.POSITIVE

    num_nodes = len(strategy.node_queue.nodes)
    num_zpf_lines = len(strategy.zpf_lines)
    strategy._process_new_node(strategy.zpf_lines[-1], stable_node)
    assert len(strategy.zpf_lines) == num_zpf_lines
    assert len(strategy.node_queue.nodes) == 1+num_nodes
    assert strategy.node_queue.nodes[-1] == stable_node

def test_plot_labels():
    assert get_label(v.NP('*')) == 'Phase Fraction'
    assert get_label(v.NP('BCC_A2')) == 'Phase Fraction (BCC_A2)'

    assert get_label(v.X('CR')) == 'X(Cr)'
    assert get_label(v.X('BCC_A2', 'CR')) == 'X(BCC_A2, Cr)'

    assert get_label(v.W('CR')) == 'W(Cr)'
    assert get_label(v.W('BCC_A2', 'CR')) == 'W(BCC_A2, Cr)'

    assert get_label(v.MU('CR')) == 'MU(Cr) (J / mol)'
    # The name of a component that is not a pure element is used as it is
    KCl, Cl2 = v.Component('KCl', {'K': 1, 'CL': 1}), v.Component('Cl2', {'CL': 2})
    assert get_label(v.X('LIQUID', KCl)) == 'X(LIQUID, KCl)'
    assert get_label(v.MU(Cl2)) == 'MU(Cl2) (J / mol)'
    # The abbreviated notation in pint converts J/mol/K to J/K/mol. This
    # seems to be some internal canonical ordering
    # While this is still correct, I do not like it
    # TODO: check if there is a way to override the default canonical
    # ordering in pint so that mol comes before K
    assert get_label('CPM') == 'Heat Capacity (J / K / mol)'
    assert get_label(v.T) == 'Temperature (K)'
    assert get_label(v.P) == 'Pressure (Pa)'

    # A string argument that doesn't have built in units will just return the string
    assert get_label('Custom Prop') == 'Custom Prop'

@select_database("crtiv_ghosh.tdb")
def test_primitive_representation(load_database):
    """
    Tests that str and repr of Point and Node show the necessary information to describe each object
    """
    dbf = load_database()
    strategy = StepStrategy(dbf, ["CR", "VA"], ["BCC_A2", "LIQUID"], conditions={v.T: (2150, 2250, 10), v.P: 101325, v.N: 1})
    strategy.do_map()

    node_str_keywords = ['Fixed CS', 'Free CS', 'Conditions', 'Chem_pot', 'Axis']
    node_repr_keywords = ['Node', 'global_conditions', 'chemical_potentials',
                          '_fixed_composition_sets', '_free_composition_sets', 'parent',
                          'axis_var', 'axis_direction', 'exit_hint'
                          ]
    point_str_keywords = ['Fixed CS', 'Free CS', 'Conditions', 'Chem_pot']
    point_repr_keywords = ['Point', 'global_conditions', 'chemical_potentials',
                           '_fixed_composition_sets', '_free_composition_sets'
                           ]
    zpf_line_str_keywords = ['points', 'Fixed phases', 'Free phases', 'Start', 'End']
    zpf_line_repr_keywords = [
        'points',
        'Point',
        'Node',
        'status',
        'axis_var',
        'axis_direction',
        'current_delta'
    ]

    # First point in the first zpf line should be a node
    zpf_line = strategy.zpf_lines[0]
    zpf_line_str = str(zpf_line)
    zpf_line_repr = repr(zpf_line)
    print(zpf_line_str)
    print(zpf_line_repr)

    for keyword in zpf_line_str_keywords:
        assert keyword in zpf_line_str
    for keyword in zpf_line_repr_keywords:
        assert keyword in zpf_line_repr


    assert isinstance(zpf_line.points[0], Node)
    node_str = str(zpf_line.points[0])
    node_repr = repr(zpf_line.points[0])

    for keyword in node_str_keywords:
        assert keyword in node_str
    for keyword in node_repr_keywords:
        assert keyword in node_repr

    assert isinstance(zpf_line.points[1], Point)
    point_str = str(zpf_line.points[1])
    point_repr = repr(zpf_line.points[1])

    for keyword in point_str_keywords:
        assert keyword in point_str
    for keyword in point_repr_keywords:
        assert keyword in point_repr

@select_database("Al-Cu-Y.tdb")
def test_issue_638_degenerate_cs_ternary(load_database):
    """
    Checks that a node is not falsely flagged as not being global min
    This can happen if the initial global min check detects a new composition
    set that is the same phase but slightly different DOF to where it is
    below the tolerance required to be detected as a new global min. The fix
    performs an equilibrium between the new CS and the CS in the node that
    has the same phase name to check whether they are the same or if there
    is a miscibility gap

    This is found in issue 638 on the Al-Cu-Y system at 1700K
    """
    temperature = 1700

    dbf = load_database()
    comps = ['AL', 'CU', 'Y', 'VA']
    phases = list(dbf.phases.keys())
    conds = {v.T: temperature, v.P: 101325, v.N: 1, v.X('AL'): (0,1,0.02), v.X('Y'): (0,1,0.02)}
    strat = TielineStrategy(dbf, comps, phases, conds)

    # this starting point should be in ['LIQUID', 'ALCU5Y']
    # first two nodes should be ['LIQUID', 'ALCU5Y', 'AL7CU2Y3'] and ['LIQUID', 'ALCU5Y', 'ALCUY']
    strat.add_nodes_from_conditions({v.T: temperature, v.P: 101325, v.N: 1, v.X('AL'): 0.4, v.X('Y'): 0.1})

    initial_nodes = len(strat.node_queue.nodes)
    # stop until there's 4 nodes or if mapping finished
    while strat.node_queue._current_node_index < (initial_nodes+1):
        if strat.iterate():
            break

    nodes = [set(n.stable_phases) for n in strat.node_queue.nodes]
    assert {'LIQUID', 'ALCU5Y'} in nodes
    assert {'LIQUID', 'ALCU5Y', 'AL7CU2Y3'} in nodes
    assert {'LIQUID', 'ALCU5Y', 'ALCUY'} in nodes

@select_database("AuSn-13Don.tdb")
def test_issue_638_degenerate_cs_binary(load_database):
    """
    Same as test_issue638_degenerate_cs_ternary but for a binary system
    This tests on the AuSn-13Don database which has issues with removing
    the HCP_A3-LIQUID tielines due to being falsly flagged as not global min
    """
    dbf = load_database()
    comps = ['AU', 'SN', 'VA']
    phases = list(dbf.phases.keys())
    conds = {v.T: (400, 1300, 20), v.P: 101325, v.N: 1, v.X('SN'): (0,1,0.02)}
    strat = TielineStrategy(dbf, comps, phases, conds)

    strat.add_nodes_from_conditions({v.T: 650, v.P: 101325, v.N: 1, v.X('SN'): 0.2})
    initial_nodes = len(strat.node_queue.nodes)
    # stop until there's 4 nodes or if mapping finished
    while strat.node_queue._current_node_index < (initial_nodes+1):
        if strat.iterate():
            break

    nodes = [set(n.stable_phases) for n in strat.node_queue.nodes]
    assert {'LIQUID', 'HCP_A3', 'AUSN_B81'} in nodes

def test_mapping_runs_just_in_time_on_data_retrieval():
    """
    Data retrieval maps just in time, and again after starting points are added
    """
    # Miscibility gap in a single phase (critical temperature ~1200 K), so little code is compiled
    TDB = """
    ELEMENT A BLANK 0 0 0 !
    ELEMENT B BLANK 0 0 0 !
    TYPE_DEFINITION % SEQ * !
    PHASE LIQUID % 1 1 !
    CONSTITUENT LIQUID :A,B: !
    PARAMETER G(LIQUID,A,B;0) 1 20000; 10000 N !
    """
    dbf = Database(TDB)
    # Each starting point maps one short ZPF line to a temperature limit
    conds = {v.P: 101325, v.N: 1, v.T: (895, 905, 10), v.X("B"): (0, 1, 0.05)}
    strategy = TielineStrategy(dbf, ["A", "B"], ["LIQUID"], conds)
    # LIQUID+LIQUID#2. Having a starting point skips the automatic starting point search
    assert strategy.add_nodes_from_conditions({v.T: 900, v.P: 101325, v.N: 1, v.X("B"): 0.3}, Direction.POSITIVE)

    # No do_map() before the first retrieval
    tieline_data = strategy.get_tieline_data(v.X("B"), v.T)
    assert len(tieline_data) == 1
    assert strategy._mapping_complete

    strategy.get_tieline_data(v.X("B"), v.T)
    assert len(strategy.zpf_lines) == 1

    added = strategy.add_nodes_from_conditions({v.T: 900, v.P: 101325, v.N: 1, v.X("B"): 0.3}, Direction.NEGATIVE)
    assert added
    assert not strategy._mapping_complete
    tieline_data = strategy.get_tieline_data(v.X("B"), v.T)
    assert strategy._mapping_complete
    assert len(tieline_data) == 2

def test_mapping_stopped_by_max_iter_finishes_on_data_retrieval():
    """
    Data retrieval finishes a do_map stopped by max_iter
    """
    # Miscibility gap in a single phase (critical temperature ~1200 K), so little code is compiled
    TDB = """
    ELEMENT A BLANK 0 0 0 !
    ELEMENT B BLANK 0 0 0 !
    TYPE_DEFINITION % SEQ * !
    PHASE LIQUID % 1 1 !
    CONSTITUENT LIQUID :A,B: !
    PARAMETER G(LIQUID,A,B;0) 1 20000; 10000 N !
    """
    dbf = Database(TDB)
    # The starting point maps one short ZPF line to a temperature limit
    conds = {v.P: 101325, v.N: 1, v.T: (895, 905, 10), v.X("B"): (0, 1, 0.05)}
    strategy = TielineStrategy(dbf, ["A", "B"], ["LIQUID"], conds)
    # LIQUID+LIQUID#2
    assert strategy.add_nodes_from_conditions({v.T: 900, v.P: 101325, v.N: 1, v.X("B"): 0.3}, Direction.POSITIVE)

    # The first iteration only finds the exit of the starting point
    strategy.do_map(max_iter=1)
    assert not strategy._mapping_complete
    assert len(strategy.zpf_lines) == 0

    tieline_data = strategy.get_tieline_data(v.X("B"), v.T)
    assert strategy._mapping_complete
    assert len(tieline_data) == 1

def test_data_retrieval_leaves_shared_axis_variable_unchanged():
    """
    Phase-local data retrieval does not make the cached axis variable, shared by all strategies, a phase wildcard
    """
    # Ideal solution with a line compound that is stable below ~605 K
    dbf = Database("""
    ELEMENT A   VACUUM                    0 0 0!
    ELEMENT B   VACUUM                    0 0 0!

    PHASE ALPHA % 1 1 !
    CONSTITUENT ALPHA :A,B: !

    PHASE AB % 2 1 1 !
    CONSTITUENT AB :A:B: !
    PARAMETER G(AB,A:B;0) 1 -10000+5*T; 6000 N !
    """)
    comps, phases = ["A", "B"], ["ALPHA", "AB"]
    tieline = TielineStrategy(dbf, comps, phases, {v.P: 101325, v.N: 1, v.T: (445, 455, 10), v.X("B"): (0, 1, 0.05)})
    # A strategy only picks up a stray X(*,B) if it was created before the axis variable was changed
    steps = [StepStrategy(dbf, comps, phases, {v.P: 101325, v.N: 1, v.T: 450, v.X("B"): (0, 0.1, 0.05)}) for _ in range(2)]
    assert tieline.axis_vars[1] is steps[0].axis_vars[0] is steps[1].axis_vars[0]
    # Start from a single ALPHA + AB tie-line instead of searching the axis limits for starting points
    tieline.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 450, v.X("B"): 0.3})

    tieline.get_tieline_data(v.X("B"), v.T)
    tieline.get_tieline_data(v.T, v.X("B"))
    tieline.get_invariant_data(v.X("B"), v.T)
    tieline.get_invariant_data(v.T, v.X("B"))
    assert len(tieline.zpf_lines) > 0
    # A stray X(*,B) condition used to make this fail with nonzero degrees of freedom
    steps[0].do_map()
    assert len(steps[0].zpf_lines) > 0

    steps[0].get_data(v.X("B"), v.NP("*"))
    steps[0].get_data(v.NP("*"), v.X("B"))
    steps[1].do_map()
    assert len(steps[1].zpf_lines) > 0


@select_database("AlTe-19Shi.tdb")
def test_degenerate_tieline_rejected_above_congruent_melting(load_database):
    """
    The AL2TE3_BETA+LIQUID tie-line is degenerate just above the congruent melting point (~1138.7 K)
    """
    from pycalphad.mapping.zpf_equilibrium import update_equilibrium_with_new_conditions
    from pycalphad.mapping.zpf_checks import _degenerate_zero_width_tieline
    import pycalphad.mapping.utils as map_utils

    dbf = load_database()
    comps = ["AL", "TE", "VA"]
    phases = list(dbf.phases.keys())

    pt = point_from_equilibrium(dbf, comps, phases, {v.P: 101325, v.N: 1, v.T: 1100, v.X("TE"): 0.61})
    assert set(pt.stable_phases) == {"AL2TE3_BETA", "LIQUID"}
    beta = [cs for cs in pt.stable_composition_sets if cs.phase_record.phase_name == "AL2TE3_BETA"][0]
    liquid = [cs for cs in pt.stable_composition_sets if cs.phase_record.phase_name == "LIQUID"][0]
    zpf_point = map_utils._generate_point_with_fixed_cs(pt, beta, liquid)

    conds = copy.deepcopy(zpf_point.global_conditions)
    conds[v.T] = 1135
    below_results = update_equilibrium_with_new_conditions(zpf_point, conds, [v.X("TE")])
    assert below_results is not None
    assert not _degenerate_zero_width_tieline(below_results[0].stable_composition_sets)

    conds = copy.deepcopy(below_results[0].global_conditions)
    conds[v.T] = 1140
    above_results = update_equilibrium_with_new_conditions(below_results[0], conds, [v.X("TE")])
    # No liquid is in equilibrium with AL2TE3_BETA above its melting point, so the solve fails or ends at zero width
    assert above_results is None or _degenerate_zero_width_tieline(above_results[0].stable_composition_sets)

def test_unary_pt_mapping_not_flagged_as_degenerate():
    """
    A univariant line in a unary P-T diagram is mapped across the diagram, not ended as a degenerate zero-width tie-line
    """
    # ALPHA and BETA (both pure A) coexist along T = 1000 K + 1e-7 K/Pa * P
    dbf = Database("""
    ELEMENT A BLANK 0 0 0 !
    TYPE_DEFINITION % SEQ * !
    PHASE ALPHA % 1 1 !
    CONSTITUENT ALPHA :A: !
    PHASE BETA % 1 1 !
    CONSTITUENT BETA :A: !
    PARAMETER G(ALPHA,A;0) 1 0; 6000 N !
    PARAMETER G(BETA,A;0) 1 1000-T+1E-7*P; 6000 N !
    """)
    comps, phases = ["A"], ["ALPHA", "BETA"]
    strategy = TielineStrategy(dbf, comps, phases, {v.N: 1, v.T: (900, 1300, 50), v.P: (0, 2e9, 2e8)})
    # Starting point: the ALPHA -> BETA transition at 1000 K, found by stepping in T along the P = 0 edge,
    # as the automatic starting point search does
    step = StepStrategy(dbf, comps, phases, {v.N: 1, v.P: 0, v.T: (900, 1300, 50)}, models=strategy.models, phase_record_factory=strategy.phase_records)
    step.do_map()
    strategy.add_starting_points_from_step(step)
    strategy.do_map()

    # Every point on the line has a zero-width tie-line, but the line must still be followed from P = 0 to the P = 2 GPa limit
    zpf_lines = [zpf_line for zpf_line in strategy.zpf_lines if set(zpf_line.stable_phases) == {"ALPHA", "BETA"}]
    assert len(zpf_lines) > 0, "No ALPHA+BETA line was mapped"
    P = np.concatenate([zpf_line.get_var_list(v.P) for zpf_line in zpf_lines])
    T = np.concatenate([zpf_line.get_var_list(v.T) for zpf_line in zpf_lines])
    assert np.max(P) == pytest.approx(2e9), "ALPHA+BETA line was ended before reaching P = 2 GPa"
    np.testing.assert_allclose(T, 1000 + 1e-7*P, atol=1e-3)

@select_database("cumg.tdb")
def test_no_degenerate_edge_pinned_zpf_lines(load_database):
    """
    The Mg-rich HCP_A3+LIQUID boundary ends at the melting point of Mg instead of following the pure Mg edge above it
    """
    dbf = load_database()
    conds = {v.P: 101325, v.N: 1, v.T: (850, 1100, 20), v.X("MG"): (0.9, 1, 0.05)}
    strategy = TielineStrategy(dbf, ["CU", "MG", "VA"], ["HCP_A3", "LIQUID"], conds)
    # The automatic starting point of this boundary, on the 850 K edge
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 850, v.X("MG"): 0.95})
    strategy.do_map()

    zpf_lines = [zl for zl in strategy.zpf_lines if set(zl.stable_phases) == {"HCP_A3", "LIQUID"}]
    T = np.concatenate([zl.get_var_list(v.T) for zl in zpf_lines])
    x_liq = np.concatenate([zl.get_var_list(v.X("LIQUID", "MG")) for zl in zpf_lines])
    # The liquidus is mapped from the starting point up to the melting point of Mg (923 K)
    below_melting = T < 923
    assert np.min(x_liq[below_melting]) < 0.93
    assert np.max(x_liq[below_melting]) > 0.99
    # Above it, the tie-line collapses to zero width at x(MG)=1, which ends the line within a step or two
    # instead of following the pure Mg edge up to the T limit (1100 K)
    assert np.max(T) < 923 + 2 * 20

def test_circular_loop_check_normalizes_axes():
    """
    A liquidus back at its starting temperature after a congruent minimum (e.g. Ba-Ca) is not ended as a loop
    """
    # A melts at 1000 K and B at 1200 K, and the BCC interaction gives a congruent minimum near 890 K
    dbf = Database("""
    ELEMENT A BLANK 0 0 0 !
    ELEMENT B BLANK 0 0 0 !
    PHASE LIQUID % 1 1 !
    CONSTITUENT LIQUID :A,B: !
    PARAMETER G(LIQUID,A;0) 1 10000-10*T; 6000 N !
    PARAMETER G(LIQUID,B;0) 1 12000-10*T; 6000 N !
    PHASE BCC % 1 1 !
    CONSTITUENT BCC :A,B: !
    PARAMETER L(BCC,A,B;0) 1 8000; 6000 N !
    """)
    strategy = TielineStrategy(dbf, ["A", "B"], ["BCC", "LIQUID"], {v.P: 101325, v.N: 1, v.T: (850, 1250, 20), v.X("B"): (0, 1, 0.05)})
    # Start just below the A melting point, so the liquidus comes back to the starting temperature on the B-rich side
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 990, v.X("B"): 0.02})
    strategy.do_map()

    T = np.concatenate([zpf_line.get_var_list(v.T) for zpf_line in strategy.zpf_lines])
    x_liq = np.concatenate([zpf_line.get_var_list(v.X("LIQUID", "B")) for zpf_line in strategy.zpf_lines])
    assert np.min(T) < 900
    # In raw units, the 20 K steps swamped the mole fraction distance and the liquidus was ended as a loop near 1000 K
    assert np.max(x_liq) > 0.95

@select_database("GaLa-11Idb.tdb")
def test_narrow_field_from_coarse_edge_step_map(load_database):
    """
    The narrow La BCC window (1134-1194 K) is mapped from an edge step map whose coarse step goes past the window
    """
    from pycalphad.mapping.primitives import MIN_COMPOSITION
    dbf = load_database()
    # La side of Ga-La. FCC_A1 is needed for the metastable node that the edge step map lands on
    phases = ["LIQUID", "BCC_A2", "FCC_A1"]
    conds = {v.P: 101325, v.N: 1, v.T: (1100, 1250, 20), v.X("LA"): (0.9, 1, 0.05)}
    strategy = TielineStrategy(dbf, ["GA", "LA", "VA"], phases, conds)
    # Step map of the automatic starting point search along the x(LA)=1 edge of the full Ga-La map (300-4000 K).
    # The coarse step of the step map (dT = 185 K) crosses the BCC window to a metastable FCC_A1+LIQUID node, so the
    # step map steps again with smaller steps and finds the BCC_A2+LIQUID node
    step_conds = {v.P: 101325, v.N: 1, v.T: (300, 4000, 185), v.X("LA"): 1 - MIN_COMPOSITION}
    step = StepStrategy(dbf, ["GA", "LA", "VA"], phases, step_conds, models=strategy.models, phase_record_factory=strategy.phase_records)
    step.do_map()
    bcc_liquid_nodes = [node for node in step.node_queue.nodes if sorted(node.stable_phases) == ["BCC_A2", "LIQUID"]]
    assert len(bcc_liquid_nodes) == 1 and bcc_liquid_nodes[0].parent is not None

    strategy.add_starting_points_from_step(step)
    strategy.do_map()

    for zpf_line in strategy.zpf_lines:
        if sorted(zpf_line.stable_phases) == ["BCC_A2", "LIQUID"]:
            Ts = zpf_line.get_var_list(v.T)
            if np.min(Ts) < 1160 and np.max(Ts) > 1190:
                break
    else:
        assert False, "No BCC_A2+LIQUID ZPF line mapped inside the La BCC window (1134-1194 K)"

@select_database("AuCu-98Sun-LB.tdb")
def test_automatic_starting_points_for_every_merged_field(load_database):
    """
    Each field of a step zpf line gets a starting point (Au-rich fcc+Au3Cu at 300 K)
    """
    dbf = load_database()
    # Au-rich half of Au-Cu. The fcc-based phases (fcc, Au3Cu, AuCu, ...) are all FCC_4SL
    conds = {v.P: 101325, v.N: 1, v.T: (300, 540, 20), v.X("CU"): (0, 0.5, 0.05)}
    strategy = TielineStrategy(dbf, ["AU", "CU", "VA"], ["FCC_4SL"], conds)
    # Step map along the T = 300 K edge. It starts in the middle of its range, in the Au3Cu+AuCu field, and its
    # 0.05 steps cross the narrow Au3Cu field (x(CU) = 0.237-0.280), where the composition sets change their ordering,
    # into the fcc+Au3Cu field
    step_conds = {v.P: 101325, v.N: 1, v.T: 300, v.X("CU"): (0.2, 0.52, 0.05)}
    step = StepStrategy(dbf, ["AU", "CU", "VA"], ["FCC_4SL"], step_conds, models=strategy.models, phase_record_factory=strategy.phase_records)
    step.do_map()
    assert any(len(zpf_line.stable_phases) == 2 and np.min(zpf_line.get_var_list(v.X("CU"))) < 0.237
               for zpf_line in step.zpf_lines)

    strategy.add_starting_points_from_step(step)
    # One starting point in each direction per field, labeled by the Au-rich end of its tie-line
    starting_points = sorted((round(min(cs.X[1] for cs in node.stable_composition_sets), 3), node.axis_direction.value)
                             for node in strategy.node_queue.nodes)
    assert starting_points == [(0.078, -1), (0.078, 1), (0.28, -1), (0.28, 1)], (
        "Each field merged into the step zpf line should get one starting point in each direction, "
        "including the Au-rich fcc+Au3Cu field (x(CU) = 0.078-0.237)"
    )

    strategy.do_map()
    for zpf_line in strategy.zpf_lines:
        xs = zpf_line.get_var_list(v.X("CU"))
        if np.min(xs) < 0.15 and np.max(xs) > 0.20:
            break
    else:
        assert False, "Au-rich fcc+Au3Cu field (x(CU)~0.08-0.24) was never mapped"

@select_database("CrTa-93Dup-LB.tdb")
def test_starting_point_dedup_distinguishes_twin_fields(load_database):
    """
    BCC_A2+C15_LAVES fields on both sides of the C15_LAVES compound (Cr2Ta) are mapped from their 300 K starting points

    The starting point of the Cr-rich field is a fraction of a step from the mapped line of the Ta-rich field at the
    C15_LAVES composition, but it is on another tie-line, so it is not already mapped
    """
    dbf = load_database()
    comps, phases = ["CR", "TA", "VA"], ["BCC_A2", "C15_LAVES"]
    conds = {v.P: 101325, v.N: 1, v.T: (300, 340, 20), v.X("TA"): (0, 1, 0.05)}
    strategy = TielineStrategy(dbf, comps, phases, conds)
    # Step map along the 300 K edge from x(TA) = 0.5, like the automatic starting point search over the whole edge,
    # with the same starting points: first the Ta-rich field at x(TA) = 0.5, then the Cr-rich field at x(TA) = 0.3325
    step_conds = {v.P: 101325, v.N: 1, v.T: 300, v.X("TA"): (0.3, 0.7, 0.05)}
    step = StepStrategy(dbf, comps, phases, step_conds, models=strategy.models, phase_record_factory=strategy.phase_records)
    step.do_map()
    strategy.add_starting_points_from_step(step)
    strategy.do_map()

    # The two fields differ in the composition of BCC_A2: x(TA) ~ 0 in the Cr-rich field and ~ 1 in the Ta-rich field
    mapped_fields = []
    for zpf_line in strategy.zpf_lines:
        Ts = zpf_line.get_var_list(v.T)
        if sorted(zpf_line.stable_phases) == ["BCC_A2", "C15_LAVES"] and np.min(Ts) < 301 and np.max(Ts) > 339:
            mapped_fields.append("Ta-rich" if np.mean(zpf_line.get_var_list(v.X("BCC_A2", "TA"))) > 0.5 else "Cr-rich")
    assert sorted(mapped_fields) == ["Cr-rich", "Ta-rich"], (
        f"Each BCC_A2+C15_LAVES field should be mapped once over 300-340 K, got {mapped_fields}"
    )

def test_starting_point_coverage_semantics():
    """
    A mapped zpf line covers its interior in both directions and its start only in the direction it was mapped

    So both directions of a starting point in the middle of a boundary are mapped, and starting points at the start
    of a mapped line (heading the same way) or inside it do not map it again
    """
    from pycalphad.mapping.primitives import MIN_COMPOSITION
    # BCC_A2 and C15_LAVES of CrTa-93Dup-LB.tdb, with the pure-element references dropped
    # (they are linear in composition, so the phase boundaries are unchanged)
    dbf = Database("""
    ELEMENT VA VACUUM 0 0 0 !
    ELEMENT CR BCC_A2 51.996 4050.0 23.5429 !
    ELEMENT TA BCC_A2 180.9479 5681.872 41.4718 !
    TYPE_DEFINITION % SEQ * !
    TYPE_DEFINITION B GES AMEND_PHASE_DESCRIPTION @ MAGNETIC -1 0.4 !

    PHASE BCC_A2 %B 2 1 3 !
    CONSTITUENT BCC_A2 :CR,TA:VA: !
    PARAMETER G(BCC_A2,CR:VA;0) 298.15 0; 6000 N !
    PARAMETER G(BCC_A2,TA:VA;0) 298.15 0; 6000 N !
    PARAMETER TC(BCC_A2,CR:VA;0) 298.15 -311.5; 6000 N !
    PARAMETER BMAGN(BCC_A2,CR:VA;0) 298.15 -0.008; 6000 N !
    PARAMETER L(BCC_A2,CR,TA:VA;0) 298.15 46800-11.4*T; 6000 N !
    PARAMETER L(BCC_A2,CR,TA:VA;1) 298.15 37200-17.3*T; 6000 N !
    PARAMETER L(BCC_A2,CR,TA:VA;2) 298.15 16200-5.4*T; 6000 N !

    PHASE C15_LAVES % 2 2 1 !
    CONSTITUENT C15_LAVES :CR,TA:CR,TA: !
    PARAMETER G(C15_LAVES,CR:CR;0) 298.15 15000; 6000 N !
    PARAMETER G(C15_LAVES,TA:TA;0) 298.15 15000; 6000 N !
    PARAMETER G(C15_LAVES,CR:TA;0) 298.15 -26850+0.69*T; 6000 N !
    PARAMETER G(C15_LAVES,TA:CR;0) 298.15 56850-0.69*T; 6000 N !
    PARAMETER L(C15_LAVES,CR,TA:CR;0) 298.15 270000-90*T; 6000 N !
    PARAMETER L(C15_LAVES,CR,TA:TA;0) 298.15 270000-90*T; 6000 N !
    PARAMETER L(C15_LAVES,CR:CR,TA;0) 298.15 117000-39*T; 6000 N !
    PARAMETER L(C15_LAVES,TA:CR,TA;0) 298.15 117000-39*T; 6000 N !
    """)
    comps, phases = ["CR", "TA", "VA"], ["BCC_A2", "C15_LAVES"]
    conds = {v.P: 101325, v.N: 1, v.T: (800, 900, 20), v.X("TA"): (0, 1, 0.05)}
    strategy = TielineStrategy(dbf, comps, phases, conds)
    # Step map along the x(TA) = 0 edge, as the automatic starting point search does. Its starting point is where
    # C15_LAVES precipitates from Cr-rich BCC_A2 (849 K), in the middle of the solvus, which goes on to lower x(TA)
    # below 849 K and to higher x(TA) above
    edge_conds = {v.P: 101325, v.N: 1, v.T: (800, 900, 5), v.X("TA"): MIN_COMPOSITION}
    edge_step = StepStrategy(dbf, comps, phases, edge_conds, models=strategy.models, phase_record_factory=strategy.phase_records)
    edge_step.do_map()
    strategy.add_starting_points_from_step(edge_step)
    strategy.do_map()

    # The line mapped up from 849 K has its first points a fraction of a step above the starting point, but it does
    # not cover the other direction, which maps the solvus down to 800 K
    Ts = np.concatenate([zpf_line.get_var_list(v.T) for zpf_line in strategy.zpf_lines])
    assert np.min(Ts) < 810 and np.max(Ts) > 890, (
        f"The solvus should be mapped from 849 K up to 900 K and down to 800 K, got {np.min(Ts):.0f}-{np.max(Ts):.0f} K"
    )
    num_lines = len(strategy.zpf_lines)

    # The same starting points again, each at the start of the line it mapped and heading the same way
    strategy.add_starting_points_from_step(edge_step)
    strategy.do_map()
    assert len(strategy.zpf_lines) == num_lines, "Starting points at the start of mapped lines mapped them again"

    # A starting point inside the line above 849 K, from a step map across the Cr-rich BCC_A2+C15_LAVES field at 870 K
    field_conds = {v.P: 101325, v.N: 1, v.T: 870, v.X("TA"): (0.05, 0.3, 0.05)}
    field_step = StepStrategy(dbf, comps, phases, field_conds, models=strategy.models, phase_record_factory=strategy.phase_records)
    field_step.do_map()
    strategy.add_starting_points_from_step(field_step)
    strategy.do_map()
    assert len(strategy.zpf_lines) == num_lines, "A starting point inside a mapped line mapped it again"

@select_database("CaMg-06Zho.tdb")
def test_no_duplicate_boundary_remapping(load_database):
    """
    A recovery starting point on a tie-line of the mapped CAMG2_C14+FCC_A1 boundary does not map it again
    """
    from pycalphad.mapping.primitives import MIN_COMPOSITION
    dbf = load_database()
    conds = {v.P: 101325, v.N: 1, v.T: (670, 700, 20), v.X("MG"): (0, 1, 0.05)}
    strategy = TielineStrategy(dbf, ["CA", "MG", "VA"], ["CAMG2_C14", "FCC_A1"], conds)
    # Automatic starting points on the boundary: one at the T edge, and a recovery node of the x(MG)=0 edge
    # step map at an off-grid temperature. Mapped line points have FCC_A1 at zero amount, so their global
    # composition is at the CAMG2_C14 end of the tie-line and the recovery node's is at the FCC_A1 end
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 670, v.X("MG"): 0.3})
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 691.243, v.X("MG"): MIN_COMPOSITION})
    for node in strategy.node_queue.nodes:
        assert sorted(node.stable_phases) == ["CAMG2_C14", "FCC_A1"]
    strategy.do_map()

    assert len(strategy.zpf_lines) == 1, f"CAMG2_C14+FCC_A1 mapped {len(strategy.zpf_lines)} times"
    Ts = [np.squeeze(pt.get_property(v.T)) for pt in strategy.zpf_lines[0].points]
    assert np.min(Ts) < 671 and np.max(Ts) > 699

def test_no_remapping_from_start_of_mapped_line():
    """
    An exit at the start of a mapped zpf line, heading the same way, does not map it again
    """
    from pycalphad.mapping.primitives import ExitHint
    # Miscibility gap, so that both composition sets are the same phase as in the FCC_4SL+FCC_4SL boundaries of Au-Cu
    dbf = Database("""
    ELEMENT A BLANK 0 0 0 !
    ELEMENT B BLANK 0 0 0 !
    PHASE ALPHA % 1 1 !
    CONSTITUENT ALPHA :A,B: !
    PARAMETER G(ALPHA,A,B;0) 1 20000; 6000 N !
    """)
    conds = {v.P: 101325, v.N: 1, v.T: (800, 820, 20), v.X("B"): (0, 1, 0.05)}
    strategy = TielineStrategy(dbf, ["A", "B"], ["ALPHA"], conds)
    # The same node found twice by mapping (like an invariant reached from both boundaries ending there), each
    # with an exit on the same tie-line, from which the boundary only rises since 800 K is the axis limit
    for x in [0.3, 0.6]:
        point = point_from_equilibrium(dbf, strategy.components, strategy.phases, {v.P: 101325, v.N: 1, v.T: 800, v.X("B"): x},
                                       models=strategy.models, phase_record_factory=strategy.phase_records)
        strategy.node_queue.add_node(strategy._create_node_from_point(point, None, None, None, ExitHint.NORMAL), True)
    strategy.do_map()
    assert len(strategy.zpf_lines) == 1, f"Boundary mapped {len(strategy.zpf_lines)} times"

@select_database("CrV-92Lee-LB.tdb")
def test_degenerate_check_does_not_veto_narrow_lens(load_database):
    """
    The narrow Cr-V melting lens is mapped from the pure Cr melting point
    """
    from pycalphad.mapping.primitives import MIN_COMPOSITION

    dbf = load_database()
    comps, phases = ["CR", "V", "VA"], ["BCC_A2", "LIQUID"]
    # With an x(V) step of 0.0002, the first step from the Cr edge (a tenth of a step) lands where the
    # lens is ~3e-8 wide, which is narrower than the degenerate tie-line tolerance
    conds = {v.P: 101325, v.N: 1, v.T: (300, 4000, 20), v.X("V"): (0, 0.001, 0.0002)}
    strategy = TielineStrategy(dbf, comps, phases, conds)

    # Starting point at the Cr melting point from the x(V)=0 edge step map, as in the automatic starting point search
    step = StepStrategy(dbf, comps, phases, {v.P: 101325, v.N: 1, v.T: (300, 4000, 185), v.X("V"): MIN_COMPOSITION},
                        models=strategy.models, phase_record_factory=strategy.phase_records)
    step.do_map()
    strategy.add_starting_points_from_step(step)
    strategy.do_map()

    for zpf_line in strategy.zpf_lines:
        if sorted(zpf_line.stable_phases) == ["BCC_A2", "LIQUID"]:
            xs = zpf_line.get_var_list(v.X("V"))
            if np.min(xs) < 1e-5 and np.max(xs) > 0.0009:
                break
    else:
        assert False, "BCC_A2+LIQUID melting lens was not mapped away from the Cr edge"

@select_database("CrPt-98Spe-LB.tdb")
def test_degenerate_check_does_not_end_line_at_congruent_extremum(load_database):
    """
    The Cr-Pt fcc liquidus is mapped through its congruent maximum (~2058 K, x(PT)~0.78)
    """
    dbf = load_database()
    # Only the phases of the boundary, since the others are not stable near the maximum
    phases = ["FCC_A1", "LIQUID"]
    # With an x(PT) step of 0.0005, one step lands within 2.5e-4 of the maximum, where the tie-line is only
    # a few 1e-6 wide. The line used to be ended there as a degenerate zero-width tie-line
    conds = {v.P: 101325, v.N: 1, v.T: (1700, 2200, 10), v.X("PT"): (0.765, 0.785, 0.0005)}
    strategy = TielineStrategy(dbf, ["CR", "PT", "VA"], phases, conds)
    # Start on the boundary on the Cr side of the maximum and map towards Pt
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 2057.8, v.X("PT"): 0.7675}, Direction.POSITIVE)
    strategy.do_map()

    for zpf_line in strategy.zpf_lines:
        if sorted(zpf_line.stable_phases) == ["FCC_A1", "LIQUID"]:
            xs = zpf_line.get_var_list(v.X("PT"))
            if np.min(xs) < 0.77 and np.max(xs) > 0.78:
                break
    else:
        assert False, "FCC_A1+LIQUID liquidus was not mapped past the congruent maximum to the Pt side"

@select_database("AuCu-98Sun-LB.tdb")
def test_ordered_configuration_of_stable_composition_set_ends_zpf_line(load_database):
    """
    The Au3Cu+AuCu boundary ends at the 525 K A1+Au3Cu+AuCu invariant instead of continuing as A1+AuCu
    """
    dbf = load_database()
    conds = {v.P: 101325, v.N: 1, v.T: (518, 530, 2), v.X("CU"): (0.30, 0.44, 0.02)}
    strategy = TielineStrategy(dbf, ["AU", "CU", "VA"], ["FCC_4SL"], conds)
    # Above the invariant, A1 at the composition of the Au3Cu composition set is lower in energy, and both are local minima
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 521, v.X("CU"): 0.37}, Direction.POSITIVE)
    strategy.do_map()

    invariant_T = [float(np.ravel(inv.data[0].y)[0]) for inv in strategy.get_invariant_data(v.X("CU"), v.T)]
    assert any(abs(T - 524.7) < 0.5 for T in invariant_T), f"No invariant at 524.7 K, got {invariant_T}"

@select_database("alnipt.tdb")
def test_zpf_line_from_saddle_point_configuration_reaches_invariant(load_database):
    """
    The Ni-Pt L12+L10 boundary at 840 K is mapped up to the 850 K L12+A1+L10 invariant
    """
    dbf = load_database()
    conds = {v.P: 101325, v.N: 1, v.T: (840, 870, 5), v.X("PT"): (0.38, 0.44, 0.005)}
    strategy = TielineStrategy(dbf, ["NI", "PT", "VA"], ["FCC_L12"], conds)
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 840, v.X("PT"): 0.40}, Direction.POSITIVE)
    strategy.do_map()

    invariant_T = [float(np.ravel(inv.data[0].y)[0]) for inv in strategy.get_invariant_data(v.X("PT"), v.T)]
    assert any(abs(T - 850.3) < 0.5 for T in invariant_T), f"No invariant at 850.3 K, got {invariant_T}"

@select_database("Al-Cu-Y.tdb")
def test_issue_662_phase_boundary_loop(load_database):
    T = 2260
    dbf = load_database()
    comps = ['AL', 'CU', 'Y', 'VA']
    phases = list(dbf.phases.keys())
    conds = {v.T: T, v.P: 101325, v.N: 1, v.X('AL'): (0,1,0.015), v.X('Y'): (0,1,0.015)}
    strat = TielineStrategy(dbf, comps, phases, conds)
    strat.add_nodes_from_conditions({v.T: T, v.P: 101325, v.N: 1, v.X('AL'): 0.33, v.X('Y'): 0.33})

    # this is pretty much the loop in strat.do_map()
    # the conditions we set here should be 90 iterations
    # so mapping does not finish by 200 iterations, then something would be wrong
    strat.do_map(200)
    zpf_finished = strat.zpf_lines[-1].status != ZPFState.NOT_FINISHED
    no_more_exits = strat._exit_index >= len(strat._exits)
    no_more_nodes = strat.node_queue.size() == 0
    assert zpf_finished
    assert no_more_exits
    assert no_more_nodes

    # should only have zpf lines for liquid-AlCuY
    # there should be one zpf line: mapped in one direction from the node we manually add,
    # it goes around the whole loop, so the other direction is already mapped
    assert len(strat.zpf_lines) == 1
    for z in strat.zpf_lines:
        assert len(set(z.stable_phases) - {'LIQUID', 'ALCUY'}) == 0

    # this will trigger plotting the zpf line as a point, so just make sure this plots
    # without fail
    plot_ternary(strat, label_nodes=True)

@select_database("Al-Cu-Y.tdb")
def test_exit_on_an_edge_steps_only_into_the_composition_space(load_database):
    "The exit along the ALY + AL2Y3 tie-line on the Al-Y edge at 830 K has no starting point at X(CU) < 0."
    dbf = load_database()
    conds = {v.T: 830, v.P: 101325, v.N: 1, v.X("CU"): (0, 1, 0.02), v.X("Y"): (0, 1, 0.02)}
    strategy = TielineStrategy(dbf, ["AL", "CU", "Y", "VA"], sorted(dbf.phases), conds)
    strategy.add_nodes_from_conditions({v.T: 830, v.P: 101325, v.N: 1, v.X("CU"): 0.05, v.X("Y"): 0.53})
    for _ in range(4):
        strategy.iterate()
    assert ["AL2Y3", "ALCUY", "ALY2"] in [sorted(node.stable_phases) for node in strategy.node_queue.nodes]

def test_starting_points_across_stoichiometric_tielines():
    """
    Exits between two stoichiometric phases add the tie-triangle across the tie-line as a starting point,
    once, and without the crossed tie-lines as exits
    """
    # Al-Cu-Y.tdb phases around AL2Y3+ALCUY+ALY2 at 700 K, with the pure-element references dropped
    # (they are linear in composition, so the tie-triangles are unchanged)
    dbf = Database("""
    ELEMENT VA VACUUM 0 0 0 !
    ELEMENT AL FCC_A1 26.982 4577.3 28.322 !
    ELEMENT CU FCC_A1 63.546 5004.1 33.15 !
    ELEMENT Y HCP_A3 88.906 0 0 !
    TYPE_DEFINITION % SEQ * !

    PHASE ALY % 2 .5 .5 !
    CONSTITUENT ALY :AL:Y: !
    PARAMETER G(ALY,AL:Y;0) 298.15 -54911.9+5.48155*T; 6000 N !

    PHASE AL2Y3 % 2 .4 .6 !
    CONSTITUENT AL2Y3 :AL:Y: !
    PARAMETER G(AL2Y3,AL:Y;0) 298.15 -48406.3+4.82944*T; 6000 N !

    PHASE ALY2 % 2 .33333 .66667 !
    CONSTITUENT ALY2 :AL:Y: !
    PARAMETER G(ALY2,AL:Y;0) 298.15 -44886.6+7.39566*T; 6000 N !

    PHASE ALCUY % 3 .333334 .333333 .333333 !
    CONSTITUENT ALCUY :AL:CU:Y: !
    PARAMETER G(ALCUY,AL:CU:Y;0) 298.15 -60989+2*T; 6000 N !

    PHASE HCP_A3 % 2 1 .5 !
    CONSTITUENT HCP_A3 :AL,CU,Y:VA: !
    PARAMETER G(HCP_A3,AL:VA;0) 298.15 5481-1.8*T; 6000 N !
    PARAMETER G(HCP_A3,CU:VA;0) 298.15 600+0.2*T; 6000 N !
    PARAMETER G(HCP_A3,Y:VA;0) 298.15 0; 6000 N !
    PARAMETER G(HCP_A3,CU,Y:VA;0) 298.15 80*T; 6000 N !
    """)
    conds = {v.T: 700, v.P: 101325, v.N: 1, v.X("CU"): (0, 1, 0.02), v.X("Y"): (0, 1, 0.02)}
    strategy = TielineStrategy(dbf, ["AL", "CU", "Y", "VA"], list(dbf.phases.keys()), conds)
    # ALCUY+ALY2+HCP_A3 and AL2Y3+ALCUY+ALY both neighbor AL2Y3+ALCUY+ALY2
    strategy.add_nodes_from_conditions({v.T: 700, v.P: 101325, v.N: 1, v.X("CU"): 0.05, v.X("Y"): 0.65})
    strategy.add_nodes_from_conditions({v.T: 700, v.P: 101325, v.N: 1, v.X("CU"): 0.05, v.X("Y"): 0.5})
    starting_nodes = list(strategy.node_queue.nodes)
    for node, tieline in zip(starting_nodes, [["ALCUY", "ALY2"], ["AL2Y3", "ALCUY"]]):
        exit_point = next(e for e in strategy._find_exits_from_node(node)[0] if sorted(e.stable_phases) == tieline)
        # No zpf line can start along the tie-line, so the tie-triangle across it is added as a starting point instead
        assert strategy._determine_start_direction(node, exit_point, None) is None

    # Reached across both tie-lines, but added once
    new_nodes = strategy.node_queue.nodes[len(starting_nodes):]
    assert [sorted(n.stable_phases) for n in new_nodes] == [["AL2Y3", "ALCUY", "ALY2"]]
    # Neither crossed tie-line is an exit of the new node
    assert [sorted(e.stable_phases) for e in strategy._find_exits_from_node(new_nodes[0])[0]] == [["AL2Y3", "ALY2"]]

@select_database("alzn_mey.tdb")
def test_step_strategy_get_data_respects_display_units_for_state_and_model_properties(load_database):
    dbf = load_database()
    strategy = StepStrategy(dbf, ["AL", "VA"], ["FCC_A1", "LIQUID"], conditions={v.T: (920, 940, 5), v.P: 101325, v.N: 1})
    strategy.do_map()

    gm_mass = as_property("GM")["J/g"]
    data = strategy.get_data(v.T["degC"], gm_mass, global_y=True, set_nan_to_zero=False)
    assert len(data.data) == 1 and data.data[0].phase == "SYSTEM"

    expected_x = []
    expected_y = []
    for zpf_line in strategy.zpf_lines:
        for point in zpf_line.points:
            expected_x.append(point.get_property(v.T) - 273.15)
            expected_y.append(to_display_units(point.get_property(gm_mass), point.stable_composition_sets, gm_mass))
    expected_x = np.asarray(expected_x)
    expected_y = np.asarray(expected_y)
    argsort = np.argsort(expected_x)

    np.testing.assert_allclose(data.data[0].x, expected_x[argsort])
    np.testing.assert_allclose(data.data[0].y, expected_y[argsort])

@select_database("pbsn.tdb")
def test_step_strategy_get_data_computes_mass_fraction(load_database):
    dbf = load_database()
    strategy = StepStrategy(dbf, ["PB", "SN", "VA"], ["FCC_A1", "LIQUID"], conditions={v.T: (500, 520, 10), v.X("SN"): 0.5, v.P: 101325, v.N: 1})
    strategy.do_map()

    data = strategy.get_data(v.X("SN"), v.W("SN"), global_x=True, global_y=True, set_nan_to_zero=False)
    assert len(data.data) == 1 and data.data[0].phase == "SYSTEM"

    x_sn = data.data[0].x
    w_sn = data.data[0].y
    pb_mass = dbf.refstates["PB"]["mass"]
    sn_mass = dbf.refstates["SN"]["mass"]
    expected_w_sn = x_sn*sn_mass / (x_sn*sn_mass + (1 - x_sn)*pb_mass)

    np.testing.assert_allclose(w_sn, expected_w_sn)
    assert np.nanmax(np.abs(w_sn - x_sn)) > 1e-3

@select_database("alzn_mey.tdb")
def test_strategy_plotting_respects_units(load_database):
    """Test that giving state variables with units to ZPFLine.get_var_list converts units appropriately"""

    dbf = load_database()
    strategy = StepStrategy(dbf, ["AL", "VA"], ["FCC_A1", "LIQUID"], conditions={v.T: (920, 940, 1), v.P: 101325, v.N: 1})
    strategy.do_map()

    # we should have found a line ending at a node, extract that here
    node_zpf_lines = [zl for zl in strategy.zpf_lines if zl.status == ZPFState.NEW_NODE_FOUND]
    assert len(node_zpf_lines) == 1
    node_zpf_line = node_zpf_lines[0]
    np.testing.assert_allclose(node_zpf_line.get_var_list(_get_phase_specific_variable(None, v.T))[-1], 933.600, atol=1e-3)  # value in Kelvin
    np.testing.assert_allclose(node_zpf_line.get_var_list(_get_phase_specific_variable(None, v.T["celsius"]))[-1], 933.600 - 273.15, atol=1e-3)  # value in Celsius
    np.testing.assert_allclose(node_zpf_line.get_var_list(_get_phase_specific_variable(None, v.T["degC"]))[-1], 933.600 - 273.15, atol=1e-3)  # value in Celsius

def test_mapping_custom_models():
    dbf = Database("""
    ELEMENT A A 1 1 1 !
    ELEMENT B B 1 1 1 !

    TYPE_DEFINITION % SEQ * !
    DEFINE_SYSTEM_DEFAULT VA !

    PHASE S %  1 1.0 !
    CONSTITUENT S :A,B: !

    PHASE M %  1 1.0 !
    CONSTITUENT M :A,B: !
    """)

    def make_custom_model(gibbs_function):
        class CustomModel(Model):
            contributions = [("custom", "custom_gibbs")]

            def build_phase(self, dbe):
                super(CustomModel, self).build_phase(dbe)

            def custom_gibbs(self, dbe):
                tmp = sorted(list(dbe.species)) # guarantee order to be [A, B]
                xs = [v.SiteFraction(self.phase_name, 0, s) for s in tmp]
                return gibbs_function(xs, v.T)

        return CustomModel

    def custom_energy_1(x, T):
        return (x[0]-0.1)**2 + (x[1]-0.9)**2 + T
    def custom_energy_2(x, T):
        return (x[0]-0.9)**2 + (x[1]-0.1)**2 + 0.99*T
    # exact phase boundaries for the above energies
    def exact_sm(T):
        return (0.1-0.003125*T)
    def exact_ms(T):
        return (0.9-0.003125*T)

    ens = [custom_energy_1, custom_energy_2]
    phases = ["S", "M"]
    comps = ["A", "B"]
    models = { k: make_custom_model(v)(dbf, comps, k) for k,v  in zip(phases, ens)}
    conds = {v.N : 1, v.P : 1e5, v.T : (0, 10, 1), v.X("A") : (0, 1, 0.05) }
    binary = TielineStrategy(dbf,  comps, phases, conditions=conds, models=models)
    binary.do_map()
    assert len(binary.zpf_lines) > 0 # without the fix passing in models this will be empty for the dummy DB
    for tl in binary.get_tieline_data(v.X("A"), v.T):
        T = tl["S"].y
        # error is mostly O(1e-11), though some O(1e-10) occur -> set tolerance above this
        np.testing.assert_allclose([tl["S"].x, tl["M"].x], [exact_sm(T), exact_ms(T)], atol=1e-9, rtol=1e-9)
        # diff from machine precision probably via search/solver tolerances


def _invariant_temperatures(strategy):
    "Temperature and sorted phases of every node with three composition sets."
    return [(float(np.squeeze(node.get_property(v.T))), sorted(node.stable_phases))
            for node in strategy.node_queue.nodes if len(node.stable_composition_sets) == 3]


@select_database("AlCo-13Ste.tdb")
def test_node_where_fixed_composition_set_crosses_its_miscibility_gap(load_database):
    """
    Al-Co B2+fcc down to the monotectoid at 1137.93 K, where fcc splits. Below the monotectoid the fcc of the boundary
    is the other fcc. The step that crosses the monotectoid ends on that fcc, 0.02 in x(CO) from the line.
    """
    dbf = load_database()
    conds = {v.P: 1e5, v.N: 1, v.T: (1100, 1200, 5), v.X("CO"): (0.5, 1, 0.01)}
    strategy = TielineStrategy(dbf, ["AL", "CO", "VA"], ["B2_BCC", "FCC_A1"], conds)
    strategy.add_nodes_from_conditions({v.P: 1e5, v.N: 1, v.T: 1160, v.X("CO"): 0.8}, Direction.NEGATIVE)
    strategy.do_map()
    invariants = _invariant_temperatures(strategy)
    assert len(invariants) == 1 and invariants[0][1] == ["B2_BCC", "FCC_A1", "FCC_A1"]
    np.testing.assert_allclose(invariants[0][0], 1137.932, atol=1e-2)


@select_database("AmPu-93Oga.tdb")
def test_node_just_before_the_end_of_a_region(load_database):
    """
    Am-Pu bcc+fcc ends at pure Pu at 754.9 K, 0.2 K below the invariant with tetragonal Pu (755.10 K). Steps beyond
    the end have no equilibrium, so the steps are halved until one step lands between the two temperatures.
    """
    dbf = load_database()
    conds = {v.P: 1e5, v.N: 1, v.T: (740, 770, 5), v.X("PU"): (0.98, 1, 0.01)}
    strategy = TielineStrategy(dbf, ["AM", "PU", "VA"], ["BCC_A2", "FCC_A1", "TETRAGONAL_A6"], conds)
    # From 759.3 K no step of the usual sizes (0.5 K and up) ends between the two temperatures
    strategy.add_nodes_from_conditions({v.P: 1e5, v.N: 1, v.T: 759.3, v.X("PU"): 0.9935}, Direction.NEGATIVE)
    strategy.do_map()
    invariants = _invariant_temperatures(strategy)
    assert len(invariants) == 1 and invariants[0][1] == ["BCC_A2", "FCC_A1", "TETRAGONAL_A6"]
    np.testing.assert_allclose(invariants[0][0], 755.102, atol=1e-2)


@select_database("ao2_b2o3_fictitious.tdb")
def test_pseudobinary_of_an_oxide_join(load_database):
    """
    The AO2-B2O3 join as a binary of its oxides at a prescribed MU(O2) has the eutectic of the two solid solutions at
    1415.2 K and no line with the gas (gh-438). With X(O2) = 0 in place of MU(O2), the tie-lines of the gas leave the
    plane of the axes, and TielineStrategy raises.
    """
    dbf = load_database()
    AO2, B2O3, O2 = v.Component("AO2", {"A": 1, "O": 2}), v.Component("B2O3", {"B": 2, "O": 3}), v.Component("O2", {"O": 2})
    components, phases = [AO2, B2O3, O2, "VA"], ["GAS", "LIQUID", "ALPHA", "BETA"]
    conds = {v.P: 1e5, v.N: 1, v.T: (1300, 1500, 10), v.X(B2O3): (0, 1, 0.02)}
    with pytest.raises(ValueError):
        TielineStrategy(dbf, components, phases, {**conds, v.X(O2): 0})
    strategy = TielineStrategy(dbf, components, phases, {**conds, v.MU(O2): -600000})
    strategy.add_nodes_from_conditions({v.P: 1e5, v.N: 1, v.T: 1350, v.X(B2O3): 0.5, v.MU(O2): -600000}, Direction.POSITIVE)
    strategy.do_map()
    invariants = [node for node in strategy.node_queue.nodes if len(node.stable_composition_sets) == 3]
    assert len(invariants) == 1 and sorted(invariants[0].stable_phases) == ["ALPHA", "BETA", "LIQUID"]
    np.testing.assert_allclose(invariants[0].get_property(v.T), 1415.2, atol=0.1)
    np.testing.assert_allclose(invariants[0].get_property(v.X("LIQUID", B2O3)), 0.6736, atol=1e-3)
    assert {phase for line in strategy.zpf_lines for phase in line.fixed_phases + line.free_phases} == {"ALPHA", "BETA", "LIQUID"}


@select_database("ao2_b2o3_fictitious.tdb")
def test_isopleth_at_a_prescribed_chemical_potential(load_database):
    dbf = load_database()
    AO2, B2O3, O2 = v.Component("AO2", {"A": 1, "O": 2}), v.Component("B2O3", {"B": 2, "O": 3}), v.Component("O2", {"O": 2})
    conds = {v.P: 1e5, v.N: 1, v.T: (1300, 1500, 10), v.X(B2O3): (0, 1, 0.02), v.MU(O2): -600000}
    strategy = IsoplethStrategy(dbf, [AO2, B2O3, O2, "VA"], ["GAS", "LIQUID", "ALPHA", "BETA"], conds)
    invariants = strategy.get_invariant_data(v.X(B2O3), v.T)
    assert len(invariants) == 1
    np.testing.assert_allclose(sorted(invariants[0].x), [0.0148, 0.6736, 0.9852], atol=1e-3)
    np.testing.assert_allclose(invariants[0].y, 1415.2, atol=0.1)


@select_database("KLiNdCl.tdb")
def test_pseudoternary_of_a_salt(load_database):
    """
    In a section of three chlorides at a prescribed MU(CL2), the dependent component is KCl, which has no condition, not
    the first component by name.
    """
    dbf = load_database()
    KCL, LICL, NDCL3, CL2 = (v.Component(name, constituents) for name, constituents in (
        ("KCL", {"K": 1, "CL": 1}), ("LICL", {"LI": 1, "CL": 1}), ("NDCL3", {"ND": 1, "CL": 3}), ("CL2", {"CL": 2})))
    conds = {v.T: 800, v.P: 1e5, v.N: 1, v.X(LICL): (0, 1, 0.1), v.X(NDCL3): (0, 1, 0.1), v.MU(CL2): -400000}
    strategy = TielineStrategy(dbf, [KCL, LICL, NDCL3, CL2, "VA"], ["IONIC_LIQUID", "K2NDCL5", "K3NDCL6"], conds)
    strategy.do_map()
    invariants = [node for node in strategy.node_queue.nodes if len(node.stable_composition_sets) == 3]
    assert len(invariants) > 0 and all(sorted(node.stable_phases) == ["IONIC_LIQUID", "K2NDCL5", "K3NDCL6"] for node in invariants)
    liquid = [v.X("IONIC_LIQUID", component) for component in (LICL, NDCL3)]
    np.testing.assert_allclose([invariants[0].get_property(x) for x in liquid], [0.2964, 0.1628], atol=1e-3)


@select_database("alzn_mey.tdb")
def test_zpf_line_ends_on_the_axis_limit(load_database):
    """
    A step that would cross an axis limit goes to the limit, and the zpf line ends at the limit. The zpf line failed
    above the limit.
    """
    dbf = load_database()
    conds = {v.P: 101325, v.N: 1, v.T: (500, 600, 10), v.X("ZN"): (0, 1, 0.01)}
    strategy = TielineStrategy(dbf, ["AL", "ZN", "VA"], ["FCC_A1", "HCP_A3"], conds)
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 541.3, v.X("ZN"): 0.5}, Direction.NEGATIVE)
    strategy.do_map()
    assert [zpf_line.status for zpf_line in strategy.zpf_lines] == [ZPFState.REACHED_LIMIT]
    assert strategy.zpf_lines[0].points[-1].global_conditions[v.T] == 500


@select_database("CrNi-24Per.tdb")
def test_composition_set_of_a_zpf_line_is_the_near_one_at_its_node(load_database):
    """
    The step map of Cr-Ni at 300 K steps from fcc at x(NI) = 0.90 into the fcc miscibility gap (0.9054 to 0.9958), past
    its spinodal. The node that is solved from that point had the fcc of the line at the far end of the gap and the
    added fcc at the near end, so the line of one fcc continued to 0.9958 and the map had no two-phase field.
    """
    dbf = load_database()
    conds = {v.P: 1e5, v.N: 1, v.T: 300, v.X("NI"): (0, 1, 0.05)}
    step = StepStrategy(dbf, ["CR", "NI", "VA"], ["BCC_A2", "FCC_A1"], conds)
    step.do_map()
    fcc_ends = [zpf_line.points[-1].get_property(v.X("NI")) for zpf_line in step.zpf_lines if zpf_line.stable_phases == ["FCC_A1"]]
    np.testing.assert_allclose(min(fcc_ends), 0.9054, atol=1e-3)


@select_database("CrNi-24Per.tdb")
def test_node_where_a_composition_set_leaves_is_solved_from_the_last_point(load_database):
    """
    The step map of Cr-Ni at 300 K has two fcc from x(NI) = 0.9054 to 0.9958. The step past 0.9958 leaves the fcc
    without amount at the composition of the other fcc, and two equal composition sets give no node.
    """
    dbf = load_database()
    conds = {v.P: 1e5, v.N: 1, v.T: 300, v.X("NI"): (0, 1, 0.05)}
    step = StepStrategy(dbf, ["CR", "NI", "VA"], ["BCC_A2", "FCC_A1"], conds)
    step.do_map()
    gap = [zpf_line for zpf_line in step.zpf_lines if zpf_line.stable_phases == ["FCC_A1", "FCC_A1"]]
    assert [zpf_line.status for zpf_line in gap] == [ZPFState.NEW_NODE_FOUND]
    np.testing.assert_allclose([gap[0].points[i].get_property(v.X("NI")) for i in (0, -1)], [0.9054, 0.9958], atol=1e-3)


@select_database("FePt-01Fre-orig.tdb")
def test_composition_sets_of_a_two_phase_zpf_line_of_one_phase_are_the_near_ones_at_its_node(load_database):
    """
    In Fe-Pt, L12 (x(PT) = 0.3231), an ordered fcc (0.3771) and L10 (0.3833) meet at 922.07 K. The zpf line of L12 and
    the ordered fcc comes from below, and its step past the node takes the ordered fcc to L10. The node had the zpf line
    end on L10, so the exit of L12 and L10 above the node was taken as mapped, and the map had no L12 + L10 field and no
    node of L12, A1 and L10 at 1070.32 K.
    """
    dbf = load_database()
    conds = {v.P: 101325, v.N: 1, v.T: (900, 1100, 20), v.X("PT"): (0.3, 0.4, 0.05)}
    strategy = TielineStrategy(dbf, ["FE", "PT", "VA"], ["FCC_4SL"], conds)
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 910, v.X("PT"): 0.35}, Direction.POSITIVE)
    strategy.do_map()
    invariants = _invariant_temperatures(strategy)
    np.testing.assert_allclose([temperature for temperature, _ in invariants], [922.07, 1070.32], atol=1e-2)


@select_database("PbZn-03Dav.tdb")
def test_exit_starts_where_its_composition_sets_keep_their_states(load_database):
    """
    Three liquids of Pb-Zn meet at 1059.22 K (x(ZN) = 0.5702, 0.6542, 0.8367), and the liquids at 0.6542 and 0.8367
    coexist above the node up to about 1066.5 K. A step down from the node takes the liquid at 0.6542 to the liquid at
    0.5702. The test of the start direction accepted that step, so the zpf line of the exit went down over the field of
    the liquids at 0.5702 and 0.8367 again, and the map had no field above the node.
    """
    dbf = load_database()
    conds = {v.P: 101325, v.N: 1, v.T: (1000, 1100, 20), v.X("ZN"): (0, 1, 0.05)}
    strategy = TielineStrategy(dbf, ["PB", "ZN", "VA"], ["LIQUID"], conds)
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 1040, v.X("ZN"): 0.7}, Direction.POSITIVE)
    strategy.do_map()
    highest = max(float(np.squeeze(point.get_property(v.T))) for zpf_line in strategy.zpf_lines for point in zpf_line.points)
    np.testing.assert_allclose(highest, 1066.5, atol=0.5)


@select_database("AgY-09Wan.tdb")
def test_exit_goes_where_the_other_composition_set_of_its_node_is_not_stable(load_database):
    """
    Three liquids of Ag-Y are in equilibrium at 4904.8 K (x(Y) = 0.325, 0.756, 0.971). The two fields with the liquid in
    the middle are below that temperature. The starting grid has no point near the minimum of the third liquid, so the
    search did not find the third liquid above the node, and one of the two fields was followed upwards for two points.
    """
    dbf = load_database()
    conds = {v.P: 1e5, v.N: 1, v.T: (4850, 4950, 5), v.X("Y"): (0, 1, 0.01)}
    strategy = TielineStrategy(dbf, ["AG", "Y", "VA"], ["LIQUID"], conds)
    strategy.add_nodes_from_conditions({v.P: 1e5, v.N: 1, v.T: 4930, v.X("Y"): 0.6}, Direction.NEGATIVE)
    strategy.do_map()
    invariants = _invariant_temperatures(strategy)
    assert len(invariants) == 1
    np.testing.assert_allclose(invariants[0][0], 4904.82, atol=1e-2)
    assert sum(zpf_line.points[-1].global_conditions[v.T] == 4850 for zpf_line in strategy.zpf_lines) == 2


@select_database("AlTe-19Shi.tdb")
def test_composition_of_a_point_does_not_make_a_component_absent(load_database):
    """
    Te with Al2Te5 melts at 699.65 K. On the zpf line with Al2Te5 at zero amount, the composition is x(TE) = 1. That
    composition is a point of the line, not a condition that leaves no Al. The global minimum check treated Al as absent
    and did not find the liquid until 12 K above the eutectic, which is too far from the line for a node.
    """
    dbf = load_database()
    conds = {v.P: 1e5, v.N: 1, v.T: (670, 730, 2), v.X("TE"): (0.6, 1, 0.01)}
    strategy = TielineStrategy(dbf, ["AL", "TE", "VA"], ["HEXAGONAL_A8", "AL2TE5", "AL2TE3_ALPHA", "LIQUID"], conds)
    strategy.add_nodes_from_conditions({v.P: 1e5, v.N: 1, v.T: 675, v.X("TE"): 0.85}, Direction.POSITIVE)
    strategy.do_map()
    np.testing.assert_allclose(sorted(T for T, _ in _invariant_temperatures(strategy)), [682.231, 699.648], atol=1e-2)


@select_database("AlNa-06Zha.tdb")
def test_composition_sets_of_one_phase_are_compared_at_a_composition_between_them(load_database):
    """
    Liquid Na with fcc Al meets the Al-rich liquid at 932.27 K. The check whether the Al-rich liquid is a new
    composition set, or the liquid of the line again, solved the two liquids at the composition of the liquid of the
    line, x(NA) = 1, where Al is absent. Both liquids ended as liquid Na, so the Al-rich liquid was not counted and the
    line continued.
    """
    dbf = load_database()
    conds = {v.P: 1e5, v.N: 1, v.T: (900, 960, 5), v.X("NA"): (0, 1, 0.01)}
    strategy = TielineStrategy(dbf, ["AL", "NA", "VA"], ["LIQUID", "FCC_A1"], conds)
    strategy.add_nodes_from_conditions({v.P: 1e5, v.N: 1, v.T: 915, v.X("NA"): 0.5}, Direction.POSITIVE)
    strategy.do_map()
    invariants = _invariant_temperatures(strategy)
    assert len(invariants) == 1 and invariants[0][1] == ["FCC_A1", "LIQUID", "LIQUID"]
    np.testing.assert_allclose(invariants[0][0], 932.274, atol=1e-2)


@select_database("FeRh-09Ohn.tdb")
def test_composition_set_of_a_zpf_line_orders_below_its_ordering_temperature(load_database):
    """
    The Fe-rich B2_BCC + FCC_A1 boundary of Fe-Rh ends at the minimum of FCC_A1 (939.41 K), with ordered B2_BCC. The
    disordered B2_BCC of the line is a saddle point below 943 K, and the line ended at 945 K, where the ordered B2_BCC is
    below the hyperplane.
    """
    dbf = load_database()
    # BCC_A2 is the disordered B2_BCC again, and the database rejects it
    conds = {v.P: 101325, v.N: 1, v.T: (900, 1000, 10), v.X("RH"): (0, 1, 0.05)}
    strategy = TielineStrategy(dbf, ["FE", "RH", "VA"], ["B2_BCC", "FCC_A1"], conds)
    strategy.add_nodes_from_conditions({v.P: 101325, v.N: 1, v.T: 1000, v.X("RH"): 0.15}, Direction.NEGATIVE)
    strategy.do_map()
    # The minimum is from Thermo-Calc 2025b, and the smallest step of the line is 1 K
    assert 939.41 <= np.min(strategy.zpf_lines[0].get_var_list(v.T)) < 940.41


@select_database("Al-Fe_sundman2009.tdb")
def test_step_finds_a_first_order_change_from_a_saddle_point(load_database):
    """
    At 300 K, D03 and B2 BCC_4SL coexist from x(AL) = 0.39372 to 0.40984. A step from B2 over that field ends with the
    B2 at a saddle point above D03. The global minimum check finds the D03 and the node, unless the B2 leaves the saddle
    point at once.
    """
    dbf = load_database()
    conds = {v.T: 300, v.P: 101325, v.N: 1, v.X("AL"): (0.35, 0.5, 0.05)}
    strategy = StepStrategy(dbf, ["AL", "FE", "VA"], ["BCC_4SL"], conds)
    strategy.add_nodes_from_conditions({v.T: 300, v.P: 101325, v.N: 1, v.X("AL"): 0.5}, Direction.NEGATIVE)
    strategy.do_map()
    two_phase = [sorted(cs.X[0] for cs in line.points[0].stable_composition_sets) for line in strategy.zpf_lines
                 if len(line.points[0].stable_composition_sets) == 2]
    # The compositions are from Thermo-Calc 2025b
    np.testing.assert_allclose(two_phase, [[0.393722, 0.409835]], atol=1e-5)


@select_database("FePt-01Fre-orig.tdb")
def test_step_finds_a_first_order_change_that_the_solver_crosses(load_database):
    """
    At 300 K, L12 and A1 FCC_4SL coexist from x(PT) = 0.94843 to 0.96249. The solver takes the L12 of a step over that
    field to A1, so the phases do not change.
    """
    dbf = load_database()
    conds = {v.T: 300, v.P: 101325, v.N: 1, v.X("PT"): (0.9, 1, 0.05)}
    strategy = StepStrategy(dbf, ["FE", "PT", "VA"], ["FCC_4SL"], conds)
    strategy.add_nodes_from_conditions({v.T: 300, v.P: 101325, v.N: 1, v.X("PT"): 0.9}, Direction.POSITIVE)
    strategy.do_map()
    two_phase = [sorted(cs.X[1] for cs in line.points[0].stable_composition_sets) for line in strategy.zpf_lines
                 if len(line.points[0].stable_composition_sets) == 2]
    # The compositions are from Thermo-Calc 2025b
    np.testing.assert_allclose(two_phase, [[0.948429, 0.962495]], atol=1e-5)


@select_database("TiO-17Yan.tdb")
def test_node_is_not_made_from_a_point_that_left_the_zpf_line(load_database):
    """
    The liquid with Ti-rich TiO ends at 1975.32 K, where the other TiO of the miscibility gap forms. The step past that
    temperature has no equilibrium near the line and ends on the liquid with the other TiO, where Ti2O3 is stable. That
    point gave the node of the liquid, TiO and Ti2O3 at 1983.86 K as the end of the line, 0.1 in x(TI) from the last
    point of the line.
    """
    dbf = load_database()
    conds = {v.P: 1e5, v.N: 1, v.T: (1970, 2000, 5), v.X("O"): (0.4, 0.6, 0.01)}
    strategy = TielineStrategy(dbf, ["TI", "O", "VA"], ["ION", "B1_OXIDE", "CORUNDUM_D51"], conds)
    strategy.add_nodes_from_conditions({v.P: 1e5, v.N: 1, v.T: 1997.317, v.X("O"): 0.47}, Direction.NEGATIVE)
    strategy.do_map()
    invariants = sorted(_invariant_temperatures(strategy))
    assert [phases for _, phases in invariants] == [["B1_OXIDE", "B1_OXIDE", "ION"], ["B1_OXIDE", "CORUNDUM_D51", "ION"]]
    np.testing.assert_allclose([T for T, _ in invariants], [1975.322, 1983.864], atol=1e-2)


@select_database("InPd-02Jia-LB.tdb")
def test_node_where_a_composition_set_jumped_is_near_the_zpf_line(load_database):
    """
    The liquid with B2 of In-Pd ends where B2 melts at x(PD) = 1, at 5173.2 K. The step past that point has no
    equilibrium near the line. The node of B2 with the two liquids of the miscibility gap is at 4503.7 K, 670 K away,
    and the map took that node as the end of the line, because the node is near the point where the step ended.
    """
    dbf = load_database()
    conds = {v.P: 1e5, v.N: 1, v.T: (4450, 5250, 5), v.X("PD"): (0, 1, 0.01)}
    strategy = TielineStrategy(dbf, ["IN", "PD", "VA"], ["LIQUID", "INPD_B2"], conds)
    strategy.add_nodes_from_conditions({v.P: 1e5, v.N: 1, v.T: 5170, v.X("PD"): 0.9999}, Direction.POSITIVE)
    strategy.do_map()
    assert len(_invariant_temperatures(strategy)) == 0
    assert [zpf_line.points[-1].global_conditions[v.T] > 5170 for zpf_line in strategy.zpf_lines] == [True]


@select_database("LaO-23Nak.tdb")
def test_transition_at_one_temperature_has_one_node_with_the_liquid(load_database):
    """
    H and X of La2O3 have one model, and their energies differ by a function of T. They transform at 2382.84 K at all
    compositions, so their zpf line is a step along x(O) at that temperature, from the node with the gas to the node
    with the liquid. The steps of T on that line are rounding error. The solver took them for steps across a jump of
    the energies and stopped with the liquid off the hyperplane, so the line ended on a second node with the liquid.
    """
    dbf = load_database()
    conds = {v.P: 1e5, v.N: 1, v.T: (2340, 2420, 5), v.X("O"): (0.45, 1, 0.01)}
    strategy = TielineStrategy(dbf, ["LA", "O", "VA"], ["GAS", "ION", "H_LA2O3", "X_LA2O3"], conds)
    strategy.add_nodes_from_conditions({v.P: 1e5, v.N: 1, v.T: 2360, v.X("O"): 0.8}, Direction.POSITIVE)
    strategy.do_map()
    nodes = [node for node in strategy.node_queue.nodes if "ION" in node.stable_phases]
    assert len(nodes) == 1 and sorted(nodes[0].stable_phases) == ["H_LA2O3", "ION", "X_LA2O3"]
    x_oxygen = sorted(cs.X[1] for cs in nodes[0].stable_composition_sets)
    np.testing.assert_allclose(x_oxygen, [0.526234, 0.588023, 0.588023], atol=1e-5)


@select_database("alzn_mey.tdb")
def test_miscibility_gap_zpf_line_ends_at_critical_point(load_database):
    """
    The fcc miscibility gap of Al-Zn is mapped to its critical point (625.7 K), and the zpf line does not continue down
    the other side of the gap
    """
    dbf = load_database()
    strategy = TielineStrategy(dbf, ["AL", "ZN", "VA"], ["FCC_A1"], {v.N: 1, v.P: 101325, v.T: (500, 700, 10), v.X("ZN"): (0, 1, 0.02)})
    strategy.add_nodes_from_conditions({v.N: 1, v.P: 101325, v.T: 550, v.X("ZN"): 0.4})
    strategy.do_map()
    Ts = [zpf_line.get_var_list(v.T) for zpf_line in strategy.zpf_lines]
    assert max(np.max(T) for T in Ts) > 625
    # The two composition sets change sides past the critical point, so T has a maximum inside the line if the line
    # continues
    assert all(np.argmax(T) in (0, len(T) - 1) for T in Ts)


@select_database("KLiNdCl.tdb")
def test_isopleth_lines_from_invariants_that_cross_the_axis_limits(load_database):
    """
    The section from the LiCl-KCl eutectic to NdCl3 has invariants at 627.8 K and 670.0 K, which the step maps along the
    axis limits find first. The zpf lines that leave the invariants inside the axis limits are mapped, each one time,
    for example the two sides of the narrow HALITE + K2NDCL5 field up to its tip near 722 K.
    """
    dbf = load_database()
    KCL, LICL, NDCL3, CL2 = (v.Component(name, constituents) for name, constituents in (
        ("KCL", {"K": 1, "CL": 1}), ("LICL", {"LI": 1, "CL": 1}), ("NDCL3", {"ND": 1, "CL": 3}), ("CL2", {"CL": 2})))
    eutectic = as_property(v.X(LICL) - 1.45098*v.X(KCL))
    conds = {v.P: 1e5, v.N: 1, v.T: (600, 850, 10), v.X(NDCL3): (0, 0.5, 0.02), eutectic: 0, v.MU(CL2): -400000}
    strategy = IsoplethStrategy(dbf, [KCL, LICL, NDCL3, CL2, "VA"], ["IONIC_LIQUID", "HALITE", "K2NDCL5", "RECL3"], conds)
    strategy.do_map()

    def ends_of_lines(fixed_phase, *free_phases):
        lines = [np.column_stack([zpf_line.get_var_list(v.T), zpf_line.get_var_list(v.X(NDCL3))])[[0, -1]] for zpf_line in strategy.zpf_lines
                 if zpf_line.fixed_phases == [fixed_phase] and sorted(zpf_line.free_phases) == sorted(free_phases)]
        return np.moveaxis(sorted(sorted(ends.tolist()) for ends in lines), -1, 0)
    T, x = ends_of_lines("IONIC_LIQUID", "HALITE", "K2NDCL5")
    np.testing.assert_allclose(T, [[627.8, 722], [670.0, 722]], atol=1)
    np.testing.assert_allclose(x, [[0.1628, 0.1685], [0.1693, 0.1685]], atol=5e-4)
    T, x = ends_of_lines("RECL3", "IONIC_LIQUID", "K2NDCL5")
    np.testing.assert_allclose(T, [[670.0, 694.2]], atol=0.1)
    np.testing.assert_allclose(x, [[0.3189, 0.3647]], atol=5e-4)

    # The 670.0 K invariant goes to NdCl3, but the map has no zpf lines past the axis limit
    assert max(np.max(zpf_line.get_var_list(v.X(NDCL3))) for zpf_line in strategy.zpf_lines) < 0.51

    # The ends of the invariants are on the section, in mole fractions and in mass fractions
    x, w = [{(round(float(y), 1), round(float(x), 4)) for data in strategy.get_invariant_data(var, v.T) for x, y in zip(data.x, data.y)}
            for var in (v.X(NDCL3), v.W(NDCL3))]
    assert x == {(627.8, 0.0), (627.8, 0.009), (627.8, 0.1628), (670.0, 0.1693), (670.0, 0.3189), (670.0, 1.0)}
    assert w == {(627.8, 0.0), (627.8, 0.0393), (627.8, 0.4674), (670.0, 0.4792), (670.0, 0.6788), (670.0, 1.0)}


@select_database("KLiNdCl.tdb")
def test_isopleth_zpf_line_does_not_jump_to_a_node_past_its_highest_temperature(load_database):
    """
    The boundary of IONIC_LIQUID + HALITE where K2NDCL5 appears is nearly flat below its highest temperature near 717 K.
    A step in T from X(LICL) = 0.97 goes past that temperature, to the node at X(LICL) = 0.54. The zpf line has the points
    between.
    """
    dbf = load_database()
    KCL, LICL, NDCL3, CL2 = (v.Component(name, constituents) for name, constituents in (
        ("KCL", {"K": 1, "CL": 1}), ("LICL", {"LI": 1, "CL": 1}), ("NDCL3", {"ND": 1, "CL": 3}), ("CL2", {"CL": 2})))
    conds = {v.P: 1e5, v.N: 1, v.T: (616, 740, 5), v.X(LICL): (0.4, 1, 0.025), as_property(v.X(KCL) - 1.4093*v.X(NDCL3)): 0, v.MU(CL2): -400000}
    strategy = IsoplethStrategy(dbf, [KCL, LICL, NDCL3, CL2, "VA"], ["IONIC_LIQUID", "HALITE", "K2NDCL5", "RECL3"], conds)
    strategy.do_map()
    x, = [zpf_line.get_var_list(v.X(LICL)) for zpf_line in strategy.zpf_lines if zpf_line.fixed_phases == ["K2NDCL5"] and sorted(zpf_line.free_phases) == ["HALITE", "IONIC_LIQUID"]]
    np.testing.assert_allclose([min(x), max(x)], [0.5415, 0.9982], atol=1e-3)
    assert np.max(np.abs(np.diff(x))) < 0.03


@select_database("Al-Cu-Y.tdb")
def test_step_does_not_go_back_to_the_node_where_its_zpf_line_starts(load_database):
    """
    AL2Y + AL7CU2Y3 + LIQUID is stable between two nodes, at W(AL) = 0.424, where AL7CU2Y3 has no amount, and 0.370, where
    the liquid has no amount. A step over the nodes at 0.370 and 0.367 leads to AL2Y + LIQUID. The node without AL7CU2Y3
    is the first node, so the step must be smaller to find the second node.
    """
    dbf = load_database()
    conds = {v.P: 101325, v.N: 1, v.T: 1650, v.W("CU"): 0.017, v.W("AL"): (0, 0.98, 0.025)}
    strategy = StepStrategy(dbf, ["AL", "CU", "Y"], ["LIQUID", "AL2Y", "AL7CU2Y3"], conds)
    strategy.do_map()
    ends = [zpf_line.get_var_list(v.W("AL"))[[0, -1]] for zpf_line in strategy.zpf_lines if sorted(zpf_line.stable_phases) == ["AL2Y", "AL7CU2Y3", "LIQUID"]]
    np.testing.assert_allclose(ends, [[0.4242, 0.3695]], atol=1e-3)
    assert min(np.min(zpf_line.get_var_list(v.W("AL"))) for zpf_line in strategy.zpf_lines) < 1e-5


@select_database("crtiv_ghosh.tdb")
def test_isopleth_zpf_line_continues_past_plait_point(load_database):
    """
    The isopleth at X(V) = 0.34 goes through the bcc miscibility gap of Cr-Ti-V, and the map starts from one boundary
    point. Near the top of the gap, the free bcc passes the fixed bcc at a plait point, and the zpf line continues down
    the other side of the gap to 600 K.
    """
    dbf = load_database()
    comps = ["CR", "TI", "V", "VA"]
    conds = {v.N: 1, v.P: 101325, v.T: (600, 1100, 10), v.X("V"): 0.34, v.X("TI"): (0, 0.66, 0.02)}
    strategy = IsoplethStrategy(dbf, comps, ["BCC_A2"], conds)
    step = StepStrategy(dbf, comps, ["BCC_A2"], {**conds, v.X("TI"): 0.1}, models=strategy.models, phase_record_factory=strategy.phase_records)
    step.do_map()
    strategy.add_starting_points_from_step(step)
    strategy.do_map()
    ends = sorted(zpf_line.get_var_list(v.X("TI"))[-1] for zpf_line in strategy.zpf_lines if zpf_line.get_var_list(v.T)[-1] == 600)
    np.testing.assert_allclose(ends, [0.0667466, 0.602055], atol=1e-6)


@select_database("Cr-Fe-Ni_shallow_bcc.tdb")
def test_isopleth_zpf_line_continues_past_tip_of_three_phase_region(load_database):
    """
    In the isopleth at X(NI) = 0.15, the bcc + bcc + bcc region ends at a tip near 358.7 K, where the fixed bcc passes a
    free bcc. The zpf line from the boundary at X(CR) = 0.7 continues over the tip and down the other boundary to 300 K.
    """
    dbf = load_database()
    comps = ["CR", "FE", "NI", "VA"]
    conds = {v.N: 1, v.P: 101325, v.T: (300, 380, 10), v.X("NI"): 0.15, v.X("CR"): (0.5, 0.85, 0.01)}
    strategy = IsoplethStrategy(dbf, comps, ["BCC_A2"], conds)
    step = StepStrategy(dbf, comps, ["BCC_A2"], {**conds, v.X("CR"): 0.7}, models=strategy.models, phase_record_factory=strategy.phase_records)
    step.do_map()
    strategy.add_starting_points_from_step(step)
    strategy.do_map()
    end = max((zpf_line.get_var_list(v.X("CR"))[-1], zpf_line.get_var_list(v.T)[-1]) for zpf_line in strategy.zpf_lines)
    np.testing.assert_allclose(end, [0.830196, 300], atol=1e-6)


@select_database("Al-Cu-Y.tdb")
def test_component_at_zero_stays_absent(load_database):
    """
    Al-Cu in Al-Cu-Y at X(Y) = 0 has the fcc + fcc + liquid node of the Al-Cu binary (785.5418 K). The conditions of the
    points had X(Y) = 1e-14 from the site fractions at their lower limit, so the solver met a dilute Y in place of an
    absent Y, and the map had two more nodes, one of them 0.0056 K lower.
    """
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: (700, 1000, 20), v.X("CU"): (0, 0.4, 0.02), v.X("Y"): 0}
    strategy = TielineStrategy(dbf, ["AL", "CU", "Y", "VA"], ["LIQUID", "FCC_A1"], conds)
    strategy.do_map()
    invariants = _invariant_temperatures(strategy)
    assert len(invariants) == 1
    np.testing.assert_allclose(invariants[0][0], 785.5418, atol=1e-4)


@select_database("Al-Cu-Y.tdb")
def test_step_through_invariant_with_component_at_zero(load_database):
    """
    A step of Al-25Cu in Al-Cu-Y at X(Y) = 0 passes the fcc + theta + liquid eutectic of Al-Cu (820.606 K), where the
    fcc + theta region starts. The eutectic is an invariant node, because the absent Y does not count in the phase rule.
    """
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: (800, 860, 5), v.X("CU"): 0.25, v.X("Y"): 0}
    strategy = StepStrategy(dbf, ["AL", "CU", "Y", "VA"], ["LIQUID", "FCC_A1", "ALCU_THETA"], conds)
    strategy.do_map()
    fcc_theta = [zpf_line for zpf_line in strategy.zpf_lines if sorted(zpf_line.stable_phases) == ["ALCU_THETA", "FCC_A1"]]
    np.testing.assert_allclose(np.max(fcc_theta[0].get_var_list(v.T)), 820.606, atol=1e-3)


@select_database("alzn_mey.tdb")
def test_size_of_the_system_by_mass_or_by_moles_of_a_component(load_database):
    dbf = load_database()
    phases = ["LIQUID", "FCC_A1", "HCP_A3"]
    tieline = TielineStrategy(dbf, ["AL", "ZN", "VA"], phases, {v.P: 101325, v.B: 30, v.T: (500, 700, 20), v.X("ZN"): (0, 1, 0.02)})
    tieline.do_map()
    np.testing.assert_allclose(sorted(T for T, _ in _invariant_temperatures(tieline)), [550.388, 654.009], atol=1e-3)
    step = StepStrategy(dbf, ["AL", "ZN", "VA"], phases, {v.P: 101325, v.Moles("AL"): 1, v.T: (500, 700, 10), v.X("ZN"): 0.6})
    step.do_map()
    nodes = [node for node in step.node_queue.nodes if node.parent is not None]
    np.testing.assert_allclose(sorted(float(np.squeeze(node.get_property(v.T))) for node in nodes), [550.388, 557.047, 677.133], atol=1e-3)


@select_database("femns.tdb")
def test_composition_sets_of_a_step_keep_their_state_where_no_node_is_found(load_database):
    """
    Where a composition set changes its state continuously, there is no node, and the zpf line continues from the
    composition sets of the step with their amounts (Fe-Mn-S at 1473 K).
    """
    dbf = load_database()
    strategy = TielineStrategy(dbf, ["FE", "MN", "S", "VA"], sorted(dbf.phases),
                               {v.T: 1473, v.P: 101325, v.N: 1, v.X("MN"): (0, 1, 0.02), v.X("S"): (0, 1, 0.02)})
    strategy.do_map()
    assert all(sum(cs.NP for cs in point.stable_composition_sets) > 0
               for zpf_line in strategy.zpf_lines for point in zpf_line.points)


@select_database("CrFeNb_Jacob2016.tdb")
def test_liquidus_projection_and_isotherm(load_database):
    """
    Liquidus projection around the L + BCC + C14 + C15 invariant of Cr-Fe-Nb (1866.7 K) and the liquidus isotherm above
    the invariant. Each map is mapped when its data is read, without do_map.
    """
    dbf = load_database()
    comps = ["CR", "FE", "NB", "VA"]
    phases = ["LIQUID", "BCC_A2", "LAVES_C14", "LAVES_C15"]
    conds = {v.N: 1, v.P: 101325, v.T: (1860, 1905, 15), v.X("FE"): (0, 0.1, 0.02), v.X("NB"): (0.14, 0.2, 0.02)}
    projection = LiquidusStrategy(dbf, comps, phases, conds)
    # The projection starts from the L + BCC + C15 eutectic of Cr-Nb on the x(FE)=0 face
    invariants = projection.get_invariant_data(v.X("FE"), v.T, include_faces=True)
    assert [sorted(invariant.phases) for invariant in invariants] == [["BCC_A2", "LAVES_C14", "LAVES_C15", "LIQUID"], ["BCC_A2", "LAVES_C15", "LIQUID"]]
    assert np.isclose(invariants[0].y[0], 1866.7, atol=0.5)

    isotherm = LiquidusStrategy(dbf, comps, phases, {**conds, v.T: 1875}, models=projection.models, phase_record_factory=projection.phase_records)
    isotherm.add_starting_points_from_map(projection)
    assert sorted(sorted(data.phases) for data in isotherm.get_tieline_data(v.X("FE"), v.X("NB"))) == [["BCC_A2", "LIQUID"], ["LAVES_C14", "LIQUID"], ["LAVES_C15", "LIQUID"]]
    # The C15 liquidus at 1875 K only runs between the L + BCC + C15 and L + C14 + C15 monovariant lines
    c15_liquidus = [zpf_line for zpf_line in isotherm.zpf_lines if "LAVES_C15" in zpf_line.stable_phases][0]
    assert c15_liquidus.status == ZPFState.NEW_NODE_FOUND

def test_liquidus_strategy_monotectic():
    """
    The liquidus of the A-B edge with a liquid miscibility gap has the L1 + L2 + fcc(A) monotectic (981.1 K) and the
    L2 + fcc(A) + fcc(B) eutectic (892.6 K)
    """
    dbf = Database(MISCIBILITY_GAPS_TDB)
    # The A-B face of a liquidus projection of A-B-C
    strategy = LiquidusStrategy(dbf, ["A", "B", "C"], ["LIQUID", "FCC_A1"], {v.N: 1, v.P: 101325, v.T: (850, 1100, 10), v.X("B"): (0, 1, 0.01), v.X("C"): 0})
    strategy.do_map()
    # fcc(A) liquidus on both sides of the miscibility gap, fcc(B) liquidus and the boundary of the miscibility gap
    assert sorted(zpf_line.stable_phases_with_multiplicity for zpf_line in strategy.zpf_lines) == [["FCC_A1", "LIQUID"]] * 3 + [["LIQUID", "LIQUID#2"]]
    # The eutectic is found once, even though the liquidus lines on both sides reach the eutectic
    invariants = sorted((invariant.phases, invariant.y[0]) for invariant in strategy.get_invariant_data(v.X("B"), v.T))
    assert [phases for phases, _ in invariants] == [["FCC_A1", "FCC_A1#2", "LIQUID"], ["FCC_A1", "LIQUID", "LIQUID#2"]]
    assert np.allclose([T for _, T in invariants], [892.6, 981.1], atol=0.5)

@select_database("cuo.tdb")
def test_liquidus_strategy_line_from_melting_point(load_database):
    """
    The Cu liquidus starts at the melting point of Cu, without a line to the oxide-rich liquid above it (Cu-O)
    """
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: (1340, 1370, 10), v.X("O"): (0, 0.02, 0.01)}
    strategy = LiquidusStrategy(dbf, ["CU", "O", "VA"], ["IONIC_LIQ", "FCC_A1", "CU2O"], conds, liquid_phase_name="IONIC_LIQ")
    strategy.do_map()
    # Above the melting point, the liquid with fcc at zero amount can only be the oxide-rich liquid (x(O) ~ 0.28)
    assert len(strategy.zpf_lines) == 1
    assert np.max(strategy.zpf_lines[0].get_var_list(v.T)) < 1358

def test_liquidus_projection_with_miscibility_gaps():
    """
    Liquidus projection lines from the L1 + L2 + fcc(A) + fcc(C) invariant, with miscibility gaps in the liquid (A-B) and in fcc (A-C, B-C)
    """
    dbf = Database(MISCIBILITY_GAPS_TDB)
    strategy = LiquidusStrategy(dbf, ["A", "B", "C"], ["LIQUID", "FCC_A1"], {v.N: 1, v.P: 101325, v.T: (590, 700, 10), v.X("B"): (0, 1, 0.01), v.X("C"): (0, 1, 0.01)})
    # On the monotectic line L1 + L2 + fcc(A), above the invariant at 592.3 K
    strategy.add_nodes_from_conditions({v.N: 1, v.P: 101325, v.T: 600, v.X("B"): 0.2, v.X("C"): 0.29})
    strategy.do_map()
    invariants = strategy.get_invariant_data(v.X("B"), v.T)
    assert [sorted(invariant.phases) for invariant in invariants] == [["FCC_A1", "FCC_A1#2", "LIQUID", "LIQUID#2"]]
    assert np.isclose(invariants[0].y[0], 592.3, atol=0.5)
    T_ranges = [(sorted(zpf_line.stable_phases), np.min(zpf_line.get_var_list(v.T)), np.max(zpf_line.get_var_list(v.T))) for zpf_line in strategy.zpf_lines]
    # L1 + fcc(A) + fcc(C) goes up to the A-C eutectic (601.4 K), and L1 + L2 + fcc(C) up to the critical point of the liquids (678 K)
    assert any(phases == ["FCC_A1", "FCC_A1", "LIQUID"] and T_min < 593 and T_max > 601 for phases, T_min, T_max in T_ranges)
    assert any(phases == ["FCC_A1", "LIQUID", "LIQUID"] and T_min < 593 and np.isclose(T_max, 678, atol=1) for phases, T_min, T_max in T_ranges)

@select_database("COST507.tdb")
def test_liquidus_projection_line_ends_at_composition_edge(load_database):
    """
    The L + hcp + Mg7Zn3 line of Al-Mg-Zn ends at the Mg-Zn eutectic (614.2 K) instead of following the Mg-Zn edge
    """
    dbf = load_database()
    conds = {v.N: 1, v.P: 101325, v.T: (610, 640, 2), v.X("MG"): (0.6, 0.8, 0.005), v.X("ZN"): (0.2, 0.4, 0.005)}
    strategy = LiquidusStrategy(dbf, ["AL", "MG", "ZN", "VA"], ["LIQUID", "HCP_A3", "MG7ZN3", "MGZN"], conds)
    # Between the Mg-Zn eutectic and the L + hcp + Mg7Zn3 + MgZn invariant (613.6 K)
    strategy.add_nodes_from_conditions({v.N: 1, v.P: 101325, v.T: 613.9, v.X("MG"): 0.7145, v.X("ZN"): 0.285})
    strategy.do_map()
    mg7zn3_lines = [zpf_line for zpf_line in strategy.zpf_lines if sorted(zpf_line.stable_phases) == ["HCP_A3", "LIQUID", "MG7ZN3"]]
    assert len(mg7zn3_lines) > 0
    # At the edge, the solver can converge with x(AL) at its lower bound, which would continue the line along the edge
    assert all(np.max(zpf_line.get_var_list(v.T)) < 614.3 for zpf_line in mg7zn3_lines)

def test_liquidus_projection_quaternary_eutectic():
    """
    Monovariant lines (liquid + three fcc) of a quaternary meet at the quaternary eutectic (416.6 K), found once from both lines
    """
    # Terminal fcc solutions of A, B, C, D (miscibility gaps between all pairs) and a liquid with negative interactions
    dbf = Database("""
    ELEMENT A BLANK 0 0 0 !
    ELEMENT B BLANK 0 0 0 !
    ELEMENT C BLANK 0 0 0 !
    ELEMENT D BLANK 0 0 0 !
    PHASE LIQUID % 1 1 !
    CONSTITUENT LIQUID :A,B,C,D: !
    PARAMETER L(LIQUID,A,B;0) 1 -3000; 6000 N !
    PARAMETER L(LIQUID,A,C;0) 1 -6000; 6000 N !
    PARAMETER L(LIQUID,A,D;0) 1 -5000; 6000 N !
    PARAMETER L(LIQUID,B,C;0) 1 -4000; 6000 N !
    PARAMETER L(LIQUID,B,D;0) 1 -2000; 6000 N !
    PARAMETER L(LIQUID,C,D;0) 1 -3000; 6000 N !
    PHASE FCC_A1 % 1 1 !
    CONSTITUENT FCC_A1 :A,B,C,D: !
    PARAMETER G(FCC_A1,A;0) 1 -10000+10*T; 6000 N !
    PARAMETER G(FCC_A1,B;0) 1 -9000+10*T; 6000 N !
    PARAMETER G(FCC_A1,C;0) 1 -12000+10*T; 6000 N !
    PARAMETER G(FCC_A1,D;0) 1 -11000+10*T; 6000 N !
    PARAMETER L(FCC_A1,A,B;0) 1 30000; 6000 N !
    PARAMETER L(FCC_A1,A,C;0) 1 24000; 6000 N !
    PARAMETER L(FCC_A1,A,D;0) 1 26000; 6000 N !
    PARAMETER L(FCC_A1,B,C;0) 1 22000; 6000 N !
    PARAMETER L(FCC_A1,B,D;0) 1 28000; 6000 N !
    PARAMETER L(FCC_A1,C,D;0) 1 25000; 6000 N !
    """)
    conds = {v.N: 1, v.P: 101325, v.T: (410, 440, 5), v.X("B"): (0, 1, 0.02), v.X("C"): (0, 1, 0.02), v.X("D"): (0, 1, 0.02)}
    strategy = LiquidusStrategy(dbf, ["A", "B", "C", "D"], ["LIQUID", "FCC_A1"], conds)
    # Liquid + fcc(A) + fcc(C) + fcc(D) and liquid + fcc(A) + fcc(B) + fcc(C)
    strategy.add_nodes_from_conditions({v.N: 1, v.P: 101325, v.T: 425, v.X("B"): 0.067, v.X("C"): 0.301, v.X("D"): 0.303})
    strategy.add_nodes_from_conditions({v.N: 1, v.P: 101325, v.T: 425, v.X("B"): 0.329, v.X("C"): 0.302, v.X("D"): 0.042})
    strategy.do_map()
    invariants = strategy.get_invariant_data(v.X("B"), v.T)
    assert [invariant.phases for invariant in invariants] == [["FCC_A1", "FCC_A1#2", "FCC_A1#3", "FCC_A1#4", "LIQUID"]]
    assert np.isclose(invariants[0].y[0], 416.6, atol=0.5)
    # All four monovariant lines (towards the four ternary eutectics) are mapped, each fcc identified by its main component
    solids = {frozenset(int(np.argmax(cs.X)) for cs in zpf_line.points[0].fixed_composition_sets) for zpf_line in strategy.zpf_lines}
    assert solids == {frozenset({0, 1, 2}), frozenset({0, 1, 3}), frozenset({0, 2, 3}), frozenset({1, 2, 3})}


@select_database("KLiNdCl.tdb")
def test_liquidus_of_defined_components(load_database):
    """
    The KCl-LiCl liquidus of KCl-LiCl-NdCl3 at a prescribed MU(CL2), with NdCl3 absent, starts at the melting points of
    KCl and LiCl and has the eutectic of the two halites. KCl is the dependent component, and its face is LiCl.
    """
    dbf = load_database()
    KCL, LICL, NDCL3, CL2 = (v.Component(name, constituents) for name, constituents in (
        ("KCL", {"K": 1, "CL": 1}), ("LICL", {"LI": 1, "CL": 1}), ("NDCL3", {"ND": 1, "CL": 3}), ("CL2", {"CL": 2})))
    conds = {v.P: 101325, v.N: 1, v.T: (600, 1050, 25), v.X(LICL): (0, 1, 0.05), v.X(NDCL3): 0, v.MU(CL2): -400000}
    strategy = LiquidusStrategy(dbf, [KCL, LICL, NDCL3, CL2, "VA"], ["IONIC_LIQUID", "HALITE"], conds, liquid_phase_name="IONIC_LIQUID")
    strategy.do_map()
    assert [zpf_line.status for zpf_line in strategy.zpf_lines] == [ZPFState.NEW_NODE_FOUND] * 2
    invariants = strategy.get_invariant_data(v.X(LICL), v.T)
    assert [invariant.phases for invariant in invariants] == [["HALITE", "HALITE#2", "IONIC_LIQUID"]]
    np.testing.assert_allclose([invariants[0]["IONIC_LIQUID"].x, invariants[0]["IONIC_LIQUID"].y], [0.5912, 629.61], atol=1e-2)


@select_database("KLiNdCl.tdb")
def test_liquidus_projection_line_steps_in_the_axis_variable_that_changes_the_most(load_database):
    """
    In the KCl-LiCl-NdCl3 liquidus projection started from the KCl-LiCl eutectic, the HALITE + K2NDCL5 line from the
    ternary eutectic near 628 K changes most in X(NDCL3), one of three axis variables. The line steps in X(NDCL3) to the
    lowest temperature of the map.
    """
    dbf = load_database()
    KCL, LICL, NDCL3, CL2 = (v.Component(name, constituents) for name, constituents in (
        ("KCL", {"K": 1, "CL": 1}), ("LICL", {"LI": 1, "CL": 1}), ("NDCL3", {"ND": 1, "CL": 3}), ("CL2", {"CL": 2})))
    comps, phases = [KCL, LICL, NDCL3, CL2, "VA"], ["IONIC_LIQUID", "HALITE", "K2NDCL5"]
    conds = {v.P: 101325, v.N: 1, v.T: (500, 1050, 10), v.X(LICL): (0, 1, 0.01), v.X(NDCL3): (0, 1, 0.01), v.MU(CL2): -400000}
    edge = LiquidusStrategy(dbf, comps, phases, {**conds, v.T: (600, 1050, 25), v.X(LICL): (0, 1, 0.05), v.X(NDCL3): 0},
                            liquid_phase_name="IONIC_LIQUID")
    projection = LiquidusStrategy(dbf, comps, phases, conds, liquid_phase_name="IONIC_LIQUID", models=edge.models,
                                  phase_record_factory=edge.phase_records)
    projection.add_starting_points_from_map(edge)
    projection.do_map()
    downward = [zpf_line for zpf_line in projection.zpf_lines if sorted(zpf_line.fixed_phases) == ["HALITE", "K2NDCL5"]
                and zpf_line.get_var_list(v.T)[-1] < zpf_line.get_var_list(v.T)[0]]
    assert [zpf_line.status for zpf_line in downward] == [ZPFState.REACHED_LIMIT]
    assert downward[0].get_var_list(v.T)[-1] < 510
    assert downward[0].get_var_list(v.X(NDCL3))[-1] > 0.5

@select_database("cumg_parameters.tdb")
def test_mapping_with_parameters(load_database):
    "Mapping keeps parameters as symbols and maps at the given parameter values."
    dbf = load_database()
    # CUMG2 (VV0000) 1 kJ/mol more stable than in the database, where the eutectic is at 707.199 K
    parameters = {'VV0000': -33539.5, 'VV0014': -31626.6}
    conds = {v.N: 1, v.P: 101325, v.T: (680, 740, 20), v.X('MG'): (0.8, 0.95, 0.05)}
    strategy = TielineStrategy(dbf, ['CU', 'MG', 'VA'], ['CUMG2', 'HCP_A3', 'LIQUID'], conds, parameters=parameters)
    strategy.do_map()
    assert [str(s) for s in strategy.phase_records.param_symbols] == ['VV0000', 'VV0014']
    eutectic_temperatures = [node.global_conditions[v.T] for node in strategy.node_queue.nodes if len(node.stable_composition_sets) == 3]
    np.testing.assert_allclose(eutectic_temperatures, [716.520], atol=1e-3)

@select_database("cumg_parameters.tdb")
def test_mapping_with_workspace_models_and_phase_records(load_database):
    "Mapping shares the phase records of a Workspace with its parameter values, and maps at its own values."
    dbf = load_database()
    comps, phases = ['CU', 'MG', 'VA'], ['CUMG2', 'HCP_A3', 'LIQUID']
    eq_conds = {v.N: 1, v.P: 101325, v.T: 700, v.X('MG'): 0.9}
    # CUMG2 (VV0000) 1 kJ/mol more stable than in the database, where the eutectic is at 707.199 K
    shifted, database_values = {'VV0000': -33539.5, 'VV0014': -31626.6}, {'VV0000': -32539.5, 'VV0014': -31626.6}
    wks = Workspace(dbf, comps, phases, eq_conds, parameters=shifted)
    conds = {v.N: 1, v.P: 101325, v.T: (680, 740, 20), v.X('MG'): (0.8, 0.95, 0.05)}
    strategy = TielineStrategy(dbf, comps, phases, conds, models=wks.models.unwrap(), phase_record_factory=wks.phase_record_factory, parameters=shifted)
    assert strategy.phase_records is wks.phase_record_factory
    strategy.add_nodes_from_conditions({v.N: 1, v.P: 101325, v.T: 725, v.X('MG'): 0.9})
    # Another Workspace on the same phase records writes the database values into the shared phase records
    Workspace(dbf, comps, phases, eq_conds, models=wks.models.unwrap(), phase_record_factory=wks.phase_record_factory, parameters=database_values).eq
    strategy.do_map()
    eutectic_temperatures = [node.global_conditions[v.T] for node in strategy.node_queue.nodes if len(node.stable_composition_sets) == 3]
    np.testing.assert_allclose(eutectic_temperatures, [716.520], atol=1e-3)
    # A map at other values builds its own phase records, so the points of this map keep their values
    other = TielineStrategy(dbf, comps, phases, conds, models=strategy.models, phase_record_factory=strategy.phase_records, parameters=database_values)
    assert other.phase_records is not strategy.phase_records
    np.testing.assert_array_equal(strategy.phase_records.param_values, [-33539.5, -31626.6])


@select_database("COST507.tdb")
def test_step_past_invariant_with_component_named_as_element(load_database):
    """
    X(AL) and X(SI) are fractions of the components AL, SI and MG2SI, not of the elements. The step in T continues past
    the eutectic at 830.6 K, as it does for the same alloy with elements as components.
    """
    dbf = load_database()
    MG2SI = v.Component("MG2SI", {"MG": 2, "SI": 1})
    conds = {v.P: 101325, v.N: 1, v.T: (780, 920, 20), v.X("SI"): 0.02, v.X(MG2SI): 0.02}
    strategy = StepStrategy(dbf, ["AL", "SI", MG2SI, "VA"], ["LIQUID", "FCC_A1", "DIAMOND_A4", "MG2SI"], conds)
    strategy.do_map()
    T = np.concatenate([zpf_line.get_var_list(v.T) for zpf_line in strategy.zpf_lines])
    np.testing.assert_allclose([min(T), max(T)], [780, 920])
    assert {tuple(sorted(zpf_line.stable_phases)) for zpf_line in strategy.zpf_lines} == {
        ("DIAMOND_A4", "FCC_A1", "MG2SI"), ("FCC_A1", "LIQUID", "MG2SI"), ("FCC_A1", "LIQUID"), ("LIQUID",)}
