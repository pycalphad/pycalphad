"""
Tests for code generation from SymPy/SymEngine objects.
"""

import gc
import pickle
import weakref
from importlib.resources import files
import numpy as np
from symengine.lib.symengine_wrapper import LambdaDouble, LLVMDouble
import pycalphad.tests.databases
from pycalphad import Database, Model, Workspace, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.codegen.sympydiff_utils import build_functions, build_constraint_functions
from pycalphad.tests.fixtures import select_database, load_database


@select_database("alnipt.tdb")
def test_build_functions_options(load_database):
    """The correct SymEngine backend can be chosen for build_functions"""
    dbf = load_database()
    mod = Model(dbf, ['AL'], 'LIQUID')
    int_cons = mod.get_internal_constraints()

    backend = 'lambda'
    fs_lambda = build_functions(mod.GM, mod.GM.free_symbols,
                                include_obj=True, func_options={'backend': backend},
                                include_grad=True, grad_options={'backend': backend},
                                include_hess=True, hess_options={'backend': backend})
    assert isinstance(fs_lambda.func, LambdaDouble)
    assert isinstance(fs_lambda.grad, LambdaDouble)
    assert isinstance(fs_lambda.hess, LambdaDouble)

    cfs_lambda = build_constraint_functions(mod.GM.free_symbols, int_cons,
                                            func_options={'backend': backend},
                                            jac_options={'backend': backend},
                                            hess_options={'backend': backend})
    assert isinstance(cfs_lambda.cons_func, LambdaDouble)
    assert isinstance(cfs_lambda.cons_jac, LambdaDouble)
    assert isinstance(cfs_lambda.cons_hess, LambdaDouble)

    backend = 'llvm'
    fs_llvm = build_functions(mod.GM, mod.GM.free_symbols,
                              include_obj=True, func_options={'backend': backend},
                              include_grad=True, grad_options={'backend': backend},
                              include_hess=True, hess_options={'backend': backend})
    print(fs_llvm.func)
    print(fs_lambda.func)
    assert isinstance(fs_llvm.func, LLVMDouble)
    assert isinstance(fs_llvm.grad, LLVMDouble)
    assert isinstance(fs_llvm.hess, LLVMDouble)

    cfs_llvm = build_constraint_functions(mod.GM.free_symbols, int_cons,
                                          func_options={'backend': backend},
                                          jac_options={'backend': backend},
                                          hess_options={'backend': backend})
    assert isinstance(cfs_llvm.cons_func, LLVMDouble)
    assert isinstance(cfs_llvm.cons_jac, LLVMDouble)
    assert isinstance(cfs_llvm.cons_hess, LLVMDouble)


@select_database("alnipt.tdb")
def test_phase_record_factory_is_freed_with_its_phase_records(load_database):
    "A PhaseRecordFactory caches its phase records and the grids of its calculations itself, so they are freed with it."
    dbf = load_database()
    prxs = PhaseRecordFactory(dbf, [v.Species('AL')], [v.T], {'LIQUID': Model(dbf, ['AL'], 'LIQUID')})
    assert prxs['LIQUID'] is prxs['LIQUID']
    factory = weakref.ref(prxs)
    del prxs
    gc.collect()
    assert factory() is None
    wks = Workspace(dbf, ['AL'], ['LIQUID'], {v.N: 1, v.P: 101325, v.T: 1000})
    wks.eq
    factory = weakref.ref(wks.phase_record_factory)
    del wks
    gc.collect()
    assert factory() is None


@select_database("alnipt.tdb")
def test_phase_records_are_picklable(load_database):
    dbf = load_database()
    dof = np.array([300, 1.0])

    mod = Model(dbf, ['AL'], 'LIQUID')
    prxs = PhaseRecordFactory(dbf, [v.Species('AL')], [v.T], {'LIQUID': mod})
    prx_liquid = prxs['LIQUID']

    out = np.array([0.0])
    prx_liquid.obj(out, dof)

    prx_loaded = pickle.loads(pickle.dumps(prx_liquid))
    out_unpickled = np.array([0.0])
    prx_loaded.obj(out_unpickled, dof)

    assert np.isclose(out_unpickled[0], -1037.653911)
    assert np.all(out == out_unpickled)


@select_database("alnipt.tdb")
def test_phase_record_from_numpy_phase_name(load_database):
    "PhaseRecordFactory accepts phase names from numpy arrays, as the solver passes them from grids."
    dbf = load_database()
    mod = Model(dbf, ['AL'], 'LIQUID')
    prxs = PhaseRecordFactory(dbf, [v.Species('AL')], [v.T], {'LIQUID': mod})
    prx_liquid = prxs[np.array(['LIQUID'])[0]]
    out = np.array([0.0])
    prx_liquid.obj(out, np.array([300, 1.0]))
    assert type(prx_liquid.phase_name) is str
    assert np.isclose(out[0], -1037.653911)


def test_exponents_of_negative_bases_can_be_built():
    """A simple expression that substitues to an exponent of a negative base does not raise an exception."""
    # This is a canary test for the simplest case
    dbf = Database("""
    ELEMENT C GRAPHITE 1.2011E+01  1.0540E+03  5.7400E+00!
    PHASE LIQUID:L %  1  1.0  !
    CONSTITUENT LIQUID:L :C:  !
    FUNCTION X 298.15 -1; 6000 N !
    PARAMETER G(LIQUID,C;0) 298.15 X**(2); 6000 N !
    """)
    mod = Model(dbf, ["C"], "LIQUID")
    mod_vars = [v.P, v.T] + mod.site_fractions
    int_cons = mod.get_internal_constraints()

    # lambdify uses real=True by default, which raises if the expression contains complex numbers
    # (-1)**(2.0) evaluates to a number with a (small) complex part in SymEngine, even though (-1)**(2) is real.
    # calling our build functions should not raise if this is the case
    build_functions(mod.GM, mod_vars, include_obj=True, include_grad=True, include_hess=True)
    build_constraint_functions(mod_vars, int_cons)


@select_database("cfe_broshe.tdb")
def test_complex_numbers_generated_in_complicated_models_can_be_built(load_database):
    """A real model with deeply nested complex numbers should build without raising."""
    # Solutions to the simplest approach might not be sufficient for a real
    # case, due to bugs and specific behavior in our Model and build implementations.
    # In this case, the base of an exponent expression in GPCL2C evaluates to a constant, negative number.
    dbf = load_database()
    mod = Model(dbf, ["C"], "LIQUID")
    mod_vars = [v.P, v.T] + mod.site_fractions
    int_cons = mod.get_internal_constraints()

    build_functions(mod.GM, mod_vars, include_obj=True, include_grad=True, include_hess=True)
    build_constraint_functions(mod_vars, int_cons)


@select_database("crtiv_ghosh.tdb")
def test_equal_energies_from_different_databases_compile_identically(load_database):
    "Equal energies written differently by two databases compile to identical functions."
    points = np.array([[101325, T, 1] for T in np.linspace(300, 3000, 100)])
    out = []
    for dbf in (load_database(), Database(files(pycalphad.tests.databases).joinpath("CrFeNb_Jacob2016.tdb"))):
        mod = Model(dbf, ['CR'], 'LIQUID')
        build_functions.cache_clear()
        out.append(build_functions(mod.GM, [v.P, v.T] + mod.site_fractions).func(points))
    np.testing.assert_array_equal(out[0], out[1])
