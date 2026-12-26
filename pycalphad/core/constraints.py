from pycalphad.codegen.sympydiff_utils import build_constraint_functions
from collections import namedtuple

ConstraintTuple = namedtuple('ConstraintTuple', ['internal_cons_func', 'internal_cons_jac', 'num_internal_cons'])


def build_constraints(mod, variables, parameters=None):
    internal_constraints = mod.get_internal_constraints()

    # The solver takes the constraints to first order, so the constraints have no Hessians
    cf_output = build_constraint_functions(variables, internal_constraints, parameters=parameters, include_hess=False)
    return ConstraintTuple(internal_cons_func=cf_output.cons_func, internal_cons_jac=cf_output.cons_jac,
                           num_internal_cons=len(internal_constraints))
