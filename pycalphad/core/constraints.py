from pycalphad.core.constants import INTERNAL_CONSTRAINT_SCALING
from pycalphad.codegen.sympydiff_utils import build_constraint_functions
from collections import namedtuple
from collections.abc import Mapping
from typing import TYPE_CHECKING
from symengine import Basic

if TYPE_CHECKING:
    import pycalphad.variables as v
    from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
    from pycalphad.model import Model

ConstraintTuple = namedtuple('ConstraintTuple', ['internal_cons_func', 'internal_cons_jac', 'num_internal_cons'])


def build_constraints(mod, variables, parameters=None):
    internal_constraints = mod.get_internal_constraints()
    internal_constraints = [INTERNAL_CONSTRAINT_SCALING*x for x in internal_constraints]

    # The solver takes the constraints to first order, so the constraints have no Hessians
    cf_output = build_constraint_functions(variables, internal_constraints, parameters=parameters, include_hess=False)
    return ConstraintTuple(internal_cons_func=cf_output.cons_func, internal_cons_jac=cf_output.cons_jac,
                           num_internal_cons=len(internal_constraints))

def phase_local_constraints(mod: "Model", phase_local_conditions: Mapping["v.StateVariable", float],
                            phase_record_factory: "PhaseRecordFactory") -> dict["v.StateVariable", Basic]:
    """
    For each phase-local condition, the expression in the site fractions of the phase that is zero where the condition
    holds. A site fraction is of a constituent (a species). A fraction of a component of the phase has the
    coefficients of the component basis (v.MolesRatio.coefficients), over the moles M of the elements in one formula
    unit of the phase, so the expression is (numerator - value * denominator) . M.
    """
    import pycalphad.variables as v
    moles = [mod.moles(el, per_formula_unit=True) for el in phase_record_factory.nonvacant_elements]
    expressions = {}
    for key, value in phase_local_conditions.items():
        if isinstance(key, v.SiteFraction):
            expressions[key] = key - value
            continue
        coefficients = key.coefficients(phase_record_factory) if isinstance(key, v.MolesRatio) else (None, None)
        if coefficients[1] is None:
            raise ValueError(f'Unsupported phase-local condition: {key}')
        numerator, denominator = coefficients
        expressions[key] = sum((n - value * d) * m for n, d, m in zip(numerator, denominator, moles)).expand()
    return expressions


def build_phase_local_constraints(mod: "Model", variables, phase_local_conditions: Mapping["v.StateVariable", float],
                                  phase_record_factory: "PhaseRecordFactory", parameters=None):
    expressions = list(phase_local_constraints(mod, phase_local_conditions, phase_record_factory).values())
    cf_output = build_constraint_functions(variables, expressions, parameters=parameters, include_hess=False)
    return ConstraintTuple(internal_cons_func=cf_output.cons_func, internal_cons_jac=cf_output.cons_jac,
                           num_internal_cons=len(expressions))
