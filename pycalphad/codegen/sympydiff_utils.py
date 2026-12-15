"""
This module defines functions for compiling symbolic SymEngine
expressions into fast callable functions.

The SymEngine ``lambdify`` function is used to compile the functions using a
particular backend, with or without common subexpression elimination (CSE).

By default, the LLVM backend is used with the ``opt_level=0`` option and common
subexpression elimination is on, as defined by the module constants::

    LAMBDIFY_DEFAULT_BACKEND = 'llvm'
    LAMBDIFY_DEFAULT_CSE = True
    LAMBDIFY_DEFAULT_LLVM_OPT_LEVEL = 0

Note that as of February 2020, SymEngine only supports using ``'lambda'`` or
``'llvm'`` backends. The LLVM backend uses the LLVM compiler to compile the
expressions, and is slower to build the callable functions than the Lambda
backend, though in principle the LLVM runtime performance can be better as
LLVM can optimize the functions.

Callables produced with the Lambda backend cannot be pickled, since SymEngine
does not define how its objects should be serialized. This is important to
packages that may want to parallelize pycalphad calls and pickle the callable
functions or PhaseRecords. The following issues track this behavior:

* SymEngine: https://github.com/symengine/symengine/issues/1394
* SymEngine.py: https://github.com/symengine/symengine.py/issues/294

"""
from pycalphad.core.cache import lru_cache
from pycalphad.core.utils import wrap_symbol
from symengine import Add, Basic, ComplexDouble, Integer, Piecewise, Pow, RealDouble, sympify, lambdify, I, zoo, oo, \
    have_llvm
from collections import namedtuple

BuildFunctionsResult = namedtuple('BuildFunctionsResult', ['func', 'grad', 'hess'])
ConstraintFunctions = namedtuple('ConstraintFunctions', ['cons_func', 'cons_jac', 'cons_hess'])

if have_llvm:
    LAMBDIFY_DEFAULT_BACKEND = 'llvm'
else:
    LAMBDIFY_DEFAULT_BACKEND = 'lambda'
LAMBDIFY_DEFAULT_CSE = True
LAMBDIFY_DEFAULT_LLVM_OPT_LEVEL = 0


def _get_lambidfy_options(user_options):
    user_options = user_options if user_options is not None else {}
    user_options.setdefault('cse', LAMBDIFY_DEFAULT_CSE)
    user_options.setdefault('backend', LAMBDIFY_DEFAULT_BACKEND)
    if user_options['backend'] == 'llvm':
        user_options.setdefault('opt_level', LAMBDIFY_DEFAULT_LLVM_OPT_LEVEL)
    return user_options


def _hessian(grad_graphs, wrt):
    "Symmetric Hessian from the gradient, differentiating only the upper triangle."
    hess = [[None] * len(wrt) for _ in wrt]
    for i, g in enumerate(grad_graphs):
        for j in range(i, len(wrt)):
            hess[i][j] = hess[j][i] = g.diff(wrt[j]).xreplace({zoo: oo})
    return hess


def _canonical_real_graph(expr):
    """Copy of expr to compile converted to real numbers in a canonical order.

    Addition terms that are mathematically identical can vary across expressions
    depending on build order and should be canonicalized.
    """
    rebuilt = {}

    def rebuild(e):
        if isinstance(e, type(zoo)):
            return oo
        args = e.args
        if not args:
            # Integer exponents written as doubles can leave negligible imaginary parts (1e-16j)
            return e.xreplace({I: 0.0}) if isinstance(e, ComplexDouble) else e
        out = rebuilt.get(e)
        if out is None:
            args = [rebuild(a) for a in args]
            if isinstance(e, Add):
                # SymEngine's hash is stable across processes (pycalphad's is not),
                # but it has ties that we break by sorting in str form that we
                # don't want to do by default because it is slow.
                if len({Basic.__hash__(a) for a in args}) < len(args):
                    args.sort(key=str)
                args.sort(key=Basic.__hash__)
            elif isinstance(e, Piecewise):
                args = zip(args[::2], args[1::2])
            elif isinstance(e, Pow) and isinstance(args[1], RealDouble) and float(args[1]).is_integer():
                # An integer exponent written as a double (T**2.0 from a TDB) would compile to a call of pow()
                args[1] = Integer(int(float(args[1])))
            out = rebuilt[e] = type(e)(*args)
        return out

    return rebuild(sympify(expr))


@lru_cache(maxsize=512)
def build_functions(symengine_graph, variables, parameters=None, wrt=None,
                    include_obj=True, include_grad=False, include_hess=False,
                    func_options=None, grad_options=None, hess_options=None):
    r"""Build function, gradient, and Hessian callables of the symengine_graph.

    Parameters
    ----------
    symengine_graph : symengine.Basic
        symengine expression to compile,
        :math:`f(x) : \mathbb{R}^{n} \\rightarrow \mathbb{R}`,
        which will corresponds to ``symengine_graph(variables+parameters)``
    variables : List[symengine.Symbol]
        Free variables in the symengine_graph. By convention these are usually all
        instances of StateVariables.
    parameters : Optional[List[symengine.Symbol]]
        Free variables in the symengine_graph. These are typically external
        parameters that are controlled by the user.
    wrt : Optional[List[symengine.Symbol]]
        Variables to differentiate *with respect to* for the gradient and
        Hessian callables. If None, will fall back to ``variables``.
    include_obj : Optional[bool]
        Whether to build the symengine_graph callable,
        :math:`f(x) : \mathbb{R}^{n} \\rightarrow \mathbb{R}`
    include_grad : Optional[bool]
        Whether to build the gradient callable,
        :math:`\\pmb{g}(x) = \\nabla f(x) : \mathbb{R}^{n} \\rightarrow \mathbb{R}^{n}`
    include_hess : Optional[bool]
        Whether to build the Hessian callable,
        :math:`\mathbb{H}(x) = \\nabla^2 f(x) : \mathbb{R}^{n} \\rightarrow \mathbb{R}^{n \\times n}`
    func_options : Optional[Dict[str, str]]
        Options to pass to ``lambdify`` when compiling the function.
    grad_options : Optional[Dict[str, str]]
        Options to pass to ``lambdify`` when compiling the gradient.
    hess_options : Optional[Dict[str, str]]
        Options to pass to ``lambdify`` when compiling Hessian.

    Returns
    -------
    BuildFunctionsResult

    Notes
    -----
    Default options for compiling the function, gradient and Hessian are defined by ``_get_lambdify_options``.

    """
    if wrt is None:
        wrt = sympify(tuple(variables))
    if parameters is None:
        parameters = []
    else:
        parameters = [wrap_symbol(p) for p in parameters]
    variables = tuple(variables)
    parameters = tuple(parameters)
    func, grad, hess = None, None, None
    # Replace complex infinity (zoo) with real infinity because SymEngine
    # cannot lambdify complex numbers. We also replace in the derivatives in
    # case some differentiation would produce a complex infinity. The
    # replacement is assumed to be cheap enough that it's safer to replace the
    # complex values and pay the minor time penalty.
    inp = sympify(variables + parameters)
    graph = _canonical_real_graph(symengine_graph)
    if include_obj:
        func = lambdify(inp, [graph], **_get_lambidfy_options(func_options))
    if include_grad or include_hess:
        grad_graphs = list(graph.diff(w).xreplace({zoo: oo}) for w in wrt)
        if include_grad:
            grad = lambdify(inp, grad_graphs, **_get_lambidfy_options(grad_options))
        if include_hess:
            hess = lambdify(inp, _hessian(grad_graphs, wrt), **_get_lambidfy_options(hess_options))
    return BuildFunctionsResult(func=func, grad=grad, hess=hess)


@lru_cache(maxsize=512)
def build_constraint_functions(variables, constraints, parameters=None, func_options=None, jac_options=None,
                               hess_options=None, include_jac=True, include_hess=True):
    """Build callables functions for the constraints, constraint Jacobian, and constraint Hessian.

    Parameters
    ----------
    variables : List[symengine.Symbol]
        Free variables in the symengine_graph. By convention these are usually all
        instances of StateVariables.
    constraints : List[symengine.Basic]
        List of SymEngine expression to compile
    parameters : Optional[List[symengine.Symbol]]
        Free variables in the symengine_graph. These are typically external
        parameters that are controlled by the user.
    func_options : None, optional
        Options to pass to ``lambdify`` when compiling the function.
    jac_options : Optional[Dict[str, str]]
        Options to pass to ``lambdify`` when compiling the Jacobian.
    hess_options : Optional[Dict[str, str]]
        Options to pass to ``lambdify`` when compiling Hessian.
    include_jac : Optional[bool]
        Whether to build the Jacobian callable.
    include_hess : Optional[bool]
        Whether to build the Hessian callable.

    Returns
    -------
    ConstraintFunctions

    Notes
    -----
    Default options for compiling the function, gradient and Hessian are defined by ``_get_lambdify_options``.

    """
    if parameters is None:
        parameters = []
    else:
        parameters = [wrap_symbol(p) for p in parameters]
    variables = tuple(variables)
    wrt = variables
    parameters = tuple(parameters)
    constraint_func, jacobian_func, hessian_func = None, None, None
    # Replace complex infinity (zoo) with real infinity because SymEngine
    # cannot lambdify complex numbers. We also replace in the derivatives in
    # case some differentiation would produce a complex infinity. The
    # replacement is assumed to be cheap enough that it's safer to replace the
    # complex values and pay the minor time penalty.
    inp = sympify(variables + parameters)
    graph = sympify([_canonical_real_graph(f) for f in constraints])
    constraint_func = lambdify(inp, [graph], **_get_lambidfy_options(func_options))

    if include_jac or include_hess:
        grad_graphs = list(list(c.diff(w).xreplace({zoo: oo}) for w in wrt) for c in graph)
        if include_jac:
            jacobian_func = lambdify(inp, grad_graphs, **_get_lambidfy_options(jac_options))
        if include_hess:
            hessian_func = lambdify(inp, [_hessian(c, wrt) for c in grad_graphs], **_get_lambidfy_options(hess_options))
    return ConstraintFunctions(cons_func=constraint_func, cons_jac=jacobian_func, cons_hess=hessian_func)


@lru_cache(maxsize=512)
def build_parameter_derivatives(symengine_graph, variables, parameters):
    """
    Callables of the gradient of symengine_graph with respect to the parameters, and of the derivatives of its gradient
    in the variables with respect to the parameters (variables x parameters). The callables take the variables, then
    the parameters.
    """
    parameters = tuple(wrap_symbol(p) for p in parameters)
    inp = sympify(tuple(variables) + parameters)
    graph = _canonical_real_graph(symengine_graph)
    parameter_gradient = [graph.diff(p).xreplace({zoo: oo}) for p in parameters]
    mixed = [[graph.diff(w).diff(p).xreplace({zoo: oo}) for p in parameters] for w in variables]
    return (lambdify(inp, parameter_gradient, **_get_lambidfy_options(None)),
            lambdify(inp, mixed, **_get_lambidfy_options(None)))
