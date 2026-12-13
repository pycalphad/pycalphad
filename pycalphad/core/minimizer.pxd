from pycalphad.core.problem cimport EquilibriumProblem
from pycalphad.core.equilibrium_system cimport LocalEquilibriumState

cpdef bint minimize(EquilibriumProblem problem, LocalEquilibriumState state, int max_iterations)
