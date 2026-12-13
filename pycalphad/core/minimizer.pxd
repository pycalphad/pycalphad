from pycalphad.core.problem cimport EquilibriumProblem
from pycalphad.core.equilibrium_system cimport SystemState

cpdef bint minimize(EquilibriumProblem problem, SystemState state, int max_iterations)
