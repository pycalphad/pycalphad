from pycalphad.core.problem cimport EquilibriumProblem
from pycalphad.core.equilibrium_system cimport Equilibrium, LocalEquilibriumState

cpdef bint minimize(EquilibriumProblem problem, LocalEquilibriumState state, int max_iterations)
cpdef Equilibrium local_equilibrium(list composition_sets, EquilibriumProblem problem)
