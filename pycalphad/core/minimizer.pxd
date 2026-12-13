from pycalphad.core.problem cimport EquilibriumProblem
from pycalphad.core.equilibrium_system cimport Equilibrium, LocalEquilibriumState

cpdef Equilibrium local_equilibrium(list composition_sets, EquilibriumProblem problem)
cdef double largest_row_residual(double[:, ::1] coefficients, double[::1] rhs, double[::1] mole_fractions,
                                 double system_amount) noexcept
