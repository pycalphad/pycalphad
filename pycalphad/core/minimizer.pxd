from pycalphad.core.equilibrium_system cimport SystemSpecification, SystemState

cpdef bint minimize(SystemSpecification spec, SystemState state, int max_iterations)
