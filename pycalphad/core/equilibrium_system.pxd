from pycalphad.core.compset_refinement cimport CompsetState
from pycalphad.core.problem cimport EquilibriumProblem

cdef class SystemState:
    cdef public list compsets
    cdef public list cs_states
    cdef double[:, ::1] dof
    cdef public int iteration
    cdef int[::1] times_compset_added
    cdef double[::1] phase_amt, delta_statevars, last_statevar_step, statevar_below, statevar_above
    cdef bint statevars_resolved
    cdef public double[::1] chemical_potentials
    cdef double[::1] next_chemical_potentials
    cdef double[:, ::1] phase_compositions
    cdef int[::1] free_stable_compset_indices
    cdef readonly int[::1] stable_compset_indices
    cdef readonly int[::1] fixed_stable_compset_indices
    cdef int max_num_free_stable_phases
    cdef double system_amount
    cdef double[::1] mole_fractions
    cdef double[:, ::1] _phase_rows
    cdef double[::1, :] _equilibrium_matrix
    cdef double[::1] _equilibrium_rhs
    cdef int _equilibrium_size
    cdef void set_free_stable_compsets(self, EquilibriumProblem problem, object indices)
    cdef void sum_amounts(self)
    cpdef void recompute(self, EquilibriumProblem problem, bint curvature_correction=*)
    cpdef void update_composition_sets(self, EquilibriumProblem problem)

cdef void fill_equilibrium_system(double[::1,:] equilibrium_matrix, double[::1] equilibrium_rhs,
                                  EquilibriumProblem problem, SystemState state, int[::1] free_stable,
                                  bint dependent_balance)
cdef int equilibrium_system_size(EquilibriumProblem problem, SystemState state, int num_free_stable,
                                 int num_reserved_rows) except -1
cpdef construct_equilibrium_system(EquilibriumProblem problem, SystemState state, int num_reserved_rows,
                                   object free_stable=*)
