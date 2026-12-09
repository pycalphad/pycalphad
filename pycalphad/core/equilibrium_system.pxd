from pycalphad.core.compset_refinement cimport CompsetState

cdef class SystemState:
    cdef public list compsets
    cdef public list cs_states
    cdef double[:, ::1] dof
    cdef public int iteration
    cdef int[::1] times_compset_added
    cdef double[::1] phase_amt, delta_statevars, last_statevar_step, statevar_below, statevar_above
    cdef bint statevars_resolved
    cdef public double[::1] chemical_potentials
    cdef double[:, ::1] phase_compositions
    cdef double step_size, largest_phase_residual, largest_internal_step
    cdef int[::1] free_stable_compset_indices
    cdef readonly int[::1] stable_compset_indices
    cdef double system_amount
    cdef double[::1] mole_fractions
    cdef double[::1] unreached_distances
    cdef double[:, ::1] _phase_rows
    cdef double[::1, :] _equilibrium_matrix
    cdef double[::1] _equilibrium_rhs
    cdef int _equilibrium_size
    cdef void tangent_hyperplane(self, SystemSpecification spec, object points, int rank)
    cdef void set_free_stable_compsets(self, SystemSpecification spec, object indices)
    cdef void sum_amounts(self)
    cpdef void recompute(self, SystemSpecification spec, bint curvature_correction=*)
    cpdef void update_composition_sets(self, SystemSpecification spec)

cdef class SystemSpecification:
    cdef int num_statevars, num_components, max_num_free_stable_phases
    cdef double[::1] initial_chemical_potentials, prescribed_mole_fraction_rhs, balance_rhs
    cdef double[:,::1] prescribed_mole_fraction_coefficients, balance_coefficients
    cdef double[::1] prescribed_mole_amount_rhs, fixed_chempot_rhs
    cdef double[:,::1] prescribed_mole_amount_coefficients, fixed_chempot_coefs
    cdef int[::1] free_chemical_potential_indices, free_statevar_indices
    cdef int[::1] fixed_chemical_potential_indices, fixed_statevar_indices, fixed_stable_compset_indices
    cdef double[::1] fixed_statevar_values
    cdef readonly int[::1] absent_element_indices
    cdef readonly tuple condition_names
    cdef bint debugging_output

cdef void fill_equilibrium_system(double[::1,:] equilibrium_matrix, double[::1] equilibrium_rhs,
                                  SystemSpecification spec, SystemState state,
                                  double[:, ::1] mole_fraction_coefficients, double[::1] mole_fraction_rhs)
cdef int equilibrium_system_size(SystemSpecification spec, SystemState state, int num_reserved_rows) except -1
cpdef construct_equilibrium_system(SystemSpecification spec, SystemState state, int num_reserved_rows)
