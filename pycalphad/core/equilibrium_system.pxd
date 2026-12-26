from pycalphad.core.compset_refinement cimport CompositionSetWork
from pycalphad.core.problem cimport EquilibriumProblem

cdef class Equilibrium:
    cdef readonly list composition_sets
    cdef readonly EquilibriumProblem problem
    cdef readonly object chemical_potentials
    cdef readonly bint converged
    cdef object _sensitivities

cdef class EquilibriumSensitivities:
    cdef readonly EquilibriumProblem problem
    cdef readonly int num_elements, num_statevars, num_stable, rank
    cdef readonly object matrix, row_scale, U, singular_values, Vt, undetermined, stable, phase_amounts
    cdef readonly object null_space, single_rows, single_columns, mole_fractions
    cdef list responses, inverse_phase_matrices, configuration_weights
    cdef tuple snapshot

cdef class LocalEquilibriumWork:
    cdef int size
    cdef double[::1, :] matrix
    cdef double[::1] rhs
    cdef double[:, ::1] phase_rows
    cdef double[::1] step, unreached_distances
    cdef double largest_internal_step, largest_phase_residual

cdef LocalEquilibriumWork take_solve_work(int size)
cdef void release_solve_work(LocalEquilibriumWork work)

cdef class LocalEquilibriumState:
    cdef double amounts_residual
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
    cdef double[::1] fixed_amounts
    cdef int max_num_free_stable_phases
    cdef double system_amount
    cdef double[::1] mole_fractions
    cdef LocalEquilibriumWork work
    cdef void set_free_stable_compsets(self, EquilibriumProblem problem, object indices)
    cdef void sum_amounts(self)
    cpdef void recompute(self, EquilibriumProblem problem, bint curvature_correction=*)
    cpdef void update_composition_sets(self, EquilibriumProblem problem)

cdef void fill_equilibrium_system(double[::1,:] equilibrium_matrix, double[::1] equilibrium_rhs,
                                  EquilibriumProblem problem, LocalEquilibriumState state, int[::1] free_stable)
cdef int equilibrium_system_size(EquilibriumProblem problem, LocalEquilibriumState state,
                                 int num_free_stable) except -1
cdef tuple construct_equilibrium_system(EquilibriumProblem problem, LocalEquilibriumState state,
                                        object free_stable=*)
