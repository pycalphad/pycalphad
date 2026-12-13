from pycalphad.core.phase_rec cimport PhaseRecord

cdef int[::1] absent_constituents(PhaseRecord phase_record, const int[::1] absent_elements)

cdef class EquilibriumProblem:
    cdef readonly int num_statevars, num_elements
    cdef readonly double system_amount
    cdef readonly double[:, ::1] fraction_coefficients, amount_coefficients, chempot_coefficients
    cdef readonly double[::1] fraction_rhs, amount_rhs, chempot_rhs
    cdef readonly double[:, ::1] balance_coefficients
    cdef readonly double[::1] balance_rhs
    cdef readonly tuple condition_names
    cdef readonly int[::1] fixed_chempot_indices, free_chempot_indices, absent_element_indices
    cdef readonly double[::1] fixed_chempot_values
    cdef readonly int[::1] fixed_statevar_indices, free_statevar_indices
    cdef readonly double[::1] fixed_statevar_values
    cdef readonly dict fixed_constituents
    cdef const int[::1] constituents_fixed_in(self, str phase_name)
    cdef EquilibriumProblem copy(self)
