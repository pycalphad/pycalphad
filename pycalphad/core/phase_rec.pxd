# distutils: language = c++

ctypedef void (*math_function_t)(double*, const double*, void* user_data) noexcept nogil

cdef class FastFunction:
    cdef readonly object _objref
    cdef math_function_t f_ptr
    cdef void *func_data
    cdef void call(self, double *out, const double *inp) noexcept nogil

cdef void call_with_parameters(FastFunction func, double* out, const double* dof, int num_dof,
                               const double[::1] parameters) noexcept nogil

cdef class PhaseRecord:
    cdef FastFunction _energy, _energy_gradient, _energy_hessian, _molar_energy, _mole_fractions
    cdef FastFunction _moles, _moles_jacobian, _moles_hessian, _constraints, _constraint_jacobian
    cdef readonly unicode phase_name
    cdef readonly tuple nonvacant_elements, state_variable_names, site_fraction_names
    cdef readonly int num_statevars, phase_dof, num_elements
    cdef readonly size_t num_internal_cons
    cdef readonly bint linear_moles
    cdef readonly double[::1] parameters
    cdef readonly int[:, ::1] constituent_holds_element  # shape (constituents, nonvacant elements)
    cdef readonly int[:, ::1] constituent_is_vacancy  # shape (constituents, sublattices)
    cdef readonly int[::1] constituent_sublattice  # shape (constituents,)
    cdef readonly double[::1] constituent_charge  # shape (constituents,)
    cdef readonly double[::1] vacancy_endmember  # site fractions of a vacancy endmember, size zero array if none exists
    cdef void call(self, FastFunction func, double* out, const double* dof) noexcept nogil
    cdef void energy(self, double* out, const double* dof) noexcept nogil
    cdef void energy_gradient(self, double* out, const double* dof) noexcept nogil
    cdef void energy_hessian(self, double* out, const double* dof) noexcept nogil
    cdef void molar_energy(self, double* out, const double* dof) noexcept nogil
    cdef void moles(self, double* out, const double* dof) noexcept nogil
    cdef void moles_jacobian(self, double* out, const double* dof) noexcept nogil
    cdef void moles_hessian(self, double* out, const double* dof) noexcept nogil
    cdef void mole_fractions_at(self, double* out, const double* dof) noexcept nogil
    cdef void constraints(self, double* out, const double* dof) noexcept nogil
    cdef void constraint_jacobian(self, double* out, const double* dof) noexcept nogil
