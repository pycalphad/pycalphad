# distutils: language = c++

cimport cython
from libcpp.map cimport map
from libcpp.utility cimport pair
from libcpp.string cimport string
import numpy
cimport numpy

ctypedef void (*math_function_t)(double*, const double*, void* user_data) noexcept nogil

cdef class FastFunction:
    cdef readonly object _objref
    cdef math_function_t f_ptr
    cdef void *func_data
    cdef void call(self, double *out, double *inp) noexcept nogil

cdef class FastFunctionFactory:
    cdef object phase_record_factory
    cdef unicode phase_name
    cdef numpy.ndarray _cache
    cdef map[pair[string, string], int] _cache_property_map
    cdef int _cache_cur_idx
    cdef void** _cache_ptr
    cdef void* get_func(self, string property_name) except * nogil
    cdef void* get_grad(self, string property_name) except * nogil
    cdef void* get_hess(self, string property_name) except * nogil

@cython.final
cdef public class PhaseRecord(object)[type PhaseRecordType, object PhaseRecordObject]:
    cdef FastFunction _obj
    cdef FastFunction _formulaobj
    cdef FastFunction _formulagrad
    cdef FastFunction _formulahess
    cdef FastFunction _internal_cons_func
    cdef FastFunction _internal_cons_jac
    cdef FastFunction _mole_fractions
    cdef FastFunction _formulamoles
    cdef FastFunction _formulamoles_jac
    cdef FastFunction _formulamoles_hess
    cdef int num_elements
    cdef public bint linear_moles
    cdef public size_t num_internal_cons
    cdef public object phase_record_factory
    cdef public FastFunctionFactory function_factory
    cdef public object variables
    cdef public object state_variables
    cdef public object components
    cdef public object pure_elements
    cdef public object nonvacant_elements
    cdef public double[::1] molar_masses
    cdef public double[::1] parameters
    cdef public int phase_dof
    # Tables of 0 and 1 that the inner loops of the solver read for each constituent, without Python objects.
    # CompsetState.evaluate uses them to find the constituents of an absent component, and is_vacant_lattice uses them
    # to find the vacancies.
    # constituent_holds_element[k, e] is 1 if constituent k holds nonvacant element e, also through a species that is
    # made of species. The shape is (constituents, nonvacant elements).
    cdef readonly int[:, ::1] constituent_holds_element
    # constituent_is_vacancy[k, s] is 1 if constituent k is the vacancy of sublattice s. The shape is (constituents,
    # sublattices).
    cdef readonly int[:, ::1] constituent_is_vacancy
    cdef public int num_statevars
    cdef public unicode phase_name 
    cpdef void prop(self, double[::1] out, double[::1] dof, string property_name) except * nogil
    cpdef void prop_2d(self, double[::1] out, double[:, ::1] dof, string property_name) except * nogil
    cpdef void prop_parameters_2d(self, double[:, ::1] out, double[:, ::1] dof,
                                  double[:, ::1] parameters, string property_name) except * nogil
    cpdef void prop_grid(self, double[:, :, ::1] out, double[:, ::1] statevars, double[:, ::1] points,
                         double[:, ::1] parameters, string property_name) except * nogil
    cpdef void prop_grad(self, double[::1] out, double[::1] dof, string property_name) except * nogil
    cpdef void obj(self, double[::1] out, double[::1] dof) nogil
    cpdef void formulaobj(self, double[::1] out, double[::1] dof) nogil
    cpdef void obj_2d(self, double[::1] out, double[:, ::1] dof) nogil
    cpdef void obj_parameters_2d(self, double[:, ::1] out, double[:, ::1] dof, double[:, ::1] parameters) nogil
    cpdef void formulagrad(self, double[::1] out, double[::1] dof) nogil
    cpdef void formulahess(self, double[:,::1] out, double[::1] dof) nogil
    cpdef void internal_cons_func(self, double[::1] out, double[::1] dof) noexcept nogil
    cpdef void internal_cons_jac(self, double[:,::1] out, double[::1] dof) noexcept nogil
    cpdef void phase_local_cons_func(self, double[::1] out, double[::1] dof, FastFunction func) noexcept nogil
    cpdef void phase_local_cons_jac(self, double[:, ::1] out, double[::1] dof, FastFunction jac_func) noexcept nogil
    cdef void _call(self, FastFunction func, double* out, double[::1] dof) noexcept nogil
    cdef void _element(self, FastFunction func, double* out, double[::1] dof, int comp_idx, size_t size) noexcept nogil
    cpdef void mole_fractions(self, double[::1] out, double[::1] dof) noexcept nogil
    cpdef void mole_fractions_2d(self, double[:, ::1] out, double[:, ::1] dof) noexcept nogil
    cpdef void formulamoles(self, double[::1] out, double[::1] dof) noexcept nogil
    cpdef void formulamoles_jac(self, double[:, ::1] out, double[::1] dof) noexcept nogil
    cpdef void formulamoles_hess(self, double[:, :, ::1] out, double[::1] dof) noexcept nogil
    cpdef void formulamole_obj(self, double[::1] out, double[::1] dof, int comp_idx) noexcept nogil
    cpdef void formulamole_grad(self, double[::1] out, double[::1] dof, int comp_idx) noexcept nogil
    cpdef void formulamole_hess(self, double[:,::1] out, double[::1] dof, int comp_idx) noexcept nogil

