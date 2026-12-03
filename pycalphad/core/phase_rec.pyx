# distutils: language = c++

cimport cython
from libcpp.map cimport map
from libcpp.utility cimport pair
from libcpp.string cimport string
from cython.operator cimport dereference as deref
from libc.stdlib cimport malloc, calloc, free
from libc.string cimport memcpy
import numpy as np
cimport numpy as np
import pycalphad.variables as v
import ctypes

cdef class FastFunction:
    """``FastFunction`` provides a stable(-ish) interface that encapsulates SymEngine function pointers.
    """
    def __cinit__(self, object func):
        if func is None:
            self.f_ptr = NULL
            self.func_data = NULL
            return
        if isinstance(func, FastFunction):
            func = func._objref
        # Preserve reference to object to prevent garbage collection
        self._objref = func
        addr1, addr2 = func.as_ctypes()
        self.f_ptr = (<math_function_t*><size_t>ctypes.addressof(addr1))[0]
        self.func_data =  (<void**><size_t>ctypes.addressof(addr2))[0]
    def __reduce__(self):
        return FastFunction, (self._objref,)
    cdef void call(self, double *out, double *inp) noexcept nogil:
        if self.f_ptr != NULL:
            self.f_ptr(out, inp, self.func_data)

cdef class FastFunctionFactory:
    def __cinit__(self, phase_record_factory, phase_name):
        cdef int INITIAL_CACHE_SIZE = 100
        self.phase_record_factory = phase_record_factory
        self.phase_name = phase_name
        self._cache = np.empty(INITIAL_CACHE_SIZE, dtype='object')
        self._cache_ptr = <void**> self._cache.data
        self._cache_cur_idx = -1

    cdef void* get_func(self, string property_name) except * nogil:
        cdef pair[string, string] cache_key = pair[string, string](string(<char*>'func'), property_name)
        cdef map[pair[string, string], int].iterator it
        it = self._cache_property_map.find(cache_key)
        if it == self._cache_property_map.end():
            with gil:
                self._cache_cur_idx += 1
                if self._cache_cur_idx > self._cache.shape[0]:
                    raise ValueError('Cache error')
                self._cache[self._cache_cur_idx] = FastFunction(self.phase_record_factory.get_phase_property(self.phase_name, (<bytes>property_name).decode('utf-8'), include_grad=False, include_hess=False).func)
                self._cache_property_map[cache_key] = self._cache_cur_idx
            it = self._cache_property_map.find(cache_key)
        return <void*>self._cache_ptr[deref(it).second]

    cdef void* get_grad(self, string property_name) except * nogil:
        cdef pair[string, string] cache_key = pair[string, string](string(<char*>'grad'), property_name)
        cdef map[pair[string, string], int].iterator it
        it = self._cache_property_map.find(cache_key)
        if it == self._cache_property_map.end():
            with gil:
                self._cache_cur_idx += 1
                if self._cache_cur_idx > self._cache.shape[0]:
                    raise ValueError('Cache error')
                # The solver differentiates the formula energy twice: one build for its gradient and its Hessian
                self._cache[self._cache_cur_idx] = FastFunction(self.phase_record_factory.get_phase_property(self.phase_name, (<bytes>property_name).decode('utf-8'), include_grad=True, include_hess=property_name == b'G', include_obj=False).grad)
                self._cache_property_map[cache_key] = self._cache_cur_idx
            it = self._cache_property_map.find(cache_key)
        return <void*>self._cache_ptr[deref(it).second]

    cdef void* get_hess(self, string property_name) except * nogil:
        cdef pair[string, string] cache_key = pair[string, string](string(<char*>'hess'), property_name)
        cdef map[pair[string, string], int].iterator it
        it = self._cache_property_map.find(cache_key)
        if it == self._cache_property_map.end():
            with gil:
                self._cache_cur_idx += 1
                if self._cache_cur_idx > self._cache.shape[0]:
                    raise ValueError('Cache error')
                self._cache[self._cache_cur_idx] = FastFunction(self.phase_record_factory.get_phase_property(self.phase_name, (<bytes>property_name).decode('utf-8'), include_grad=property_name == b'G', include_hess=True, include_obj=False).hess)
                self._cache_property_map[cache_key] = self._cache_cur_idx
            it = self._cache_property_map.find(cache_key)
        return <void*>self._cache_ptr[deref(it).second]

@cython.boundscheck(False)
@cython.wraparound(False)
cdef double* alloc_dof_with_parameters(double[::1] dof, double[::1] parameters) nogil:
    """Remember to free() if parameters.shape[0] > 0"""
    cdef double* dof_concat
    cdef int j
    cdef int num_dof = dof.shape[0] + parameters.shape[0]
    if parameters.shape[0] == 0:
        dof_concat = &dof[0]
    else:
        dof_concat = <double *> malloc(num_dof * sizeof(double))
        for j in range(0,dof.shape[0]):
            dof_concat[j] = dof[j]
        for j in range(dof.shape[0], num_dof):
            dof_concat[j] = parameters[j - dof.shape[0]]
    return dof_concat

@cython.boundscheck(False)
@cython.wraparound(False)
cdef double* alloc_dof_with_parameters_vectorized(double[:, ::1] dof, double[::1] parameters) nogil:
    """Remember to free() if parameters.shape[0] > 0"""
    cdef double* dof_concat
    cdef int i, j
    cdef int num_inps = dof.shape[0]
    cdef int num_dof = dof.shape[1] + parameters.shape[0]

    if parameters.shape[0] == 0:
        dof_concat = &dof[0, 0]
    else:
        dof_concat = <double *> malloc(num_inps * num_dof * sizeof(double))
        for i in range(num_inps):
            for j in range(0,dof.shape[1]):
                dof_concat[i * num_dof + j] = dof[i, j]
            for j in range(dof.shape[1], num_dof):
                dof_concat[i * num_dof + j] = parameters[j - dof.shape[1]]
    return dof_concat


def _elements(species, components):
    "The elements of a species. A constituent can be a species itself (name: Species), like the ions of a quadruplet."
    elements = set()
    for name in species.constituents:
        constituent = components.get(name)
        elements |= {name} if constituent is None or name in constituent.constituents else _elements(constituent, components)
    return elements


cdef public class PhaseRecord(object)[type PhaseRecordType, object PhaseRecordObject]:
    """
    This object exposes a common API to the solver so it doesn't need to know about the differences
    between Model implementations. PhaseRecords are immutable after initialization.
    """
    def __reduce__(self):
            return PhaseRecord, (self.phase_record_factory, self.phase_name)

    def __cinit__(self, object phase_record_factory, str phase_name):
        self.phase_record_factory = phase_record_factory
        self.components = phase_record_factory.comps
        self.phase_name = phase_name
        self.variables = phase_record_factory.models[phase_name].site_fractions
        self.state_variables = phase_record_factory.state_variables
        self.num_statevars = len(phase_record_factory.state_variables)
        self.pure_elements = phase_record_factory.pure_elements
        self.nonvacant_elements = phase_record_factory.nonvacant_elements
        self.basis_components = phase_record_factory.basis_components
        self.basis_component_index = phase_record_factory.basis_component_index
        self.component_basis = phase_record_factory.component_basis
        self.component_basis_inv_T = phase_record_factory.component_basis_inv_T
        self.component_molar_masses = phase_record_factory.component_molar_masses
        self.basis_is_trivial = phase_record_factory.basis_is_trivial
        self.molar_masses = phase_record_factory.molar_masses
        self.parameters = phase_record_factory.param_values
        
        self.phase_dof = len(phase_record_factory.models[phase_name].site_fractions)
        species = {str(sp): sp for sp in self.components}
        self.element_in_constituent = np.array([[element in _elements(variable.species, species) for variable in self.variables]
                                                for element in self.nonvacant_elements], dtype=np.int32).reshape(-1, self.phase_dof)
        sublattices = sorted({variable.sublattice_index for variable in self.variables})
        self.vacancy_in_sublattice = np.array([[variable.sublattice_index == sublattice and variable.species.number_of_atoms == 0
                                                for variable in self.variables] for sublattice in sublattices], dtype=np.int32).reshape(-1, self.phase_dof)

        self.function_factory = FastFunctionFactory(phase_record_factory, phase_name)

        constraints = phase_record_factory.get_phase_constraints(phase_name)
        self._internal_cons_func = FastFunction(constraints.internal_cons_func)
        self._internal_cons_jac = FastFunction(constraints.internal_cons_jac)
        self.num_internal_cons = constraints.num_internal_cons
        self.num_elements = len(self.nonvacant_elements)
        self._mole_fractions = FastFunction(phase_record_factory.get_phase_moles(phase_name, per_formula_unit=False).cons_func)
        formulamoles = phase_record_factory.get_phase_moles(phase_name, per_formula_unit=True)
        self._formulamoles = FastFunction(formulamoles.cons_func)
        self._formulamoles_jac = FastFunction(formulamoles.cons_jac)
        self._formulamoles_hess = FastFunction(formulamoles.cons_hess)
        self.linear_moles = formulamoles.cons_hess is None

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void prop(self, double[::1] outp, double[::1] dof, string property_name) except * nogil:
        self._call(<FastFunction>self.function_factory.get_func(property_name), &outp[0], dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void prop_2d(self, double[::1] outp, double[:, ::1] dof, string property_name) except * nogil:
        # dof.shape[1] may be oversized by the caller; do not trust it
        cdef double* dof_concat = alloc_dof_with_parameters_vectorized(dof[:, :self.num_statevars+self.phase_dof], self.parameters)
        cdef int i
        cdef int num_inps = dof.shape[0]
        cdef int num_dof = self.num_statevars + self.phase_dof + self.parameters.shape[0]
        cdef void* callptr = self.function_factory.get_func(property_name)
        for i in range(num_inps):
           (<FastFunction>callptr).call(&outp[i], &dof_concat[i * num_dof])
        if self.parameters.shape[0] > 0:
            free(dof_concat)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void prop_parameters_2d(self, double[:, ::1] outp, double[:, ::1] dof,
                                  double[:, ::1] parameters, string property_name) except * nogil:
        """
        Calculate objective function using custom parameters.
        Note dof and parameters are vectorized separately, i.e., broadcast against each other.
        Let dof.shape[0] = M and parameters.shape[0] = N
        Then outp.shape = (M,N)
        """
        # dof.shape[1] may be oversized by the caller; do not trust it
        cdef size_t i, j, dof_idx, param_idx
        cdef size_t num_dof_inps = dof.shape[0]
        cdef size_t num_param_inps = parameters.shape[0]
        # We are trusting parameters.shape[1] to be sized correctly here
        cdef size_t num_params = parameters.shape[1]
        cdef size_t num_dof = self.num_statevars + self.phase_dof + num_params
        cdef size_t dof_offset = self.num_statevars + self.phase_dof
        cdef double* dof_concat = <double *> malloc(num_param_inps * num_dof * sizeof(double))
        for i in range(num_dof_inps):
            # Initialize all parameter arrays with current dof
            for j in range(num_param_inps):
                for dof_idx in range(num_dof-num_params):
                    dof_concat[j * num_dof + dof_idx] = dof[i, dof_idx]
                for param_idx in range(num_params):
                    dof_concat[j * num_dof + dof_offset + param_idx] = parameters[j, param_idx]
            for j in range(num_param_inps):
                (<FastFunction>self.function_factory.get_func(property_name)).call(&outp[i,j], &dof_concat[j * num_dof])
        free(dof_concat)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void prop_grid(self, double[:, :, ::1] outp, double[:, ::1] statevars, double[:, ::1] points,
                         double[:, ::1] parameters, string property_name) except * nogil:
        """
        outp[i, j, k] is the property at statevars[i], points[j] and parameters[k]: every combination, without an
        array of all of them. A row of statevars followed by a row of points are the degrees of freedom. statevars
        has no columns where each row of points starts with state variables of its own.
        """
        cdef size_t i, j, k, idx
        cdef size_t num_leading = statevars.shape[1]
        cdef size_t num_dof = self.num_statevars + self.phase_dof
        cdef void* func = self.function_factory.get_func(property_name)
        cdef double* x = <double *> malloc((num_dof + parameters.shape[1]) * sizeof(double))
        for i in range(statevars.shape[0]):
            for idx in range(num_leading):
                x[idx] = statevars[i, idx]
            for k in range(parameters.shape[0]):
                for idx in range(parameters.shape[1]):
                    x[num_dof + idx] = parameters[k, idx]
                for j in range(points.shape[0]):
                    for idx in range(num_leading, num_dof):
                        x[idx] = points[j, idx - num_leading]
                    (<FastFunction>func).call(&outp[i, j, k], x)
        free(x)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void prop_grad(self, double[::1] out, double[::1] dof, string property_name) except * nogil:
        self._call(<FastFunction>self.function_factory.get_grad(property_name), &out[0], dof)

    cpdef void obj(self, double[::1] outp, double[::1] dof) nogil:
        self.prop(outp, dof, <char*>'GM')

    cpdef void formulaobj(self, double[::1] outp, double[::1] dof) nogil:
        self.prop(outp, dof, <char*>'G')

    cpdef void obj_2d(self, double[::1] outp, double[:, ::1] dof) nogil:
        self.prop_2d(outp, dof, <char*>'GM')

    cpdef void obj_parameters_2d(self, double[:, ::1] outp, double[:, ::1] dof, double[:, ::1] parameters) nogil:
        self.prop_parameters_2d(outp, dof, parameters, <char*>'GM')

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void formulagrad(self, double[::1] out, double[::1] dof) nogil:
        self._call(<FastFunction>self.function_factory.get_grad(<char*>'G'), &out[0], dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void formulahess(self, double[:, ::1] out, double[::1] dof) nogil:
        self._call(<FastFunction>self.function_factory.get_hess(<char*>'G'), &out[0, 0], dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void internal_cons_func(self, double[::1] out, double[::1] dof) noexcept nogil:
        self._call(self._internal_cons_func, &out[0], dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void internal_cons_jac(self, double[:, ::1] out, double[::1] dof) noexcept nogil:
        self._call(self._internal_cons_jac, &out[0, 0], dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void phase_local_cons_func(self, double[::1] out, double[::1] dof, FastFunction func) noexcept nogil:
        self._call(func, &out[0], dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void phase_local_cons_jac(self, double[:, ::1] out, double[::1] dof, FastFunction jac_func) noexcept nogil:
        self._call(jac_func, &out[0, 0], dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef void _call(self, FastFunction func, double* out, double[::1] dof) noexcept nogil:
        # dof.shape[0] may be oversized by the caller; do not trust it
        cdef double* dof_concat = alloc_dof_with_parameters(dof[:self.num_statevars+self.phase_dof], self.parameters)
        func.call(out, dof_concat)
        if self.parameters.shape[0] > 0:
            free(dof_concat)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void mole_fractions(self, double[::1] out, double[::1] dof) noexcept nogil:
        "Mole fractions of the nonvacant elements."
        self._call(self._mole_fractions, &out[0], dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void mole_fractions_2d(self, double[:, ::1] out, double[:, ::1] dof) noexcept nogil:
        "Mole fractions of the nonvacant elements at every row of dof."
        cdef int i
        for i in range(dof.shape[0]):
            self._call(self._mole_fractions, &out[i, 0], dof[i])

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void formulamoles(self, double[::1] out, double[::1] dof) noexcept nogil:
        "Moles of the nonvacant elements per formula unit."
        self._call(self._formulamoles, &out[0], dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void formulamoles_jac(self, double[:, ::1] out, double[::1] dof) noexcept nogil:
        self._call(self._formulamoles_jac, &out[0, 0], dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void formulamoles_hess(self, double[:, :, ::1] out, double[::1] dof) noexcept nogil:
        "Zero where the moles are linear in the site fractions (linear_moles): there is nothing to evaluate."
        if self.linear_moles:
            out[:, :, :] = 0
        else:
            self._call(self._formulamoles_hess, &out[0, 0, 0], dof)

    cdef void _element(self, FastFunction func, double* out, double[::1] dof, int comp_idx, size_t size) noexcept nogil:
        "What a function of every element gives for one of them (size values), for callers that go element by element."
        cdef double* values = <double *> calloc(self.num_elements * size, sizeof(double))
        self._call(func, values, dof)
        memcpy(out, values + comp_idx * size, size * sizeof(double))
        free(values)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void formulamole_obj(self, double[::1] out, double[::1] dof, int comp_idx) noexcept nogil:
        self._element(self._formulamoles, &out[0], dof, comp_idx, 1)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void formulamole_grad(self, double[::1] out, double[::1] dof, int comp_idx) noexcept nogil:
        self._element(self._formulamoles_jac, &out[0], dof, comp_idx, self.num_statevars + self.phase_dof)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void formulamole_hess(self, double[:,::1] out, double[::1] dof, int comp_idx) noexcept nogil:
        self._element(self._formulamoles_hess, &out[0, 0], dof, comp_idx, (self.num_statevars + self.phase_dof) ** 2)
