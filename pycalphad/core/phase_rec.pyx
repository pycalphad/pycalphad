# distutils: language = c++
"""
The phase record: the functions of one phase that the core uses, as compiled functions with the C ABI
f(out, in, user_data), and the tables of its constituents.
"""
cimport cython
from libc.stdlib cimport malloc, calloc, free
from libc.string cimport memcpy
import numpy as np
cimport numpy as np
import ctypes


cdef class FastFunction:
    """
    A compiled function with the C ABI f(out, in, user_data), from an object with as_ctypes(), which gives the function
    pointer and its user data. The object stays referenced, so that the compiled code stays in memory.
    """
    def __cinit__(self, object func):
        if func is None:
            self.f_ptr = NULL
            self.func_data = NULL
            return
        if isinstance(func, FastFunction):
            func = func._objref
        self._objref = func
        addr1, addr2 = func.as_ctypes()
        self.f_ptr = (<math_function_t*><size_t>ctypes.addressof(addr1))[0]
        self.func_data =  (<void**><size_t>ctypes.addressof(addr2))[0]

    def __reduce__(self):
        return FastFunction, (self._objref,)

    cdef void call(self, double *out, const double *inp) noexcept nogil:
        if self.f_ptr != NULL:
            self.f_ptr(out, inp, self.func_data)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void call_with_parameters(FastFunction func, double* out, const double* dof, int num_dof,
                               const double[::1] parameters) noexcept nogil:
    "Call the function with the num_dof degrees of freedom followed by the parameters."
    cdef double* inputs
    cdef int j
    if parameters.shape[0] == 0:
        func.call(out, dof)
        return
    inputs = <double *> malloc((num_dof + parameters.shape[0]) * sizeof(double))
    memcpy(inputs, dof, num_dof * sizeof(double))
    for j in range(parameters.shape[0]):
        inputs[num_dof + j] = parameters[j]
    func.call(out, inputs)
    free(inputs)


@cython.boundscheck(False)
@cython.wraparound(False)
def evaluate_grid(FastFunction func, double[:, :, ::1] out, const double[:, ::1] statevars, const double[:, ::1] points,
                  const double[:, ::1] parameters, int num_dof):
    """
    out[i, j, k] is the function at statevars[i], points[j] and parameters[k], for each combination, without an array of
    all combinations. The degrees of freedom are a row of statevars followed by a row of points. statevars has no
    columns if each row of points starts with its own state variables.
    """
    cdef size_t i, j, k, idx
    cdef size_t num_leading = statevars.shape[1]
    cdef double* x = <double *> malloc((num_dof + parameters.shape[1]) * sizeof(double))
    with nogil:
        for i in range(statevars.shape[0]):
            for idx in range(num_leading):
                x[idx] = statevars[i, idx]
            for k in range(parameters.shape[0]):
                for idx in range(parameters.shape[1]):
                    x[num_dof + idx] = parameters[k, idx]
                for j in range(points.shape[0]):
                    for idx in range(num_leading, num_dof):
                        x[idx] = points[j, idx - num_leading]
                    func.call(&out[i, j, k], x)
    free(x)


@cython.boundscheck(False)
@cython.wraparound(False)
def evaluate_rows(FastFunction func, double[:, ::1] out, const double[:, ::1] dof, int num_dof,
                  const double[::1] parameters):
    "out[i] is the function at the first num_dof columns of dof[i], with the parameters."
    cdef int i
    with nogil:
        for i in range(dof.shape[0]):
            call_with_parameters(func, &out[i, 0], &dof[i, 0], num_dof, parameters)


cdef class PhaseRecord:
    """
    The functions of one phase that the core uses, and the tables of its constituents. Every function is compiled when
    the phase record is made. The functions take the state variables, then the site fractions, then the parameters:
    the energy G and its gradient and Hessian, the molar energy GM, the moles of each nonvacant element per formula
    unit with their Jacobian (and Hessian, if the moles are not linear in the site fractions), the mole fractions, and
    the internal constraints and their Jacobian. The phase record holds no reference to the source that made it.

    Parameters
    ----------
    phase_name : str
    nonvacant_elements, state_variable_names, site_fraction_names : tuple of str
    constituent_sublattice : ndarray of int
        The sublattice of each constituent
    constituent_is_vacancy : ndarray of int
        Whether each constituent is a vacancy, by sublattice
    constituent_holds_element : ndarray of int
        Whether each constituent holds each nonvacant element
    constituent_charge : ndarray
        The charge of each constituent
    parameters : ndarray
        The parameter values of the functions, an array that the source can change between calculations
    functions : dict
        'G', 'G_gradient', 'G_hessian', 'GM', 'moles', 'moles_jacobian', 'moles_hessian' (None if the moles are linear),
        'X', 'constraints' and 'constraints_jacobian', each an object with as_ctypes()
    num_internal_cons : int
        The number of internal constraints
    """
    def __init__(self, str phase_name, tuple nonvacant_elements, tuple state_variable_names, tuple site_fraction_names,
                 int[::1] constituent_sublattice, int[:, ::1] constituent_is_vacancy,
                 int[:, ::1] constituent_holds_element, double[::1] constituent_charge, double[::1] parameters,
                 dict functions, int num_internal_cons):
        self.phase_name = phase_name
        self.nonvacant_elements = nonvacant_elements
        self.state_variable_names = state_variable_names
        self.site_fraction_names = site_fraction_names
        self.num_elements = len(nonvacant_elements)
        self.num_statevars = len(state_variable_names)
        self.phase_dof = len(site_fraction_names)
        self.constituent_sublattice = constituent_sublattice
        self.constituent_is_vacancy = constituent_is_vacancy
        self.constituent_holds_element = constituent_holds_element
        self.constituent_charge = constituent_charge
        vacancies = np.asarray(constituent_is_vacancy)
        self.vacancy_endmember = vacancies.sum(axis=1, dtype=float) if np.all(vacancies.any(axis=0)) else np.zeros(0)
        self.parameters = parameters
        self._energy = FastFunction(functions['G'])
        self._energy_gradient = FastFunction(functions['G_gradient'])
        self._energy_hessian = FastFunction(functions['G_hessian'])
        self._molar_energy = FastFunction(functions['GM'])
        self._moles = FastFunction(functions['moles'])
        self._moles_jacobian = FastFunction(functions['moles_jacobian'])
        self._moles_hessian = FastFunction(functions['moles_hessian'])
        self._mole_fractions = FastFunction(functions['X'])
        self._constraints = FastFunction(functions['constraints'])
        self._constraint_jacobian = FastFunction(functions['constraints_jacobian'])
        self.linear_moles = functions['moles_hessian'] is None
        self.num_internal_cons = num_internal_cons

    cdef void call(self, FastFunction func, double* out, const double* dof) noexcept nogil:
        call_with_parameters(func, out, dof, self.num_statevars + self.phase_dof, self.parameters)

    cdef void energy(self, double* out, const double* dof) noexcept nogil:
        self.call(self._energy, out, dof)

    cdef void energy_gradient(self, double* out, const double* dof) noexcept nogil:
        self.call(self._energy_gradient, out, dof)

    cdef void energy_hessian(self, double* out, const double* dof) noexcept nogil:
        self.call(self._energy_hessian, out, dof)

    cdef void molar_energy(self, double* out, const double* dof) noexcept nogil:
        self.call(self._molar_energy, out, dof)

    cdef void moles(self, double* out, const double* dof) noexcept nogil:
        "Moles of the nonvacant elements per formula unit."
        self.call(self._moles, out, dof)

    cdef void moles_jacobian(self, double* out, const double* dof) noexcept nogil:
        self.call(self._moles_jacobian, out, dof)

    cdef void moles_hessian(self, double* out, const double* dof) noexcept nogil:
        "Zero if the moles are linear in the site fractions (linear_moles), without an evaluation."
        cdef int num_dof = self.num_statevars + self.phase_dof
        cdef int i
        if self.linear_moles:
            for i in range(self.num_elements * num_dof * num_dof):
                out[i] = 0
        else:
            self.call(self._moles_hessian, out, dof)

    cdef void mole_fractions_at(self, double* out, const double* dof) noexcept nogil:
        "Mole fractions of the nonvacant elements."
        self.call(self._mole_fractions, out, dof)

    cdef void constraints(self, double* out, const double* dof) noexcept nogil:
        self.call(self._constraints, out, dof)

    cdef void constraint_jacobian(self, double* out, const double* dof) noexcept nogil:
        self.call(self._constraint_jacobian, out, dof)

    def molar_energies(self, const double[::1] statevars, const double[:, ::1] points):
        "GM at the state variables of each row of site fractions."
        out = np.zeros((1, points.shape[0], 1))
        evaluate_grid(self._molar_energy, out, np.atleast_2d(statevars), points, np.atleast_2d(self.parameters),
                      self.num_statevars + self.phase_dof)
        return out[0, :, 0]

    # The functions for Python callers. dof has the state variables, then the site fractions.

    def formulaobj(self, double[::1] out, const double[::1] dof):
        self.energy(&out[0], &dof[0])

    def formulagrad(self, double[::1] out, const double[::1] dof):
        self.energy_gradient(&out[0], &dof[0])

    def formulahess(self, double[:, ::1] out, const double[::1] dof):
        self.energy_hessian(&out[0, 0], &dof[0])

    def obj(self, double[::1] out, const double[::1] dof):
        self.molar_energy(&out[0], &dof[0])

    def obj_2d(self, double[::1] out, const double[:, ::1] dof):
        cdef int i
        for i in range(dof.shape[0]):
            self.molar_energy(&out[i], &dof[i, 0])

    def formulamoles(self, double[::1] out, const double[::1] dof):
        self.moles(&out[0], &dof[0])

    def formulamoles_jac(self, double[:, ::1] out, const double[::1] dof):
        self.moles_jacobian(&out[0, 0], &dof[0])

    def formulamoles_hess(self, double[:, :, ::1] out, const double[::1] dof):
        self.moles_hessian(&out[0, 0, 0], &dof[0])

    def mole_fractions(self, double[::1] out, const double[::1] dof):
        self.mole_fractions_at(&out[0], &dof[0])

    def mole_fractions_2d(self, double[:, ::1] out, const double[:, ::1] dof):
        "Mole fractions of the nonvacant elements at every row of dof."
        cdef int i
        for i in range(dof.shape[0]):
            self.mole_fractions_at(&out[i, 0], &dof[i, 0])

    def internal_cons_func(self, double[::1] out, const double[::1] dof):
        self.constraints(&out[0], &dof[0])

    def internal_cons_jac(self, double[:, ::1] out, const double[::1] dof):
        self.constraint_jacobian(&out[0, 0], &dof[0])

    def _element(self, FastFunction func, double[::1] out, const double[::1] dof, int comp_idx, size_t size):
        "The `size` values of one element from a function of all elements, for callers that use one element at a time."
        cdef double* values = <double *> calloc(self.num_elements * size, sizeof(double))
        self.call(func, values, &dof[0])
        memcpy(&out[0], values + comp_idx * size, size * sizeof(double))
        free(values)

    def formulamole_obj(self, double[::1] out, const double[::1] dof, int comp_idx):
        self._element(self._moles, out, dof, comp_idx, 1)

    def formulamole_grad(self, double[::1] out, const double[::1] dof, int comp_idx):
        self._element(self._moles_jacobian, out, dof, comp_idx, self.num_statevars + self.phase_dof)

    def formulamole_hess(self, double[:, ::1] out, const double[::1] dof, int comp_idx):
        cdef int num_dof = self.num_statevars + self.phase_dof
        if self.linear_moles:
            out[:, :] = 0
        else:
            self._element(self._moles_hessian, np.asarray(out).reshape(-1), dof, comp_idx, num_dof ** 2)
