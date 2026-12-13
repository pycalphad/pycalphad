"""
The equilibrium problem at one point: the conditions written over the elements, with what they imply for each phase.
"""
import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport INFINITY


cdef int dependent_element(EquilibriumProblem problem) noexcept:
    "The one element with a free chemical potential that no fixed mole fraction is of, or -1"
    cdef int i, row, el
    cdef int dependent = -1
    for i in range(problem.free_chempot_indices.shape[0]):
        el = problem.free_chempot_indices[i]
        for row in range(problem.fraction_rhs.shape[0]):
            if problem.fraction_coefficients[row, el] != 0:
                break
        else:
            if dependent >= 0:
                return -1
            dependent = el
    return dependent


cdef bint is_mole_fraction(const double[::1] coefficients) noexcept:
    "Whether a row is the mole fraction of one element, with a largest coefficient of one and a next largest of zero"
    cdef double largest = -INFINITY
    cdef double second_largest = -INFINITY
    cdef int k
    for k in range(coefficients.shape[0]):
        if coefficients[k] > largest:
            second_largest = largest
            largest = coefficients[k]
        elif coefficients[k] > second_largest:
            second_largest = coefficients[k]
    return largest == 1 and second_largest == 0


cdef void use_dependent_balance(EquilibriumProblem problem):
    """
    If the mole fractions of all elements but one are fixed, the Newton steps use the balance of that dependent element
    in place of the balance of the element with the largest fixed fraction. Then the balance of a dilute dependent
    element has its own relative precision, and the largest fraction follows from the other fractions to the same
    relative precision. A present element with a fixed chemical potential has a free mole fraction, and then the
    dependent element does not have 1 - total.
    """
    cdef double[::1] rhs = problem.fraction_rhs
    cdef int dependent = dependent_element(problem)
    cdef int largest_row = 0
    cdef int row
    cdef double total = 0
    cdef bint mole_fractions = problem.chempot_rhs.shape[0] == 0 and \
        problem.fixed_chempot_indices.shape[0] == problem.absent_element_indices.shape[0]
    for row in range(rhs.shape[0]):
        mole_fractions = mole_fractions and is_mole_fraction(problem.fraction_coefficients[row])
        total += rhs[row]
        if rhs[row] > rhs[largest_row]:
            largest_row = row
    if 0 < rhs.shape[0] == problem.free_chempot_indices.shape[0] - 1 and dependent >= 0 and mole_fractions \
            and 1 - total < rhs[largest_row]:
        problem.balance_coefficients[largest_row, :] = 0
        problem.balance_coefficients[largest_row, dependent] = 1
        problem.balance_rhs[largest_row] = 1 - total


@cython.boundscheck(False)
cdef bint holds_absent_element(PhaseRecord phase_record, int i, const int[::1] absent_elements) noexcept:
    cdef int k
    for k in range(absent_elements.shape[0]):
        if phase_record.constituent_holds_element[i, absent_elements[k]]:
            return True
    return False


@cython.boundscheck(False)
cdef int[::1] absent_constituents(PhaseRecord phase_record, const int[::1] absent_elements):
    """
    The constituents that hold an absent element where another constituent of their sublattice holds no absent element,
    so that they stay at the lower limit. If every constituent of a sublattice holds an absent element, either a site
    ratio of zero removes the absent elements from the phase (the cations of an ionic liquid of neutral species), or
    every configuration of the phase holds an absent element.
    """
    cdef int[::1] fixed = np.zeros(phase_record.phase_dof, dtype=np.int32)
    cdef int i, j
    for i in range(phase_record.phase_dof):
        if not holds_absent_element(phase_record, i, absent_elements):
            continue
        for j in range(phase_record.phase_dof):
            if phase_record.constituent_sublattice[j] == phase_record.constituent_sublattice[i] and \
                    not holds_absent_element(phase_record, j, absent_elements):
                fixed[i] = 1
                break
    return fixed


cdef int[::1] NO_FIXED_CONSTITUENTS = np.zeros(0, dtype=np.int32)


cdef class EquilibriumProblem:
    """
    The conditions at one point as rows over the nonvacant elements: coefficients . x = rhs for the mole fractions x,
    coefficients . n = rhs for the moles n, coefficients . mu = rhs for the chemical potentials mu of several elements.
    The chemical potentials of single elements and the state variables that the conditions give are fixed values. The
    elements that only components with no amount have are absent. For each phase by name, the problem has the
    constituents that the conditions fix at the lower limit (fixed_constituents). The problem holds no phase records.

    Parameters
    ----------
    num_statevars : int
    fraction_coefficients, fraction_rhs, amount_coefficients, amount_rhs, chempot_coefficients, chempot_rhs : ndarray
        The rows of the conditions on fractions, amounts and chemical potentials of several elements
    condition_names : tuple of str
        The conditions of the rows, first of the fractions, then of the amounts, then of the chemical potentials
    fixed_chempot_indices, fixed_chempot_values : ndarray
        The elements with a fixed chemical potential, the absent elements too, and their chemical potentials
    absent_element_indices : ndarray
    fixed_statevar_indices, fixed_statevar_values : ndarray
        The state variables that the conditions give, and their values
    system_amount : float
        The moles of atoms of the system, or one if no condition gives them
    phase_records : sequence of PhaseRecord
        The phase records of the calculation, for the constituents that the absent elements fix
    """
    def __init__(self, int num_statevars, double[:, ::1] fraction_coefficients, double[::1] fraction_rhs,
                 double[:, ::1] amount_coefficients, double[::1] amount_rhs, double[:, ::1] chempot_coefficients,
                 double[::1] chempot_rhs, tuple condition_names, int[::1] fixed_chempot_indices,
                 double[::1] fixed_chempot_values, int[::1] absent_element_indices, int[::1] fixed_statevar_indices,
                 double[::1] fixed_statevar_values, double system_amount, object phase_records=(),
                 dict fixed_constituents=None):
        cdef PhaseRecord phase_record
        self.num_statevars = num_statevars
        self.num_elements = fraction_coefficients.shape[1]
        self.fraction_coefficients = fraction_coefficients
        self.fraction_rhs = fraction_rhs
        self.amount_coefficients = amount_coefficients
        self.amount_rhs = amount_rhs
        self.chempot_coefficients = chempot_coefficients
        self.chempot_rhs = chempot_rhs
        self.condition_names = condition_names
        order = np.argsort(fixed_chempot_indices, kind='stable')
        self.fixed_chempot_indices = np.asarray(fixed_chempot_indices)[order].astype(np.int32)
        self.fixed_chempot_values = np.asarray(fixed_chempot_values)[order].astype(np.float64)
        self.free_chempot_indices = np.setdiff1d(np.arange(self.num_elements), self.fixed_chempot_indices).astype(np.int32)
        self.absent_element_indices = absent_element_indices
        self.fixed_statevar_indices = fixed_statevar_indices
        self.fixed_statevar_values = fixed_statevar_values
        self.free_statevar_indices = np.setdiff1d(np.arange(num_statevars), fixed_statevar_indices).astype(np.int32)
        self.system_amount = system_amount
        self.balance_coefficients = np.array(fraction_coefficients)
        self.balance_rhs = np.array(fraction_rhs)
        use_dependent_balance(self)
        self.fixed_constituents = {} if fixed_constituents is None else fixed_constituents
        if absent_element_indices.shape[0] > 0 and fixed_constituents is None:
            for phase_record in phase_records:
                self.fixed_constituents[phase_record.phase_name] = absent_constituents(phase_record,
                                                                                       absent_element_indices)

    def __reduce__(self):
        return EquilibriumProblem, (self.num_statevars, np.array(self.fraction_coefficients), np.array(self.fraction_rhs),
                np.array(self.amount_coefficients), np.array(self.amount_rhs), np.array(self.chempot_coefficients),
                np.array(self.chempot_rhs), self.condition_names, np.array(self.fixed_chempot_indices),
                np.array(self.fixed_chempot_values), np.array(self.absent_element_indices),
                np.array(self.fixed_statevar_indices), np.array(self.fixed_statevar_values), self.system_amount, (),
                {name: np.array(fixed) for name, fixed in self.fixed_constituents.items()})

    cdef const int[::1] constituents_fixed_in(self, str phase_name):
        "The constituents of the phase that the conditions fix at the lower limit (one or zero for each), or none."
        fixed = self.fixed_constituents.get(phase_name)
        return NO_FIXED_CONSTITUENTS if fixed is None else fixed

    cdef EquilibriumProblem copy(self):
        "A shallow copy, whose fields can be set to other arrays."
        cdef EquilibriumProblem other = EquilibriumProblem.__new__(EquilibriumProblem)
        other.num_statevars, other.num_elements, other.system_amount = \
            self.num_statevars, self.num_elements, self.system_amount
        other.fraction_coefficients, other.fraction_rhs = self.fraction_coefficients, self.fraction_rhs
        other.amount_coefficients, other.amount_rhs = self.amount_coefficients, self.amount_rhs
        other.chempot_coefficients, other.chempot_rhs = self.chempot_coefficients, self.chempot_rhs
        other.balance_coefficients, other.balance_rhs = self.balance_coefficients, self.balance_rhs
        other.condition_names = self.condition_names
        other.fixed_chempot_indices, other.fixed_chempot_values = self.fixed_chempot_indices, self.fixed_chempot_values
        other.free_chempot_indices, other.absent_element_indices = self.free_chempot_indices, self.absent_element_indices
        other.fixed_statevar_indices, other.fixed_statevar_values = self.fixed_statevar_indices, self.fixed_statevar_values
        other.free_statevar_indices = self.free_statevar_indices
        other.fixed_constituents = self.fixed_constituents
        return other

    def chemical_potentials(self):
        "The chemical potentials of the elements, which are the fixed chemical potentials and zero for the others."
        result = np.zeros(self.num_elements)
        result[np.asarray(self.fixed_chempot_indices)] = self.fixed_chempot_values
        return result

    def of_mole_fractions(self):
        """
        Coefficients and right-hand sides of all rows on the mole fractions of the elements. The rows are the fixed
        fractions, the sum of the fractions, which is one, and the ratios of the fixed amounts.
        """
        amount_coefficients = np.asarray(self.amount_coefficients)
        amount_rhs = np.asarray(self.amount_rhs)
        ratios = [amount_rhs[0] * row - rhs * amount_coefficients[0]
                  for row, rhs in zip(amount_coefficients[1:], amount_rhs[1:])]
        coefficients = np.concatenate([self.fraction_coefficients, np.ones((1, self.num_elements)),
                                       np.array(ratios, dtype=np.float64).reshape(-1, self.num_elements)])
        return coefficients, np.concatenate([self.fraction_rhs, [1.0], np.zeros(len(ratios))])

