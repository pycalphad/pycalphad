"""
The equilibrium problem at one point: the conditions written over the elements, with what they imply for each phase.
"""
import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport INFINITY
from pycalphad.core.constants import COMPOSITION_RESOLUTION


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


def constituents_holding_absent_elements(PhaseRecord phase_record, const int[::1] absent_elements):
    "The constituents of the phase that the absent elements fix at the lower limit (absent_constituents)."
    return np.asarray(absent_constituents(phase_record, absent_elements))


cdef class PhaseConditions:
    """
    What the conditions at a point imply for one phase: the constituents that they fix at the lower limit, and the
    phase-local conditions as rows. A row on the moles M of the elements per formula unit is coefficients . M = 0, for
    example (x(AL) - 0.3) . M = 0 for X(LIQUID, AL) = 0.3. A row on a site fraction is y[index] = value.

    Parameters
    ----------
    fixed_constituents : ndarray of int
        One for each constituent that the conditions fix at the lower limit, else zero, or a size zero array for none
    moles_coefficients : ndarray
        The rows of the phase-local conditions on the moles of the elements
    site_fraction_indices, site_fraction_values : ndarray
        The constituents and the values of the phase-local conditions on site fractions
    """
    def __init__(self, int[::1] fixed_constituents, double[:, ::1] moles_coefficients, int[::1] site_fraction_indices,
                 double[::1] site_fraction_values):
        self.fixed_constituents = fixed_constituents
        self.moles_coefficients = moles_coefficients
        self.site_fraction_indices = site_fraction_indices
        self.site_fraction_values = site_fraction_values
        self.num_conditions = moles_coefficients.shape[0] + site_fraction_indices.shape[0]

    def __reduce__(self):
        return PhaseConditions, (np.array(self.fixed_constituents), np.array(self.moles_coefficients),
                                 np.array(self.site_fraction_indices), np.array(self.site_fraction_values))


cdef PhaseConditions NO_CONDITIONS = PhaseConditions(np.zeros(0, dtype=np.int32), np.zeros((0, 0)),
                                                     np.zeros(0, dtype=np.int32), np.zeros(0))


cdef class EquilibriumProblem:
    """
    The conditions at one point as rows over the nonvacant elements: coefficients . x = rhs for the mole fractions x,
    coefficients . n = rhs for the moles n, coefficients . mu = rhs for the chemical potentials mu of several elements.
    The chemical potentials of single elements and the state variables that the conditions give are fixed values. The
    elements that only components with no amount have are absent. For each phase by name, the problem has the
    constituents that the conditions fix at the lower limit and its phase-local conditions (PhaseConditions). The
    problem holds no phase records.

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
    phases : dict
        The PhaseConditions of each phase by name, for the phases that the conditions imply something for
    """
    def __init__(self, int num_statevars, double[:, ::1] fraction_coefficients, double[::1] fraction_rhs,
                 double[:, ::1] amount_coefficients, double[::1] amount_rhs, double[:, ::1] chempot_coefficients,
                 double[::1] chempot_rhs, tuple condition_names, int[::1] fixed_chempot_indices,
                 double[::1] fixed_chempot_values, int[::1] absent_element_indices, int[::1] fixed_statevar_indices,
                 double[::1] fixed_statevar_values, double system_amount, dict phases=None):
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
        self.phases = {} if phases is None else phases

    def __reduce__(self):
        return EquilibriumProblem, (self.num_statevars, np.array(self.fraction_coefficients), np.array(self.fraction_rhs),
                np.array(self.amount_coefficients), np.array(self.amount_rhs), np.array(self.chempot_coefficients),
                np.array(self.chempot_rhs), self.condition_names, np.array(self.fixed_chempot_indices),
                np.array(self.fixed_chempot_values), np.array(self.absent_element_indices),
                np.array(self.fixed_statevar_indices), np.array(self.fixed_statevar_values), self.system_amount,
                self.phases)

    cdef PhaseConditions of_phase(self, str phase_name):
        "What the conditions imply for the phase."
        return self.phases.get(phase_name, NO_CONDITIONS)

    def phase_conditions(self, str phase_name):
        "What the conditions imply for the phase (PhaseConditions)."
        return self.of_phase(phase_name)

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
        other.phases = self.phases
        return other

    def chemical_potentials(self):
        "The chemical potentials of the elements, which are the fixed chemical potentials and zero for the others."
        result = np.zeros(self.num_elements)
        result[np.asarray(self.fixed_chempot_indices)] = self.fixed_chempot_values
        return result

    def fixes_negative_composition(self):
        """
        Whether the rows on the mole fractions of the elements (of_mole_fractions) fix a negative mole fraction of an
        element, for example X(A) + X(B) > 1 in A-B-C. A negative fraction of a component of several elements can leave
        positive fractions of the elements, for example X(O2) = -0.1 in the basis AO2, B2O3, O2.
        """
        coefficients, rhs = self.of_mole_fractions()
        if coefficients.shape[0] != coefficients.shape[1]:
            return False
        try:
            return bool(np.any(np.linalg.solve(coefficients, rhs) < -COMPOSITION_RESOLUTION))
        except np.linalg.LinAlgError:
            return False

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

