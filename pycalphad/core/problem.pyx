"""
The equilibrium problem at one point: the conditions written over the elements, with what they imply for each phase.
"""
from itertools import combinations
import numpy as np
cimport numpy as np
cimport cython
from pycalphad.core.constants import COMPOSITION_RESOLUTION


cdef bint holds_absent_element(PhaseRecord phase_record, int i, const int[::1] absent_elements) noexcept:
    cdef int k
    for k in range(absent_elements.shape[0]):
        if phase_record.constituent_holds_element[i, absent_elements[k]]:
            return True
    return False


@cython.boundscheck(False)
cdef int[::1] constituents_to_fix(PhaseRecord phase_record, const int[::1] absent_elements):
    """
    The constituents that hold an absent element where another constituent of their sublattice holds no absent element,
    so that they stay at the lower limit.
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


def phase_absence(PhaseRecord phase_record, const int[::1] absent_elements, double[:, ::1] moles_coefficients,
                  int[::1] site_fraction_indices, double[::1] site_fraction_values):
    """
    The PhaseConditions of a phase with absent elements and with its phase-local conditions. The constituents that
    hold an absent element are fixed at the lower limit where another constituent of their sublattice can take their
    place (constituents_to_fix). Where every constituent of a sublattice holds an absent element, either every
    configuration of the phase holds it, and the phase cannot form, or a site ratio of zero removes it from the phase,
    for example the cations of an ionic liquid of neutral species. The site ratios vary only where the moles are not
    linear in the site fractions. Then the constituents that the moles of that absent element depend on, for example
    the charged anions and the vacancies, are fixed at the lower limit where another constituent of their sublattice
    can take their place, and the phase is the subsystem without the element.
    """
    cdef int i, j, k
    cdef int num_dof = phase_record.num_statevars + phase_record.phase_dof
    fixed = np.asarray(constituents_to_fix(phase_record, absent_elements))
    unfixable = sorted({el for i in range(phase_record.phase_dof) for el in absent_elements
                        if not fixed[i] and phase_record.constituent_holds_element[i, el]})
    can_form = len(unfixable) == 0 or not phase_record.linear_moles
    if len(unfixable) > 0 and not phase_record.linear_moles:
        # The moles depend on the site fractions through the site ratios, so a configuration inside every sublattice
        # shows the dependence of each constituent
        sublattices = np.asarray(phase_record.constituent_sublattice)
        point = np.concatenate([np.ones(phase_record.num_statevars),
                                [1 / np.count_nonzero(sublattices == sublattice) for sublattice in sublattices]])
        jacobian = np.zeros((phase_record.num_elements, num_dof))
        phase_record.formulamoles_jac(jacobian, point)
        carries = np.any(jacobian[unfixable, phase_record.num_statevars:] != 0, axis=0)
        holds = np.array([holds_absent_element(phase_record, i, absent_elements)
                          for i in range(phase_record.phase_dof)])
        for i in range(phase_record.phase_dof):
            if carries[i] and not holds[i] and any(sublattices[j] == sublattices[i] and not carries[j] and not holds[j]
                                                   for j in range(phase_record.phase_dof)):
                fixed[i] = 1
    return PhaseConditions(fixed.astype(np.int32), moles_coefficients, site_fraction_indices, site_fraction_values,
                           can_form)


cdef class PhaseConditions:
    """
    The constituents of one phase that the conditions at a point fix at the lower limit, and the phase-local conditions
    of the phase as rows. A row on the moles M of the elements per formula unit is coefficients . M = 0, for
    example (x(AL) - 0.3) . M = 0 for X(LIQUID, AL) = 0.3. A row on a site fraction is y[index] = value.

    Parameters
    ----------
    fixed_constituents : ndarray of int
        One for each constituent that the conditions fix at the lower limit, else zero, or a size zero array for none
    moles_coefficients : ndarray
        The rows of the phase-local conditions on the moles of the elements
    site_fraction_indices, site_fraction_values : ndarray
        The constituents and the values of the phase-local conditions on site fractions
    can_form : bool
        False if every configuration of the phase holds an absent element (phase_absence)
    """
    def __init__(self, int[::1] fixed_constituents, double[:, ::1] moles_coefficients, int[::1] site_fraction_indices,
                 double[::1] site_fraction_values, bint can_form=True):
        self.fixed_constituents = fixed_constituents
        self.moles_coefficients = moles_coefficients
        self.site_fraction_indices = site_fraction_indices
        self.site_fraction_values = site_fraction_values
        self.num_conditions = moles_coefficients.shape[0] + site_fraction_indices.shape[0]
        self.can_form = can_form

    def __reduce__(self):
        return PhaseConditions, (np.array(self.fixed_constituents), np.array(self.moles_coefficients),
                                 np.array(self.site_fraction_indices), np.array(self.site_fraction_values),
                                 self.can_form)


cdef PhaseConditions NO_CONDITIONS = PhaseConditions(np.zeros(0, dtype=np.int32), np.zeros((0, 0)),
                                                     np.zeros(0, dtype=np.int32), np.zeros(0))


cdef class EquilibriumProblem:
    """
    The conditions at one point as rows over the nonvacant elements: coefficients . x = rhs for the mole fractions x,
    coefficients . n = rhs for the moles n, coefficients . mu = rhs for the chemical potentials mu of several elements.
    The chemical potentials of single elements and the state variables that the conditions give are fixed values. The
    elements that only components with no amount have are absent: they are no part of the calculation, and their
    reported chemical potential is -inf (reported_potentials). For each phase by name, the problem has the
    constituents that the conditions fix at the lower limit and its phase-local conditions (PhaseConditions). The
    problem holds no phase records.

    Parameters
    ----------
    num_statevars : int
    fraction_coefficients, fraction_rhs, amount_coefficients, amount_rhs, chempot_coefficients, chempot_rhs : ndarray
        The rows of the conditions on fractions, amounts and chemical potentials of several elements
    condition_names : tuple of str
        The condition of each row, in the order fractions, amounts, combinations of chemical potentials, fixed chemical
        potentials and fixed state variables
    fixed_chempot_indices, fixed_chempot_values : ndarray
        The elements with a fixed chemical potential, and their chemical potentials
    absent_element_indices : ndarray
    fixed_statevar_indices, fixed_statevar_values : ndarray
        The state variables that the conditions give, and their values
    system_amount : float
        The moles of atoms of the system, or one if no condition gives them
    phases : dict
        The PhaseConditions of each phase by name, for the phases that the conditions imply something for
    fraction_denominators : ndarray, optional
        The denominator of the fraction of each fraction row over the elements (default: all atoms)
    fixed_chempot_scales : ndarray, optional
        For each fixed chemical potential, its change for a unit change of the value of its condition, for example 1/2
        for MU(ZN2) (default: one)
    """
    def __init__(self, int num_statevars, double[:, ::1] fraction_coefficients, double[::1] fraction_rhs,
                 double[:, ::1] amount_coefficients, double[::1] amount_rhs, double[:, ::1] chempot_coefficients,
                 double[::1] chempot_rhs, tuple condition_names, int[::1] fixed_chempot_indices,
                 double[::1] fixed_chempot_values, int[::1] absent_element_indices, int[::1] fixed_statevar_indices,
                 double[::1] fixed_statevar_values, double system_amount, dict phases=None,
                 fraction_denominators=None, fixed_chempot_scales=None):
        self.num_statevars = num_statevars
        self.num_elements = fraction_coefficients.shape[1]
        self.fraction_coefficients = fraction_coefficients
        self.fraction_rhs = fraction_rhs
        self.amount_coefficients = amount_coefficients
        self.amount_rhs = amount_rhs
        self.chempot_coefficients = chempot_coefficients
        self.chempot_rhs = chempot_rhs
        cdef int i, k
        cdef int num_elements = self.num_elements
        # The index arrays are small, so loops make them faster than numpy's set operations
        order = sorted(range(fixed_chempot_indices.shape[0]), key=lambda i: fixed_chempot_indices[i])
        first = fraction_rhs.shape[0] + amount_rhs.shape[0] + chempot_rhs.shape[0]
        self.condition_names = condition_names[:first] + tuple(condition_names[first + i] for i in order) + \
            condition_names[first + len(order):]
        self.fixed_chempot_indices = np.array([fixed_chempot_indices[i] for i in order], dtype=np.int32)
        self.fixed_chempot_values = np.array([fixed_chempot_values[i] for i in order], dtype=np.float64)
        scales = np.ones(len(order)) if fixed_chempot_scales is None else np.asarray(fixed_chempot_scales)
        self.fixed_chempot_scales = np.array([scales[i] for i in order], dtype=np.float64)
        self.fraction_denominators = np.ones((fraction_rhs.shape[0], self.num_elements)) \
            if fraction_denominators is None else np.asarray(fraction_denominators, dtype=np.float64)
        self.absent_element_indices = absent_element_indices
        absent = {absent_element_indices[k] for k in range(absent_element_indices.shape[0])}
        fixed = {fixed_chempot_indices[k] for k in range(fixed_chempot_indices.shape[0])}
        self.free_chempot_indices = np.array([i for i in range(num_elements) if i not in absent and i not in fixed],
                                             dtype=np.int32)
        self.present_element_indices = np.array([i for i in range(num_elements) if i not in absent], dtype=np.int32)
        # The column of each element in the equilibrium system, -1 for an absent element
        self.element_columns = np.full(num_elements, -1, dtype=np.int32)
        for k in range(self.present_element_indices.shape[0]):
            self.element_columns[self.present_element_indices[k]] = k
        self.fixed_statevar_indices = fixed_statevar_indices
        self.fixed_statevar_values = fixed_statevar_values
        fixed = {fixed_statevar_indices[k] for k in range(fixed_statevar_indices.shape[0])}
        self.free_statevar_indices = np.array([i for i in range(num_statevars) if i not in fixed], dtype=np.int32)
        self.system_amount = system_amount
        self.phases = {} if phases is None else phases

    def __reduce__(self):
        return EquilibriumProblem, (
            self.num_statevars, np.array(self.fraction_coefficients), np.array(self.fraction_rhs),
            np.array(self.amount_coefficients), np.array(self.amount_rhs), np.array(self.chempot_coefficients),
            np.array(self.chempot_rhs), self.condition_names, np.array(self.fixed_chempot_indices),
            np.array(self.fixed_chempot_values), np.array(self.absent_element_indices),
            np.array(self.fixed_statevar_indices), np.array(self.fixed_statevar_values), self.system_amount,
            self.phases, np.array(self.fraction_denominators), np.array(self.fixed_chempot_scales))

    def with_mole_fraction(self, int element, double mole_fraction):
        "The problem with the mole fraction of the element in place of its fixed chemical potential."
        num_fractions = self.fraction_rhs.shape[0]
        fixed = [k for k in range(self.fixed_chempot_indices.shape[0]) if self.fixed_chempot_indices[k] != element]
        first = num_fractions + self.amount_rhs.shape[0] + self.chempot_rhs.shape[0]
        names = self.condition_names
        return EquilibriumProblem(
            self.num_statevars,
            np.concatenate([self.fraction_coefficients, np.eye(self.num_elements)[element:element + 1]]),
            np.append(self.fraction_rhs, mole_fraction), np.array(self.amount_coefficients), np.array(self.amount_rhs),
            np.array(self.chempot_coefficients), np.array(self.chempot_rhs),
            names[:num_fractions] + (f'X_{element}',) + names[num_fractions:first] +
            tuple(names[first + k] for k in fixed) + names[first + self.fixed_chempot_indices.shape[0]:],
            np.asarray(self.fixed_chempot_indices)[fixed].astype(np.int32),
            np.asarray(self.fixed_chempot_values)[fixed].astype(np.float64), np.array(self.absent_element_indices),
            np.array(self.fixed_statevar_indices), np.array(self.fixed_statevar_values), self.system_amount,
            self.phases, np.concatenate([self.fraction_denominators, np.ones((1, self.num_elements))]),
            np.asarray(self.fixed_chempot_scales)[fixed])

    def change_of_rhs(self, int row, mole_fractions):
        """
        The change of the right-hand side of a row of the conditions (condition_names) for a unit change of the value of
        its condition, at the mole fractions of the system: denominator . x for a fraction, whose row is
        (numerator - value * denominator) . x = 0, the scale of a fixed chemical potential of an element
        (fixed_chempot_scales), and one for the other rows.
        """
        num_fractions = self.fraction_rhs.shape[0]
        first_fixed = num_fractions + self.amount_rhs.shape[0] + self.chempot_rhs.shape[0]
        if row < num_fractions:
            return float(np.asarray(self.fraction_denominators[row]) @ np.asarray(mole_fractions))
        if first_fixed <= row < first_fixed + self.fixed_chempot_indices.shape[0]:
            return self.fixed_chempot_scales[row - first_fixed]
        return 1.0

    cdef PhaseConditions of_phase(self, str phase_name):
        "What the conditions imply for the phase."
        return self.phases.get(phase_name, NO_CONDITIONS)

    def chemical_potentials(self):
        "The chemical potentials of the elements, which are the fixed chemical potentials and zero for the others."
        result = np.zeros(self.num_elements)
        result[np.asarray(self.fixed_chempot_indices)] = self.fixed_chempot_values
        return result

    def reported_potentials(self, chemical_potentials):
        "The chemical potentials with -inf, their limit, for the absent elements."
        result = np.array(chemical_potentials, dtype=np.float64)
        result[np.asarray(self.absent_element_indices)] = -np.inf
        return result

    def internal_potentials(self, chemical_potentials):
        "The chemical potentials with zero for the absent elements, which are no part of the calculation."
        result = np.array(chemical_potentials, dtype=np.float64).reshape(-1)
        result[np.asarray(self.absent_element_indices)] = 0
        return result

    def fixes_negative_composition(self):
        """
        Whether the rows on the mole fractions of the elements (of_mole_fractions) fix each mole fraction and one of
        them is negative, for example X(A) + X(B) > 1 in A-B-C, so that no equilibrium meets the conditions. This is the
        case of vertices with one composition, which costs one solve, for the test at each point.
        """
        coefficients, rhs = self.of_mole_fractions()
        return coefficients.shape[0] == coefficients.shape[1] and \
            bool(np.any(np.linalg.solve(coefficients, rhs) < -COMPOSITION_RESOLUTION))

    def vertices(self, bounds=()):
        """
        The compositions of the elements (mole fractions) at the vertices of the set of compositions x that meet the
        rows on the mole fractions (of_mole_fractions), with the absent elements at zero, and the `bounds`, pairs of
        coefficients and value with coefficients . x >= value. None if no composition meets them, for example
        X(A) + X(B) > 1 in A-B-C. A bound is a row with a slack, which cannot be negative, like a mole fraction. A
        vertex has as many mole fractions and slacks other than zero as the rows have independent rows, at most.
        """
        coefficients, rhs = self.of_mole_fractions()
        absent = np.asarray(self.absent_element_indices)
        bound_rows = np.array([row for row, _ in bounds], dtype=np.float64).reshape(-1, self.num_elements)
        num_bounds = bound_rows.shape[0]
        coefficients = np.block([[coefficients, np.zeros((coefficients.shape[0], num_bounds))],
                                 [np.eye(self.num_elements)[absent], np.zeros((absent.shape[0], num_bounds))],
                                 [bound_rows, -np.eye(num_bounds)]])
        rhs = np.concatenate([rhs, np.zeros(absent.shape[0]), [value for _, value in bounds]])
        # The independent rows of the rows themselves, not of a decomposition, keep exact values exact (1 - 0.3 = 0.7)
        independent = []
        for row in range(coefficients.shape[0]):
            if np.linalg.matrix_rank(coefficients[independent + [row]]) > len(independent):
                independent.append(row)
        rank = len(independent)
        independent, independent_rhs = coefficients[independent], rhs[independent]
        vertices = []
        for columns in combinations(range(coefficients.shape[1]), rank):
            try:
                values = np.linalg.solve(independent[:, columns], independent_rhs)
            except np.linalg.LinAlgError:
                continue
            x = np.zeros(coefficients.shape[1])
            x[list(columns)] = values
            if np.all(x > -COMPOSITION_RESOLUTION) and np.allclose(coefficients @ x, rhs, rtol=0,
                                                                     atol=COMPOSITION_RESOLUTION):
                vertices.append(np.maximum(x[:self.num_elements], 0))
        return np.array(vertices).reshape(-1, self.num_elements)

    def attainable_range(self, numerator, denominator=None, bounds=()):
        """
        The smallest and the largest value of numerator . x / denominator . x (a mole fraction of all atoms without the
        denominator) over the compositions x that meet the rows on the mole fractions and the bounds (vertices): NaN if
        none does, and -inf and inf if the denominator changes sign, because the ratio then has no bound. A ratio of two
        linear functions whose denominator keeps one sign has its extremes at vertices.
        """
        vertices = self.vertices(bounds)
        if vertices.shape[0] == 0:
            return np.nan, np.nan
        denominators = vertices @ (np.ones(self.num_elements) if denominator is None else np.asarray(denominator))
        if not (np.all(denominators > 0) or np.all(denominators < 0)):
            return -np.inf, np.inf
        values = (vertices @ np.asarray(numerator)) / denominators
        return values.min(), values.max()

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

