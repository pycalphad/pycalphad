# distutils: language = c++
cimport numpy as np
import numpy as np
cimport cython
from libc.stdlib cimport malloc, free
cimport scipy.linalg.cython_lapack as cython_lapack
from libc.math cimport fabs
import pycalphad.core.constants as constants

cdef double COMPOSITION_RESOLUTION = constants.COMPOSITION_RESOLUTION


@cython.boundscheck(False)
cdef void solve(double* A, int N, double* x, int* ipiv) noexcept nogil:
    cdef int i
    cdef int info = 0
    cdef int NRHS = 1
    cython_lapack.dgesv(&N, &NRHS, A, &N, ipiv, x, &N, &info)
    # Special for our case: singular matrix results get set to a special value
    if info != 0:
        for i in range(N):
            x[i] = -1e19


@cython.boundscheck(False)
cdef void prodsum(double[::1] chempots, double[:,::1] points, double[::1] result) noexcept nogil:
    for i in range(chempots.shape[0]):
        for j in range(result.shape[0]):
            result[j] -= chempots[i]*points[j,i]


@cython.boundscheck(False)
cdef double _min(double* a, int a_shape) noexcept nogil:
    cdef int i
    cdef double result = 1e300
    for i in range(a_shape):
        if a[i] < result:
            result = a[i]
    return result

@cython.boundscheck(False)
cdef int argmin(double* a, int a_shape, double* lowest) noexcept nogil:
    cdef int i
    cdef int result = 0
    for i in range(a_shape):
        if a[i] < lowest[0]:
            lowest[0] = a[i]
            result = i
    return result


@cython.boundscheck(False)
cdef int argmax(double* a, int a_shape) noexcept nogil:
    cdef int i
    cdef int result = 0
    cdef double highest = -1e30
    for i in range(a_shape):
        if a[i] > highest:
            highest = a[i]
            result = i
    return result

@cython.boundscheck(False)
cdef void simplex_fractions(const double[:,::1] compositions, int* trial_simplex, int simplex_size,
                            double[:,::1] fixed_lincomb_molefrac_coefs, double[::1] fixed_lincomb_molefrac_rhs,
                            double* out_fractions, double* f_matrix, int* int_tmp) noexcept nogil:
    """
    Amounts of the points of the simplex that meet the prescribed (linear combinations of) mole fractions. The number of
    rows of the prescribed fractions equals the number of points. f_matrix and int_tmp are work arrays for
    simplex_size**2 and simplex_size values.
    """
    cdef int i, j, row
    for row in range(simplex_size):
        for i in range(simplex_size):
            f_matrix[row + simplex_size*i] = 0
            for j in range(compositions.shape[1]):
                f_matrix[row + simplex_size*i] += fixed_lincomb_molefrac_coefs[row, j] * compositions[trial_simplex[i], j]
        out_fractions[row] = fixed_lincomb_molefrac_rhs[row]
    solve(f_matrix, simplex_size, &out_fractions[0], int_tmp)

@cython.boundscheck(False)
cdef bint same_free_composition(const double[:,::1] compositions, int point, int other, int* free_chempot_indices,
                                int num_free) nogil:
    """
    Whether two points have the free components in the same proportions. The other components have prescribed chemical
    potentials, so their amounts can change freely.
    """
    cdef int i
    cdef double total = 0
    cdef double other_total = 0
    for i in range(num_free):
        total += compositions[point, free_chempot_indices[i]]
        other_total += compositions[other, free_chempot_indices[i]]
    for i in range(num_free):
        if fabs(compositions[point, free_chempot_indices[i]] * other_total
                - compositions[other, free_chempot_indices[i]] * total) > COMPOSITION_RESOLUTION * fabs(total * other_total):
            return False
    return total != 0 and other_total != 0


@cython.boundscheck(False)
cpdef double hyperplane(const double[:,::1] compositions,
                        double[::1] energies,
                        double[::1] chemical_potentials,
                        size_t[::1] fixed_chempot_indices,
                        double[:, ::1] fixed_lincomb_molefrac_coefs,
                        double[::1] fixed_lincomb_molefrac_rhs,
                        double[::1] result_fractions,
                        int[::1] result_simplex) except *:
    """
    Find chemical potentials which approximate the tangent hyperplane
    at the given composition.

    Parameters
    ----------
    compositions : ndarray
        A sample of the energy surface of the system.
        Aligns with 'energies'.
        Shape of (M, N)
    energies : ndarray
        A sample of the energy surface of the system.
        Aligns with 'compositions'.
        Shape of (M,)
    chemical_potentials : ndarray
        Shape of (N,)
        Will be overwritten
    fixed_chempot_indices : ndarray
        Variable shape from (0,) to (N-1,)
    fixed_lincomb_molefrac_coefs : ndarray
        Variable shape from (0,P) to (N-1, P)
    fixed_lincomb_molefrac_rhs : ndarray
        Variable shape from (0,) to (N-1,)
    result_fractions : ndarray
        Relative amounts of the points making up the hyperplane simplex. Shape of (P,).
        Will be overwritten. Output sums to 1.
    result_simplex : ndarray
        Energies of the points making up the hyperplane simplex. Shape of (P,).
        Will be overwritten. Output*result_fractions sums to out_energy (return value).

    Returns
    -------
    out_energy : double
        Energy of the output configuration.

    Examples
    --------
    None yet.

    Notes
    -----
    M: number of energy points that have been sampled
    N: number of components
    P: N+1, max phases by gibbs phase rule that we can find in a point calculations
    """
    # Scalars
    cdef Py_ssize_t num_points = compositions.shape[0]
    cdef Py_ssize_t num_components = compositions.shape[1]
    cdef Py_ssize_t num_fixed_chempots = fixed_chempot_indices.shape[0]
    cdef Py_ssize_t simplex_size = num_components - num_fixed_chempots
    cdef Py_ssize_t fixed_index = 0
    cdef Py_ssize_t saved_trial = 0
    cdef Py_ssize_t min_df, same
    cdef int max_iterations = 1000
    cdef int iterations = 0
    cdef Py_ssize_t i, j, idx, ici, comp_idx, simplex_idx, trial_idx, chempot_idx
    cdef bint skip_index = False
    cdef double lowest_df = 0
    cdef double out_energy = 0
    cdef double driving_force
    if fixed_lincomb_molefrac_rhs.shape[0] != simplex_size:
        raise ValueError('Constraint matrix is not square')
    # 1-D
    cdef int* best_guess_simplex = <int*>malloc(simplex_size * sizeof(int))
    for i in range(num_components):
        skip_index = False
        for j in range(num_fixed_chempots):
            if i == fixed_chempot_indices[j]:
                skip_index = True
        if skip_index:
            pass
        else:
            best_guess_simplex[fixed_index] = i
            fixed_index += 1
    cdef int* free_chempot_indices = <int*>malloc(simplex_size * sizeof(int))
    cdef int* candidate_simplex = <int*>malloc(simplex_size * sizeof(int))
    for i in range(simplex_size):
        free_chempot_indices[i] = best_guess_simplex[i]
        candidate_simplex[i] = best_guess_simplex[i]
    cdef int* int_tmp = <int*>malloc(simplex_size * sizeof(int))
    cdef double* free_candidate_potentials = <double*>malloc(simplex_size * sizeof(double))
    cdef double* candidate_potentials = <double*>malloc(num_components * sizeof(double))
    for ici in range(num_fixed_chempots):
        chempot_idx = fixed_chempot_indices[ici]
        candidate_potentials[chempot_idx] = chemical_potentials[chempot_idx]
    cdef double* smallest_fractions = <double*>malloc(simplex_size * sizeof(double))
    # 2-D
    cdef int* trial_simplices = <int*>malloc(simplex_size * simplex_size * sizeof(int))
    cdef double* fractions = <double*>malloc(simplex_size * simplex_size * sizeof(double))
    for i in range(simplex_size):
        for j in range(simplex_size):
            trial_simplices[i*simplex_size + j] = best_guess_simplex[j]
    cdef double* f_candidate_tieline = <double*>malloc(simplex_size * simplex_size * sizeof(double))


    while iterations < max_iterations:
        iterations += 1

        for trial_idx in range(simplex_size):
            for simplex_idx in range(simplex_size):
                fractions[trial_idx*simplex_size + simplex_idx] = 0
            simplex_fractions(compositions, &trial_simplices[trial_idx*simplex_size], simplex_size,
                              fixed_lincomb_molefrac_coefs, fixed_lincomb_molefrac_rhs, &fractions[trial_idx*simplex_size],
                              f_candidate_tieline, int_tmp)
            smallest_fractions[trial_idx] = _min(&fractions[trial_idx*simplex_size], simplex_size)
        # Choose simplex with the largest smallest-fraction
        saved_trial = argmax(smallest_fractions, simplex_size)
        if smallest_fractions[saved_trial] < -simplex_size:
            break
        # Should be exactly one candidate simplex
        for i in range(simplex_size):
            candidate_simplex[i] = trial_simplices[saved_trial*simplex_size + i]
        for i in range(simplex_size):
            idx = candidate_simplex[i]
            for ici in range(simplex_size):
                chempot_idx = free_chempot_indices[ici]
                f_candidate_tieline[i + simplex_size*ici] = compositions[idx, chempot_idx]
            free_candidate_potentials[i] = energies[idx]
            for ici in range(num_fixed_chempots):
                chempot_idx = fixed_chempot_indices[ici]
                free_candidate_potentials[i] -= chemical_potentials[chempot_idx] * compositions[idx, chempot_idx]
        solve(f_candidate_tieline, simplex_size, free_candidate_potentials, int_tmp)
        if free_candidate_potentials[0] == -1e19:
            break
        for ici in range(simplex_size):
            candidate_potentials[free_chempot_indices[ici]] = free_candidate_potentials[ici]
        lowest_df = 1e10
        min_df = -1
        for idx in range(num_points):
            driving_force = energies[idx]
            for comp_idx in range(num_components):
                driving_force -= candidate_potentials[comp_idx] * compositions[idx, comp_idx]
            if driving_force < lowest_df:
                lowest_df = driving_force
                min_df = idx
        for i in range(simplex_size):
            best_guess_simplex[i] = candidate_simplex[i]
            if candidate_simplex[i] == min_df:
                # A point of the simplex is on its hyperplane, and a driving force below zero is rounding error
                lowest_df = 0
        for i in range(simplex_size):
            for j in range(simplex_size):
                trial_simplices[i*simplex_size + j] = best_guess_simplex[j]

        # The trial simplices are the current simplex with each vertex replaced by the trial point. Exactly one of these
        # simplices contains a given test point, except in edge cases. A point at the composition of a point of the
        # simplex replaces that point and no other point, because a simplex with both points has no extent and no
        # hyperplane goes through it. The amounts cannot identify that case where a chemical potential is prescribed,
        # because the two points can differ in the component of that chemical potential and so in their amounts under
        # the conditions.
        same = -1
        for i in range(simplex_size if lowest_df <= -1e-8 else 0):
            if same_free_composition(compositions, min_df, best_guess_simplex[i], free_chempot_indices, simplex_size):
                same = i
        for i in range(simplex_size):
            trial_simplices[i*simplex_size + (i if same < 0 else same)] = min_df
        if lowest_df > -1e-8:
            break
    out_energy = 0
    for i in range(simplex_size):
        idx = best_guess_simplex[i]
        out_energy += fractions[saved_trial*simplex_size + i] * energies[idx]
    for i in range(simplex_size):
        result_fractions[i] = fractions[saved_trial*simplex_size + i]
    for ici in range(simplex_size):
        chempot_idx = free_chempot_indices[ici]
        chemical_potentials[chempot_idx] = free_candidate_potentials[ici]
        result_simplex[ici] = best_guess_simplex[ici]

    # Hack to enforce Gibbs phase rule, shape of result is comp+1, shape of hyperplane is comp
    result_fractions[simplex_size:] = 0.0
    result_simplex[simplex_size:] = 0

    # 1-D
    free(best_guess_simplex)
    free(free_chempot_indices)
    free(candidate_simplex)
    free(int_tmp)
    free(free_candidate_potentials)
    free(candidate_potentials)
    free(smallest_fractions)
    # 2-D
    free(trial_simplices)
    free(fractions)
    free(f_candidate_tieline)

    return out_energy
