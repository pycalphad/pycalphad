# distutils: language = c++
cimport cython
from libc.stdlib cimport malloc, free
from libc.math cimport fabs
from pycalphad.core.linalg cimport solve
from pycalphad.core.tolerances cimport COMPOSITION_RESOLUTION


@cython.boundscheck(False)
cdef double _min(double* a, int a_shape) noexcept nogil:
    cdef int i
    cdef double result = 1e300
    for i in range(a_shape):
        if a[i] < result:
            result = a[i]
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
    Amounts of the points of the simplex that meet the fixed (linear combinations of) mole fractions. The number of
    rows of the fixed fractions equals the number of points. f_matrix and int_tmp are work arrays for
    simplex_size**2 and simplex_size values.
    """
    cdef int i, j, row
    for row in range(simplex_size):
        for i in range(simplex_size):
            f_matrix[row + simplex_size*i] = 0
            for j in range(compositions.shape[1]):
                f_matrix[row + simplex_size*i] += (fixed_lincomb_molefrac_coefs[row, j]
                                                   * compositions[trial_simplex[i], j])
        out_fractions[row] = fixed_lincomb_molefrac_rhs[row]
    solve(f_matrix, simplex_size, &out_fractions[0], int_tmp)

@cython.boundscheck(False)
cdef bint same_free_composition(const double[:,::1] compositions, int point, int other, int* free_chempot_indices,
                                int num_free) nogil:
    """
    Whether two points have the free composition axes in the same proportions. The other axes have fixed chemical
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
                - compositions[other, free_chempot_indices[i]] * total) \
                > COMPOSITION_RESOLUTION * fabs(total * other_total):
            return False
    return total != 0 and other_total != 0


@cython.boundscheck(False)
cdef int free_axes(size_t[::1] fixed_chempot_indices, int num_axes, int* out) noexcept nogil:
    "The composition axes whose chemical potentials are not fixed, in `out`"
    cdef int i, j
    cdef int num_free = 0
    cdef bint fixed
    for i in range(num_axes):
        fixed = False
        for j in range(fixed_chempot_indices.shape[0]):
            fixed = fixed or i == fixed_chempot_indices[j]
        if not fixed:
            out[num_free] = i
            num_free += 1
    return num_free


@cython.boundscheck(False)
cdef void simplex_potentials(const double[:,::1] compositions, double[::1] energies, double[::1] chemical_potentials,
                             size_t[::1] fixed_chempot_indices, int* simplex, int* free_chempot_indices,
                             int simplex_size, double* out_potentials, double* f_matrix, int* int_tmp) noexcept nogil:
    """
    The free chemical potentials of the hyperplane through the points of the simplex, at the fixed chemical
    potentials. f_matrix and int_tmp are work arrays for simplex_size**2 and simplex_size values.
    """
    cdef Py_ssize_t i, ici, idx, chempot_idx
    for i in range(simplex_size):
        idx = simplex[i]
        for ici in range(simplex_size):
            chempot_idx = free_chempot_indices[ici]
            f_matrix[i + simplex_size*ici] = compositions[idx, chempot_idx]
        out_potentials[i] = energies[idx]
        for ici in range(fixed_chempot_indices.shape[0]):
            chempot_idx = fixed_chempot_indices[ici]
            out_potentials[i] -= chemical_potentials[chempot_idx] * compositions[idx, chempot_idx]
    solve(f_matrix, simplex_size, out_potentials, int_tmp)


@cython.boundscheck(False)
cdef void repeat_simplex(int* trial_simplices, int* simplex, int simplex_size) noexcept nogil:
    cdef int i, j
    for i in range(simplex_size):
        for j in range(simplex_size):
            trial_simplices[i*simplex_size + j] = simplex[j]


@cython.boundscheck(False)
cdef void write_trial_simplices(int* trial_simplices, int* simplex, int simplex_size, int point,
                                const double[:,::1] compositions, int* free_chempot_indices) noexcept nogil:
    """
    The trial simplices are the simplex with each vertex replaced by the trial point. Exactly one of them contains a
    given test point, except in edge cases. A point at the composition of a point of the simplex replaces only that
    point, because a simplex with both points has no extent and no hyperplane goes through it. The amounts cannot
    identify that case where a chemical potential is fixed, because the two points can differ along the axis of
    that chemical potential and so in their amounts under the conditions.
    """
    cdef int i
    cdef int same = -1
    for i in range(simplex_size):
        if same_free_composition(compositions, point, simplex[i], free_chempot_indices, simplex_size):
            same = i
    repeat_simplex(trial_simplices, simplex, simplex_size)
    for i in range(simplex_size):
        trial_simplices[i*simplex_size + (i if same < 0 else same)] = point


@cython.boundscheck(False)
cdef double hyperplane(const double[:,::1] compositions,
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

    Notes
    -----
    M: number of energy points that have been sampled
    N: number of composition axes, the elements or the vectors of potential_basis
    P: N+1, max phases by gibbs phase rule that we can find in a point calculations
    """
    cdef Py_ssize_t num_points = compositions.shape[0]
    cdef Py_ssize_t num_axes = compositions.shape[1]
    cdef Py_ssize_t num_fixed_chempots = fixed_chempot_indices.shape[0]
    cdef Py_ssize_t simplex_size = num_axes - num_fixed_chempots
    cdef int max_iterations = 1000
    cdef Py_ssize_t iteration, i, ici, chempot_idx, saved_trial, min_df, idx, axis
    cdef double lowest_df, driving_force
    cdef double out_energy = 0
    if fixed_lincomb_molefrac_rhs.shape[0] != simplex_size:
        raise ValueError('Constraint matrix is not square')
    # The trial simplices are simplex_size simplices of simplex_size points each
    cdef int* best_guess_simplex = <int*>malloc((4 + simplex_size) * simplex_size * sizeof(int))
    cdef int* free_chempot_indices = best_guess_simplex + simplex_size
    cdef int* candidate_simplex = free_chempot_indices + simplex_size
    cdef int* int_tmp = candidate_simplex + simplex_size
    cdef int* trial_simplices = int_tmp + simplex_size
    cdef double* free_candidate_potentials = <double*>malloc((2 + 2 * simplex_size) * simplex_size * sizeof(double))
    cdef double* smallest_fractions = free_candidate_potentials + simplex_size
    cdef double* fractions = smallest_fractions + simplex_size
    cdef double* f_candidate_tieline = fractions + simplex_size * simplex_size
    cdef double* candidate_potentials = <double*>malloc(num_axes * sizeof(double))
    free_axes(fixed_chempot_indices, num_axes, best_guess_simplex)
    for i in range(simplex_size):
        free_chempot_indices[i] = best_guess_simplex[i]
        candidate_simplex[i] = best_guess_simplex[i]
    for ici in range(num_fixed_chempots):
        chempot_idx = fixed_chempot_indices[ici]
        candidate_potentials[chempot_idx] = chemical_potentials[chempot_idx]
    repeat_simplex(trial_simplices, best_guess_simplex, simplex_size)
    for iteration in range(max_iterations):
        for i in range(simplex_size):
            simplex_fractions(compositions, &trial_simplices[i*simplex_size], simplex_size,
                              fixed_lincomb_molefrac_coefs, fixed_lincomb_molefrac_rhs, &fractions[i*simplex_size],
                              f_candidate_tieline, int_tmp)
            smallest_fractions[i] = _min(&fractions[i*simplex_size], simplex_size)
        # Choose simplex with the largest smallest-fraction
        saved_trial = argmax(smallest_fractions, simplex_size)
        if smallest_fractions[saved_trial] < -simplex_size:
            break
        for i in range(simplex_size):
            candidate_simplex[i] = trial_simplices[saved_trial*simplex_size + i]
        simplex_potentials(compositions, energies, chemical_potentials, fixed_chempot_indices, candidate_simplex,
                           free_chempot_indices, simplex_size, free_candidate_potentials, f_candidate_tieline, int_tmp)
        if free_candidate_potentials[0] == -1e19:
            break
        for ici in range(simplex_size):
            candidate_potentials[free_chempot_indices[ici]] = free_candidate_potentials[ici]
        # The point furthest below the hyperplane of the candidate potentials
        lowest_df = 1e10
        min_df = -1
        for idx in range(num_points):
            driving_force = energies[idx]
            for axis in range(num_axes):
                driving_force -= candidate_potentials[axis] * compositions[idx, axis]
            if driving_force < lowest_df:
                lowest_df = driving_force
                min_df = idx
        for i in range(simplex_size):
            best_guess_simplex[i] = candidate_simplex[i]
            if candidate_simplex[i] == min_df:
                # A point of the simplex is on its hyperplane, and a driving force below zero is rounding error
                lowest_df = 0
        if lowest_df > -1e-8:
            break
        write_trial_simplices(trial_simplices, best_guess_simplex, simplex_size, min_df, compositions,
                              free_chempot_indices)
    for i in range(simplex_size):
        out_energy += fractions[saved_trial*simplex_size + i] * energies[best_guess_simplex[i]]
        result_fractions[i] = fractions[saved_trial*simplex_size + i]
        chemical_potentials[free_chempot_indices[i]] = free_candidate_potentials[i]
        result_simplex[i] = best_guess_simplex[i]
    # The results have room for the N+1 points of the Gibbs phase rule, and the hyperplane has N
    result_fractions[simplex_size:] = 0.0
    result_simplex[simplex_size:] = 0
    free(best_guess_simplex)
    free(free_candidate_potentials)
    free(candidate_potentials)
    return out_energy
