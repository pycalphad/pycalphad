"""
Samples of the configurations of a phase, from the tables of its constituents and its linear constraints.
"""
import functools
import itertools
import operator
import weakref
import numpy as np
from pycalphad.core.constants import MIN_SITE_FRACTION, ALLOWED_NET_CHARGE, MAX_ENDMEMBER_PAIRS, MAX_EXTRA_POINTS, \
    STARTING_GRID_DENSITY, STARTING_GRID_LINE_POINTS
from pycalphad.core.halton import halton
from pycalphad.core.polytope import sample


def point_sample(comp_count, pdof=10):
    """
    Sample 'pdof * (sum(comp_count) - len(comp_count))' points in
    composition space for the sublattice configuration specified
    by 'comp_count'. Points are sampled quasi-randomly from a Halton sequence.
    A Halton sequence is like a uniform random distribution, but the
    result will always be the same for a given 'comp_count' and 'pdof'.
    Note: For systems with only one component, only one point will be
    returned, regardless of 'pdof'. This is because the degrees of freedom
    are zero for that case.

    Parameters
    ----------
    comp_count : list
        Number of components in each sublattice.
    pdof : int
        Number of points to sample per degree of freedom.

    Returns
    -------
    ndarray of generated points satisfying the mass balance.

    Examples
    --------
    >>> comps = [8,1] # 8 components in sublattice 1; only 1 in sublattice 2
    >>> pts = point_sample(comps, pdof=20) # 7 d.o.f, returns a 140x7 ndarray
    """
    # Generate Halton sequence with appropriate dimensions and size
    pts = halton(sum(comp_count),
                 pdof * (sum(comp_count) - len(comp_count)), scramble=True)
    # Convert low-discrepancy sequence to normalized exponential
    # This will be uniformly distributed over the simplices
    pts = -np.log(pts)
    cur_idx = 0
    for ctx in comp_count:
        end_idx = cur_idx + ctx
        pts[:, cur_idx:end_idx] /= pts[:, cur_idx:end_idx].sum(axis=1)[:, None]
        cur_idx = end_idx

    if len(pts) == 0:
        pts = np.atleast_2d([1] * len(comp_count))
    return pts


def endmember_matrix(dof, vacancy_indices=None):
    """
    Accept the number of components in each sublattice.
    Return a matrix corresponding to the compositions of all endmembers.

    Parameters
    ----------
    dof : list of int
        Number of components in each sublattice.
    vacancy_indices, list of list of int, optional
        If vacancies are present in every sublattice, specify their indices
        in each sublattice to ensure the "pure vacancy" endmembers are excluded.

    Examples
    --------
    Sublattice configuration like: `(AL, NI, VA):(AL, NI, VA):(VA)`
    >>> endmember_matrix([3,3,1], vacancy_indices=[[2], [2], [0]])
    """
    total_endmembers = functools.reduce(operator.mul, dof, 1)
    res_matrix = np.empty((total_endmembers, sum(dof)), dtype=np.float64)
    dof_arrays = [np.eye(d).tolist() for d in dof]
    row_idx = 0
    for row in itertools.product(*dof_arrays):
        res_matrix[row_idx, :] = np.concatenate(row, axis=0)
        row_idx += 1
    if vacancy_indices is not None and len(vacancy_indices) == len(dof):
        dof_adj = np.array([sum(dof[0:i]) for i in range(len(dof))])
        for vacancy_em in itertools.product(*vacancy_indices):
            indices = np.array(vacancy_em) + dof_adj
            row_idx_to_delete = np.where(np.all(res_matrix[:, indices] == 1,
                                                axis=1))
            res_matrix = np.delete(res_matrix, (row_idx_to_delete), axis=0)
    # Adjust site fractions to the numerical limit
    cur_idx = 0
    res_matrix[res_matrix == 0] = MIN_SITE_FRACTION
    for ctx in dof:
        end_idx = cur_idx + ctx
        res_matrix[:, cur_idx:end_idx] /= res_matrix[:, cur_idx:end_idx].sum(axis=1)[:, None]
        cur_idx = end_idx
    return res_matrix


def _line_positions(num_points, with_endmembers):
    if with_endmembers:
        return np.linspace(0, 1, num_points)
    return np.linspace(0, 1, num_points + 2)[1:-1]


def _neutral_endmembers(endmembers, species_charge):
    """
    The neutral endmembers, and the neutral points between each positive and each negative endmember, or None if no
    point can balance the charge.
    """
    Q = np.dot(endmembers, species_charge)
    neutral = [endmembers[idx] for idx in range(endmembers.shape[0]) if abs(Q[idx]) <= ALLOWED_NET_CHARGE]
    positive = [idx for idx in range(endmembers.shape[0]) if Q[idx] > ALLOWED_NET_CHARGE]
    negative = [idx for idx in range(endmembers.shape[0]) if Q[idx] < -ALLOWED_NET_CHARGE]
    for pos_idx, neg_idx in itertools.product(positive, negative):
        # Solve equation: Q_{pos}*x + Q_{neg}(1-x) = 0
        x = - Q[neg_idx] / (Q[pos_idx] - Q[neg_idx])
        neutral.append(endmembers[pos_idx] * x + endmembers[neg_idx] * (1-x))
    return np.asarray(neutral) if len(neutral) > 0 else None


def _with_line_points(points, line_points, with_endmembers):
    "The points and points on the line between each pair of points, which are often the equilibria (the edges)."
    em_pairs = list(itertools.combinations(points, 2))[:MAX_ENDMEMBER_PAIRS]
    if len(em_pairs) == 0:
        return points
    lingrid = _line_positions(int(min(line_points, MAX_EXTRA_POINTS/len(em_pairs))), with_endmembers)
    extra_points = [first_em * lingrid[np.newaxis].T + second_em * lingrid[::-1][np.newaxis].T
                    for first_em, second_em in em_pairs]
    return np.concatenate(list(itertools.chain([points], extra_points)))


def _constrained_points(points, constraint_jac, constraint_rhs, num_local_conditions, charge_constrained, pdens):
    """
    The points with uniform samples of the polytope of the linear constraints, or NaN points if it has none. Under
    phase-local conditions, only the samples, which meet the conditions.
    """
    num_points = min((pdens ** 2) * (constraint_jac.shape[1] - constraint_jac.shape[0]), MAX_EXTRA_POINTS)
    try:
        extra_points = sample(num_points, np.full(constraint_jac.shape[1], MIN_SITE_FRACTION),
                              np.ones(constraint_jac.shape[1]), A2=constraint_jac, b2=constraint_rhs)
    except ValueError:
        return np.full((num_points, constraint_jac.shape[1]), np.nan)
    if num_local_conditions > 0:
        points = extra_points
    elif not (charge_constrained and extra_points.shape[-2] == 1):
        # With no freedom left to the sampler, its one point is probably a point of the endmembers
        points = np.concatenate((points, extra_points))
    if points.shape[0] == 0:
        # No feasible points; return array of nan to preserve shape
        return np.full((num_points, constraint_jac.shape[1]), np.nan)
    assert np.max(np.abs(constraint_jac.dot(points.T).T - constraint_rhs)) < 1e-6
    return points


def sample_constitution(sublattice_dof, vacancy_indices, species_charge, constraint_jac, constraint_rhs,
                        num_local_conditions, sampler, fixed_grid, pdens):
    """
    Sample the internal degrees of freedom of a phase.

    Parameters
    ----------
    sublattice_dof : list of int
        Number of constituents of each sublattice
    vacancy_indices : list of list of int
        Indices of the vacancies within each sublattice
    species_charge : ndarray or None
        Charge of each constituent times the site ratio of its sublattice, if the phase has a charge balance, else None
    constraint_jac, constraint_rhs : ndarray or None
        The linear constraints of the site fractions, constraint_jac . y = constraint_rhs: the internal constraints, then
        the phase-local conditions. They are needed only if the phase has a charge balance or phase-local conditions.
    num_local_conditions : int
        The number of phase-local conditions, the last rows of the constraints
    sampler : Callable
        Callable returning an ArrayLike of points (point_sample)
    fixed_grid : bool or int
        Points between each pair of endmembers: pdens points if True, none if False, or this number of points
    pdens : int
        Number of points to sample in each sampled dimension

    Returns
    -------
    ndarray of points
    """
    # Add all endmembers to guarantee their presence
    points = endmember_matrix(sublattice_dof, vacancy_indices=vacancy_indices)
    charge_constrained = species_charge is not None
    # A phase is linearly constrained if constraints other than the site fraction balances, which the default sampler
    # meets, restrict its configurations
    linearly_constrained = charge_constrained or num_local_conditions > 0
    if charge_constrained:
        points = _neutral_endmembers(points, species_charge)
        if points is None:
            # This phase cannot form. Return a size zero array of the correct shape
            return np.full((0, sum(sublattice_dof)), np.nan)
    line_points = pdens if fixed_grid is True else int(fixed_grid)
    if line_points > 0 and not linearly_constrained:
        points = _with_line_points(points, line_points, fixed_grid is True)
    # Sample composition space for more points
    if sum(sublattice_dof) > len(sublattice_dof):
        if linearly_constrained:
            points = _constrained_points(points, constraint_jac, constraint_rhs, num_local_conditions,
                                         charge_constrained, pdens)
            if np.all(np.isnan(points)):
                return points
        else:
            points = np.concatenate((points, sampler(sublattice_dof, pdof=pdens)))
    # Filter out nan's that may have slipped in if we sampled too high a vacancy concentration
    # Issues with this appear to be platform-dependent
    points = points[~np.isnan(points).any(axis=-1)]
    # Ensure that points has the correct dimensions and dtype
    return np.atleast_2d(np.asarray(points, dtype=np.float64))


def _sublattice_tables(constituent_sublattice, constituent_is_vacancy):
    "The number of constituents of each sublattice and the indices of the vacancies within each sublattice."
    sublattices = np.unique(constituent_sublattice)
    sublattice_dof = [int(np.count_nonzero(constituent_sublattice == s)) for s in sublattices]
    vacancy_indices = [[int(i) for i in np.flatnonzero(constituent_is_vacancy[constituent_sublattice == s, idx])]
                       for idx, s in enumerate(sublattices)]
    return sublattice_dof, vacancy_indices


_CONFIGURATION_SPACES = weakref.WeakKeyDictionary()


def _configuration_space(phase_record):
    """
    The number of constituents of each sublattice, the vacancies of each sublattice, the charges of the constituents (or
    None) and the rows and right-hand sides of the internal constraints of a phase record, which do not change. The
    internal constraints are linear in the site fractions, so their rows are the Jacobian at any configuration. The
    internal constraints beyond the site fraction balances are of the charge. A phase with charged constituents and no
    such row has a charge balance that the site fraction balances imply, so that each endmember is neutral. The moles of
    an ionic liquid are not linear in its site fractions, and its variable site ratios balance its charge.
    """
    space = _CONFIGURATION_SPACES.get(phase_record)
    if space is not None:
        return space
    constituent_sublattice = np.asarray(phase_record.constituent_sublattice)
    num_statevars, num_dof = phase_record.num_statevars, phase_record.phase_dof
    sublattice_dof, vacancy_indices = _sublattice_tables(constituent_sublattice,
                                                         np.asarray(phase_record.constituent_is_vacancy))
    origin = np.concatenate([np.ones(num_statevars), np.zeros(num_dof)])
    jac = np.zeros((phase_record.num_internal_cons, num_statevars + num_dof))
    values = np.zeros(phase_record.num_internal_cons)
    if phase_record.num_internal_cons > 0:
        phase_record.internal_cons_jac(jac, origin)
        phase_record.internal_cons_func(values, origin)
    is_balance = np.array([np.any(row != 0) and np.array_equal(row, constituent_sublattice == constituent_sublattice[np.argmax(row != 0)])
                           for row in jac[:, num_statevars:]], dtype=bool)
    species_charge = None
    if phase_record.linear_moles and np.any(np.asarray(phase_record.constituent_charge) != 0):
        species_charge = jac[np.flatnonzero(~is_balance)[0], num_statevars:] if np.any(~is_balance) else np.zeros(num_dof)
    space = (tuple(sublattice_dof), tuple(map(tuple, vacancy_indices)),
             None if species_charge is None else tuple(species_charge), jac[:, num_statevars:], -values)
    _CONFIGURATION_SPACES[phase_record] = space
    return space


def sample_phase_record(phase_record, phase_conditions=None, sampler=point_sample, fixed_grid=STARTING_GRID_LINE_POINTS,
                        pdens=STARTING_GRID_DENSITY):
    """
    Sample the configurations of a phase from its phase record (sample_constitution), under its internal constraints
    (_configuration_space) and its phase-local conditions (PhaseConditions). With the defaults, the configurations are
    those of the starting grid of an equilibrium. The samples of a configuration space are kept, so the returned array is
    read-only.
    """
    sublattice_dof, vacancy_indices, species_charge, constraint_rows, constraint_rhs = _configuration_space(phase_record)
    num_statevars, num_dof = phase_record.num_statevars, phase_record.phase_dof
    rows, rhs = [constraint_rows], [constraint_rhs]
    num_local_conditions = 0 if phase_conditions is None else phase_conditions.num_conditions
    if num_local_conditions > 0:
        coefficients = np.asarray(phase_conditions.moles_coefficients)
        if len(coefficients) > 0 and not phase_record.linear_moles:
            raise ValueError(f'The phase-local conditions of {phase_record.phase_name} are not linear in its site fractions')
        origin = np.concatenate([np.ones(num_statevars), np.zeros(num_dof)])
        moles_jac = np.zeros((phase_record.num_elements, num_statevars + num_dof))
        moles = np.zeros(phase_record.num_elements)
        phase_record.formulamoles_jac(moles_jac, origin)
        phase_record.formulamoles(moles, origin)
        rows.append(coefficients.reshape(-1, phase_record.num_elements) @ moles_jac[:, num_statevars:])
        rhs.append(-coefficients.reshape(-1, phase_record.num_elements) @ moles)
        site_fraction_rows = np.zeros((len(phase_conditions.site_fraction_indices), num_dof))
        site_fraction_rows[np.arange(len(site_fraction_rows)), np.asarray(phase_conditions.site_fraction_indices)] = 1
        rows.append(site_fraction_rows)
        rhs.append(np.asarray(phase_conditions.site_fraction_values))
    rows = np.concatenate(rows)
    return _sample(sublattice_dof, vacancy_indices, species_charge, tuple(rows.ravel()), rows.shape,
                   tuple(np.concatenate(rhs)), num_local_conditions, sampler, fixed_grid, pdens)


@functools.lru_cache(maxsize=1024)
def _sample(sublattice_dof, vacancy_indices, species_charge, rows, shape, rhs, num_local_conditions, sampler,
            fixed_grid, pdens):
    "sample_constitution of a configuration space, kept for each configuration space and density"
    points = sample_constitution(list(sublattice_dof), [list(indices) for indices in vacancy_indices],
                                 None if species_charge is None else np.array(species_charge),
                                 np.array(rows).reshape(shape), np.array(rhs), num_local_conditions, sampler,
                                 fixed_grid, pdens)
    points.flags.writeable = False
    return points
