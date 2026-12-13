"""
The lower_convex_hull module handles geometric calculations associated with
equilibrium calculation.
"""
from pycalphad.core.condition_rows import equilibrium_problem, fixed_composition_is_negative
from pycalphad.core.problem import EquilibriumProblem
from pycalphad.core.errors import ConditionError
from pycalphad.core.constants import COMPOSITION_RESOLUTION
from .hyperplane import hyperplane
import numpy as np


def candidate_energies(compositions: np.ndarray, energies: np.ndarray,
                       absent_element_indices: np.ndarray) -> np.ndarray:
    """
    The energies of the points for hyperplane(). The energy is infinite where a point holds an absent element
    (EquilibriumProblem.absent_element_indices). The fixed chemical potential ABSENT_POTENTIAL of an absent element alone
    does not keep such a point out of a search that starts from fictitious points with an energy a thousand times
    larger. The first points are the fictitious points.
    """
    if len(absent_element_indices) == 0:
        return energies
    holds_absent = compositions[:, absent_element_indices].sum(axis=1) > COMPOSITION_RESOLUTION
    holds_absent[:compositions.shape[1]] = False
    return np.where(holds_absent, np.inf, energies)


def potential_basis(rows: EquilibriumProblem, chemical_potentials: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    A basis of the composition space, with its rows over the elements, in which each prescribed chemical potential of
    the EquilibriumProblem is the chemical potential of a basis vector. Each prescribed combination of chemical potentials
    replaces an element that is in the combination and whose own chemical potential is not prescribed. Returns the
    basis, the chemical potentials in the basis (only the prescribed chemical potentials are set) and the indices of the
    prescribed chemical potentials.
    """
    num_elements = rows.num_elements
    basis = np.eye(num_elements)
    potentials = np.array(chemical_potentials, dtype=np.float64)
    fixed = [int(idx) for idx in rows.fixed_chempot_indices]
    for coefficients, rhs in zip(np.asarray(rows.chempot_coefficients), np.asarray(rows.chempot_rhs)):
        coordinates = coefficients @ np.linalg.inv(basis)
        free = [idx for idx in range(num_elements) if idx not in fixed]
        idx = max(free, key=lambda i: abs(coordinates[i]), default=None)
        if idx is not None:
            basis[idx] = coefficients
        if idx is None or np.linalg.matrix_rank(basis) < num_elements:
            raise ConditionError('A prescribed chemical potential follows from the others')
        potentials[idx] = rhs
        fixed.append(idx)
    return basis, potentials, np.array(sorted(fixed), dtype=np.uintp)


def lower_convex_hull(global_grid, state_variables, conds_keys, phase_record_factory, result_array):
    """
    Find the simplices on the lower convex hull satisfying the specified
    conditions in the result array.

    Parameters
    ----------
    global_grid : Dataset
        A sample of the energy surface of the system.
    state_variables : List[v.StateVariable]
        A list of the state variables (e.g., P, T) used in this calculation.
    conds_keys : List
        A list of the keys of the conditions used in this calculation.
    phase_record_factory : PhaseRecordFactory
        PhaseRecordFactory object corresponding to this calculation.
    result_array : Dataset
        This object will be modified!
        Coordinates correspond to conditions axes.

    Returns
    -------
    None. Results are written to result_array.

    Notes
    -----
    This routine will not check if any simplex is degenerate.
    Degenerate simplices will manifest with duplicate or NaN indices.

    Examples
    --------
    None yet.
    """
    state_variables = sorted(state_variables, key=str)
    local_conds_keys = [c for c in conds_keys if getattr(c, 'phase_name', None) is not None]
    str_conds_keys = [str(c) for c in conds_keys]

    # factored out via profiling
    result_array_GM_values = result_array.GM
    result_array_points_values = result_array.points
    result_array_MU_values = result_array.MU
    result_array_NP_values = result_array.NP
    result_array_X_values = result_array.X
    result_array_Y_values = result_array.Y
    result_array_Phase_values = result_array.Phase
    global_grid_GM_values = global_grid.GM
    global_grid_X_values = global_grid.X
    global_grid_Y_values = global_grid.Y
    global_grid_Phase_values = global_grid.Phase
    num_comps = len(result_array.coords['component'])

    basis_compositions = {}
    it = np.nditer(result_array_GM_values, flags=['multi_index'])

    while not it.finished:
        primary_index = it.multi_index
        grid_index = []
        # Relies on being ordered
        for lc in local_conds_keys:
            coord_idx = conds_keys.index(lc)
            grid_index.append(primary_index[coord_idx])
        for sv in state_variables:
            if sv in conds_keys:
                coord_idx = conds_keys.index(sv)
                grid_index.append(primary_index[coord_idx])
            else:
                # free state variable
                grid_index.append(0)
        grid_index = tuple(grid_index)

        idx_global_grid_X_values = global_grid_X_values[grid_index]
        idx_global_grid_GM_values = global_grid_GM_values[grid_index]
        idx_result_array_MU_values = result_array_MU_values[it.multi_index]
        point_conds = {conds_keys[str_conds_keys.index(str_cond_key)]: result_array.coords[str_cond_key][primary_index[coord_idx]]
                       for coord_idx, str_cond_key in enumerate(sorted(result_array.coords.keys())) if str_cond_key in str_conds_keys}
        rows = equilibrium_problem(point_conds, phase_record_factory)
        idx_result_array_MU_values[:] = rows.chemical_potentials()
        idx_fixed_lincomb_molefrac_coefs, idx_fixed_lincomb_molefrac_rhs = rows.of_mole_fractions()
        if fixed_composition_is_negative(idx_fixed_lincomb_molefrac_coefs, idx_fixed_lincomb_molefrac_rhs):
            # No result, and no error, so that a grid of compositions can go past the edge of the composition space
            for values in (result_array_GM_values, result_array_MU_values, result_array_NP_values,
                           result_array_X_values, result_array_Y_values):
                values[it.multi_index] = np.nan
            result_array_Phase_values[it.multi_index] = ''
            it.iternext()
            continue
        idx_fixed_chempot_indices = np.asarray(rows.fixed_chempot_indices).astype(np.uintp)
        idx_energies = candidate_energies(idx_global_grid_X_values, idx_global_grid_GM_values,
                                          np.asarray(rows.absent_element_indices))

        idx_result_array_NP_values = result_array_NP_values[it.multi_index]
        idx_result_array_points_values = result_array_points_values[it.multi_index]

        if len(rows.chempot_rhs) > 0:
            # hyperplane() fixes chemical potentials along composition axes. In the basis of potential_basis, each
            # prescribed combination of chemical potentials is the chemical potential of an axis. In that basis the
            # compositions are x inv(basis), a condition c.x = rhs is (c basis.T).y = rhs, and the chemical potentials
            # are basis mu.
            basis, potentials, fixed = potential_basis(rows, idx_result_array_MU_values)
            if grid_index not in basis_compositions:
                basis_compositions[grid_index] = np.ascontiguousarray(idx_global_grid_X_values @ np.linalg.inv(basis))
            result_array_GM_values[it.multi_index] = \
                hyperplane(basis_compositions[grid_index], idx_energies, potentials, fixed,
                           np.ascontiguousarray(idx_fixed_lincomb_molefrac_coefs @ basis.T), idx_fixed_lincomb_molefrac_rhs,
                           idx_result_array_NP_values, idx_result_array_points_values)
            idx_result_array_MU_values[:] = np.linalg.solve(basis, potentials)
        else:
            result_array_GM_values[it.multi_index] = \
                hyperplane(idx_global_grid_X_values, idx_energies,
                           idx_result_array_MU_values, idx_fixed_chempot_indices, idx_fixed_lincomb_molefrac_coefs, idx_fixed_lincomb_molefrac_rhs,
                           idx_result_array_NP_values, idx_result_array_points_values)
        # Copy phase values out
        points = result_array_points_values[it.multi_index]
        result_array_Phase_values[it.multi_index][:num_comps] = global_grid_Phase_values[grid_index].take(points, axis=0)[:num_comps]
        result_array_X_values[it.multi_index][:num_comps] = global_grid_X_values[grid_index].take(points, axis=0)[:num_comps]
        result_array_Y_values[it.multi_index][:num_comps,:global_grid_Y_values.shape[-1]] = \
            global_grid_Y_values[grid_index].take(points, axis=0)[:num_comps]
        # Special case: Sometimes fictitious points slip into the result
        if '_FAKE_' in result_array_Phase_values[it.multi_index]:
            new_energy = 0.
            molesum = 0.
            for idx in range(len(result_array_Phase_values[it.multi_index])):
                midx = it.multi_index + (idx,)
                if result_array_Phase_values[midx] == '_FAKE_':
                    result_array_Phase_values[midx] = ''
                    result_array_X_values[midx] = np.nan
                    result_array_Y_values[midx] = np.nan
                    idx_result_array_NP_values[idx] = np.nan
                else:
                    new_energy += idx_result_array_NP_values[idx] * global_grid.GM[np.index_exp[grid_index + (points[idx],)]]
                    molesum += idx_result_array_NP_values[idx]
            if molesum != 0:
                result_array_GM_values[it.multi_index] = new_energy / molesum
        it.iternext()
    result_array.remove('points')
    return result_array
