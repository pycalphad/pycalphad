"""
The lower_convex_hull module handles geometric calculations associated with
equilibrium calculation.
"""
from pycalphad.core.conditions import Conditions
from pycalphad.core.constants import ABSENT_POTENTIAL, MIN_SITE_FRACTION
from pycalphad.property_framework.computed_property import LinearCombination
from .hyperplane import hyperplane
from pycalphad.variables import ChemicalPotential, MassFraction, MoleFraction, IndependentPotential, SiteFraction, SystemMolesType
import numpy as np


def condition_rows(conds, components, molar_masses, chemical_potentials):
    """
    The conditions on the composition at one point (property: value) as hyperplane() takes them: coefficients and
    right-hand sides of the prescribed linear combinations of mole fractions, and the indices of the components with
    a prescribed chemical potential, which is written to chemical_potentials.
    """
    num_comps = len(components)
    coefs, rhs_values, fixed_chempot_indices = [], [], []
    for cond_key, rhs in Conditions.without_absent_components(conds, components).items():
        if isinstance(cond_key, (IndependentPotential, SiteFraction)) or getattr(cond_key, 'phase_name', None) is not None:
            # State variables and phase-local conditions are in the construction of the grid
            continue
        elif isinstance(cond_key, ChemicalPotential):
            component_idx = components.index(str(cond_key.species))
            fixed_chempot_indices.append(component_idx)
            chemical_potentials[component_idx] = rhs
        elif isinstance(cond_key, MassFraction):
            # wA = k -> (1-k)*MWA*xA - k*MWB*xB - k*MWC*xC = 0
            coef_vector = np.full(num_comps, -float(rhs))
            coef_vector[components.index(str(cond_key.species))] += 1
            coefs.append(coef_vector * np.asarray(molar_masses))
            rhs_values.append(0.)
        elif isinstance(cond_key, MoleFraction):
            coef_vector = np.zeros(num_comps)
            coef_vector[components.index(str(cond_key.species))] = 1
            coefs.append(coef_vector)
            rhs_values.append(rhs)
        elif isinstance(cond_key, SystemMolesType):
            coefs.append(np.ones(num_comps))
            rhs_values.append(rhs)
        elif isinstance(cond_key, LinearCombination):
            coef_vector = np.zeros(num_comps)
            if cond_key.denominator == 1:
                for symbol_idx, symbol in enumerate(cond_key.symbols):
                    if symbol != 1:
                        coef_vector[components.index(str(symbol.species))] = cond_key.coefs[symbol_idx]
                    else:
                        rhs_values.append(rhs-cond_key.coefs[symbol_idx])
            else:
                # This is a molar ratio
                denominator_idx = cond_key.symbols.index(cond_key.denominator)
                for symbol_idx, symbol in enumerate(cond_key.symbols):
                    if symbol_idx == denominator_idx:
                        coef_vector[components.index(str(symbol.species))] = cond_key.coefs[symbol_idx] - rhs
                    elif symbol != 1:
                        coef_vector[components.index(str(symbol.species))] = cond_key.coefs[symbol_idx]
                    else:
                        if cond_key.coefs[symbol_idx] != 0:
                            # Constant term for molar ratio should be zero
                            raise ValueError(f'Unsupported condition {cond_key}')
                        rhs_values.append(-cond_key.coefs[symbol_idx])
            coefs.append(coef_vector)
        else:
            raise ValueError(f'Unsupported condition {cond_key}')
    return (np.array(coefs, dtype=np.float64).reshape(-1, num_comps), np.array(rhs_values, dtype=np.float64),
            np.array(fixed_chempot_indices, dtype=np.uintp))


def candidate_energies(compositions, energies, chemical_potentials, fixed_chempot_indices):
    """
    The energies of the points for hyperplane(), infinite where a point holds a component that is absent (one with the
    chemical potential ABSENT_POTENTIAL). That potential does not keep such a point out of a search that starts
    from fictitious points with an energy a thousand times larger. The first points are those fictitious ones.
    """
    absent = [idx for idx in fixed_chempot_indices if chemical_potentials[idx] == ABSENT_POTENTIAL]
    if len(absent) == 0:
        return energies
    holds_absent = compositions[:, absent].sum(axis=1) > 100 * MIN_SITE_FRACTION
    holds_absent[:compositions.shape[1]] = False
    return np.where(holds_absent, np.inf, energies)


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
        idx_result_array_MU_values[:] = 0
        point_conds = {conds_keys[str_conds_keys.index(str_cond_key)]: result_array.coords[str_cond_key][primary_index[coord_idx]]
                       for coord_idx, str_cond_key in enumerate(sorted(result_array.coords.keys())) if str_cond_key in str_conds_keys}
        idx_fixed_lincomb_molefrac_coefs, idx_fixed_lincomb_molefrac_rhs, idx_fixed_chempot_indices = condition_rows(
            point_conds, result_array.coords['component'], phase_record_factory.molar_masses, idx_result_array_MU_values)

        idx_result_array_NP_values = result_array_NP_values[it.multi_index]
        idx_result_array_points_values = result_array_points_values[it.multi_index]

        result_array_GM_values[it.multi_index] = \
            hyperplane(idx_global_grid_X_values,
                       candidate_energies(idx_global_grid_X_values, idx_global_grid_GM_values, idx_result_array_MU_values, idx_fixed_chempot_indices),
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
