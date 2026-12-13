"""
The conditions at one point as an EquilibriumProblem, with linear rows over the elements.
"""
import numpy as np
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING
from pycalphad.core.constants import ABSENT_POTENTIAL, COMPOSITION_RESOLUTION
from pycalphad.core.errors import ConditionError
from pycalphad.core.problem import EquilibriumProblem, PhaseConditions, constituents_holding_absent_elements
import pycalphad.variables as v

if TYPE_CHECKING:
    from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
    from pycalphad.core.phase_rec import PhaseRecord


def without_absent_components(conds: Mapping, components: Sequence["v.Component"]) -> tuple[Mapping, list[str]]:
    """
    A copy of the conditions without the fractions of the components that have no amount, and the names of those
    components. These are the components with a mole or mass fraction of zero, and the dependent component when the
    other fractions add up to one, whose largest fraction then depends on the others. A component with no amount is
    absent and not dilute, so that its mass balance is not the difference of all the other mass balances.
    """
    absent = []
    for kind in (v.MoleFraction, v.MassFraction):
        fractions = [(key, float(np.asarray(value).flat[0])) for key, value in conds.items()
                     if isinstance(key, kind) and key.phase_name is None]
        present = [(key, value) for key, value in fractions if value != 0]
        removed = [key for key, value in fractions if value == 0]
        absent.extend(str(key.species) for key in removed)
        total = sum(value for _, value in present)
        if len(fractions) == len(components) - 1 and abs(1 - total) < COMPOSITION_RESOLUTION:
            absent.extend(set(map(str, components)) - {str(key.species) for key, _ in fractions})
            removed.append(max(present, key=lambda fraction: fraction[1])[0])
        if len(removed) > 0:
            conds = type(conds)(conds)
        for key in removed:
            del conds[key]
    return conds, absent


def fixed_composition_is_negative(coefficients: np.ndarray, rhs: np.ndarray) -> bool:
    """
    Whether the rows on the mole fractions of the elements (EquilibriumProblem.of_mole_fractions) fix a negative mole
    fraction of an element, for example X(A) + X(B) > 1 in A-B-C. A negative fraction of a component of several elements
    can leave positive fractions of the elements, for example X(O2) = -0.1 in the basis AO2, B2O3, O2.
    """
    if coefficients.shape[0] != coefficients.shape[1]:
        return False
    try:
        return bool(np.any(np.linalg.solve(coefficients, rhs) < -COMPOSITION_RESOLUTION))
    except np.linalg.LinAlgError:
        return False


def _fraction_row(key, value: float, numerator: np.ndarray, denominator: np.ndarray) -> tuple[np.ndarray, float, str]:
    """
    The row of the condition `key` = value on a fraction, (numerator - value * denominator) . x = 0, with its
    right-hand side and name. The mole fraction of one element among all atoms is numerator . x = value, so that
    the problem can use the balance of a dependent element. A row with coefficients of one sign has no
    composition of the elements and raises a ConditionError.
    """
    plain = np.all(denominator == 1) and sorted(numerator)[-2:] == [0, 1]
    row = numerator if plain else numerator - value * denominator
    if isinstance(key, v.MolesRatio) and ((not 0 <= value <= 1) if plain else (min(row) > 0 or max(row) < 0)):
        raise ConditionError(f'No composition of the elements has {key} = {value}')
    return row, value if plain else 0.0, str(key)


def _absent_elements(phase_records: "PhaseRecordFactory", absent: list[str]) -> tuple[list[int], list[tuple]]:
    """
    The elements that only the components with no amount have, and the rows of zero amount of the absent components
    whose elements the other components all have, for example zero oxygen beyond the oxides of a join.
    """
    basis = np.asarray(phase_records.component_basis)
    components = phase_records.basis_component_index
    present = [idx for name, idx in components.items() if name not in absent]
    elements, fractions = [], []
    for name in absent:
        own = [int(el) for el in np.flatnonzero(basis[components[name]]) if not np.any(basis[present, el])]
        if len(own) == 0:
            fractions.append((phase_records.component_rows[name][0], 0.0, str(v.X(name))))
        elements.extend(own)
    return elements, fractions


def _named_condition(key):
    "The property of a condition that a Solver can be given by its name ('N', 'N_AL', 'MU_AL')"
    if not isinstance(key, str):
        return key
    return v.N if key == 'N' else v.Moles(key[2:]) if key.startswith('N_') else v.MU(key[3:]) if key.startswith('MU_') else key


def equilibrium_problem(conds: Mapping, phase_records: "PhaseRecordFactory | PhaseRecord") -> EquilibriumProblem:
    """
    The conditions at one point, a dict of property to value, as an EquilibriumProblem. Phase-local conditions are not
    part of the rows. `phase_records` has the basis of the components, S, with one row over the elements for each
    component. From the `coefficients` of a property, the row of an amount is numerator . n = value and the row of a
    fraction is (numerator - value * denominator) . x = 0. The row of MU(c) = k is S[c] . mu = k. The elements that
    only components with no amount have get the chemical potential ABSENT_POTENTIAL.
    """
    phase_records = getattr(phase_records, 'phase_record_factory', phase_records)
    elements = list(phase_records.nonvacant_elements)
    components = phase_records.basis_component_index
    basis = np.asarray(phase_records.component_basis)
    conds, absent = without_absent_components(conds, phase_records.basis_components)
    absent_elements, fractions = _absent_elements(phase_records, absent)
    fixed_chempots = [(el, ABSENT_POTENTIAL) for el in absent_elements]
    amounts, chempots, values = [], [], {}
    system_amount = 1.0
    for key, value in conds.items():
        key = _named_condition(key)
        value = float(np.asarray(value).flat[0])
        values[str(key)] = value
        if key == v.N:
            system_amount = value
        if isinstance(key, (str, v.IndependentPotential, v.SiteFraction)) or getattr(key, 'phase_name', None) is not None:
            continue
        for symbol in getattr(key, 'symbols', [key]):
            if getattr(symbol, 'species', None) is not None and str(symbol.species) not in components:
                raise ConditionError(f"{str(symbol.species)!r} is not one of the components {list(components)}")
        if isinstance(key, v.ChemicalPotential):
            row = basis[components[str(key.species)]]
            if np.count_nonzero(row) == 1:
                el = int(np.flatnonzero(row)[0])
                fixed_chempots.append((el, value / row[el]))
            else:
                chempots.append((row, value, str(key)))
        elif not hasattr(key, 'coefficients'):
            raise ValueError(f'Unsupported condition {key}')
        else:
            numerator, denominator = key.coefficients(phase_records)
            if denominator is None:
                amounts.append((numerator, value, str(key)))
            else:
                fractions.append(_fraction_row(key, value, numerator, denominator))
    fixed_statevars = [idx for idx, statevar in enumerate(phase_records.state_variables) if str(statevar) in values]

    def rows(triples):
        return (np.array([coefficients for coefficients, _, _ in triples], dtype=np.float64).reshape(-1, len(elements)),
                np.array([rhs for _, rhs, _ in triples], dtype=np.float64))
    return EquilibriumProblem(
        len(phase_records.state_variables), *rows(fractions), *rows(amounts), *rows(chempots),
        tuple(name for _, _, name in fractions + amounts + chempots),
        np.array([el for el, _ in fixed_chempots], dtype=np.int32),
        np.array([value for _, value in fixed_chempots], dtype=np.float64),
        np.array(absent_elements, dtype=np.int32), np.array(fixed_statevars, dtype=np.int32),
        np.array([values[str(phase_records.state_variables[idx])] for idx in fixed_statevars], dtype=np.float64),
        system_amount, phase_conditions(conds, phase_records, absent_elements))


def phase_conditions(conds: Mapping, phase_records: "PhaseRecordFactory", absent_elements=()) -> dict:
    """
    The PhaseConditions of each phase that the conditions imply something for: the constituents that the absent
    elements fix, and the phase-local conditions as rows. A fraction of a component of one phase,
    numerator . M / denominator . M = value with M the moles of the elements per formula unit of the phase, is the row
    (numerator - value * denominator) . M = 0.
    """
    local = {}
    for key, value in conds.items():
        key = _named_condition(key)
        if not isinstance(key, str) and getattr(key, 'phase_name', None) is not None:
            local.setdefault(key.phase_name, []).append((key, float(np.asarray(value).flat[0])))
    phases = {}
    for name in (phase_records.keys() if len(absent_elements) > 0 else local.keys()):
        phase_record = phase_records[name]
        fixed = constituents_holding_absent_elements(phase_record, np.asarray(absent_elements, dtype=np.int32)) \
            if len(absent_elements) > 0 else np.zeros(0, dtype=np.int32)
        rows, indices, values = [], [], []
        for key, value in local.get(name, []):
            if isinstance(key, v.SiteFraction):
                indices.append(phase_record.site_fraction_names.index(str(key)))
                values.append(value)
                continue
            numerator, denominator = key.coefficients(phase_records) if isinstance(key, v.MolesRatio) else (None, None)
            if denominator is None:
                raise ValueError(f'Unsupported phase-local condition: {key}')
            rows.append(numerator - value * denominator)
        phases[name] = PhaseConditions(fixed, np.array(rows, dtype=np.float64).reshape(-1, phase_record.num_elements),
                                       np.array(indices, dtype=np.int32), np.array(values, dtype=np.float64))
    return phases

