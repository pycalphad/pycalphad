# Purpose: Serialize supported authored MQMQA databases and companion phases.
# Created: Pre-existing; header updated 2026-11-30.
# Authoring agent/model: Original authors retained in Git; curated by OpenAI Codex
# (exact runtime model identifier unavailable).
# Rationale: Enable DAT export without an imported source layout.
# Inputs: Database models, parameters, masses and symbols.
# Outputs: Legacy ChemSage DAT text or an explicit unsupported-input error.

"""Serialize newly authored databases in the ChemSage Gibbs-coefficient format."""

from collections import defaultdict
from itertools import combinations_with_replacement, product
from math import isfinite, prod

from symengine import Piecewise, S, Symbol, log, sympify

from pycalphad import variables as v
from pycalphad.io.cs_dat import (
    DEFAULT_T_MIN,
    EXCESS_TERMS,
    GIBBS_TERMS,
    _coefficient_deltas,
    _monomial,
    _parse_species_postfix_charge,
)
from pycalphad.io.tdb import to_interval
from pycalphad.model import _MAX_PARAM_NESTING


def _row(values):
    return " ".join(format(number, ".17g") if isinstance(number, float) else str(number)
                    for number in values)


def _labels(names):
    for name in names:
        if not name or len(name) > 25 or any(char.isspace() for char in name):
            raise ValueError(f"invalid ChemSage constituent label {name!r}")
    return ["".join(f"{name:<25}" for name in names[i:i + 3])
            for i in range(0, len(names), 3)]


def _gibbs_record(name, amounts, expression, symbols, magnetic=None):
    expression = _resolve_symbols(expression, symbols)
    if isinstance(expression, Piecewise):
        branches = [(term, cond) for term, cond in zip(expression.args[::2], expression.args[1::2])
                    if not (term == S.Zero and cond == S.true)]
        if not all(cond.free_symbols == {v.T} for _, cond in branches):
            raise ValueError("Gibbs intervals must have explicit temperature bounds")
        bounds = [to_interval(cond).args[:2] for _, cond in branches]
        if not bounds or any(previous[1] != after[0] for previous, after in zip(bounds, bounds[1:])):
            raise ValueError("Gibbs intervals must be adjacent and ordered")
        if float(bounds[0][0]) != DEFAULT_T_MIN:
            raise ValueError("DAT export cannot preserve this lower temperature bound")
        segments = [(float(upper), term) for (term, _), (_, upper) in zip(branches, bounds)]
    else:
        segments = [(10000.0, expression)]

    basis = {_monomial(term)[1]: i for i, term in enumerate(GIBBS_TERMS[1:])}
    out = []
    for upper, term in segments:
        if not isfinite(upper) or upper <= 0:
            raise ValueError("Gibbs interval upper bound must be finite and positive")
        coeffs = [0.0] * 6
        extra = []
        term = term.expand()
        for monomial in term.args if term.is_Add else (term,):
            coefficient, factors = _monomial(monomial)
            coefficient = float(coefficient)
            if not isfinite(coefficient):
                raise ValueError("Gibbs coefficients must be finite")
            if not coefficient:
                continue
            if factors in basis:
                coeffs[basis[factors]] += coefficient
            elif factors == {(log(v.T), 1.0)}:
                extra.extend((coefficient, 99))
            elif len(factors) == 1:
                (base, exponent), = factors
                if base != v.T or abs(exponent) > 9:
                    raise ValueError(f"cannot represent Gibbs term {monomial}")
                extra.extend((coefficient, exponent))
            else:
                raise ValueError(f"cannot represent Gibbs term {monomial}")
        out.append((upper, coeffs, extra))
    extended = any(extra for _, _, extra in out)
    option = (4 if extended else 1) + (12 if magnetic is not None else 0)
    lines = [name, _row((option, len(out), *amounts))]
    for upper, coeffs, extra in out:
        lines.append(_row((upper, *coeffs)))
        if extended:
            lines.append(_row((len(extra) // 2, *extra)) if extra else "1 0 0")
    if magnetic is not None:
        lines.append(_row(magnetic))
    return lines


def _resolve_symbols(expression, symbols):
    expression = sympify(expression)
    for _ in range(_MAX_PARAM_NESTING):
        resolved = expression.xreplace(symbols)
        if resolved == expression:
            return resolved
        expression = resolved
    raise ValueError("exceeded the DAT parameter symbol nesting limit")


def _species_label(species, *, mqm, electronic=False):
    label = species.name
    if species.charge:
        charge = float(species.charge)
        suffix = f"{charge:+}"
        if label.endswith(suffix):
            label = label[:-len(suffix)]
        elif charge.is_integer() and label.endswith(f"{int(charge):+}"):
            label = label[:-len(f"{int(charge):+}")]
        if not mqm:
            if not charge.is_integer():
                raise ValueError(f"noninteger CEF valence for {species.name}")
            if _parse_species_postfix_charge(label).charge == 0:
                label += f"[{abs(int(charge))}{'+' if charge > 0 else '-'}]"
    expected = _parse_species_postfix_charge(label)
    if expected.constituents != species.constituents or (electronic and expected.charge != species.charge):
        raise ValueError(f"constituent {species.name} has no lossless ChemSage formula label")
    return label


def _mqm_records(phase, params, elements, symbols):
    hints = phase.model_hints["mqmqa"]
    if hints.get("interpolation_overrides") or hints.get("chemical_group_overrides"):
        raise ValueError("active interpolation overrides require source-preserving DAT export")
    kind = hints["type"]
    if kind not in ("SUBG", "SUBQ"):
        raise ValueError(f"unsupported MQM form {kind}")
    if kind == "SUBQ" and not hints.get("weighted_quadruplet_entropy", True):
        raise ValueError("the FactSage 8.3 SUBQ entropy variant requires its source DAT")
    if len(phase.constituents) != 2:
        raise ValueError("an MQM phase must declare two ionic sublattices")
    stored_order = hints.get("chemsage_constituent_order")
    if stored_order is None:
        cations, anions = (sorted(subl) for subl in phase.constituents)
    else:
        ordered = []
        for sublattice, names in zip(phase.constituents, stored_order):
            by_name = {s.name: s for s in sublattice}
            if set(names) != by_name.keys():
                raise ValueError("the ChemSage constituent order does not match the phase")
            ordered.append([by_name[name] for name in names])
        cations, anions = ordered
    if any(s.charge <= 0 for s in cations) or any(s.charge >= 0 for s in anions):
        raise ValueError("MQM constituent charges must identify the cations and anions")
    if set(params) - {"MQMG", "MQMZ", "MQMX"}:
        raise ValueError(f"unsupported MQM parameter kinds {sorted(set(params) - {'MQMG', 'MQMZ', 'MQMX'})}")

    def label(species):
        return _species_label(species, mqm=True)

    pairs = {(a[0], b[0]): value for (a, b), value in params["MQMG"].items()}
    order = list(product(cations, anions))
    if pairs.keys() != set(order):
        raise ValueError("every cation–anion pair needs one MQMG record")
    zetavalues = [float(pairs[pair]["zeta"]) for pair in order]
    if not all(isfinite(zeta) and zeta > 0 for zeta in zetavalues):
        raise ValueError("zeta must be finite and positive")
    if kind == "SUBG" and len(set(zetavalues)) != 1:
        raise ValueError("SUBG requires one common zeta")

    lines = [phase.name, kind]
    if kind == "SUBG":
        lines.append(_row(zetavalues[:1]))
    coords = params.get("MQMZ", {})
    expected_coords = {(tuple(sorted((a, a))), tuple(sorted((x, x)))) for a, x in order}
    if not expected_coords <= coords.keys():
        raise ValueError("all pure quadruplets need MQMZ records")
    lines.append(_row((len(pairs), len(coords))))
    for (a, x), zeta in zip(order, zetavalues):
        pair = pairs[a, x]
        amounts = pair.get("elemental_stoichiometry")
        if amounts is None or len(pair["stoichiometry"]) != 5:
            raise ValueError(f"{a.name}/{x.name} needs pair stoichiometry and elemental amounts")
        name = pair.get("chemsage_pair_name", f"{label(a)}/{label(x)}")
        _labels([name])
        lines.extend(_gibbs_record(name, [amounts.get(e, 0) for e in elements], pair["parameter"], symbols))
        lines.append(_row(pair["stoichiometry"]))
        if kind == "SUBQ":
            lines.append(_row((zeta,)))

    indices = {species: i for i, species in enumerate(cations + anions, 1)}
    lines.append(_row((len(cations), len(anions))))
    lines.extend(_labels([label(s) for s in cations]))
    lines.extend(_labels([label(s) for s in anions]))
    for sublattice, side in ((cations, "cations"), (anions, "anions")):
        lines.append(_row(abs(s.charge) for s in sublattice))
        lines.append(_row(hints["chemical_groups"][side][s] for s in sublattice))
    lines.extend((_row(indices[a] for a, _ in order),
                  _row(indices[x] - len(cations) for _, x in order)))
    for constituents, record in coords.items():
        coords_values = record["coordinations"]
        if len(constituents[0]) != 2 or len(constituents[1]) != 2 or len(coords_values) != 4:
            raise ValueError("invalid MQMZ quadruplet shape")
        quad_indices = [indices[s] for subl in constituents for s in subl]
        order = sorted((0, 1), key=quad_indices.__getitem__) + sorted((2, 3), key=quad_indices.__getitem__)
        lines.append(_row([*(quad_indices[i] for i in order), *(coords_values[i] for i in order)]))
    for record in params.get("MQMX", {}).values():
        quadruplet = record["constituent_array"]
        exponents = record["exponents"]
        code = record["mixing_code"]
        if code not in ("G", "Q", "B", "R") or len(exponents) != 4:
            raise ValueError(f"unsupported MQMX record {code!r} with exponents {exponents}")
        a, b, x, y = (indices[s] for subl in quadruplet for s in subl)
        if a > b or x > y:
            raise ValueError("MQMX interaction order conflicts with the ChemSage constituent order")
        modifier = record.get("additional_mixing_constituent")
        modifiers = modifier if isinstance(modifier, (list, tuple)) else [modifier]
        extra_cation = next((indices[s] for s in modifiers if s in cations), 0)
        extra_anion = next((indices[s] for s in modifiers if s in anions), 0)
        if any(s is not None and s != v.Species(None) and s not in indices for s in modifiers):
            raise ValueError("unknown MQMX interpolation constituent")
        interaction = _resolve_symbols(record["parameter"], symbols)
        coeffs = _coefficient_deltas(interaction, EXCESS_TERMS[1:7])
        auxiliary = record.get("chemsage_interaction_auxiliary", (0,) * 12)
        if len(auxiliary) != 12 or not all(isfinite(x) for x in auxiliary):
            raise ValueError("MQMX auxiliary records require twelve finite values")
        mixing_type = record.get("chemsage_mixing_type", 3)
        if mixing_type == 1:
            mixing_type = 3  # Older generated files use 1 for the same record layout.
        if mixing_type not in (3, 4):
            raise ValueError(f"unsupported MQMX parameter type {mixing_type}")
        lines.extend((str(mixing_type), _row((code, a, b, x, y, *exponents)),
                      _row(auxiliary[:6]), _row(auxiliary[6:]),
                      _row((extra_cation, extra_anion, *coeffs))))
    overrides = hints.get("chemical_group_overrides", ())
    lines.extend([str(-len(overrides)), *overrides])
    count = prod(len(list(combinations_with_replacement(subl, 2))) for subl in (cations, anions))
    return count, lines


def _cef_records(phase, params, elements, symbols):
    if ":" in phase.name:
        raise ValueError("a CEF molar-basis suffix requires source-preserving DAT export")
    chemical_groups = phase.model_hints.get("chemical_groups")
    if chemical_groups is not None:
        return _qkto_records(phase, params, elements, symbols, chemical_groups)
    if set(params) - {"G", "L", "TC", "BMAGN"}:
        raise ValueError(f"unsupported CEF parameter kinds {sorted(set(params) - {'G', 'L', 'TC', 'BMAGN'})}")
    supported_hints = {"chemsage_dummy", "chemsage_ideal_gas",
                       "ihj_magnetic_structure_factor", "ihj_magnetic_afm_factor"}
    if set(phase.model_hints) - supported_hints:
        raise ValueError(f"unsupported CEF model hints {sorted(set(phase.model_hints) - supported_hints)}")
    gas = phase.model_hints.get("chemsage_ideal_gas", False)
    constituents = [sorted(subl) for subl in phase.constituents]
    combinations = list(product(*constituents))
    labels = [[s.name if gas else _species_label(s, mqm=False, electronic="E(1)" in elements) for s in subl]
              for subl in constituents]

    def amounts(endmember):
        return [sum(ratio * (-s.charge if el == "E(1)" else s.constituents.get(el, 0))
                    for ratio, s in zip(phase.sublattices, endmember)) for el in elements]

    energies = params.get("G", {})
    if energies.keys() != {tuple((s,) for s in combo) for combo in combinations}:
        raise ValueError("every CEF endmember needs one explicit G record")
    tc_values = params.get("TC", {})
    b_values = params.get("BMAGN", {})
    magnetic_hints = "ihj_magnetic_afm_factor" in phase.model_hints
    if (tc_values or b_values) and not magnetic_hints:
        raise ValueError("magnetic CEF records require IHJ factors")
    if (tc_values.keys() | b_values.keys()) - energies.keys():
        raise ValueError("magnetic CEF interactions are unsupported")

    def magnetism(array):
        if array not in tc_values and array not in b_values:
            return None
        return tuple(float(_resolve_symbols(records.get(array, {}).get("parameter", 0), symbols))
                     for records in (tc_values, b_values))

    factors = None
    if magnetic_hints:
        factors = (-1 / phase.model_hints["ihj_magnetic_afm_factor"],
                   phase.model_hints["ihj_magnetic_structure_factor"])
    if (len(combinations) == 1 and not params.get("L")
            and not any(s.charge for s in combinations[0])
            and not phase.model_hints.get("chemsage_ideal_gas")):
        only = combinations[0]
        suffix = "#" if phase.model_hints.get("chemsage_dummy") else ""
        array = tuple((s,) for s in only)
        lines = _gibbs_record(phase.name + suffix, amounts(only), energies[array]["parameter"],
                              symbols, (magnetism(array) or (0, 0)) if factors else None)
        if factors:
            lines[-1] += " " + _row(factors)
        return None, lines

    if gas and (len(constituents) != 1 or phase.sublattices != (1.0,) or params.get("L") or factors):
        raise ValueError("IDMX export requires a single unit-ratio sublattice without interactions")
    lines = [phase.name, "IDMX" if gas else "SUBLM" if factors else "SUBL"]
    if factors:
        lines.append(_row(factors))
    for combo in combinations:
        name = ":".join(labels[i][subl.index(s)] for i, (subl, s) in enumerate(zip(constituents, combo)))
        if gas:
            name = combo[0].name
        array = tuple((s,) for s in combo)
        lines.extend(_gibbs_record(name, amounts(combo), energies[array]["parameter"],
                                   symbols, magnetism(array)))
    if gas:
        return len(combinations), lines
    lines.extend((str(len(constituents)), _row(phase.sublattices),
                  _row(len(subl) for subl in constituents)))
    for subl in labels:
        lines.extend(_labels(subl))
    for subl, species_for_endmember in zip(constituents, zip(*combinations)):
        lines.append(_row(subl.index(species) + 1 for species in species_for_endmember))
    if factors:
        lines.append("0")

    groups = defaultdict(dict)
    for record in params.get("L", {}).values():
        groups[record["constituent_array"]][record["parameter_order"]] = record["parameter"]
    offsets = [sum(len(subl) for subl in constituents[:i]) for i in range(len(constituents))]
    for array, orders in groups.items():
        if len(array) != len(constituents) or any(not subl for subl in array):
            raise ValueError("CEF interactions must list constituents for every sublattice")
        indices = [offset + choices.index(s) + 1
                   for offset, choices, subl in zip(offsets, constituents, array) for s in subl]
        if any(not isinstance(order, int) or order < 0 for order in orders):
            raise ValueError("CEF interaction orders must be nonnegative integers")
        count = max(orders) + 1
        lines.extend((str(len(indices)), _row((*indices, count))))
        for order in range(count):
            expr = _resolve_symbols(orders.get(order, 0), symbols)
            lines.append(_row(_coefficient_deltas(expr, EXCESS_TERMS[1:7])))
    lines.append("0")
    return len(combinations), lines


def _qkto_records(phase, params, elements, symbols, chemical_groups):
    if (len(phase.constituents) != 1 or phase.sublattices != (1.0,)
            or set(phase.model_hints) != {"chemical_groups"}):
        raise ValueError("QKTO export supports one nonmagnetic unit-ratio sublattice")
    if set(params) - {"G", "QKT"}:
        raise ValueError(f"unsupported QKTO parameter kinds {sorted(set(params) - {'G', 'QKT'})}")
    species = list(chemical_groups)
    if set(species) != phase.constituents[0] or any(s.charge for s in species):
        raise ValueError("QKTO export needs one group for each neutral constituent")
    endmembers = params.get("G", {})
    if endmembers.keys() != {((s,),) for s in species}:
        raise ValueError("every QKTO constituent needs one explicit G record")
    _labels([s.name for s in species])
    records = [phase.name, "QKTO"]
    for member in species:
        amounts = [member.constituents.get(element, 0) for element in elements]
        records.extend(_gibbs_record(member.name, amounts, endmembers[((member,),)]["parameter"], symbols))
        records.append(_row((1, chemical_groups[member])))
    for record in params.get("QKT", {}).values():
        members, = record["constituent_array"]
        exponents = record["exponents"]
        if len(members) not in (2, 3) or len(exponents) != len(members):
            raise ValueError("invalid QKT interaction size")
        indices = [species.index(member) + 1 for member in members]
        expression = _resolve_symbols(record["parameter"], symbols)
        records.append(str(len(members)))
        records.append(_row((*indices, *(exponent + 1 for exponent in exponents),
                             *_coefficient_deltas(expression, EXCESS_TERMS[1:7]))))
    records.append("0")
    return len(species), records


def render_authored_dat(dbf):
    """Render a database with complete MQM and ordinary CEF parameter records."""
    elements = sorted(dbf.elements - {"VA", "E-", "E(1)"})
    if not elements:
        raise ValueError("DAT export requires at least one element")
    if any(species.charge for p in dbf.phases.values() if "mqmqa" not in p.model_hints
           for subl in p.constituents for species in subl):
        elements.append("E(1)")
    by_phase = defaultdict(lambda: defaultdict(dict))
    for record in dbf._parameters.all():
        phase, kind = record["phase_name"], record["parameter_type"]
        array = record["constituent_array"]
        if kind == "L":
            key = (array, record["parameter_order"])
        elif kind == "QKT":
            key = (array, tuple(record["exponents"]))
        elif kind == "MQMX":
            key = (array, record["mixing_code"], tuple(record["exponents"]),
                   str(record.get("additional_mixing_constituent")))
        else:
            key = array
        if key in by_phase[phase][kind]:
            raise ValueError(f"DAT export {phase} {kind}: duplicate record for {key}")
        by_phase[phase][kind][key] = record
    if set(by_phase) - dbf.phases.keys():
        raise ValueError("DAT export contains parameters for undeclared phases")

    masses = []
    for element in elements:
        if element == "E(1)":
            masses.append(0)
        else:
            mass = dbf.refstates.get(element, {}).get("mass")
            if mass is None or not isfinite(mass) or mass <= 0:
                raise ValueError(f"DAT export needs a positive atomic mass for {element}")
            masses.append(mass)
    solution_counts, solutions, pure_phases = [], [], []
    gas_count, gas_lines = 0, []
    symbols = {Symbol(name): expr for name, expr in dbf.symbols.items()}
    for phase in dbf.phases.values():
        try:
            _labels([phase.name])
            params = by_phase[phase.name]
            if "mqmqa" in phase.model_hints:
                count, records = _mqm_records(phase, params, elements, symbols)
            else:
                count, records = _cef_records(phase, params, elements, symbols)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"DAT export {phase.name}: {exc}") from exc
        if count is None:
            pure_phases.append(records)
        elif phase.model_hints.get("chemsage_ideal_gas"):
            if gas_count:
                raise ValueError("DAT export supports one IDMX gas phase")
            gas_count, gas_lines = count, records
        else:
            solution_counts.append(count)
            solutions.extend(records)

    # Thermochimica uses a pure species record for every element when setting up
    # the reference basis. Dummy records satisfy this requirement without
    # introducing stable phases or altering the authored thermodynamic model.
    for i, element in enumerate(elements):
        if element == "E(1)":
            continue
        stoich = [int(j == i) for j in range(len(elements))]
        if not any(records[0].endswith("#") and
                   [float(x) for x in records[1].split()[2:]] == stoich for records in pure_phases):
            name = f"{element}_DAT_REF"
            if name in dbf.phases:
                raise ValueError(f"DAT export conflicts with elemental reference phase {name}")
            pure_phases.append(_gibbs_record(name + "#", stoich, 0, {}))
    counts = _row((len(elements), len(solution_counts) + 1, gas_count,
                   *solution_counts, len(pure_phases)))
    basis = "6 1 2 3 4 5 6"
    element_labels = [element.capitalize() if element != "E(1)" else "e(1)" for element in elements]
    lines = ["System PyCalphad", counts, *_labels(element_labels), _row(masses), basis, basis,
             *gas_lines, *solutions, *(line for records in pure_phases for line in records)]
    return "\n".join(lines) + "\n"
