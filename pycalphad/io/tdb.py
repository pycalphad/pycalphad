"""
The tdb module provides support for reading and writing databases in
Thermo-Calc TDB format.
"""

from pyparsing import CaselessKeyword, CharsNotIn, Group
from pyparsing import LineEnd, MatchFirst, OneOrMore, Optional, Regex, SkipTo
from pyparsing import ZeroOrMore, Suppress, White, Word, alphanums, alphas, nums
from pyparsing import DelimitedList, ParseException, WordEnd
import re
from symengine.lib.symengine_wrapper import UniversalSet, Union, Complement
from symengine import And, Or, Not, Interval, Piecewise, Add, Mul, Pow, log, exp
from symengine import Dummy, Float, Symbol, LessThan, StrictLessThan, S, E
from tinydb import where
from pycalphad import Database
from pycalphad.io.database import DatabaseExportError, DiffusionModel
from pycalphad.io.grammar import float_number, chemical_formula
from pycalphad.variables import Species
import pycalphad.variables as v
from pycalphad.io.tdb_keywords import expand_keyword, TDB_PARAM_TYPES, TDB_PHASE_DESCRIPTIONS
from pycalphad.core.utils import generate_symmetric_group
from collections import defaultdict
import ast
import operator
import sys
import inspect
import functools
import itertools
import getpass
import datetime
import warnings
import hashlib
from copy import deepcopy


_AST_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
                  ast.Pow: operator.pow, ast.UAdd: operator.pos, ast.USub: operator.neg}
_TDB_FUNCTIONS = {'LN': log, 'LOG': log, 'EXP': exp}


def _ast_to_symengine(node):
    "Build a SymEngine object from the Python syntax tree of a TDB expression."
    if isinstance(node, ast.BinOp) and type(node.op) in _AST_OPERATORS:
        return _AST_OPERATORS[type(node.op)](_ast_to_symengine(node.left), _ast_to_symengine(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _AST_OPERATORS:
        return _AST_OPERATORS[type(node.op)](_ast_to_symengine(node.operand))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.upper() in _TDB_FUNCTIONS \
            and len(node.args) == 1 and not node.keywords:
        return _TDB_FUNCTIONS[node.func.id.upper()](_ast_to_symengine(node.args[0]))
    elif isinstance(node, ast.Name):
        return Symbol(node.id)
    elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return S(node.value)
    raise ValueError(f'Expression from TDB file not in whitelist: {ast.unparse(node)}')


def _sympify_string(math_string):
    "Convert math string into SymEngine object."
    # drop pound symbols ('#') since they denote function names
    # we detect those automatically
    # Python does not allow leading zeros in integers (gh-455)
    math_string = re.sub(r'(?<![\w.])0+(?=\d)', '', math_string)
    tree = ast.parse(math_string.replace('#', ''), mode='eval')
    expr = _ast_to_symengine(tree.body).xreplace(get_supported_variables())
    # Keep EXP symbolic (gh-420)
    e = Dummy()
    return expr.xreplace({E: e}).n().xreplace({e: E})

def _parse_action(func):
    """
    Decorator for pyparsing parse actions to ease debugging.

    pyparsing uses trial & error to deduce the number of arguments a parse
    action accepts. Unfortunately any ``TypeError`` raised by a parse action
    confuses that mechanism.

    This decorator replaces the trial & error mechanism with one based on
    reflection. If the decorated function itself raises a ``TypeError`` then
    that exception is re-raised if the wrapper is called with less arguments
    than required. This makes sure that the actual ``TypeError`` bubbles up
    from the call to the parse action (instead of the one caused by pyparsing's
    trial & error).

    Modified slightly from the original for Py3 compatibility
    Source: Florian Brucker on StackOverflow
    http://stackoverflow.com/questions/10177276/pyparsing-setparseaction-function-is-getting-no-arguments
    """
    func_items = inspect.signature(func).parameters.items()
    func_args = [name for name, param in func_items
                 if param.kind == param.POSITIONAL_OR_KEYWORD]
    num_args = len(func_args)
    if num_args > 3:
        raise ValueError('Input function must take at most 3 parameters.')

    @functools.wraps(func)
    def action(*args):
        "Wrapped function."
        if len(args) < num_args:
            if action.exc_info:
                raise action.exc_info[0](action.exc_info[1], action.exc_info[2])
        action.exc_info = None
        try:
            return func(*args[:-(num_args + 1):-1])
        except TypeError as err:
            action.exc_info = sys.exc_info()
            raise err

    action.exc_info = None
    return action

@_parse_action
def _make_piecewise_ast(toks):
    """
    Convenience function for converting tokens into a piecewise symengine object.
    """
    cur_tok = 0
    expr_cond_pairs = []
    while cur_tok < len(toks)-1:
        low_temp, expr, high_temp = toks[cur_tok:cur_tok+3]
        expr_cond_pairs.append((_sympify_string(expr), And(low_temp <= v.T, v.T < high_temp)))
        cur_tok = cur_tok + 2
    expr_cond_pairs.append((0, True))
    return Piecewise(*expr_cond_pairs)

class TCCommand(CaselessKeyword): #pylint: disable=R0903
    """
    Parser element for dealing with Thermo-Calc command abbreviations.
    """
    # Only whitespace ends a keyword, or the '(' after a parameter type
    _keyword = re.compile(r'[^\s(]+')

    def parseImpl(self, instring, loc, doActions=True):
        word = self._keyword.match(instring, loc)
        if word is not None:
            try:
                return word.end(), expand_keyword([self.match], word[0])[0]
            except ValueError:
                pass
        raise ParseException(instring, loc, self.errmsg, self)

# A quoted text ends at a quote that is followed by whitespace, so an apostrophe in a word does not end it
_REFERENCE_TOKEN = re.compile(r"'(.*?)'(?!\S)|(\S+)")
_REFERENCE_COMMAND_LENGTH = 9000

def _tdb_grammar(): #pylint: disable=R0914
    """
    Convenience function for getting the pyparsing grammar of a TDB file.
    """
    int_number = Word(nums).set_parse_action(lambda t: [int(t[0])])
    # symbol name, e.g., phase name, function name
    symbol_name = Word(alphanums+'_:', min=1)
    ref_phase_name = symbol_name = Word(alphanums+'_-:()/', min=1)
    # species name, e.g., CO2, AL, FE3+
    species_name = Word(alphanums+'+-*/_.', min=1) + Optional(Suppress('%'))
    reference_key = Regex(r"[^\s'$][^\s']*")
    # constituent arrays are colon-delimited
    # each subarray can be comma- or space-delimited
    constituent_array = Group(DelimitedList(Group(OneOrMore(Optional(Suppress(',')) + species_name)), ':'))
    param_types = MatchFirst([TCCommand(param_type) for param_type in TDB_PARAM_TYPES])
    # Let symengine do heavy arithmetic / algebra parsing for us
    # a convenience function will handle the piecewise details
    # The default temperature limit ,, is an open limit
    func_expr = (float_number | ZeroOrMore(',').set_parse_action(lambda t: [S.NegativeInfinity])) + OneOrMore(SkipTo(';') \
        + Suppress(';') + ZeroOrMore(Suppress(',')) + Optional(float_number, default=S.Infinity) + \
        Suppress(Optional(Word('Yy', exact=1))), stop_on=CaselessKeyword('N')) + Suppress(Optional(Word('Nn', exact=1)))
    # ELEMENT
    cmd_element = TCCommand('ELEMENT') + Word(alphas+'/-', min=1, max=2) + ref_phase_name + \
        float_number + float_number + float_number + LineEnd()
    # SPECIES
    cmd_species = TCCommand('SPECIES') + species_name + chemical_formula + LineEnd()
    # TYPE_DEFINITION
    cmd_typedef = TCCommand('TYPE_DEFINITION') + \
        Suppress(White()) + CharsNotIn(' !', exact=1) + SkipTo(LineEnd())
    # FUNCTION
    cmd_function = TCCommand('FUNCTION') + symbol_name + \
        func_expr.set_parse_action(_make_piecewise_ast) + \
        Optional(reference_key, default=None) + LineEnd()
    # ASSESSED_SYSTEMS
    cmd_ass_sys = TCCommand('ASSESSED_SYSTEMS') + SkipTo(LineEnd())
    # DEFINE_SYSTEM_DEFAULT
    cmd_defsysdef = TCCommand('DEFINE_SYSTEM_DEFAULT') + SkipTo(LineEnd())
    # DEFAULT_COMMAND
    cmd_defcmd = TCCommand('DEFAULT_COMMAND') + SkipTo(LineEnd())
    # DATABASE_INFORMATION
    cmd_database_info = TCCommand('DATABASE_INFORMATION') + SkipTo(LineEnd())
    # VERSION_DATE
    cmd_version_date = TCCommand('VERSION_DATE') + SkipTo(LineEnd())
    # REFERENCE_FILE
    cmd_reference_file = TCCommand('REFERENCE_FILE') + SkipTo(LineEnd())
    # ADD_REFERENCES
    cmd_add_ref = TCCommand('ADD_REFERENCES') + SkipTo(LineEnd())
    # LIST_OF_REFERENCES
    cmd_lor = TCCommand('LIST_OF_REFERENCES') + SkipTo(LineEnd())
    # TEMPERATURE_LIMITS
    cmd_templim = TCCommand('TEMPERATURE_LIMITS') + SkipTo(LineEnd())
    # PHASE
    cmd_phase = TCCommand('PHASE') + symbol_name + \
        Suppress(White()) + CharsNotIn(' !', min=1) + Suppress(White()) + \
        Optional(int_number + WordEnd(), default=None) + Group(OneOrMore(float_number)) + \
        Suppress(SkipTo(LineEnd()))
    # CONSTITUENT
    cmd_constituent = TCCommand('CONSTITUENT') + symbol_name + \
        Suppress(White()) + Suppress(':') + constituent_array + \
        Suppress(':') + LineEnd()
    # PARAMETER
    cmd_parameter = TCCommand('PARAMETER') + param_types + \
        Suppress('(') + symbol_name + \
        Optional(Suppress('&') + Word(alphas+'/-', min=1, max=2), default=None) + \
        Suppress(',') + constituent_array + \
        Optional(Suppress(';') + int_number, default=0) + \
        Suppress(')') + func_expr.set_parse_action(_make_piecewise_ast) + \
        Optional(reference_key, default=None) + LineEnd()
    # ZEROVOLUME_SPECIES
    cmd_zerovolume = TCCommand('ZEROVOLUME_SPECIES') + SkipTo(LineEnd())
    # DIFFUSION
    diffusion_coefficient = Group((CaselessKeyword('ALPHA2') | CaselessKeyword('ALPHA')) + \
        Optional(Suppress('&') + species_name, default=None) + \
        Suppress('=') + float_number)
    cmd_diffusion = TCCommand('DIFFUSION') + \
        ((CaselessKeyword('NONE') + symbol_name) | \
         ((CaselessKeyword('DILUTE') | CaselessKeyword('SIMPLE')) + symbol_name + \
          Group(Suppress(':') + OneOrMore(species_name + Suppress(':')))) | \
         (CaselessKeyword('MAGNETIC') + symbol_name + Group(OneOrMore(diffusion_coefficient)))) + \
        LineEnd()
    # Now combine the grammar together
    all_commands = cmd_element | \
                    cmd_species | \
                    cmd_typedef | \
                    cmd_function | \
                    cmd_ass_sys | \
                    cmd_defsysdef | \
                    cmd_defcmd | \
                    cmd_database_info | \
                    cmd_version_date | \
                    cmd_reference_file | \
                    cmd_add_ref | \
                    cmd_lor | \
                    cmd_templim | \
                    cmd_phase | \
                    cmd_constituent | \
                    cmd_parameter | \
                    cmd_zerovolume | \
                    cmd_diffusion
    return all_commands

def _process_typedef(targetdb, typechar, line):
    """
    Process a TYPE_DEFINITION command.

    Assumes all phases are entered into the database already and that the
    database defines _typechar_map, which defines a map of typechar to the
    phases that use it. Any phases that in the typechar dict for this will have
    the model_hints updated based on this type definition, regardless of which
    phase names may be defined in this TYPE_DEF line.

    """
    IGNORED_KEYWORDS = {
        # PyCalphad does not use these hints
        "COMPOSITION_SETS",
        "MAJOR_CONSTITUENT",
        "FRACTION_LIMITS"
    }

    matching_phases = targetdb._typechar_map[typechar]
    del targetdb._typechar_map[typechar]
    tokens = line.replace(',', '').split()
    if len(tokens) < 4:
        return
    if len(matching_phases) == 0:
        warnings.warn(f"The type definition character `{typechar}` in `TYPE_DEFINITION {typechar} {line}` is not used by any phase.")
    # Don't process IF-THEN type definitions for now
    if 'IF' in tokens or 'THEN' in tokens:
        warnings.warn("Type definitions using IF/THEN logic is not supported")
        return
    keyword = expand_keyword(TDB_PHASE_DESCRIPTIONS, tokens[3].upper())[0]
    if len(keyword) == 0:
        raise ValueError('Unknown type definition keyword: {}'.format(tokens[3]))
    elif keyword == 'MAGNETIC_ORDERING':
        # GES A_P_D BCC_A2 MAGNETIC  -1    0.4
        # Magnetic model, both IHJ and Xiong models use these model hints when
        # constructing Model instances, despite being prefixed `ihj_magnetic_`
        model_hints = {
            'ihj_magnetic_afm_factor': float(tokens[4]),
            'ihj_magnetic_structure_factor': float(tokens[5])
        }
        for phase_name in matching_phases:
            targetdb.phases[phase_name].model_hints.update(model_hints)
    elif keyword == 'DISORDERED_PART':
        # GES A_P_D L12_FCC DIS_PART FCC_A1
        # order-disorder model: since we need to add model_hints to both the
        # ordered and disorderd phase, we special case to update the phase
        # names defined by the TYPE_DEF, rather than the updating the phases
        # with matching typechars.
        ordered_phase = tokens[2].upper()
        disordered_phase = tokens[4].upper()
        hint = {
            'ordered_phase': ordered_phase,
            'disordered_phase': disordered_phase,
        }
        if ordered_phase in targetdb.phases:
            targetdb.phases[ordered_phase].model_hints.update(hint)
        else:
            raise ValueError(f"The {ordered_phase} phase is not in the database, but is defined by: `TYPE_DEFINTION {typechar} {line}`")
        if disordered_phase in targetdb.phases:
            targetdb.phases[disordered_phase].model_hints.update(hint)
        else:
            raise ValueError(f"The {disordered_phase} phase is not in the database, but is defined by: `TYPE_DEFINTION {typechar} {line}`")
    elif keyword == 'NEVER_DISORDER':
        # GES A_P_D SIGMA_D8B NEVER_DIS SIGMA_DIS
        # never disorder model: since we need to add model_hints to both the
        # ordered and disorderd phase, we special case to update the phase
        # names defined by the TYPE_DEF, rather than the updating the phases
        # with matching typechars.
        ordered_phase = tokens[2].upper()
        disordered_phase = tokens[4].upper()
        hint = {
            'ordered_phase': ordered_phase,
            'disordered_phase': disordered_phase,
            'never_disorder': True,
        }
        if ordered_phase in targetdb.phases:
            targetdb.phases[ordered_phase].model_hints.update(hint)
        else:
            raise ValueError(f"The {ordered_phase} phase is not in the database, but is defined by: `TYPE_DEFINTION {typechar} {line}`")
        if disordered_phase in targetdb.phases:
            targetdb.phases[disordered_phase].model_hints.update(hint)
        else:
            raise ValueError(f"The {disordered_phase} phase is not in the database, but is defined by: `TYPE_DEFINTION {typechar} {line}`")
    elif keyword == "STATUS_BITS" and tokens[4] == "02200800":
        # GES A_P_D ORD STATUS 02200800
        # This is a legacy hint for NEVER_DISORDER that is assumed to be paired with a DIS_PART
        # The status bit MUST be set on the ordered phase
        ordered_phase = tokens[2].upper()
        hint = {"never_disorder": True}
        if ordered_phase in targetdb.phases:
            targetdb.phases[ordered_phase].model_hints.update(hint)
        else:
            raise ValueError(f"The {ordered_phase} phase is not in the database, but is defined by: `TYPE_DEFINTION {typechar} {line}`")
    elif keyword in IGNORED_KEYWORDS:
        pass
    else:
        raise ValueError(
            f"The type definition keyword {keyword} used by `TYPE_DEFINITION {typechar} {line}` used by the phases "
            f"{matching_phases} is not handled by PyCalphad. If you need to use this feature, please report an issue: "
            f"https://github.com/pycalphad/pycalphad/issues"
            )



phase_options = {'ionic_liquid_2SL': 'Y',
                 'symmetry_FCC_4SL': 'F',
                 'symmetry_BCC_4SL': 'B',
                 'liquid': 'L',
                 'gas': 'G',
                 'aqueous': 'A',
                 'charged_phase': 'I'}
inv_phase_options = dict([reversed(i) for i in phase_options.items()])


def _process_phase(targetdb, name, typedefs, num_subls, subls):
    """
    Process the PHASE command.
    """
    splitname = name.split(':')
    phase_name = splitname[0].upper()
    options = ''
    if len(splitname) > 1:
        options = splitname[1]
    targetdb.add_structure_entry(phase_name, phase_name)
    model_hints = {}
    for option in inv_phase_options.keys():
        if option in options:
            model_hints[inv_phase_options[option]] = True

    for typedef_char in list(typedefs):
        targetdb._typechar_map[typedef_char].append(phase_name)

    # Model hints are updated later based on the type definitions
    targetdb.add_phase(phase_name, model_hints, subls[:num_subls])

def _process_parameter(targetdb, param_type, phase_name, diffusing_species,
                       constituent_array, param_order, param, ref=None):
    """
    Process the PARAMETER command.
    """
    # sorting lx is _required_ here: see issue #17 on GitHub
    targetdb.add_parameter(param_type, phase_name.upper(),
                           [[c.upper() for c in sorted(lx)]
                            for lx in constituent_array.as_list()],
                           param_order, param, ref, diffusing_species, force_insert=False)

def _unimplemented(*args, **kwargs): #pylint: disable=W0613
    """
    Null function.
    """
    pass

def _process_diffusion(targetdb, model, phase_name, arguments=()):
    """
    Process the DIFFUSION command.

    DIFFUSION commands can precede the PHASE commands, so the arguments are
    queued and the DiffusionModel is built once all phases are defined.
    """
    phase_name = phase_name.upper()
    if model == 'MAGNETIC':
        arguments = [(keyword, None if species is None else species.upper(), value) for keyword, species, value in arguments]
        given = set()
        for keyword, species, _ in arguments:
            if (keyword, species) in given:
                name = keyword if species is None else f'{keyword}&{species}'
                raise ValueError(f"`DIFFUSION {model} {phase_name}` gives {name} more than once")
            given.add((keyword, species))
    else:
        arguments = [species.upper() for species in arguments]
    if phase_name in targetdb._diffusion_queue:
        warnings.warn(f"The {phase_name} phase has more than one DIFFUSION command. Using the last one: `DIFFUSION {model} {phase_name}`")
    targetdb._diffusion_queue[phase_name] = (model, arguments)

def _apply_diffusion_queue(targetdb):
    """
    Add the queued DIFFUSION commands to the model hints of the phases they name.
    """
    for phase_name, (model, arguments) in targetdb._diffusion_queue.items():
        command = f'DIFFUSION {model} {phase_name}'
        phase = targetdb.phases.get(phase_name)
        if phase is None:
            raise ValueError(f"The {phase_name} phase is not in the database, but is named by: `{command}`")
        if model in ('DILUTE', 'SIMPLE'):
            if len(arguments) != len(phase.constituents):
                raise ValueError(f"`{command}` gives {len(arguments)} dependent species, but the {phase_name} phase has {len(phase.constituents)} sublattices")
            dependent_constituents = []
            for sublattice, species_name in zip(phase.constituents, arguments):
                species = {sp.name: sp for sp in sublattice}.get(species_name)
                if species is None:
                    raise ValueError(f"`{command}` gives the dependent species {species_name}, which is not a constituent of its sublattice")
                dependent_constituents.append(species)
            diffusion = DiffusionModel(model, dependent_constituents=tuple(dependent_constituents))
        elif model == 'MAGNETIC':
            phase_species = {sp.name: sp for sublattice in phase.constituents for sp in sublattice}
            alphas = {'ALPHA': [], 'ALPHA2': []}
            for keyword, species_name, value in arguments:
                if species_name is None:
                    species = None
                elif species_name in phase_species:
                    species = phase_species[species_name]
                else:
                    raise ValueError(f"`{command}` gives {keyword}&{species_name}, but {species_name} is not a constituent of the {phase_name} phase")
                alphas[keyword].append((species, value))
            diffusion = DiffusionModel(model, magnetic_alpha=tuple(alphas['ALPHA']), magnetic_alpha_2=tuple(alphas['ALPHA2']))
        else:
            diffusion = DiffusionModel(model)
        phase.model_hints['diffusion'] = diffusion

def _process_species(db, sp_name, sp_comp, charge=0, *args):
    """Add a species to the Database. If charge not specified, the Species will be neutral."""
    # process the species composition list of [element1, ratio1, element2, ratio2, ..., elementN, ratioN]
    constituents = {sp_comp[i]: sp_comp[i+1] for i in range(0, len(sp_comp), 2)}
    db.species.add(Species(sp_name, constituents, charge=charge))

# g/mol
_molmass = \
    {"H": 1.008, "HE": 4.003, "LI": 6.941, "BE": 9.012, "B": 10.811, "C": 12.011, "N": 14.007, "O": 15.999,
     "F": 18.998, "NE": 20.18, "NA": 22.99, "MG": 24.305, "AL": 26.982, "SI": 28.086, "P": 30.974, "S": 32.065,
     "CL": 35.453, "AR": 39.948, "K": 39.098, "CA": 40.078, "SC": 44.956, "TI": 47.867, "V": 50.942, "CR": 51.996,
     "MN": 54.938, "FE": 55.845, "CO": 58.933, "NI": 58.693, "CU": 63.546, "ZN": 65.39, "GA": 69.723, "GE": 72.64,
     "AS": 74.922, "SE": 78.96, "BR": 79.904, "KR": 83.8, "RB": 85.468, "SR": 87.62, "Y": 88.906, "ZR": 91.224,
     "NB": 92.906, "MO": 95.94, "TC": 98, "RU": 101.07, "RH": 102.906, "PD": 106.42, "AG": 107.868, "CD": 112.411,
     "IN": 114.818, "SN": 118.71, "SB": 121.76, "TE": 127.6, "I": 126.905, "XE": 131.293, "CS": 132.906,
     "BA": 137.327, "LA": 138.906, "CE": 140.116, "PR": 140.908, "ND": 144.24, "PM": 145, "SM": 150.36,
     "EU": 151.964, "GD": 157.25, "TB": 158.925, "DY": 162.5, "HO": 164.93, "ER": 167.259, "TM": 168.934,
     "YB": 173.04, "LU": 174.967, "HF": 178.49, "TA": 180.948, "W": 183.84, "RE": 186.207, "OS": 190.23,
     "IR": 192.217, "PT": 195.078, "AU": 196.967, "HG": 200.59, "TL": 204.383, "PB": 207.2, "BI": 208.98,
     "PO": 209, "AT": 210, "RN": 222, "FR": 223, "RA": 226, "AC": 227, "TH": 232.038, "PA": 231.036, "U": 238.029,
     "NP": 237, "PU": 244, "AM": 243, "CM": 247, "BK": 247, "CF": 251, "ES": 252, "FM": 257, "MD": 258, "NO": 259,
     "LR": 262, "RF": 261, "DB": 262, "SG": 266, "BH": 264, "HS": 277, "MT": 268
     }

def _process_reference_state(db, el, refphase, mass, H298, S298):
    # If user database doesn't specify mass, use periodic table values (if the element exists)
    db.refstates[el] = {
        'phase': refphase,
        'mass': mass if mass != 0.0 else _molmass.get(el, 0.0),
        'H298': H298,
        'S298': S298,
    }

def _process_function(db, name, expr, ref):
    if name in db.symbols:
        raise ValueError(f"TDB contains duplicate FUNCTION {name}")
    db.symbols[name] = expr
    if ref is not None:
        db.symbol_references[name] = ref

def _process_references(db, text):
    """
    Process the ADD_REFERENCES and LIST_OF_REFERENCES commands.
    """
    text = re.sub(r'^(\s*NUMBER\s+SOURCE(?!\S))+', '', text, flags=re.IGNORECASE)
    words, unread = [], []
    for match in _REFERENCE_TOKEN.finditer(text):
        quoted, word = match.groups()
        if word is not None and "'" not in word:
            words.append(word)
            continue
        if quoted is not None and words:
            db.references.setdefault(words[0], ' '.join(quoted.split()))
        if quoted is None or len(words) not in (1, 2):
            unread.append((words or match[0].split())[0])
        if quoted is None and word.startswith("'"):
            break
        words = []
    if unread:
        warnings.warn(f"{len(unread)} reference entries are not a key followed by a quoted text: {', '.join(unread)}")

_TDB_PROCESSOR = {
    'ELEMENT': lambda db, el, ref_phase, mass, h, s: (db.elements.add(el), _process_reference_state(db, el, ref_phase, mass, h, s), _process_species(db, el, [el, 1], 0)),
    'SPECIES': _process_species,
    'TYPE_DEFINITION': lambda db, typechar, line: db._typedefs_queue.append((typechar, line)),
    'FUNCTION': _process_function,
    'DEFINE_SYSTEM_DEFAULT': _unimplemented,
    'ASSESSED_SYSTEMS': _unimplemented,
    'DEFAULT_COMMAND': _unimplemented,
    'DATABASE_INFORMATION': _unimplemented,
    'VERSION_DATE': _unimplemented,
    'REFERENCE_FILE': _unimplemented,
    'ADD_REFERENCES': _process_references,
    'LIST_OF_REFERENCES': _process_references,
    'TEMPERATURE_LIMITS': _unimplemented,
    'PHASE': _process_phase,
    'CONSTITUENT': \
        lambda db, name, c: db.add_phase_constituents(
            name.split(':')[0].upper(), c),
    'PARAMETER': _process_parameter,
    'ZEROVOLUME_SPECIES': _unimplemented,
    'DIFFUSION': _process_diffusion,
}

def to_interval(relational):
    if isinstance(relational, And):
        result = UniversalSet()
        for i in relational.args:
            result = result.intersection(to_interval(i))
        return result
    elif isinstance(relational, Or):
        return Union(*[to_interval(i) for i in relational.args])
    elif isinstance(relational, Not):
        return Complement(*[to_interval(i) for i in relational.args])
    if relational == S.true:
        return Interval(S.NegativeInfinity, S.Infinity, left_open=True, right_open=True)

    if len(relational.free_symbols) != 1:
        raise ValueError(f'Relational must only have one free symbol. Got {len(relational.free_symbols)} ({relational.free_symbols}) for relational {relational}')
    if len(relational.args) != 2:
        raise ValueError(f'Relational must only have two arguments. Got {len(relational.args)} ({relational.args}) for relational {relational}')
    free_symbol = list(relational.free_symbols)[0]
    lhs = relational.args[0]
    rhs = relational.args[1]
    if isinstance(relational, LessThan):
        if rhs == free_symbol:
            return Interval(lhs, S.Infinity, left_open=False, right_open=True)
        else:
            return Interval(S.NegativeInfinity, rhs, left_open=True, right_open=False)
    elif isinstance(relational, StrictLessThan):
        if rhs == free_symbol:
            return Interval(lhs, S.Infinity, left_open=True, right_open=False)
        else:
            return Interval(S.NegativeInfinity, rhs, left_open=False, right_open=True)
    else:
        raise ValueError('Unsupported Relational: {}'.format(relational.__class__.__name__))


def _factor_rank(expr):
    "Rank of a factor in a TDB product: number, name, power, then sums and the LN and EXP functions."
    if expr.is_Number:
        return 0
    elif isinstance(expr, Symbol):
        return 1
    elif isinstance(expr, Pow) and expr.args[0] != E:
        return 2
    return 3


def _is_term(expr):
    "True for a product of a number, names and at most one power."
    ranks = [_factor_rank(factor) for factor in (expr.args if isinstance(expr, Mul) else (expr,))]
    return max(ranks) < 3 and ranks.count(2) <= 1


def _temperature_limits(cond):
    "Lower and upper temperature limits of a Piecewise condition, with None for an open limit."
    limits = [S.NegativeInfinity, S.Infinity]
    for relational in (cond.args if isinstance(cond, And) else () if cond == S.true else (cond,)):
        if not isinstance(relational, (LessThan, StrictLessThan)) or v.T not in relational.args:
            raise ValueError(f'Only temperature-dependent piecewise conditions are supported. Got: {cond}')
        lhs, rhs = relational.args
        if rhs == v.T:
            limits[0] = lhs
        else:
            limits[1] = rhs
    return [None if limit in (S.NegativeInfinity, S.Infinity) else limit for limit in limits]


def _limit_string(limit):
    "TDB temperature limit, with the space before a number."
    return ',,' if limit is None else ' ' + repr(float(limit))


class TCPrinter(object):
    """
    Prints Thermo-Calc style function expressions.
    """

    def __init__(self, if_incompatible='warn'):
        if if_incompatible not in ('warn', 'raise', 'ignore', 'fix'):
            raise ValueError('Incorrect options passed to \'if_incompatible\'. Valid args are \'raise\', \'warn\', or \'fix\'.')
        self.if_incompatible = if_incompatible

    def doprint(self, expr):
        if not isinstance(expr, Piecewise):
            # Every TDB expression has temperature limits
            expr = Piecewise((expr, And(v.T >= 1, v.T < 10000)))
        return self._print_Piecewise(expr)

    def _incompatible(self, message):
        "Apply the if_incompatible strategy to an expression that a TDB cannot hold."
        if self.if_incompatible in ('fix', 'raise'):
            raise DatabaseExportError(message)
        elif self.if_incompatible == 'warn':
            warnings.warn(f'Ignoring that {message[0].lower()}{message[1:]}')

    def _stringify_expr(self, expr):
        if isinstance(expr, Add):
            # A space before each term lets reflow_text break the line there
            terms = [self._stringify_expr(arg) for arg in expr.args]
            return terms[0] + ''.join(' ' + (term if term[0] == '-' else '+' + term) for term in terms[1:])
        elif isinstance(expr, Mul):
            factors = sorted(expr.args, key=_factor_rank)
            if [_factor_rank(arg) for arg in factors].count(3) > 1 or any(isinstance(arg, Add) for arg in factors):
                self._incompatible(f'Products of sums or of two functions cannot be represented in TDB compatibility mode. Got: {expr}')
            return '*'.join('(' + self._stringify_expr(arg) + ')' if isinstance(arg, Add) else self._stringify_expr(arg)
                            for arg in factors)
        elif isinstance(expr, Pow):
            base, exponent = expr.args
            if base == E:
                return self._print_function('exp', exponent)
            argument = self._stringify_expr(base)
            if not isinstance(base, Symbol):
                self._incompatible(f'Powers of an expression other than a name cannot be represented in TDB compatibility mode. Got: {expr}')
            if isinstance(base, (Add, Mul, Pow)):
                argument = '( ' + argument + ' )'
            if exponent.is_Number and float(exponent).is_integer():
                return f'{argument}**({int(float(exponent))})'
            self._incompatible(f'Non-integer exponents cannot be represented in TDB compatibility mode. Got: {expr}')
            return f'{argument}**({self._stringify_expr(exponent)})'
        elif isinstance(expr, log):
            return self._print_function('log', expr.args[0])
        elif expr.is_Number and not expr.is_integer:
            return repr(float(expr))
        else:
            return str(expr)

    def _print_function(self, name, argument):
        if not _is_term(argument):
            self._incompatible(f'Functions LN and EXP of an expression other than the product of a number, names and one '
                               f'power cannot be represented in TDB compatibility mode. Got: {name}({argument})')
        return f'{name}({self._stringify_expr(argument)})'

    def _print_Piecewise(self, expr):
        # Filter out default zeros since they are implicit in a TDB
        pieces = [(x, _temperature_limits(cond)) for x, cond in zip(*[iter(expr.args)]*2)
                  if not ((cond == S.true) and (x == S.Zero))]
        # A TDB gives one lower limit, then the upper limit of each expression
        for (_, (_, high)), (_, (low, _)) in itertools.pairwise(pieces):
            if high is None or low is None or float(high) != float(low):
                raise ValueError('Piecewise intervals must be continuous')
        result = _limit_string(pieces[0][1][0])
        for x, (_, high) in pieces:
            result += f' {self._stringify_expr(x)};{_limit_string(high)} Y'
        return result[:-1] + 'N'


def reflow_text(text, linewidth=80):
    """
    Add line breaks at spaces to ensure text doesn't exceed a certain line width.

    Parameters
    ----------
    text : str
    linewidth : int, optional

    Returns
    -------
    reflowed_text : str
    """
    output_lines = []
    for line in text.split("\n"):
        while len(line) > linewidth:
            linebreak_idx = line.rfind(" ", 0, linewidth)
            # Need to check 2 (rather than zero) because we prepend newlines with 2 characters
            if linebreak_idx <= 2:
                raise ValueError(f"Unable to reflow the following line of length {len(line)} below the maximum length of {linewidth}: \n{line}")
            output_lines.append(line[:linebreak_idx])
            # Comment lines continue as comments, and other continuation lines start with spaces
            line = ("$ " if line.startswith("$") else "  ") + line[linebreak_idx + 1:]
        output_lines.append(line)
    return "\n".join(output_lines)


def _apply_new_symbol_names(dbf, symbol_name_map):
    """
    Push changes in symbol names through the SymEngine expressions in symbols and parameters

    Parameters
    ----------
    dbf : Database
        A pycalphad Database.
    symbol_name_map : dict
        Map of {old_symbol_name: new_symbol_name}
    """
    # first apply the rename to the keys
    dbf.symbols = {symbol_name_map.get(name, name): expr for name, expr in dbf.symbols.items()}
    dbf.symbol_references = {symbol_name_map.get(name, name): ref for name, ref in dbf.symbol_references.items()}
    # then propagate through to the symbol SymEngine expression values
    dbf.symbols = {name: S(expr).xreplace({Symbol(s): Symbol(v) for s, v in symbol_name_map.items()}) for name, expr in dbf.symbols.items()}
    # finally propagate through to the parameters
    for p in dbf._parameters.all():
        dbf._parameters.update({'parameter': S(p['parameter']).xreplace({Symbol(s): Symbol(v) for s, v in symbol_name_map.items()})}, doc_ids=[p.doc_id])


KNOWN_SUBLATTICE_SYMMETRY_RELATIONS = {
    # Keys should correspond to the model hints added via the `phase_options` dict
    "symmetry_FCC_4SL": [[0, 1, 2, 3]],
    "symmetry_BCC_4SL": [[0, 1], [2, 3]],
}


def add_phase_symmetry_ordering_parameters(dbf):
    for phase_name, phase_obj in dbf.phases.items():
        if phase_obj.model_hints.get("ordered_phase", "") == phase_name:
            for symmetry_hint, symmetry in KNOWN_SUBLATTICE_SYMMETRY_RELATIONS.items():
                if phase_obj.model_hints.get(symmetry_hint, False):
                    for param in dbf.search(where("phase_name") == phase_name):
                        const_array = param["constituent_array"]
                        for symm_unique_const_array in generate_symmetric_group(const_array, symmetry):
                            if symm_unique_const_array == const_array:
                                continue
                            new_param = {key: val for key, val in param.items()}
                            new_param["constituent_array"] = symm_unique_const_array
                            new_param["_generated_by_symmetry_option"] = True  # flag to be able to remove it later and preserve the phase option
                            dbf._parameters.insert(new_param)


def _symmetry_added_parameter(dbf, param):
    """
    Return true if parameter belongs to a phase with an active symmetry
    option and the parameter was added by a symmetry option.
    """
    phase_obj = dbf.phases.get(param["phase_name"])
    if phase_obj is None:
        # Phase isn't in the database at all, so it's impossible for this parameter
        # to get added by symmetry
        return False
    for symm_hint in set(KNOWN_SUBLATTICE_SYMMETRY_RELATIONS.keys()).intersection(phase_obj.model_hints.keys()):
            if phase_obj.model_hints[symm_hint] and param.get("_generated_by_symmetry_option", False):
                return True
    return False

def get_supported_variables():
    "When loading databases, these symbols should be replaced by their IndependentPotential counterparts"
    return {Symbol(x): getattr(v, x) for x in v.__dict__ if isinstance(getattr(v, x), (v.IndependentPotential, Float))}

def _diffusion_command(phase_name, diffusion):
    """
    Return the DIFFUSION command for the DiffusionModel of a phase.
    """
    arguments = [diffusion.model, phase_name.upper()]
    if len(diffusion.dependent_constituents) > 0:
        arguments.append(':' + ':'.join(species.name for species in diffusion.dependent_constituents) + ':')
    for keyword, coefficients in (('ALPHA', diffusion.magnetic_alpha), ('ALPHA2', diffusion.magnetic_alpha_2)):
        for species, value in coefficients:
            arguments.append(f'{keyword}={value}' if species is None else f'{keyword}&{species.name}={value}')
    return 'DIFFUSION {} !\n'.format(' '.join(arguments))

def _reference_key(ref):
    """
    Return the reference key ref, or raise if a TDB cannot hold it.
    """
    if not re.fullmatch(r"[^\s'!$][^\s'!]*", ref):
        raise DatabaseExportError(f"The reference key {ref!r} cannot be written to a TDB. Reference keys cannot contain whitespace, ' or ! or start with $.")
    return ref

def _reference_commands(references, linewidth, if_incompatible):
    """
    Return the LIST_OF_REFERENCES and ADD_REFERENCES commands for reference texts indexed by key.
    """
    commands = [['LIST_OF_REFERENCES', 'NUMBER SOURCE']]
    for key, text in sorted(references.items()):
        text = ' '.join(text.split())
        if '!' in text or "' " in text:
            raise DatabaseExportError(f"The text of the reference {key} cannot be written to a TDB because it contains ! or ' before a space: {text!r}")
        if "'" in text:
            message = f"the text of the reference {key} contains ', where Thermo-Calc's LIST_REFERENCES ends the text and stops reading the reference list: {text!r}"
            if if_incompatible in ('fix', 'raise'):
                raise DatabaseExportError(message[0].upper() + message[1:])
            elif if_incompatible == 'warn':
                warnings.warn(f'Ignoring that {message}')
        first_word, *words = f"'{text}'".split(' ')
        lines = [f' {_reference_key(key)} {first_word}']
        for word in words:
            # A line that starts with $ is a comment
            if len(lines[-1]) + 1 + len(word) > linewidth and not word.startswith('$'):
                lines.append('   ' + word)
            else:
                lines[-1] += ' ' + word
        if sum(len(line) + 1 for line in commands[-1] + lines) > _REFERENCE_COMMAND_LENGTH:
            commands.append(['ADD_REFERENCES'])
        commands[-1] += lines
    return ''.join('\n'.join(command) + '\n !\n' for command in commands)


def write_tdb(dbf, fd, groupby='subsystem', if_incompatible='warn', maxlen=78):
    """
    Write a TDB file from a pycalphad Database object.

    The goal is to produce TDBs that conform to the most restrictive subset of database specifications. Some of these
    can be adjusted for automatically, such as the Thermo-Calc line length limit of 78. Others require changing the
    database in non-trivial ways, such as the maximum length of function names (8). The default is to warn the user when
    attempting to write an incompatible database and the user must choose whether to warn and write the file anyway or
    to fix the incompatibility.

    Currently the supported compatibility fixes are:
    - Line length <= 78 characters (Thermo-Calc)
    - Function names <= 8 characters (Thermo-Calc)

    The current unsupported fixes include:
    - Keyword length <= 2000 characters (Thermo-Calc)
    - Element names <= 2 characters (Thermo-Calc)
    - Phase names <= 24 characters (Thermo-Calc)
    - Apostrophes in reference texts (Thermo-Calc LIST_REFERENCES)

    Other TDB compatibility issues required by Thermo-Calc or other software should be reported to the issue tracker.

    Parameters
    ----------
    dbf : Database
        A pycalphad Database.
    fd : file-like
        File descriptor.
    groupby : ['subsystem', 'phase'], optional
        Desired grouping of parameters in the file.
    if_incompatible : string, optional ['raise', 'warn', 'fix']
        Strategy if the database does not conform to the most restrictive database specification.
        The 'warn' option (default) will write out the incompatible database with a warning.
        The 'raise' option will raise a DatabaseExportError.
        The 'ignore' option will write out the incompatible database silently.
        The 'fix' option will rectify the incompatibilities e.g. through name mangling.
    """
    # Before writing anything, check that the TDB is valid and take the appropriate action if not
    if if_incompatible not in ('warn', 'raise', 'ignore', 'fix'):
        raise ValueError('Incorrect options passed to \'if_incompatible\'. Valid args are \'raise\', \'warn\', or \'fix\'.')
    # Handle function names > 8 characters
    long_function_names = {k for k in dbf.symbols.keys() if len(k) > 8}
    if len(long_function_names) > 0:
        if if_incompatible == 'raise':
            raise DatabaseExportError('The following function names are beyond the 8 character TDB limit: {}. Use the keyword argument \'if_incompatible\' to control this behavior.'.format(long_function_names))
        elif if_incompatible == 'fix':
            # if we are going to make changes, make the changes to a copy and leave the original object untouched
            dbf = deepcopy(dbf) # TODO: if we do multiple fixes, we should only copy once
            symbol_name_map = {}
            for name in long_function_names:
                hashed_name = 'F' + str(hashlib.md5(name.encode('UTF-8')).hexdigest()).upper()[:7] # this is implictly upper(), but it is explicit here
                symbol_name_map[name] = hashed_name
            _apply_new_symbol_names(dbf, symbol_name_map)
        elif if_incompatible == 'warn':
            warnings.warn('Ignoring that the following function names are beyond the 8 character TDB limit: {}. Use the keyword argument \'if_incompatible\' to control this behavior.'.format(long_function_names))

    # Begin constructing the written database
    writetime = datetime.datetime.now()
    output = ""
    # Comment header block
    # Import here to prevent circular imports
    from pycalphad import __version__
    try:
        # getuser() will raise on Windows if it can't find a username: https://bugs.python.org/issue32731
        username = getpass.getuser()
    except:
        # if we can't find a good username, just choose a default and move on
        username = 'user'
    output += ("$" * maxlen) + "\n"
    output += "$ Date: {}\n".format(writetime.strftime("%Y-%m-%d %H:%M"))
    output += "$ Components: {}\n".format(', '.join(sorted(dbf.elements)))
    output += "$ Phases: {}\n".format(', '.join(sorted(dbf.phases.keys())))
    output += "$ Generated by {} (pycalphad {})\n".format(username, __version__)
    output += ("$" * maxlen) + "\n\n"
    for element in sorted(dbf.elements):
        ref = dbf.refstates.get(element, {})
        refphase = ref.get('phase', 'BLANK')
        mass = ref.get('mass', 0.0)
        H298 = ref.get('H298', 0.0)
        S298 = ref.get('S298', 0.0)
        output += "ELEMENT {0} {1} {2} {3} {4} !\n".format(element.upper(), refphase, mass, H298, S298)
    if len(dbf.elements) > 0:
        output += "\n"
    for species in sorted(dbf.species, key=lambda s: s.name):
        if species.name not in dbf.elements:
            # TDB charges are integers, but species from other formats can have charges such as 3.0
            if species.charge != int(species.charge):
                raise ValueError(f"Species {species.name} has the charge {species.charge}, but TDB charges are "
                                 "integers")
            charge = f"/{int(species.charge):+d}" if species.charge else ""
            species_constituents = ''.join(['{}{}'.format(el, val) for el, val in sorted(species.constituents.items(), key=lambda t: t[0])])
            output += "SPECIES {0} {1}{2} !\n".format(species.name.upper(), species_constituents, charge)
    if len(dbf.species) > 0:
        output += "\n"
    # Write FUNCTION block
    for name, expr in sorted(dbf.symbols.items()):
        expr = TCPrinter(if_incompatible=if_incompatible).doprint(expr).upper()
        if name in dbf.symbol_references:
            expr += ' ' + _reference_key(dbf.symbol_references[name])
        output += f"FUNCTION {name.upper()}{expr} !\n"
    output += "\n"
    # Boilerplate code
    output += "TYPE_DEFINITION % SEQ * !\n"
    output += "DEFINE_SYSTEM_DEFAULT ELEMENT 2 !\n"
    default_elements = [i.upper() for i in sorted(dbf.elements) if i.upper() == 'VA' or i.upper() == '/-']
    if len(default_elements) > 0:
        output += 'DEFAULT_COMMAND DEFINE_SYSTEM_ELEMENT {} !\n'.format(' '.join(default_elements))
    output += "\n"
    typedef_chars = list("^&*()'ABCDEFGHIJKLMNOPQSRTUVWXYZ")[::-1]
    #  Write necessary TYPE_DEF based on model hints
    typedefs = defaultdict(lambda: ["%"])
    for name, phase_obj in sorted(dbf.phases.items()):
        model_hints = phase_obj.model_hints.copy()
        possible_options = set(phase_options.keys()).intersection(model_hints)
        # Phase options are handled later
        for option in possible_options:
            del model_hints[option]
        if ('ordered_phase' in model_hints.keys()) and (model_hints['ordered_phase'] == name):
            new_char = typedef_chars.pop()
            typedefs[name].append(new_char)
            keyword = 'NEVER_DISORDER' if model_hints.pop('never_disorder', False) else 'DISORDERED_PART'
            output += 'TYPE_DEFINITION {} GES AMEND_PHASE_DESCRIPTION {} {} {} !\n'\
                .format(new_char, model_hints['ordered_phase'].upper(), keyword,
                        model_hints['disordered_phase'].upper())
            del model_hints['ordered_phase']
            del model_hints['disordered_phase']
        if ('disordered_phase' in model_hints.keys()) and (model_hints['disordered_phase'] == name):
            # We handle adding the correct typedef when we write the ordered phase
            del model_hints['ordered_phase']
            del model_hints['disordered_phase']
            model_hints.pop('never_disorder', None)
        if 'ihj_magnetic_afm_factor' in model_hints.keys():
            new_char = typedef_chars.pop()
            typedefs[name].append(new_char)
            output += 'TYPE_DEFINITION {} GES AMEND_PHASE_DESCRIPTION {} MAGNETIC {} {} !\n'\
                .format(new_char, name.upper(), model_hints['ihj_magnetic_afm_factor'],
                        model_hints['ihj_magnetic_structure_factor'])
            del model_hints['ihj_magnetic_afm_factor']
            del model_hints['ihj_magnetic_structure_factor']
        # The diffusion model is written as a DIFFUSION command below, after the type definitions
        model_hints.pop('diffusion', None)
        if len(model_hints) > 0:
            # Some model hints were not properly consumed
            raise ValueError('Not all model hints are supported: {}'.format(model_hints))
    diffusion_lines = [_diffusion_command(name, phase_obj.model_hints['diffusion'])
                       for name, phase_obj in sorted(dbf.phases.items()) if 'diffusion' in phase_obj.model_hints]
    if len(diffusion_lines) > 0:
        output += ''.join(diffusion_lines) + '\n'
    # Perform a second loop now that all typedefs / model hints are consistent
    # Ordered phases come after their disordered phases
    for name, phase_obj in sorted(dbf.phases.items(), key=lambda item: (item[1].model_hints.get('ordered_phase') == item[0], item[0])):
        # model_hints may also contain "phase options", e.g., ionic liquid
        model_hints = phase_obj.model_hints.copy()
        name_with_options = str(name.upper())
        possible_options = sorted(set(phase_options.keys()).intersection(model_hints.keys()))
        if len(possible_options) > 0:
            name_with_options += ':'
        for option in possible_options:
            name_with_options += phase_options[option]
        output += "PHASE {0} {1}  {2} {3} !\n".format(name_with_options, ''.join(typedefs[name]),
                                                      len(phase_obj.sublattices),
                                                      ' '.join([str(i) for i in phase_obj.sublattices]))
        constituents = ':'.join([', '.join([spec.name for spec in sorted(subl)]) for subl in phase_obj.constituents])
        output += "CONSTITUENT {0} :{1}: !\n".format(name_with_options, constituents)
        output += "\n"

    # PARAMETERs by subsystem or by phase
    param_groups = defaultdict(list)
    for param in dbf._parameters.all():
        if _symmetry_added_parameter(dbf, param):
            continue  # skip this parameter
        if groupby == 'subsystem':
            elements = {el.upper() for subl in param['constituent_array'] for species in subl
                        for el in species.constituents}
            elements |= set(param['diffusing_species'].constituents)
            # Remove vacancy if it's not the only component (pure vacancy endmember)
            if len(elements) > 1:
                elements -= {'VA'}
            grouping = tuple(sorted(elements))
        elif groupby == 'phase':
            grouping = (param['phase_name'].upper(),)
        else:
            raise ValueError('Unknown groupby attribute \'{}\''.format(groupby))
        param_groups[grouping].append(param)

    def sort_key(param):
        # The number of constituents sorts endmembers before interactions
        return (param['phase_name'], param['parameter_type'], sum(len(subl) for subl in param['constituent_array']),
                param['constituent_array'], param['parameter_order'], param['diffusing_species'])

    def write_parameter(param):
        constituents = ':'.join([','.join(sorted([i.name.upper() for i in subl]))
                         for subl in param['constituent_array']])
        exprx = TCPrinter(if_incompatible=if_incompatible).doprint(param['parameter']).upper()
        if param['reference']:
            exprx += ' ' + _reference_key(param['reference'])
        if param['diffusing_species'] != Species(None):
            ds = "&" + param['diffusing_species'].name
        else:
            ds = ""
        return "PARAMETER {}({}{},{};{}){} !\n".format(param['parameter_type'].upper(),
                                                       param['phase_name'].upper(),
                                                       ds,
                                                       constituents,
                                                       param['parameter_order'],
                                                       exprx)
    for grouping in sorted(param_groups, key=lambda g: (len(g), g)):
        output += "\n\n"
        output += "$" * maxlen + "\n"
        output += "$ {}".format('-'.join(grouping).center(maxlen, " ")[2:-1]) + "$\n"
        output += "$" * maxlen + "\n"
        output += "\n"
        for param in sorted(param_groups[grouping], key=sort_key):
            output += write_parameter(param)
    # Reflow text to respect character limit per line
    fd.write(reflow_text(output, linewidth=maxlen))
    if len(dbf.references) > 0:
        fd.write('\n' + _reference_commands(dbf.references, maxlen, if_incompatible))


def read_tdb(dbf, fd):
    """
    Parse a TDB file into a pycalphad Database object.

    Parameters
    ----------
    dbf : Database
        A pycalphad Database.
    fd : file-like
        File descriptor.
    """
    lines = fd.read()
    lines = lines.replace('\t', ' ')
    # Split the string by newlines
    splitlines = lines.split('\n')
    # Remove comments
    splitlines = ['' if k.lstrip().startswith('$') else k for k in splitlines]
    # Remove everything after command delimiter, but keep the delimiter so we can split later
    splitlines = [k.split('!')[0] + ('!' if len(k.split('!')) > 1 else '') for k in splitlines]
    # Combine everything back together
    lines = ' '.join(splitlines).rstrip()
    # Now split by the command delimeter
    commands = lines.split('!')

    # Temporarily track which typedef characters were used by which phase
    # before we process the type definitions
    # Map {typedef character: [phases using that typedef]}
    dbf._typechar_map = defaultdict(list)
    dbf._typedefs_queue = []  # queue of type defintion lines to process
    dbf._diffusion_queue = {}  # {phase name: (model, arguments)} of the DIFFUSION commands

    grammar = _tdb_grammar()

    char_idx = 0
    for command in commands:
        if len(command) == 0:
            continue
        try:
            tokens = grammar.parse_string(command.upper())
            # Reference keys and texts keep their case
            if tokens[0] in ('ADD_REFERENCES', 'LIST_OF_REFERENCES'):
                tokens = grammar.parse_string(command)
            elif tokens[0] in ('FUNCTION', 'PARAMETER') and tokens[-1] is not None:
                tokens[-1] = command.split()[-1]
            _TDB_PROCESSOR[tokens[0]](dbf, *tokens[1:])
        except ParseException as e:
            context = e.line + '\n' + (" " * (e.column - 1) + "^")
            # pyparsing is only given one line at a time, so we modify
            # the exception metadata to correspond with the original input
            err_char_idx = char_idx + (e.column - 1) # e.column is an index that starts at 1
            joinedlines = "\n".join(splitlines)
            e.pstr = joinedlines
            e.loc = err_char_idx
            # context variable includes a helpful cursor aligned with the 'error character'
            # this requires being on a newline so it renders correctly in consoles
            e.msg = f'Invalid TDB syntax.\n{context}'
            # In pyparsing >=3.2.0, e.column and e.line are cached_property objects and need to be reset, since pstr and loc were mutated above
            # Details of how this works can be found in https://stackoverflow.com/questions/62662564/how-do-i-clear-the-cache-from-cached-property-decorator
            e.__dict__.pop('column', None)
            e.__dict__.pop('line', None)
            raise e
        # Add 1 for removed '!' delimiter
        char_idx += len(command) + 1

    # Process type definitions last, updating model_hints for defined phases.
    for typechar, line in dbf._typedefs_queue:
        _process_typedef(dbf, typechar, line)
    # The legacy STATUS_BITS form of never disorder names only the ordered phase, unlike NEVER_DISORDER
    for phase in dbf.phases.values():
        if phase.model_hints.get('never_disorder') and 'disordered_phase' in phase.model_hints:
            dbf.phases[phase.model_hints['disordered_phase']].model_hints['never_disorder'] = True
    # Raise warnings if there are any remaining type characters that one or more
    # phases expected to be defined
    for typechar, phases_expecting_typechar in dbf._typechar_map.items():
        warnings.warn(f"The type definition character `{typechar}` was defined in the following phases: "
                      f"{phases_expecting_typechar}, but no corresponding TYPE_DEFINITION line was found in the TDB.")
    del dbf._typechar_map
    del dbf._typedefs_queue
    _apply_diffusion_queue(dbf)
    del dbf._diffusion_queue

    dbf.process_parameter_queue()
    # TDBs may use RTLNP without defining it, so we add it to symbols automatically
    if 'RTLNP' not in dbf.symbols:
        expressions = itertools.chain(dbf.symbols.values(), (p['parameter'] for p in dbf._parameters.all()))
        if any(Symbol('RTLNP') in S(expr).free_symbols for expr in expressions):
            dbf.symbols['RTLNP'] = v.R*v.T*log(v.P/v.P0)

    # Add phase option B/F parameters
    # Must occur after adding model hints and parameters
    add_phase_symmetry_ordering_parameters(dbf)


Database.register_format("tdb", read=read_tdb, write=write_tdb)
