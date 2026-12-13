import warnings
import numpy as np
from collections import namedtuple
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.minimizer import local_equilibrium

SolverResult = namedtuple('SolverResult', ['converged', 'x', 'chemical_potentials'])


class Solver:
    """
    Deprecated: use pycalphad.core.minimizer.local_equilibrium with an EquilibriumProblem
    (pycalphad.core.condition_rows.equilibrium_problem).
    """
    def __init__(self, verbose=False, remove_metastable=True, **options):
        warnings.warn('Solver is deprecated and will be removed in pycalphad 1.0. Use '
                      'pycalphad.core.minimizer.local_equilibrium(composition_sets, problem) with '
                      'pycalphad.core.condition_rows.equilibrium_problem(conditions, phase_records).',
                      DeprecationWarning, stacklevel=2)
        self.verbose = verbose
        self.remove_metastable = remove_metastable

    def solve(self, composition_sets, conditions):
        """
        The local equilibrium of the composition sets under the conditions. With remove_metastable, the list keeps only
        the composition sets of the equilibrium.

        Returns
        -------
        SolverResult
        """
        result = local_equilibrium(composition_sets, equilibrium_problem(conditions, composition_sets[0].phase_record))
        if self.remove_metastable:
            composition_sets[:] = result.composition_sets
        num_statevars = composition_sets[0].phase_record.num_statevars
        # State variables, then the site fractions of every composition set, then their amounts
        x = np.concatenate([np.asarray(compset.dof)[num_statevars * (idx > 0):] for idx, compset in enumerate(composition_sets)]
                           + [[compset.NP for compset in composition_sets]])
        return SolverResult(converged=result.converged, x=x, chemical_potentials=result.chemical_potentials)
