import numpy as np
from collections import namedtuple
from pycalphad.core.minimizer import minimize
from pycalphad.core.equilibrium_system import LocalEquilibriumState
from pycalphad.core.condition_rows import equilibrium_problem, set_phase_local_conditions

SolverResult = namedtuple('SolverResult', ['converged', 'x', 'chemical_potentials'])

class SolverBase(object):
    """"Base class for solvers."""
    ignore_convergence = False
    def solve(self, composition_sets, conditions):
        """
        *Implement this method.*
        Minimize the energy under the specified conditions using the given candidate composition sets.

        Parameters
        ----------
        composition_sets : List[pycalphad.core.composition_set.CompositionSet]
            List of CompositionSet objects in the starting point. Modified in place.
        conditions : OrderedDict[str, float]
            Conditions to satisfy.

        Returns
        -------
        pycalphad.core.solver.SolverResult
        """
        raise NotImplementedError("A subclass of Solver must be implemented.")


class Solver(SolverBase):
    def __init__(self, verbose=False, remove_metastable=True, **options):
        self.verbose = verbose
        self.remove_metastable = remove_metastable
        self.options = options


    def get_system_spec(self, composition_sets, conditions):
        """
        Create an EquilibriumProblem for the specified conditions.

        Parameters
        ----------
        composition_sets : List[pycalphad.core.composition_set.CompositionSet]
            List of CompositionSet objects in the starting point. Modified in place.
        conditions : OrderedDict[StateVariable, float]
            Conditions to satisfy.

        Returns
        -------
        EquilibriumProblem

        """
        set_phase_local_conditions(composition_sets, conditions)
        return equilibrium_problem(conditions, composition_sets[0].phase_record)

    def solve(self, composition_sets, conditions):
        """
        Minimize the energy under the specified conditions using the given candidate composition sets.

        Parameters
        ----------
        composition_sets : List[pycalphad.core.composition_set.CompositionSet]
            List of CompositionSet objects in the starting point. Modified in place.
        conditions : OrderedDict[str, float]
            Conditions to satisfy.

        Returns
        -------
        SolverResult

        """
        if self.verbose:
            print(f"Solver: Attempting to solve system at conditions {conditions} with starting point: {composition_sets}")
        problem = self.get_system_spec(composition_sets, conditions)
        num_statevars = len(composition_sets[0].phase_record.state_variables)
        state = LocalEquilibriumState(problem, composition_sets)
        converged = minimize(problem, state, self.options.get("max_iterations", 100))
        state.update_composition_sets(problem)
        state.release()

        if self.remove_metastable:
            # A composition set can be in the equilibrium with zero amount, where its row keeps the chemical potentials
            # on its hyperplane
            stable = set(np.asarray(state.stable_compset_indices).tolist())
            composition_sets[:] = [compset for idx, compset in enumerate(composition_sets) if idx in stable]

        # State variables, then the site fractions of every composition set, then their amounts
        x = np.concatenate([np.asarray(compset.dof)[num_statevars * (idx > 0):] for idx, compset in enumerate(composition_sets)]
                           + [[compset.NP for compset in composition_sets]])
        chemical_potentials = np.array(state.chemical_potentials)

        if self.verbose:
            soln_desc = f"Chemical Potentials: {np.round(chemical_potentials, 5).tolist()}; Composition Sets: {composition_sets}"
            if converged:
                print(f"Solver: (converged in {state.iteration+1} iterations): {soln_desc}", )
            else:
                print(f"Solver: (not converged): {soln_desc}", )
        return SolverResult(converged=converged, x=x, chemical_potentials=chemical_potentials)
