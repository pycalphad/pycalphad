import numpy as np
from collections import namedtuple
from pycalphad.core.minimizer import minimize
from pycalphad.core.equilibrium_system import SystemSpecification, SystemState
from pycalphad.core.condition_rows import condition_rows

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
        Create a SystemSpecification object for the specified conditions.

        Parameters
        ----------
        composition_sets : List[pycalphad.core.composition_set.CompositionSet]
            List of CompositionSet objects in the starting point. Modified in place.
        conditions : OrderedDict[StateVariable, float]
            Conditions to satisfy.

        Returns
        -------
        SystemSpecification

        """
        compsets = composition_sets
        phase_record = compsets[0].phase_record
        state_variables = phase_record.state_variables
        num_statevars = len(state_variables)
        num_components = len(phase_record.nonvacant_elements)
        local_conditions = {key: value for key, value in conditions.items()
                            if getattr(key, 'phase_name', None) is not None}
        for compset in compsets:
            phase_local_conditions = {key: value for key, value in local_conditions.items()
                                      if compset.phase_record.phase_name == key.phase_name}
            if len(phase_local_conditions) > 0:
                compset.set_local_conditions(phase_local_conditions)
        rows = condition_rows(conditions, phase_record)
        fixed_chemical_potential_indices = np.sort(rows.fixed_chempot_indices)
        free_chemical_potential_indices = np.array(sorted(set(range(num_components)) - set(fixed_chemical_potential_indices)), dtype=np.int32)
        condition_names = {str(key) for key in conditions}
        fixed_statevar_indices = [statevar_idx for statevar_idx, statevar in enumerate(state_variables)
                                  if str(statevar) in condition_names]
        free_statevar_indices = np.array(sorted(set(range(num_statevars)) - set(fixed_statevar_indices)), dtype=np.int32)
        fixed_statevar_indices = np.array(fixed_statevar_indices, dtype=np.int32)
        fixed_stable_compset_indices = np.array([i for i, compset in enumerate(compsets) if compset.fixed], dtype=np.int32)
        spec = SystemSpecification(num_statevars, num_components, rows.amount_coefficients, rows.amount_rhs,
                                   rows.chemical_potentials(), rows.fraction_coefficients, rows.fraction_rhs,
                                   free_chemical_potential_indices, free_statevar_indices,
                                   fixed_chemical_potential_indices, fixed_statevar_indices,
                                   fixed_stable_compset_indices, rows.chempot_coefficients, rows.chempot_rhs,
                                   rows.fraction_names + rows.amount_names + rows.chempot_names,
                                   rows.absent_element_indices,
                                   debugging_output=self.options.get("debugging_output", False)
                                   )
        return spec

    @staticmethod
    def _fix_state_variables_in_compsets(composition_sets, conditions):
        "Ensure state variables in each CompositionSet are set to the fixed value."
        str_state_variables = [str(k) for k in composition_sets[0].phase_record.state_variables]
        fixed = [(str_state_variables.index(str(key)), value) for key, value in conditions.items()
                 if str(key) in str_state_variables]
        for compset in composition_sets:
            for statevar_idx, value in fixed:
                compset.dof[statevar_idx] = value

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
        spec = self.get_system_spec(composition_sets, conditions)
        num_statevars = len(composition_sets[0].phase_record.state_variables)
        self._fix_state_variables_in_compsets(composition_sets, conditions)
        state = SystemState(spec, composition_sets)
        converged = minimize(spec, state, self.options.get("max_iterations", 100))
        state.update_composition_sets(spec)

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
