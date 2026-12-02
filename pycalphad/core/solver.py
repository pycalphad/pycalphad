import numpy as np
from collections import namedtuple
from pycalphad.core.minimizer import SystemSpecification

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
        # Prevent circular import
        from pycalphad.core.conditions import Conditions
        from pycalphad.variables import ChemicalPotential, MassFraction, MoleFraction, \
            SiteFraction
        compsets = composition_sets
        state_variables = compsets[0].phase_record.state_variables
        nonvacant_elements = compsets[0].phase_record.nonvacant_elements
        conditions = Conditions.without_absent_components(conditions, nonvacant_elements)
        num_statevars = len(state_variables)
        num_components = len(nonvacant_elements)
        chemical_potentials = np.zeros(num_components)
        prescribed_mole_fraction_coefficients = []
        prescribed_mole_fraction_rhs = []
        local_conditions = {key: value for key, value in conditions.items()
                            if getattr(key, 'phase_name', None) is not None}
        for compset in compsets:
            phase_local_conditions = {key: value for key, value in local_conditions.items()
                                      if compset.phase_record.phase_name == key.phase_name}
            if len(phase_local_conditions) > 0:
                compset.set_local_conditions(phase_local_conditions)
        for cond, value in conditions.items():
            # values should all be scalar floats
            value = float(np.asarray(value).flat[0])
            if isinstance(cond, MoleFraction) and cond.phase_name is None:
                el = str(cond)[2:]
                el_idx = list(nonvacant_elements).index(el)
                prescribed_mole_fraction_rhs.append(value)
                coefs = np.zeros(num_components)
                coefs[el_idx] = 1.0
                prescribed_mole_fraction_coefficients.append(coefs)
            elif isinstance(cond, MoleFraction) and cond.phase_name is not None:
                # phase-local condition; already handled
                continue
            elif isinstance(cond, SiteFraction):
                # phase-local condition; already handled
                continue
            elif isinstance(cond, MassFraction):
                # wA = k -> (1-k)*MWA*xA - k*MWB*xB - k*MWC*xC = 0
                el = str(cond)[2:]
                el_idx = list(nonvacant_elements).index(el)
                coef_vector = np.zeros(num_components)
                coef_vector -= value
                coef_vector[el_idx] += 1
                # multiply coef_vector times a vector of molecular weights
                coef_vector = np.multiply(coef_vector, compsets[0].phase_record.molar_masses)
                prescribed_mole_fraction_rhs.append(0.)
                prescribed_mole_fraction_coefficients.append(coef_vector)
            elif str(cond).startswith('LinComb_'):
                coefs = np.zeros(num_components)
                constant = 0.0
                for symbol, coef in zip(cond.symbols, cond.coefs):
                    if symbol == 1:
                        constant = coef
                        continue
                    el_idx = list(nonvacant_elements).index(str(symbol.species))
                    coefs[el_idx] = coef
                if cond.denominator == 1:
                    prescribed_mole_fraction_rhs.append(value - float(constant))
                else:
                    # Adjust coefficients to account for molar ratio
                    prescribed_mole_fraction_rhs.append(-float(constant))
                    denominator_idx = list(nonvacant_elements).index(str(cond.denominator.species))
                    coefs[denominator_idx] -= value
                prescribed_mole_fraction_coefficients.append(coefs)
        prescribed_mole_fraction_coefficients = np.array(prescribed_mole_fraction_coefficients).reshape(-1, num_components)
        prescribed_mole_fraction_rhs = np.array(prescribed_mole_fraction_rhs)
        prescribed_system_amount = conditions.get('N', 1.0)
        fixed_chemical_potential_indices = np.array([nonvacant_elements.index(str(key)[3:]) for key in conditions.keys() if str(key).startswith('MU_')], dtype=np.int32)
        free_chemical_potential_indices = np.array(sorted(set(range(num_components)) - set(fixed_chemical_potential_indices)), dtype=np.int32)
        for fixed_chempot_index in fixed_chemical_potential_indices:
            el = nonvacant_elements[fixed_chempot_index]
            chemical_potentials[fixed_chempot_index] = conditions.get(ChemicalPotential(el))
        # Start from the hyperplane through the composition sets. The solver changes the chemical potentials as little
        # as the equilibrium needs, so where it leaves them undetermined they stay near this starting point. A
        # component that is dilute in every composition set does not tilt it.
        compositions = np.array([compset.X for compset in compsets])
        energies = np.array([compset.energy for compset in compsets])
        energies -= compositions[:, fixed_chemical_potential_indices] @ chemical_potentials[fixed_chemical_potential_indices]
        if np.all(np.isfinite(energies)):
            chemical_potentials[free_chemical_potential_indices] = np.linalg.lstsq(
                compositions[:, free_chemical_potential_indices], energies, rcond=np.sqrt(np.finfo(np.float64).eps))[0]
        fixed_statevar_indices = []
        for statevar_idx, statevar in enumerate(state_variables):
            if str(statevar) in [str(k) for k in conditions.keys()]:
                fixed_statevar_indices.append(statevar_idx)
        free_statevar_indices = np.array(sorted(set(range(num_statevars)) - set(fixed_statevar_indices)), dtype=np.int32)
        fixed_statevar_indices = np.array(fixed_statevar_indices, dtype=np.int32)
        fixed_stable_compset_indices = np.array([i for i, compset in enumerate(compsets) if compset.fixed], dtype=np.int32)
        spec = SystemSpecification(num_statevars, num_components, prescribed_system_amount,
                                   chemical_potentials, prescribed_mole_fraction_coefficients,
                                   prescribed_mole_fraction_rhs,
                                   free_chemical_potential_indices, free_statevar_indices,
                                   fixed_chemical_potential_indices, fixed_statevar_indices,
                                   fixed_stable_compset_indices,
                                   debugging_output=self.options.get("debugging_output", False)
                                   )
        return spec

    @staticmethod
    def _fix_state_variables_in_compsets(composition_sets, conditions):
        "Ensure state variables in each CompositionSet are set to the fixed value."
        str_state_variables = [str(k) for k in composition_sets[0].phase_record.state_variables]
        for compset in composition_sets:
            for k,v in conditions.items():
                if str(k) in str_state_variables:
                    statevar_idx = str_state_variables.index(str(k))
                    compset.dof[statevar_idx] = v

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
        state = spec.get_new_state(composition_sets)
        converged = spec.run_loop(state, self.options.get("max_iterations", 1000))

        if self.remove_metastable:
            # A composition set can be in the equilibrium with zero amount (it holds the chemical potentials)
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
