# distutils: language = c++
# cython: language_level=3
"""
A C API of pycalphad's core for a C++ program: core_setup reads a database and makes the phase records and the grid
once; core_equilibria solves a batch of compositions at one temperature with global_equilibria.
"""
import numpy as np
from pycalphad import Database, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.global_minimization import global_equilibria
from pycalphad.core.grid import Grid
from pycalphad.core.sampling import sample_phase_record
from pycalphad.core.utils import filter_phases, instantiate_models, unpack_species

_system = {}


cdef public api int core_setup(const char* database, const char* components) except -1:
    "Phase records and grid of all phases of the database for the comma-separated components. Returns the number of elements."
    names = components.decode().split(',')
    dbf = Database(database.decode())
    phases = filter_phases(dbf, unpack_species(dbf, names), list(dbf.phases))
    factory = PhaseRecordFactory(dbf, names, [v.P, v.T], instantiate_models(dbf, names, phases))
    records = {name: factory[name] for name in phases}
    _system.update(factory=factory, grid=Grid(records, {name: sample_phase_record(r) for name, r in records.items()}),
                   elements=list(factory.nonvacant_elements))
    return len(_system['elements'])


cdef public api int core_equilibria(double temperature, double pressure, int num_points, const double* fractions,
                                    double* gm, double* chemical_potentials) except -1:
    """
    Equilibria at num_points compositions; fractions has num_points rows of the mole fractions of the elements after the
    first. gm receives GM of each point and chemical_potentials its row of chemical potentials (NaN if not converged).
    Returns the number of converged points.
    """
    elements = _system['elements']
    num = len(elements)
    grid = _system['grid'].at([pressure, temperature])
    problems = [equilibrium_problem({v.N: 1, v.P: pressure, v.T: temperature,
                                     **{v.X(el): fractions[p * (num - 1) + i] for i, el in enumerate(elements[1:])}},
                                    _system['factory'])
                for p in range(num_points)]
    converged = 0
    for p, equilibrium in enumerate(global_equilibria(problems, grid)):
        mu = np.asarray(equilibrium.chemical_potentials) if equilibrium.converged else np.full(num, np.nan)
        x = np.array([1 - sum(fractions[p * (num - 1) + i] for i in range(num - 1))] +
                     [fractions[p * (num - 1) + i] for i in range(num - 1)])
        gm[p] = float(mu @ x)
        for i in range(num):
            chemical_potentials[p * num + i] = mu[i]
        converged += equilibrium.converged
    return converged
