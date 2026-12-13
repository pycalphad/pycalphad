"""
The grid: a sample of the configurations of all phases of a calculation, and their energies at given state variables.
"""
import numpy as np
cimport numpy as np
from pycalphad.core.phase_rec cimport PhaseRecord
from pycalphad.core.constants import FICTITIOUS_ENERGY


cdef class Grid:
    """
    Configurations of each phase, the first after one fictitious point for each element, with their mole fractions and,
    after `at`, their Gibbs energies per mole of atoms at given state variables. The fictitious points are the pure
    elements at FICTITIOUS_ENERGY, above every phase, and they make the first simplex of a lower convex hull. The
    configurations do not change, but more can be added between calculations (add).

    Parameters
    ----------
    phase_records : Mapping[str, PhaseRecord]
    configurations : Mapping[str, ndarray]
        Site fractions of the configurations of each phase, one row for each configuration. A phase without
        configurations is no part of the grid.
    """
    def __init__(self, phase_records, configurations):
        self.phase_records = {name: phase_records[name] for name in sorted(configurations)}
        self.phase_names = tuple(self.phase_records)
        self.configurations = {name: np.atleast_2d(np.asarray(configurations[name], dtype=np.float64))
                               for name in self.phase_names}
        self.state_variables = None
        self.energies = None
        self._arrange()

    def _arrange(self):
        "The arrays of all points from the configurations of each phase."
        cdef PhaseRecord phase_record
        first = next(iter(self.phase_records.values()))
        num_elements = len(first.nonvacant_elements)
        max_dof = max((phase_record.phase_dof for phase_record in self.phase_records.values()), default=0)
        site_fractions = [np.full((num_elements, max_dof), np.nan)]
        compositions = [np.eye(num_elements)]
        point_phases = [np.full(num_elements, -1, dtype=np.int32)]
        self.phase_slices = {}
        start = num_elements
        for phase_idx, name in enumerate(self.phase_names):
            phase_record = self.phase_records[name]
            points = self.configurations[name].reshape(-1, phase_record.phase_dof)
            padded = np.full((points.shape[0], max_dof), np.nan)
            padded[:, :phase_record.phase_dof] = points
            site_fractions.append(padded)
            # The mole fractions do not depend on the state variables
            dof = np.ascontiguousarray(np.hstack([np.ones((points.shape[0], phase_record.num_statevars)), points]))
            moles = np.zeros((points.shape[0], num_elements))
            phase_record.mole_fractions_2d(moles, dof)
            compositions.append(moles)
            point_phases.append(np.full(points.shape[0], phase_idx, dtype=np.int32))
            self.phase_slices[name] = slice(start, start + points.shape[0])
            start += points.shape[0]
        self.site_fractions = np.concatenate(site_fractions)
        self.compositions = np.concatenate(compositions)
        self.point_phases = np.concatenate(point_phases)

    def add(self, str phase_name, site_fractions):
        "Add configurations of a phase. The grid must not be in use by a calculation."
        points = np.atleast_2d(np.asarray(site_fractions, dtype=np.float64))
        self.configurations[phase_name] = np.concatenate([self.configurations[phase_name], points])
        self._arrange()
        if self.state_variables is not None:
            self.energies = self._energies(self.state_variables)

    def at(self, state_variables):
        "The grid with the energies of its configurations at the state variables. The arrays of points are shared."
        cdef Grid other = Grid.__new__(Grid)
        other.phase_records, other.phase_names, other.configurations = \
            self.phase_records, self.phase_names, self.configurations
        other.site_fractions, other.compositions, other.point_phases, other.phase_slices = \
            self.site_fractions, self.compositions, self.point_phases, self.phase_slices
        other.state_variables = np.array(state_variables, dtype=np.float64)
        other.energies = self._energies(other.state_variables)
        return other

    def _energies(self, state_variables):
        "Gibbs energies per mole of atoms of all points at the state variables."
        cdef PhaseRecord phase_record
        num_elements = self.compositions.shape[1]
        energies = np.empty(self.compositions.shape[0])
        energies[:num_elements] = FICTITIOUS_ENERGY
        statevars = np.atleast_2d(state_variables)
        for name, phase_slice in self.phase_slices.items():
            phase_record = self.phase_records[name]
            points = np.ascontiguousarray(self.configurations[name].reshape(-1, phase_record.phase_dof))
            out = np.zeros((1, points.shape[0], 1))
            phase_record.prop_grid(out, statevars, points, np.atleast_2d(phase_record.parameters), b'GM')
            energies[phase_slice] = out[0, :, 0]
        return energies

    def phase_name(self, int point):
        "The name of the phase of a point, or '' for a fictitious point."
        phase_idx = self.point_phases[point]
        return '' if phase_idx < 0 else self.phase_names[phase_idx]
