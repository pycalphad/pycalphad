"""
The grid: a sample of the configurations of all phases of a calculation, and their energies at given state variables.
"""
from bisect import bisect_right
import numpy as np
cimport numpy as np
from pycalphad.core.phase_rec cimport PhaseRecord
from pycalphad.core.constants import FICTITIOUS_ENERGY


cdef class Grid:
    """
    Configurations of each phase.

    Mole fractions are assumed to be dependent only on site fractions.
    Energies are dependent on site fractions and state variables and are evaluated by `Grid.at`.
    One fictitious high energy point is added for each element so that a full rank convex hull always exists.

    Parameters
    ----------
    phase_records : Mapping[PhaseName, PhaseRecord]
    configurations : Mapping[PhaseName, ndarray]
        Site fractions of the configurations of each phase, shape (num_configurations, Y).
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
        self.phase_slices = {}
        start = num_elements
        for name in self.phase_names:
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
            self.phase_slices[name] = slice(start, start + points.shape[0])
            start += points.shape[0]
        self.site_fractions = np.concatenate(site_fractions)
        self.compositions = np.concatenate(compositions)
        self.phase_ends = tuple(self.phase_slices[name].stop for name in self.phase_names)

    def at(self, state_variables):
        "The grid with the energies of its configurations at the state variables. The arrays of points are shared."
        cdef Grid other = Grid.__new__(Grid)
        other.phase_records, other.phase_names, other.configurations = \
            self.phase_records, self.phase_names, self.configurations
        other.site_fractions, other.compositions, other.phase_slices, other.phase_ends = \
            self.site_fractions, self.compositions, self.phase_slices, self.phase_ends
        other.state_variables = np.array(state_variables, dtype=np.float64)
        other.energies = self._energies(other.state_variables)
        return other

    def _energies(self, state_variables):
        "Gibbs energies per mole of atoms of all points at the state variables."
        cdef PhaseRecord phase_record
        num_elements = self.compositions.shape[1]
        energies = np.empty(self.compositions.shape[0])
        energies[:num_elements] = FICTITIOUS_ENERGY
        for name, phase_slice in self.phase_slices.items():
            phase_record = self.phase_records[name]
            points = np.ascontiguousarray(self.configurations[name].reshape(-1, phase_record.phase_dof))
            energies[phase_slice] = phase_record.molar_energies(state_variables, points)
        return energies

    def phase_name(self, int point):
        "The name of the phase of a point, or '' for a fictitious point."
        if point < self.compositions.shape[1]:
            return ''
        return self.phase_names[bisect_right(self.phase_ends, point)]
