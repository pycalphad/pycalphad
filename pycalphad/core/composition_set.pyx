# distutils: language = c++
from pycalphad.core.phase_rec cimport PhaseRecord
cimport numpy as np
import numpy as np
cimport cython

cdef public class CompositionSet(object)[type CompositionSetType, object CompositionSetObject]:
    """
    A configuration of a phase (its state variables and site fractions) with an amount (NP, in moles of atoms). The core
    changes a composition set in place, so callers copy it where they need the earlier state. Several composition sets
    can have one phase record, for example on the two sides of a miscibility gap. A fixed composition set has the
    amount that a condition gives it, usually zero.
    """
    def __cinit__(self, PhaseRecord prx):
        self.phase_record = prx
        self.dof = np.zeros(prx.phase_dof + prx.num_statevars)
        self.X = np.zeros(prx.num_elements)
        self.energy = 0
        self.NP = 0
        self.fixed = False

    def __deepcopy__(self, memodict=None):
        cdef CompositionSet other = CompositionSet(self.phase_record)
        other.dof[:] = self.dof
        other.X[:] = self.X
        other.energy = self.energy
        other.NP = self.NP
        other.fixed = self.fixed
        return other

    def __repr__(self):
       return str(self.__class__.__name__) + "({0}, {1}, NP={2}, GM={3})".format(self.phase_record.phase_name, np.asarray(self.X).tolist(), self.NP, self.energy)

    def __str__(self):
        return str(self.__class__.__name__) + "({0}, {1}, NP={2:0.5e}, GM={3})".format(self.phase_record.phase_name, np.round(np.asarray(self.X), 5).tolist(), self.NP, np.round(self.energy, 5))

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void update(self, const double[::1] site_fracs, double phase_amt, const double[::1] state_variables) noexcept:
        "Set the state variables, site fractions and amount. The arrays must have the lengths of those of the phase."
        cdef int num_statevars = self.phase_record.num_statevars
        cdef int i
        for i in range(num_statevars):
            self.dof[i] = state_variables[i]
        for i in range(self.phase_record.phase_dof):
            self.dof[num_statevars + i] = site_fracs[i]
        self.NP = phase_amt
        self.energy = 0
        self.phase_record.molar_energy(&self.energy, &self.dof[0])
        self.phase_record.mole_fractions_at(&self.X[0], &self.dof[0])
