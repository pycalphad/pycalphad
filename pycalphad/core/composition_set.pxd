# distutils: language = c++
from pycalphad.core.phase_rec cimport PhaseRecord

cdef public class CompositionSet(object)[type CompositionSetType, object CompositionSetObject]:
    cdef public PhaseRecord phase_record
    cdef readonly double[::1] dof, X
    cdef public double NP
    cdef public bint fixed
    cdef readonly double energy
    cpdef void update(self, const double[::1] site_fracs, double phase_amt, const double[::1] state_variables) noexcept
