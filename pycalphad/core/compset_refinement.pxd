from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.phase_rec cimport PhaseRecord
from pycalphad.core.problem cimport EquilibriumProblem, PhaseConditions
from pycalphad.core.tolerances cimport MIN_SITE_FRACTION

cdef inline bint at_lower_limit(double site_fraction) noexcept nogil:
    """
    Whether a site fraction has less than MIN_SITE_FRACTION, the resolution of the constraints, left to give. The
    response of a held constituent to the chemical potentials moves it within that resolution.
    """
    return site_fraction - MIN_SITE_FRACTION <= MIN_SITE_FRACTION


cdef class CompositionSetWork:
    cdef readonly tuple shape
    cdef PhaseConditions phase
    cdef double[::1] condition_moles
    cdef double[:, ::1] condition_moles_jac
    cdef double energy
    cdef double[::1] grad
    cdef double[:,::1] hess
    cdef double[::1] masses
    cdef double[:,::1] mass_jac
    cdef double[:,::1] free_mass_jac
    cdef double[:,::1] phase_matrix
    cdef double[:,::1] full_e_matrix
    cdef double[::1] c_G
    cdef double[:, ::1] c_statevars
    cdef double[:, ::1] c_chempots
    cdef double[::1] delta_y
    cdef int[::1] held
    cdef int[::1] fixed_constituent
    cdef double[::1] gradient
    cdef double[::1] gradient_scale
    cdef double[::1] limit_step
    cdef double[:, ::1] free_phase_matrix
    cdef double moles_normalization
    cdef double[::1] constraints
    cdef double[::1] moles_normalization_grad
    cdef int[::1] ipiv
    cdef double[:, ::1] constraint_jac
    cdef double[:, :, ::1] mass_hess_tmp
    cdef double[::1] previous_y
    cdef double[::1] negative_curvature_step
    cdef bint has_negative_curvature
    cdef double[::1, :] restoring_matrix
    cdef double[::1, :] restoring_factor
    cdef double[:, ::1] constraint_basis
    cdef double[::1] restoring_multipliers
    cdef double[::1] no_statevar_change
    cdef void evaluate_constraints(self, CompositionSet compset, double[::1] x) noexcept nogil
    cdef void evaluate_constraint_jac(self, CompositionSet compset, double[::1] x) noexcept nogil
    cdef int independent_constraints(self, int num_dof, bint drop) noexcept nogil
    cdef void evaluate_energy(self, CompositionSet compset, double[::1] x) noexcept nogil
    cdef void evaluate(self, CompositionSet compset, double[::1] x, double[::1] chemical_potentials,
                       bint curvature_correction) noexcept nogil
    cdef void invert_with_lower_limits(self, double[::1] y, int num_constituents,
                                       bint curvature_correction) noexcept nogil
    cdef void newton_step(self, double[::1] chemical_potentials, double[::1] delta_statevars) noexcept nogil

cdef bint step_site_fractions(CompositionSet compset, CompositionSetWork csst, double[::1] x, double step_size,
                              bint exponential_growth) noexcept nogil
cdef double free_energy(CompositionSetWork csst, double[::1] chemical_potentials, double* resolution) noexcept nogil
cdef double free_energy_gradient(CompositionSetWork csst, double[::1] chemical_potentials, int k) noexcept nogil
cdef double slope_of_step(CompositionSetWork csst, double[::1] chemical_potentials) noexcept nogil
cdef bint is_vacant_lattice(PhaseRecord phase_record, double[::1] site_fractions) noexcept nogil
cdef bint unbounded_vacant_lattice(PhaseRecord phase_record, double[::1] x) noexcept nogil
cdef double refine_site_fractions(CompositionSetWork csst, CompositionSet compset, double[::1] x,
                                  double[::1] chemical_potentials, const int[::1] absent_elements,
                                  bint leave_saddle_points=*) noexcept nogil
cpdef double refine(CompositionSet compset, EquilibriumProblem problem, double[::1] chemical_potentials,
                    bint leave_saddle_points=*)
cdef double refine_at(CompositionSet compset, EquilibriumProblem problem, double[::1] internal_potentials,
                      bint leave_saddle_points=*)
cdef CompositionSetWork take_work(CompositionSet compset, PhaseConditions phase)
cdef void release_work(CompositionSetWork work)
cdef dict pool_of_thread()
cdef double largest_relative_step(CompositionSetWork csst, double[::1] y) noexcept nogil
