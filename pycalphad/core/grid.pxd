cdef class Grid:
    cdef readonly dict phase_records, configurations, phase_slices
    cdef readonly tuple phase_names
    cdef readonly object site_fractions, compositions, point_phases, energies, state_variables
