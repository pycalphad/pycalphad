cdef class Grid:
    cdef readonly dict phase_records, configurations, phase_slices
    cdef readonly tuple phase_names, phase_ends
    cdef readonly object site_fractions, compositions, energies, state_variables
