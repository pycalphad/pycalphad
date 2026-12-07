"""
The constants module contains some numerical constants for use
in the module.
Note that modifying these may yield unpredictable results.
"""
# Force zero values to this amount, for numerical stability
MIN_SITE_FRACTION = 1e-14
MIN_PHASE_FRACTION = 1e-6
# Chemical potential (J/mol) of an absent component. At this chemical potential, no phase holds more of the component
# than MIN_SITE_FRACTION.
ABSENT_POTENTIAL = -1e7
# Phase amounts below the resolution of the mass balance are zero
MIN_PHASE_AMOUNT = 1e-14
# A composition set outside the equilibrium enters the equilibrium when its driving force (J/mol-atom) is larger than
# MIN_DRIVING_FORCE
MIN_DRIVING_FORCE = 1e-5
# A mole fraction up to COMPOSITION_RESOLUTION is what the lower limit of the site fractions leaves of a component with
# no amount. Mole fractions that differ by less than COMPOSITION_RESOLUTION are the same.
COMPOSITION_RESOLUTION = 100 * MIN_SITE_FRACTION
# Composition sets of a phase with mole fractions or site fractions less than COMP_DIFFERENCE_TOL apart (by Chebyshev
# distance) are the same configuration
COMP_DIFFERENCE_TOL = 1e-4

# Constraint scaling factors, for numerical stability
INTERNAL_CONSTRAINT_SCALING = 1.0

# Prevent excessive sampling for very complex phase models
# This avoids running out of RAM
MAX_ENDMEMBER_PAIRS = 5000 # ~100 endmembers
MAX_EXTRA_POINTS = 90000
# The starting grid of an equilibrium calculation has STARTING_GRID_DENSITY points per internal degree of freedom of a
# phase, and STARTING_GRID_LINE_POINTS points on each line between two endmembers of a phase. The solver minimizes the
# grid points with the largest driving forces (eqsolver.add_candidates), so the grid need not be dense near a minimum.
STARTING_GRID_DENSITY = 60
STARTING_GRID_LINE_POINTS = 10
# Energy (J/mol) of the fictitious points of a starting grid, one for each pure component, which are above each phase
FICTITIOUS_ENERGY = 1e10
# Net charge (per formula unit) below which a constitution is treated as charge neutral
ALLOWED_NET_CHARGE = 1e-10
