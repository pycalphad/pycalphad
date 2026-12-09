from libc.math cimport sqrt
from libc.float cimport DBL_EPSILON
import pycalphad.core.constants as constants

# The tolerances of constants.py
MIN_SITE_FRACTION = constants.MIN_SITE_FRACTION
MIN_DRIVING_FORCE = constants.MIN_DRIVING_FORCE
MIN_PHASE_AMOUNT = constants.MIN_PHASE_AMOUNT
COMPOSITION_RESOLUTION = constants.COMPOSITION_RESOLUTION
COMP_DIFFERENCE_TOL = constants.COMP_DIFFERENCE_TOL
FICTITIOUS_ENERGY = constants.FICTITIOUS_ENERGY
# The unit (J/mol) of the changes of the chemical potentials in the solve of the equilibrium system. The value is near
# RT at 1000 K, which is the size of a change of a chemical potential in one Newton step. Then the unknowns of the solve
# are near one, like the changes of the amounts. With the changes in J/mol, the rank cutoff of the solve drops the
# response of a phase with a small amount. The value is a power of two, so the scaling adds no rounding error.
POTENTIAL_SCALE = 8192
# The relative resolution of the Newton iterations. The site fractions have converged when the Newton step of each site
# fraction is smaller than NEWTON_RTOL times the site fraction. A free state variable is resolved within NEWTON_RTOL of
# its value (bracket_state_variables). A prescribed amount is met when its residual is smaller than NEWTON_RTOL times
# the sum of the magnitudes of the terms of its condition, so that trace amounts have a relative tolerance too. The
# value keeps half the digits of the arithmetic.
NEWTON_RTOL = sqrt(DBL_EPSILON)
# The largest distance (J per mole of formula units) of a stable composition set from the hyperplane of the chemical
# potentials
ALLOWED_PHASE_RESIDUAL = 1e-6
# A backtracking line search multiplies the step by BACKTRACKING_FACTOR until the energy decreases by at least
# SUFFICIENT_DECREASE times the decrease that the slope gives (the Armijo condition)
BACKTRACKING_FACTOR = 0.5
SUFFICIENT_DECREASE = 1e-4
# A sum smaller than SUM_RTOL times the sum of the magnitudes of its terms is the rounding error of zero
SUM_RTOL = 8 * DBL_EPSILON
