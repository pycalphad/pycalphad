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
# The unit (J/mol) of the changes of the chemical potentials in the solve of the equilibrium system, near RT at 1000 K,
# so that the unknowns are near one like the changes of the amounts. In J/mol, the rank cutoff of the solve drops the
# response of a phase with a small amount. A power of two adds no rounding error.
POTENTIAL_SCALE = 8192
# The relative resolution of the Newton iterations, which keeps half the digits of the arithmetic. It applies to the
# Newton step of a site fraction, to a free state variable (bracket_state_variables), and to the residual of a
# prescribed amount relative to the magnitudes of its terms, so that trace amounts have a relative tolerance too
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
