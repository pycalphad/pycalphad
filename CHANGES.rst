Release Notes
=============

Development
-----------

Fixes
^^^^^
* Fixes a bug where steps in temperature could stop at an invariant if a component has the name of an element, such as the components AL, SI and MG2SI (:issue:`818`)
* Fixes a bug where isopleths could miss phase boundaries that start at an invariant (:issue:`815`)
* Fixes a bug where the energy of an MQMQA phase was zero above the last temperature range of an endmember. MQMQA endmember energies now extrapolate outside their temperature ranges, as the parameters of other phases do (:issue:`816`, :issue:`817`)

0.13.0 (2026-12-25)
-------------------

PyCalphad 0.13 has a new core for equilibrium calculations with many fixes to the solver and to mapping.
Point equilibria have significant improvements to correctness and performance, making PyCalphad about 2.5x faster and using much less memory than PyCalphad 0.12.1.
Conditions can be given for ``v.Component`` objects that are linear combinations of the elements, such as in oxide or chloride systems.
Mapping now supports pseudobinary and pseudoternary phase diagrams and liquidus projections.

This release contains breaking changes.
Conditions have no default ``N``, so each set of conditions must include at least one extensive condition, such as ``v.N: 1``.
Code that uses ``PhaseRecord`` objects or the ``eqsolver``, ``lower_convex_hull``, and ``starting_point`` modules must use the new entry points of the core.

We will use the 0.13.X series of releases to prepare for PyCalphad 1.0.
Users should expect additional deprecations over the 0.13.X series that will be removed in the 1.0 release.

Breaking changes
^^^^^^^^^^^^^^^^
* ``N`` is no longer a state variable of ``PhaseRecord`` and ``CompositionSet``, and there is no default ``N`` condition. Conditions need at least one extensive condition (``N``, ``N(c)``, ``B`` or ``B(c)``), and the results of ``calculate`` have no ``N`` dimension (:issue:`695`, :issue:`805`)
* The chemical potential of an element with no amount is ``-inf`` (:issue:`279`, :issue:`805`)
* ``PhaseRecord`` objects are made by a phase record source, such as ``PhaseRecordFactory``, and have no ``mass_obj``, ``get_cons_len``, ``internal_cons_hess``, ``phase_local_cons_func`` and ``phase_local_cons_jac`` methods. ``calculate`` has no ``fake_points`` argument (:issue:`805`)
* The ``eqsolver``, ``lower_convex_hull`` and ``starting_point`` modules are replaced by the entry points ``refine``, ``local_equilibrium``, ``find_candidates``, ``global_equilibrium`` and ``global_equilibria`` (:issue:`805`)
* ``Solver``, ``map_binary``, and a list of species as components (more components than elements) are deprecated (:issue:`805`)
* ``SolverBase`` and the ``solver`` argument of ``equilibrium`` and ``Workspace`` are removed. ``equilibrium`` and ``Solver`` raise ``TypeError`` for an unknown argument (:issue:`805`)

Features
^^^^^^^^
* Component bases with ``v.Component`` objects, which are linear combinations of the elements, for example ``AO2``, ``B2O3`` and ``O2``. Conditions and outputs are of the components of the basis (:issue:`692`, :issue:`805`)
* New conditions and properties: ``N`` other than one and ``N(c)`` (:issue:`695`), ``B``, ``B(c)`` and ``Mass(c)`` (:issue:`696`), ``MU(c)`` of a component of several elements, and fractions of components in a phase, for example for para-equilibrium (:issue:`805`)
* A candidate search refines the best grid points of each phase for the starting points, for the global minimum check after each local equilibrium and for mapping, so the starting grid is much coarser. Point equilibria are about 2.5x faster than in 0.12.1, and calculations over a range of conditions use up to 11x less memory (:issue:`805`)
* ``Equilibrium.sensitivities()`` gives the response of an equilibrium to any condition or model parameter from one decomposition of the equilibrium system. Sensitivities are NaN only for properties that the equilibrium does not determine (:issue:`805`)
* Mapping of pseudobinary and pseudoternary diagrams and of isopleths between two materials with ``v.Component`` objects, and with any number of axis variables (:issue:`438`, :issue:`805`)
* ``LiquidusStrategy`` maps liquidus projections and liquidus isotherms of any number of components, with automatic starting points from the faces of the composition space (:issue:`806`)
* Read and write TDB references (:issue:`813`)

Fixes
^^^^^
* Solver fixes (:issue:`805`):

  * A component with no amount is absent, not dilute, so calculations on the edges of composition space work without a change of the components (:issue:`279`)
  * Negative curvature, in a spinodal or between ordered and disordered configurations, is reflected so that each Newton step goes down, and a local equilibrium leaves saddle points (:issue:`670`, :issue:`746`)
  * The solver converges on the residuals of the conditions, and needs converged chemical potentials while the residual of the amounts still decreases (:issue:`766`)
  * Starting points of ordered phases from their disordered configurations (:issue:`762`)
  * Composition sets leave where their amounts would go below zero, candidates enter by the ratio test at the limit of the Gibbs phase rule, and a chemical potential condition of one element is met by a search on its mole fraction

* Mapping fixes: lines end where their regions end (at a pure component, where two phases reach one composition, at an axis limit or at a critical point), and the global minimum check finds ordered phases (:issue:`805`)
* ``extract_parameters`` takes ``None`` as no parameters (:issue:`284`)
* ``MU`` of a component by its name is of the component of the basis, as a ``MU`` condition is (:issue:`805`)
* ``calculate`` with several values of the parameters works with more than one phase (:issue:`805`)
* A component with an element that is not in the database raises ``ConditionError`` (:issue:`805`)
* Fixes a bug where endmember ``L`` parameters were not counted as ``G`` in the reference energy (:issue:`807`)
* Fixes a bug where the IHJ magnetic energy was zero when the temperature was exactly equal to the Curie or Néel temperature (:issue:`809`)
* Fixes a bug where the full ``DATABASE_INFORMATION`` TDB keyword could not be read. TDB keywords now end only at whitespace (:issue:`228`)
* Fixes TDB reading and writing of ``EXP`` and ``LN``, temperature limits, and type definitions (:issue:`420`, :issue:`455`)

Documentation
^^^^^^^^^^^^^
* Mapping examples with ``v.Component`` objects: the KCl-NdCl3 pseudobinary, the KCl-LiCl-NdCl3 pseudoternary and the isopleth from Fe-18Cr-8Ni to Ni-20Cr, which uses the iron database of Hallstedt (2017). A binary example of Cu-O with MQMQA liquids (:issue:`805`)
* Liquidus projections of Al-Mg-Zn and of KCl-LiCl-NdCl3 with their invariant reactions (:issue:`806`)

Maintenance
^^^^^^^^^^^
* A new core with a few entry points over ``PhaseRecord``, ``CompositionSet``, ``EquilibriumProblem``, ``Grid``, ``Equilibrium`` and ``EquilibriumSensitivities``. Every condition is a row of the equilibrium system, grids and their energies are kept between calculations, the results do not depend on earlier calculations or on threads, and the refinement of a composition set runs without the GIL (:issue:`805`)
* The internal names of the core follow the definitions of elements, components, species and constituents (:issue:`226`)

0.12.1 (2026-12-15)
-------------------

This release fixes several model implementation bugs, supports more of the ChemSage DAT format, and makes ``Model`` construction and equilibrium calculations faster.

We'd like to welcome and thank the new contributors to this release:

* `@bustamantem12 <https://github.com/bustamantem12>`_
* `@Rohit-Singh-01 <https://github.com/Rohit-Singh-01>`_

Features
^^^^^^^^
* Read more of the ChemSage DAT format:

  * Two-sublattice ionic liquid (``SUBI``) phases (:issue:`418`, :issue:`790`, :issue:`800`)
  * Gibbs energies given by the enthalpy and entropy at 298.15 K and heat capacity coefficients (:issue:`401`, :issue:`789`)
  * The function format of newer files, which have ``L`` and ``F`` in the title (:issue:`789`)
  * Add the pressure term ``RT ln(P/P0)`` to the species of the gas phase in DAT files (:issue:`799`)

* Improve ``ModelComputedProperty`` and ``JanssonDerivative`` ``__repr__`` that makes the keys of ``Workspace.get_dict`` readable (:issue:`607`, :issue:`776`)
* When the solver adds a phase at the limit of the Gibbs phase rule, it removes the phase by the ratio test of the simplex method. Before, the solver removed the phase that it had removed the fewest times, which ignored mass balance and could cause convergence failures (:issue:`779`)
* Performance improvements:

  * Differentiate only the upper triangle of Hessians, which builds Hessians 10-40% faster (:issue:`782`)
  * ``Model`` construction is up to 3x faster for deeply nested functions and up to 25x faster with symbolic parameters (:issue:`773`)
  * MQMQA models build up to 13x faster and calculate 2-10x faster (:issue:`789`)
  * Order-disorder phases no longer build a second ``Model`` for the ordering contribution (:issue:`792`)
  * ``DormantPhase`` stops at convergence, which makes mapping the SGTE binary systems about 12% faster (:issue:`778`)
  * Integer exponents that a database gives as floating point numbers, such as ``T**2.0``, compile to multiplications instead of calls to ``pow``, which makes multicomponent equilibrium calculations about 7% faster (:issue:`803`)
  * ``Workspace`` filters its phases only when its database, components or phases change, instead of at each access (:issue:`803`)

Fixes
^^^^^
* Model implementation fixes:

  * Partition physical properties of order-disorder phases, such as the Curie temperature and the Bohr magneton number, in the same way as the Gibbs energy (:issue:`318`, :issue:`792`)
  * Constituent arrays of interaction order three or higher, such as a quaternary interaction on one sublattice, are composition independent, and a degree above zero for them raises ``ValueError``. Before, some of these parameters raised for all degrees and others ignored the degree (:issue:`179`, :issue:`798`)
  * Use 1 bar (``pycalphad.variables.P0``) as the reference pressure for volume energies and as the default pressure of ``ReferenceState``, instead of 1 atm (:issue:`799`)
  * Extrapolate functions nested in a parameter outside the temperature range of the function (:issue:`772`, :issue:`773`)
  * Keep the parameters of the disordered part of an order-disorder phase symbolic when they are given to ``Model(..., parameters=...)``. This fixes ESPEI fits of disordered phase parameters, which stayed at their database values (:issue:`769`)
  * In the Kohler-Toop terms of QKTO phases, a species of a third chemical group is Kohler type. This changes the energies of QKTO phases with more than one chemical group (:issue:`801`)
  * Define ``RTLNP`` for TDB files that use it without a definition, such as COST507 (:issue:`799`)

* MQMQA and DAT file fixes (:issue:`789`):

  * The constituent compositions of MQMQA phases come from the pair records, so names such as ``Fe2`` are only labels, and the moles of atoms include dimers such as ``Al2`` (:issue:`419`)
  * Correct the MQMQA reference energy, the configurational entropy of ``SUBG`` and ``SUBQ`` phases, and the Bragg-Williams (``B``), reciprocal (``R``) and ternary excess terms (:issue:`403`)
  * Apply chemical group override records around their common ion (:issue:`402`)
  * Raise an error for MQMQA mixing codes that PyCalphad does not support, such as ``H``
  * Leave dummy (``#``) and dormant (``!``) phases out of the ``Database`` (:issue:`417`)
  * Treat the constituents of ``SUBL`` phases as charged only when the file has an electron species
  * Read the correct constituent array for magnetic parameters of stoichiometric phases
  * Read species names with a colon, such as ``(Al2O3):2``, as one constituent, and give species unique names when their uppercase names are equal, such as ``CO`` and ``Co`` (:issue:`425`)
  * Warn about non-standard input, such as pair records that are not charge balanced

* Numerical correctness fixes:

  * Compiled energies no longer depend on the order of database parameters, on ``PYTHONHASHSEED``, or on calculations that ran earlier in the process. Results differ from earlier versions by amounts within the solver tolerances (:issue:`739`)
  * ``IsolatedPhase`` returns NaN when the solver does not converge, instead of values from the failed calculation (:issue:`777`)
  * Pass leading dimensions to LAPACK in ``lstsq`` that are valid for non-square matrices (:issue:`779`)
  * The value of a ratio condition, such as ``X(AL)/X(FE)``, is the ratio of the mole fractions. Before, the value was only the numerator, so mapping at a fixed ratio could calculate points at other ratios (:issue:`803`)
  * ``calculate`` and ``CompositionSet.update`` raise ``ValueError`` when an array of state variables has a different length than the state variables of the phase record. Before, they wrote past the end of an array or read the wrong columns, and gave wrong results without an error (:issue:`803`)

* ``filter_phases`` keeps a disordered phase when its ordered phase cannot form with the components. Before, neither phase was in the result (:issue:`803`)
* Each ``PhaseRecordFactory`` has its own cache of compiled functions and phase records. Before, all factories shared caches of 128 entries, so systems with more than 128 phases compiled their phase records again at each lookup, and the caches kept all factories in memory (:issue:`803`)
* ``PhaseRecordFactory.get`` accepts NumPy string phase names. Before, equilibrium calculations with many phases could raise ``TypeError`` (:issue:`787`)
* ``StateVariable`` objects are not iterable, so they can be elements of SymEngine matrices (:issue:`547`, :issue:`774`)

Documentation
^^^^^^^^^^^^^
* Add an example that calculates surface tension with the Butler equation (:issue:`768`)
* The energy surface example calculates all phases in one call, and the formation enthalpy convex hull example calculates at 298.15 K instead of 2800 K (:issue:`321`, :issue:`793`)
* Fix a spelling error in the onboarding guide (:issue:`785`)

Maintenance
^^^^^^^^^^^
* Deprecate ``Model.atomic_ordering_energy``, which now returns zero, and remove the ``ord`` contribution from ``Model.contributions``. The parameter sums of an order-disorder phase include the ordering part, and ``Model.disordering_substitutions`` gives the substitutions for the disordered configuration of an ordered phase (:issue:`792`)
* Source distributions no longer include the C/C++ files that Cython generates. Cython generates these files at build time, so builds from a source distribution work with older NumPy versions than the one that made the source distribution (:issue:`765`)
* The ``Species`` of an MQMQA quadruplet has the elements of its ions as constituents, for example ``{"CU": 1, "FE": 1, "CL": 2}`` instead of ``{"CU+1": 1, "FE+3": 1, "CL-1": 2}`` (:issue:`803`)

0.12.0 (2026-11-09)
-------------------

PyCalphad 0.12 contains a substantial number of features, fixes, and performance improvements.
We've expanded support for database parsing and more modern models, and corrected several model implementation bugs.
Normal paths through the code should be about 50% faster, with larger gains in multi-component systems and fewer failures overall.

This release contains one breaking change: model contributions must now return their energies per mole of formula units, rather than per mole of atoms.

We have a number of new contributors to welcome and thank for their contributions to this exciting release:

* `@sapunyangkut <https://github.com/sapunyangkut>`_
* `@Zhyrek <https://github.com/Zhyrek>`_
* `@sorkins <https://github.com/sorkins>`_
* `@mts42 <https://github.com/mts42>`_
* `@dwonshin <https://github.com/dwonshin>`_
* `@TanjaKovacevic <https://github.com/TanjaKovacevic>`_

Features
^^^^^^^^
* Performance improvements:

  * Finding starting points (:issue:`758`, :issue:`725`)
  * Running the Newton refinement solver (:issue:`758`)
  * Avoid sorting all samples in mapping global minimum checks (:issue:`740`)
  * Raise the ``build_functions`` cache limit to prevent rebuilding ``PhaseRecord`` objects (:issue:`741`)

* Merge ``BinaryStrategy`` and ``TernaryStrategy`` into ``TielineStrategy`` (:issue:`722`). ``TielineStrategy`` and ``IsoplethStrategy`` now generically support the cases where tie-lines are in and out of the plane of the mapping calculation, respectively. Mapping still supports only 2D axes for now.
* Explicit support for unary P/T diagrams in ``TielineStrategy`` (:issue:`722`)
* Expanded TDB support (``DIFFUSION``, ``LNTHETA``, ``LNTHETAF``, ``VB``, and the status bit form of ``NEVER_DISORDER``) and parsing of TDB syntax that is not used by PyCalphad (``COMPOSITION_SETS``, ``MAJOR_CONSTITUENT``, ``FRACTION_LIMITS``) (:issue:`720`, :issue:`723`)
* Better error messages when setting ratio conditions of nonexistent elements (:issue:`761`)

Fixes
^^^^^
* Fix several model implementation issues:

  * Ionic liquids: correct cation-neutral ionic-liquid interactions (:issue:`730`)
  * Fix Xiong magnetic energy for non-positive magnetic moments (:issue:`752`)
  * Fix ``Model.shift_reference_state`` for species constituents (:issue:`755`)

* Mapping correctness improvements:

  * Handle plotting without tie-line data (:issue:`718`)
  * Fix mapping with custom Gibbs energy (:issue:`727`)
  * A number of correctness improvements in binary phase diagram mapping that remove duplicate work, miss fewer phase regions, and prevent extraneous lines (:issue:`722`)

* Numerical correctness fixes:

  * Solver convergence was sometimes erroneously declared before all composition set internal degrees of freedom stopped changing (:issue:`716`)
  * Solver convergence criteria for mass residuals were tuned and fixed to better handle linear combination conditions (:issue:`716`)
  * Add second derivative (Hessian) contributions to the phase matrix for moles of elements (affected ionic liquids, whose moles are non-linear with respect to site fractions) (:issue:`716`)
  * Fix Jansson derivatives for phases where one mole of atoms is not also one mole of formula units (:issue:`737`)
  * Fix crash in solver for large systems due to wrong ``iwork`` (:issue:`747`)
  * Fix sampling of (non-ionic-liquid) phases that had charged constituents that changed their alphabetical sorting order (:issue:`719`)
  * Prevent (non-ionic-liquid) phases with charged constituents that are charge neutral by construction from contributing internal charge constraints that make their phase matrix rank deficient (:issue:`710`)

* Fix ratio condition denominators when conditions are not in sorted order (:issue:`761`)

Documentation
^^^^^^^^^^^^^
* Update installation guide for project- vs. environment-based workflows, similar to the NumPy and SciPy installation docs (:issue:`759`)
* Add Reference section to documentation (:issue:`709`)
* Documentation reorganization (:issue:`689`)

Maintenance
^^^^^^^^^^^
* **BREAKING**: Refactor ``Model.ast`` to be in formula units (:issue:`724`)
* Remove deprecated ``generate_dof`` helper utility and deprecate legacy (non-mapping) phase diagram plotting code (:issue:`763`)
* Dependencies:

  * Fix NumPy 2.5 shape deprecations (:issue:`702`)
  * Support SymEngine 0.15 and later, skipping the buggy 0.14.x series (:issue:`756`). Big thanks to the SymEngine team!
  * Support Python 3.14 and 3.15 (:issue:`756`)

* Fix uv cache-key globs to the pycalphad package so the code is rebuilt when Cython files change (:issue:`749`)

0.11.2 (2026-06-05)
-------------------

This release contains several features, bug fixes, and centralization of examples from other documentation sources.
We also switch the reccomended build tools and package manager for development to `uv <https://docs.astral.sh/uv/>`_.

We'd like to welcome and thank the new contributors that made it in to this release!

* `@disouzam <https://github.com/disouzam>`_
* `@jat255 <https://github.com/jat255>`_
* `@n-takumasa <https://github.com/n-takumasa>`_
* `@daniel-sintef <https://github.com/daniel-sintef>`_
* `@adityamoolya <https://github.com/adityamoolya>`_

Features
^^^^^^^^
* ENH: Support the never disorder paritioned model often used for topologically close-packed phases (:issue:`651`)
* ENH/FIX: Add unit support to mapping (:issue:`678`)
* ENH: Add support for Modified Quasichemical Model reciprocal interaction parameters (:issue:`667`)
* ENH: Refactor ``eqplot``to use ``_axis_label`` with ``mapping.plotting.get_label`` (:issue:`677`)

Fixes
^^^^^
* FIX: Cache ``StateVariable`` objects to mitigate memory leak (:issue:`656`)
* FIX: phase filtering for order/disorder models with unmatched consituents (:issue:`548`)
* FIX: raise ``ConditionError`` in ``calculate()`` when there are missing state variables (:issue:`681`)
* MAINT: Upgrade to pyparsing v3 pep-8 API (:issue:`646`)
* MAINT: Suppress pint unit redefinition warnings (:issue:`650`)
* MAINT: Database object typing (:issue:`634`)
* FIX: global min check on invariant calculations in binary and ternary mapping (:issue:`639`)
* FIX: Fix constraint violation in Hit & Run sampler (:issue:`679`)
* FIX: fix an infinite loop in mapping caused by cycles (:issue:`676`)

Documentation
^^^^^^^^^^^^^
* DOC: Add examples from cookbook and workshop content, including more ``Workspace`` examples, high-throughput calculations examples, and updates to mapping examples (:issue:`673`, :issue:`672`, :issue:`680`)
* DOC: Example documentation cleanups (:issue:`657`, :issue:`669`, :issue:`668`)

Build tools
^^^^^^^^^^^
* MAINT: Transition setup.py to pyproject.toml and use uv in CI (:issue:`633`)
* FIX/CI: Support installing from Git URLs (:issue:`683`)

0.11.1 (2025-10-22)
-------------------

This is a maintenance and bugfix release that addresses several dependency-related regressions and fixes related to new features introduced in 0.11.

* MAINT: Support Python version 3.13, drop support for Python 3.9 and 3.10; test and dependency fixes mitigating CI instabilities (:issue:`602`, :issue:`622`)
* ENH: Improve minimizer convergence behavior and correctness (:issue:`605`)
* FIX: Improve correctness and usage of the stepping and mapping functions, including usability improvements for automatic starting point generation (:issue:`564`)
* FIX: Fix incorrect implementation of recriprocal Redlich-Kister interaction parameters (:issue:`581`).
* FIX: Fix ``IsolatedPhase`` chemical potentials to correctly refer to the constrainted, isolated phase state rather than the equilibrium state (:issue:`595`).
* FIX: Correct the implemententation of Jansson derivatives in multi-component cases with composition denominators (:issue:`595`).
* FIX: Mitigate an issue where SymEngine expression that contain complex numbers can fail to lambdifying (:issue:`599`).
* FIX: Regression in handling TDB parsing errors caused by ``ParseException`` changes in pyparsing 3.2.0 (:issue:`584`).
* FIX: Allow creating empty ``Workspace`` creation (without a ``Database`` object) (:issue:`563`).
* FIX: Fix ``_compute_phase_values`` adding a point with garbage data when the size of feasible ``points`` is zero. (:issue:`627`)
* FIX: Avoid ``ZeroDivisionError`` on converting units (:issue:`615`)

0.11.0 (2024-08-09)
-------------------

This is a feature-rich release with several enhancements, bug fixes, and improvements in general usability. In particular, this release introduces the new Workspace and Mapping APIs.

* ENH: Introduce the Workspace API, a new object-oriented framework for managing and calculating thermodynamic properties, enabling more flexible and efficient computations. This API supports the definition of custom properties, physical units, complex condition-setting, and JIT compilation of model properties. It also enables the calculation of driving forces, T0, and other advanced properties (:issue:`432`).
* ENH: Add support for 1D stepping and 2D phase diagram mapping, including improved plotting for binary and ternary phase diagrams, isopleths, and enhanced visual quality. This update also introduces a new API for accessing phase boundaries and equilibria, and provides drop-in replacements for ``binplot`` and ``ternplot`` (:issue:`543`).
* ENH: Add Component implementation in variables. This adds a new ``Component`` class to distinguish between ``Component`` and ``Species``, and renames various utility functions for clarity and future-proofing (:issue:`546`).
* FIX: Better handle convergence failures in Workspace. Introduces a ``ConvergenceFailureSolver`` for testing and fixes issues with getting properties from unconverged states (:issue:`558`).
* ENH: Workspace: Suspend attribute dependency updates during initialization to improve performance and robustness. Includes several optimizations in condition-setting and local conditions handling (:issue:`554`).
* FIX: Improve wildcard support. This includes expanding wildcards in component and sublattice index contexts, and improving the handling of site fractions in unstable phases (:issue:`560`).
* ENH: tdb: ParseException now returns correct line and column numbers for better error reporting (:issue:`550`).
* ENH: PhaseRecord: Refactor ``FastFunctionFactory.getfunc()`` to optimize tight loops (:issue:`552`).
* ENH: Add pathlib support to Database reading, allowing seamless use of ``Path`` objects in the Workspace API (:issue:`545`).

0.10.5 (2024-07-12)
-------------------

This is a minor release containing bug fixes, dependency updates, updated Python build targets, and CI updates.

* ENH: Improve error message for ordering models having mismatched constituents ( :issue:`541` )
* FIX: Writing TDB with float exponents ( :issue:`516` )
* FIX: Writing TDB with ``A*(B+C)`` expressions ( :issue:`522` )
* FIX/BLD: NumPy 2.0 Support ( :issue:`530` and :issue:`538` )
* MAINT/BLD: Bump OS versions for wheel build/deploy workflow ( :issue:`531` )
* BLD: Enable "Trusted Publisher" support for PyPI wheels ( :issue:`523` )
* MAINT/BLD: Drop Python 3.8 support ( :issue:`537` )
* ENH/BLD: Drop universal wheel builds on macOS ( :issue:`536` )
* BLD/CI: Set fetch-depth to zero to guarantee version tags are picked up from SCM in sdist workflow ( :issue:`533` )
* BLD/CI: Remove local version specifier for TestPyPI uploads ( :issue:`534` )

0.10.4 (2024-01-29)
-------------------

This is a minor release containing bug fixes, updated dependency versions, and updated Python build targets.

* MAINT/BLD: Add support for building, testing, and deploying on Python 3.12. Drop End-of-life Python 3.7. ( :issue:`508` )
* FIX: Fix molar volume model to have more consistent property name, ``VM`` instead of ``MV``, and to property normalize ``VA``, ``VK`, and ``VC`` parameters to be per-mole-atoms ( :issue:`501` )
* FIX: Minimizer stability improvements when one or more phases are fixed. ( :issue:`507` )
* MAINT: Relax SymEngine version requirement. ( :issue:`498` )
* FIX: Precision error in Halton sampling resolving divide by zero warnings. ( :issue:`495` )


0.10.3 (2023-09-13)
-------------------

This is a minor release containing new features, bug fixes, and performance improvements.

* ENH: Add molar volume model support: ``V0`` and ``VA`` parameters, ``molar_volume`` property, and ``PV`` volume energy entribution ( :issue:`466` )
* FIX: Improve Just-In-Time (JIT) compiler startup time for complex phases/models that have many piecewise expressions. This change also changes the behavior of PyCalphad to extrapolate parameters beyond temperature limits of piecewise expressions, consistent with other Calphad software tools ( :issue:`431` )
* FIX: Add the ``pycalphad.core.constants.MAX_ENDMEMBER_PAIRS`` and ``pycalphad.core.constants.MAX_EXTRA_POINTS`` to limit the number of points generated by ``calculate`` for very large phase models (particularly phases with many sublattices and species) ( :issue:`431` )
* FIX: Fixed a bug where the minimizer sometimes added more phases than allowed by Gibbs phase rule that led to exceptions in the minimizer ( :issue:`470` )
* FIX: ``__repr__`` methods for ``Species(None)`` and ``Species('*')`` better follow typical ``__repr__`` conventions ( :issue:`479` )
* FIX: Support reading (and then disregarding) ``IF``/``THEN`` statements in TDB ``TYPE_DEFINITION`` keywords. These statements used to be unhandled and raise errors, but now they are simply ignored. TDB-level flow control is usually used to influence defaults (like rejecting a phase) or help global minimizers (by adding composition sets), which are not necessary to control from the level of the TDB. ( :issue:`476` )

0.10.2 (2023-02-14)
-------------------

This is a minor release containing bug fixes.

* MAINT: Update symengine to 0.9.2 and add Python 3.11 support ( :issue:`456` )
* FIX: hyperplane: Incorrectly throwing out stable starting points ( :issue:`428` )
* ENH: minimizer: performance improvements ( :issue:`424` )


0.10.1 (2022-05-25)
-------------------

This is a minor release containing several new features, bug fixes, and some
breaking changes to internal APIs for interacting with ``Solver`` objects and
the Gibbs energy minimizer.

* ENH: Internal API refactor to enable a ``CompositionSet``-based solver API ( :issue:`415` )
* ENH: Enable option B and option F support for TDBs ( :issue:`412` )
* FIX: Make minimizer state more internally consistent, fixing a bug when changing phases in the minimizer ( :issue:`410` )
* ENH: pycalphad will now discover and import plugin packages (installed packages that have names prefixed with ``pycalphad-``)  ( :issue:`406` )
* ENH: Implementation of a reader for ChemSage DAT files and various bug fixes ( :issue:`389`, :issue:`405`, :issue:`416` )
* ENH: Add support for the modified quasichemical model in the quadruplet approximation ( :issue:`389` )
* FIX: TCPrinter: Special-case printing for exponential function ( :issue:`400` )


0.10.0 (2022-02-21)
-------------------

This is a major release containing performance improvements, bug fixes, and breaking changes for custom models.
Note that, if you use custom Models with pycalphad, you will need to change all your sympy imports to symengine.
It should be a drop-in replacement in most cases; if you have any issues, please file a GitHub issue or contact us.

* BLD: Support for Python 3.10 ( :issue:`374` )
* ENH: Use SymEngine everywhere and remove SymPy support ( :issue:`376` )
* ENH: Minimizer: refactor and convergence improvements ( :issue:`373` )
* ENH: General charge-constrained phases support ( :issue:`386` )
* FIX: tdb: Silently drop (for now) DIFFUSION and ZEROVOLUME_SPECIES commands ( :issue:`397` )
* FIX: tdb: writer line length bugs ( :issue:`392` )
* MAINT: plot: Create new axes with specified projection without deprecated functionality ( :issue:`370` )


0.9.2 (2021-08-12)
------------------

This is a minor release containing a bug fix for a regression introduced by the previous release.

* FIX: Associate model computation in ``calculate`` when number of components is different from number of elements ( :issue:`367`, :issue:`368` )


0.9.1 (2021-08-08)
------------------

This is a minor release containing performance improvements and bug fixes.

* ENH: Add metastable composition sets to solver starting point ( :issue:`362` )
* ENH: Refactor solver and improve solver performance ( :issue:`357`, :issue:`360` )
* FIX: Custom state variables cannot be set equal to zero ( :issue:`365` )
* ENH: Allow passing dictionaries of PhaseRecord objects to equilibrium and calculate ( :issue:`361` )
* FIX: Database parsing fails if some tokens are not uppercase ( :issue:`364` )
* ENH: Add parsing support for all TC parameters as of 2021b documentation ( :issue:`358` )


0.9.0 (2021-06-06)
------------------

This is a major release including a new minimizer, support for installing from PyPI using pip, performance improvements, documentation improvements, and bug fixes.

* ENH: Introduce a new energy minimizer based on the method described by [Sundman2015]_.
  The new minimizer improves performance, convergence for dilute and pseudo-binary systems,
  and reduces the point grid density (memory) required for convergence.
  ( :issue:`329`, :issue:`332`, :issue:`336`, :issue:`339`, :issue:`343`, :issue:`344` )
* BLD: Improve the build system to support PEP 517 and PEP 518 isolated builds and
  the ``pyproject.toml`` standard. ( :issue:`330`, :issue:`331`, :issue:`334` )
* BLD: Distributed pycalphad wheels on PyPI in addition to the conda-forge package.
  Using pip to install pycalphad is now supported and recommended. ( :issue:`346` )
* ENH: Improve performance of ``Model`` instantiation ( :issue:`340` )
* MAINT: Add support for pyparsing 3.0 ( :issue:`348` )
* DOC: Improve installation documentation with the newly supported pip/PyPI packages.
  An installation configuration tool is provided in the installation guide. ( :issue:`351` )
* MAINT: Refactor _sample_phase_constitution ( :issue:`335` )
* MAINT: Remove ``refdata.py`` that was deprecated in pycalphad 0.6 ( :issue:`333` )
* MAINT: Using setuptools_scm instead of versioneer to version pycalphad.
  The version scheme for development versions has changed. ( :issue:`341` )


0.8.5 (2021-05-20)
------------------

* MAINT: Introduce a warning when partitioned phase models incorrectly use ``_MIX`` properties ( :issue:`328` )
* FIX: Generalize assumptions for the species that can be in substitutional and interstitial sublattices of partitioned phase models ( :issue:`311` )
* FIX: Improve strictness when parsing TDB FUNCTION and PARAMETER lines ( :issue:`308` )
* FIX: Fix Triangular axes projections to allow padding for text labels ( :issue:`295` )
* ENH: Phase diagram plotting: enable tie-line/triangle and legend customization ( :issue:`292` )
* FIX: Fix a bug where ``Model._array_validity`` could include species that are not in the phase constituents ( :issue:`258` )
* FIX: Fix but where ``eqplot`` could attempt to plot tie-triangles for T-X diagrams ( :issue:`288` )

* MAINT: Dependency and build system changes:

  * Support Python 3.9 ( :issue:`298` )
  * Bump cyipopt to support new package name and v1.0 API ( :issue:`289` )
  * Bump SymPy pin to v1.8 ( :issue:`289` )
  * Bump SymEngine pin to v0.7.0 ( :issue:`316` )
  * Bump SymEngine.py pin to v0.7.2 ( :issue:`289` )
  * Switch to matplotlib-base; bump to v3.3 ( :issue:`327` )
  * Fix NumPy deprecation warnings introduced in v1.20 ( :issue:`312` )
  * Use ``setup_requires`` for build Python build dependences ( :issue:`325` )
  * The pycalphad conda channel is no longer required for installation ( :issue:`297` )


0.8.4 (2020-10-28)
------------------

This is a minor release containing performance improvements and bug fixes.

* DOC: Fix array indexing in examples ( :issue:`282` )
* ENH: Improve compilation performance by unwraping ``Piecewise`` with only one nonzero branch in ``Model.redlich_kister_sum`` ( :issue:`281` )
* ENH: Improve ``hyperplane()`` performance and support parameter vectorization in ``calculate()`` ( :issue:`274` )
* FIX: Bug fixes and tests for the two sublattice ionic liquid where energies were calculated incorrectly ( :issue:`273` )
* MAINT: Fixes an internal API regression in ``_eqcalculate``, the ``models`` aregument is now ``model`` ( :issue:`272` )
* FIX: Fixes a bug where databases with many components would raise an error because ``_eqcalculate`` computed the degrees of freedom based on  all components instead of the active components defined in the current ``Model`` instance ( :issue:`270` )

0.8.3 (2020-03-31)
------------------

This is a minor bug fix release.

* FIX: Improved ``model_hints`` construction when reading databases with out of order type definitions, fixes detecting disordered phases with ``filter_phases`` ( :issue:`269` )
* FIX: Complex infinity in ``Model`` expressions are converted to real infinity so SymEngine can ``lambdify`` the expressions ( :issue:`267` )

0.8.2 (2020-03-07)
------------------

This is a minor release with bug fixes and performance improvements. Python 2.7 support is dropped as well as Python 3.5 and below. Python 3.6-3.8 are explictly supported.

* ENH: Reading large databases via delayed parameter processing ( :issue:`266` )
* FIX: Support PhaseRecord pickling, switch SymEngine backend to LLVM ( :issue:`264` )
* DOC: Regenerate examples ( :issue:`263` )
* DOC: Update examples ( :issue:`262` )
* ENH: variables.MassFraction object implementation ( :issue:`254` )
* MAINT: Update and pin to SymPy 1.5 ( :issue:`251` )
* MAINT: Support Python 3.8, drop Python 2, <3.6 ( :issue:`257` )

0.8.1 (2019-11-28)
------------------

This is a minor release with bug fixes and performance improvements.

* ENH: Calculation speed and accuracy improvements via exact Hessians and the SymEngine lambda backend ( :issue:`249` )
* ENH: Faster binary phase diagram mapping ( :issue:`209` )
* FIX: Calculating disordered phase only if respective ordered phase inactive. Thanks @igorjrd ( :issue:`248` )
* ENH: Use better colors in phase_legend(). Thanks @igorjrd ( :issue: `242` )
* FIX: Suspend a phase if only a pure-vacancy endmember would be active. Thanks @igorjrd ( :issue:`239` )
* ENH: Add element reference data reading/writing to TDB parser ( :issue:`240` )
* DOC: Typo in documentation. Thanks @jwsiegel2150 ( :issue:`237` )
* FIX: SymPy namespace clash with TDBs, and other deprecation fixes ( :issue:`234` )
* DOC: Update installation instructions ( :issue:`241` )
* MNT: Relax dask requirements to the minimum required for ``scheduler=`` syntax ( :issue:`223` )

0.8 (2019-05-31)
----------------

This is a major release with bug fixes and performance improvements.

* ENH: Major performance improvement with new Just-In-Time SymEngine/LLVM-based compiler. ( :issue:`220` )
* ENH: Support for fixing the chemical potential of an element as an equilibrium constraint. ( :issue:`200` )
* ENH: Support for shifting the reference state of an equilibrium calculation. ( :issue:`205` )
* MAINT: Internal reorganization of the phase model constructors. ( :issue:`214` :issue:`217` )
* DOC: A new example for computing properties of custom models has been added.
* MAINT: Windows Python 2.7 support has been dropped. ( :issue:`220` )


0.7.1 (2018-11-14)
------------------

This is a minor release with bug fixes and performance improvements.

* FIX: PhaseRecord: Fix pickling, so distributed scheduling will work ( :issue:`196` )
* FIX: Max phases by Gibbs phase rule accommodated  ( :issue:`184` )
* FIX: SymPy 1.2 compatibility ( :issue:`180` )
* FIX: Model: Degree of ordering property calculation when vacancy is in the system
* FIX: Species Python 2 unicode support ( :issue:`166` )
* ENH: Allow solution refinement by the Ipopt solver to be disabled. ( :issue:`187` )
* ENH: Enable custom solvers ( :issue:`177` )
* DOC: Update pycalphad logo to be smoother and have a version with text. Thanks to Joyce Yong. ( :issue:`193` )
* MNT: Refactor callables creation in equilibrium() and calculate() ( :issue:`192` )
* ENH: tdb: Move tdb grammar creation out of loop
* ENH: Add magnetic moment as default Model property BMAG
* ENH: Optimize _compute_phase_values ( :issue:`175` )


0.7 (2018-03-19)
----------------

This is a major release with new features and performance improvements.

* ENH: Add support for calculations with species, including support for the associate, ionic liquid, and gas phase models ( :issue:`161` ).
* The compiled backed of common models has been removed. Users should expect that the first set of calculations with new phases in a Python script or session be slower as the models for each phase are compiled in real time.
* ENH: Performance of JIT compilation of phases has been improved.
* ENH: equilibrium: Performance optimizations to reduce the overhead of calling equilibrium, particularly in tight loops.


0.6.1 (2017-12-01)
------------------

This is a minor release with bug fixes and new features.

* ENH: tdb: Add more command parsing: TEMPERATURE_LIMITS, DATABASE_INFO, VERSION_DATE, REFERENCE_FILE, ADD_REFERENCES
* FIX: tdb: Allow '-' character in phase names.
* ENH/FIX: tdb: Allow comma character to specify default low temperature limit (0.01 K)


0.6 (2017-11-26)
----------------

This is a major release with new features, bug fixes and performance improvements.

* Users updating from an earlier version should follow the updated installation instructions to ensure they have all the correct dependencies.
* MAINT: Python 3.4 support has been dropped ( :issue:`145` ).
* MAINT: Windows Python 2.7 32-bit support has been dropped. 64-bit is still supported.
* ENH: A new solver based on the optimization package IPOPT has been implemented, leading to increased accuracy and lower memory consumption ( :issue:`124` ).
* ENH: Windows users no longer have to install the Microsoft C compiler if they use Anaconda. The installer will now automatically download a MinGW-based compiler toolchain.
* DOC: The documentation has been updated and expanded ( :issue:`146` ).
* ENH: calculate: Automatically suspend inactive phases from calculation ( :issue:`141` ).
* ENH: Tielines can now be toggled on and off in phase diagrams ( :issue:`136` ).
* ENH: Species support in Database and TDB read/write ( :issue:`137` ).
* FIX: Axis labeling bug in eqplot due to leaking list comprehension variable.
* FIX: Maintain sorted state variable ordering when one or more state variables is left as default ( :issue:`116` ).
* MAINT: Cleanup refdata, fitting, and core.eqresult modules ( :issue:`135` ).
* FIX: tdb: Update float parsing regex ( :issue:`144` ).


0.5.2 (2017-08-10)
------------------

This is a minor release with a new feature, bug fixes and performance improvements.

* ENH: Add ternary isothermal phase diagram plotting. ( :issue:`98` ).
* FIX: sympy 1.1 compatibility ( :issue:`108` ).
* ENH/FIX: Make equilibrium Datasets serializable to netCDF ( :issue:`111` ).
* FIX: Raise an error if invalid keyword arguments are passed to Database.write ( :issue:`117` ).
* ENH/DOC: Remove log.py module ( :issue:`104` ).
* FIX: Mistake in the Cementite Analysis example ( :issue:`91` ).


0.5.1 (2017-05-12)
------------------

This is a minor release with bug fixes.

* FIX: Custom Models involving certain mathematical constants will compile. Fixes :issue:`91`.
* FIX: Undefined symbols in CompiledModel are automatically set to zero. Fixes :issue:`90`.

0.5 (2017-05-04)
----------------

This is a major release with bug fixes and performance improvements.

* Python 3.6 is now supported. Python 3.3 support has been dropped.
* The equilibrium solver is now significantly faster and more robust. A new Cython-based implementation of the Model class,
  CompiledModel, has virtually eliminated cold-start calculation time.
* Cython is now a run-time and build-time dependency. Obsolete dependencies have been removed. Windows is still supported
  with the caveat that users will need to install the Microsoft Visual C++ Build Tools to get a working C compiler.
* The [pycalphad paper](http://doi.org/10.5334/jors.140) has been published.
* The progress bar has been removed along with the dependency on tqdm.
* ENH: Raise warning if unused kwargs are passed to equilibrium
* ENH: TDB compatibility: All characters after command delimiters should be ignored.
* FIX: Fix solver when sum of compositions > 1
* DOC: calculate: Add default pdens value to docstring. Fixes  :issue:`85`.
* FIX: Indexing errors ( :issue:`63` ).
* FIX: eqsolver: Handle component index correctly when VA is not last component in alphabetical order. Fixes :issue:`62`.
* ENH: calculate/equilibrium: Add parameters kwarg to allow users to override Database FUNCTIONs.
* DOC: Add Getting Help section to readme and docs.
* FIX: binplot: Fix ordering of phase labels and colors.
* tdb: Make ELEMENT grammar more strict to catch typos easier. Fixes :issue:`57`.
* ENH: Caching rewrite and performance increase. Database objects are now hashable.
* ENH: calculate: Performance enhancements via profiling.
* ENH: equilibrium: Break computation up into parallelizable pieces using dask.

0.4.2 (2016-08-26)
------------------

This is a minor feature release with one breaking change.

* There is now support for the Xiong magnetic model (Xiong et al, Calphad, 2012), two-state liquid-amorphous model,
  and Einstein model in the Model class. TDB support has been extended where necessary.
* ENH/BRK: Model: Add 'contributions' class attribute to make it easier for users to define custom energetic
  contributions. The API for custom contributions has changed; the old method will no longer work.
* FIX: equilibrium: Correctly use custom models during property calculation with ``output`` keyword argument.

0.4.1 (2016-08-08)
------------------

This is a minor bug fix release.

* Python 3.3 support has been dropped. See :issue:`46`.
* Documentation has been transitioned to a new domain, [https://pycalphad.org](https://pycalphad.org). See :issue:`47`.
* BLD: Exclude xarray 0.8 from dependencies since it has a regression. (Newer versions are fine.)
* DOC: Automated project documentation building and deployment via Travis CI.

0.4 (2016-08-03)
----------------

This is a major release with bug fixes and performance improvements.

* The equilibrium solver core has been rewritten, resulting in a significant increase in robustness and accuracy,
  particularly for chemical potential calculation with miscibility gaps. See :issue:`43`.
* For performance, dask-powered multiprocessing is now used to parallelize equilibrium calculations.
  Because of this, dask and dill are now dependencies.
* Database and Model objects can now be pickled on all supported platforms, fixing a multiprocessing issue.

0.3.6 (2016-06-01)
------------------

This is a minor release with bug fixes and performance improvements.

* Fix installation problem on Windows when using Anaconda.
* Add new compiled backend for phase models. This new backend provides a significant performance improvement.
* Experimental support for the numba library has been removed.

0.3.5 (2016-05-14)
------------------

This is a minor bug fix release.

* ``tdb``: Fix TDB parsing errors on recent (>=2.1) versions of pyparsing.
* ``equilibrium``: Improve convergence and numerical stability of solver. Fix potential sign error in Hessian matrix.
  Support mapping over two composition variables at once.
  An error is now raised if a calculation specifies components not in the Database.

0.3.4 (2016-04-28)
------------------

This is a minor bug fix release.

* ``Model``: Support the use of the absolute value function in the energy function.

0.3.3 (2016-04-21)
------------------

This is a minor release with bug fixes and performance improvements.

* ``equilibrium``: Significant improvements to the speed and accuracy of the solver.
  There is still some work to do for step and map calculations, planned for 0.4.
* ``Model``: Numerical accuracy improvement for the magnetic model :issue:`40`.
* ``Database``: Improvements to TDB writing, particularly for order-disorder models.
* ``Database``: Support for reading diffusion mobility databases.
  Kinetic simulations are not on the roadmap, but this makes it easier to manipulate diffusion data.
  Pull requests improving pycalphad's support for kinetic calculations are welcome.

0.3.2 (2016-02-22)
------------------

This is a minor bug fix release.

* ``equilibrium``: Fix a bug causing calculations at multiple temperatures to fail in multi-component systems.
  Thanks to Ali for reporting.
* ``equilibrium``: More numerical robustness improvements.
  (Global search now satisfies the strong Wolfe conditions on every iteration.)
  Further performance improvements will come to this soon.
* pycalphad now depends on pyparsing<2.1.0 pending resolution of :issue:`38`.

0.3.1 (2016-02-18)
------------------

This is a minor bug fix release.

* ``Model``: Make the ``curie_temperature`` attribute work when dealing with the order-disorder model.
* ``equilibrium``: Fix a bug involving the ``output`` keyword argument in multi-phase calculations.

0.3 (2016-02-17)
----------------

This is a major release with new features and fixes. It is very likely that
if you will need to update code to be compatible with this version.

* **Breaking change**: Removed ``residuals`` module and the deprecated ``energy_surf`` routine.
* **Breaking change**: Removed ternary isotherm plotting for now, pending a rewrite.
* **Breaking change**: The ``refstates`` module has been renamed to ``refdata``.
* **Breaking change** in ``Database``: Removed ``typedefs`` member.
* ``binplot``:
  Completely rewritten to use the new equilibrium engine. See also the new companion function ``eqplot``.
  **Breaking change**: The API for calling ``binplot`` has also been completely changed.
* ``Database``:
  ``to_file`` learned a ``groupby`` keyword argument for changing how PARAMETERs are sorted.
  Loading a TDB will now raise ``ValueError`` if the file contains duplicate FUNCTIONs.
  The TDB writer now generates output more conformant with Thermo-Calc.
* ``equilibrium``:
  Substantively rewritten for robustness and accuracy. Users will notice a difference, especially for dilute calculations.
  Unfortunately it's still a bit slow; fixing that will be a focus of the 0.3.x cycle. See :issue:`37`.
  Learned a ``output`` keyword argument for specifying additional equilibrium properties to compute.
* The ``tqdm`` library is now a dependency. It adds progress bar support to ``equilibrium``.
* ``Model``:
  Added ``constituents``, ``phase_name`` and ``site_ratios`` attributes, in analogy with ``Phase`` objects.
  This makes it easier to interact with the sublattice model without having to keep ``Database`` objects around.
  Added a ``degree_of_ordering`` (abbreviation ``DOO``) property. Only has meaning for phases with sublattice ordering.
  Added a ``curie_temperature`` (abbreviation ``TC``) property. Only nonzero for phases with magnetic ordering.
* ``calculate``:
  Learned a ``broadcast`` boolean keyword argument for turning broadcasting off. This is useful
  for computing many different system configurations in a pointwise fashion, when there's no
  obvious way of expressing the calculation as a traditional "step" or "map".
* The ``xray`` dependency was renamed to ``xarray``. The change should be transparent to users when updating.

0.2.5 (2015-12-22)
------------------

This is a minor release with new features and bug fixes.

* **Breaking change** in ``Model``: All mixing attributes have been renamed from ``MIX_{attr}`` to ``{attr}_MIX``.
* Early support for reference states has been added to the ``refstates`` module. The reference molar Gibbs energies
  of the pure elements according to the 1991 SGTE standard can be found in ``pycalphad.refstates.SGTE91``.
* ``Database`` now has file import/export support with ``to_file``, ``from_file``, ``from_string`` and ``to_string``.
  Currently TDB is the only supported format, but more can now easily be added in the future.
  The function for extending pycalphad with new formats is ``Database.register_format``.
  Loading databases with the default constructor, i.e., ``Database('file.tdb')``, will continue to work.
* Equivalence comparison support for ``Database`` and ``Model``.
  For example, if ``dbf`` is a ``Database``, ``dbf == Database.from_string(dbf.to_string(fmt='tdb'), fmt='tdb')``.
  Equivalent ``Database`` objects should always produce equivalent ``Model`` objects.
  We have tests for this, but if you find a case where this isn't true, it's a bug and can be reported on the issue tracker.
* A new sampling algorithm for equilibrium calculation, based on the scrambled Halton sequence, has been implemented.
  It should improve performance for multi-component systems once some other improvements have been finalized.
  For now, users will probably not notice a difference.
* ``Model``: Added ``CPM_MIX`` attribute for molar isobaric heat capacity of mixing.
* Many unit tests have been cleaned up and streamlined, with test coverage back up above 80%.

0.2.4 (2015-11-18)
------------------

This is a minor release with bug fixes and performance improvements.

* Optional, experimental support for numba_ has been added to ``calculate``.
  If numba>=0.22 is installed and ``calculate`` is directly called without the ``mode``
  keyword argument, a numba-optimized function will be generated for the calculation.
  You can force the old behavior with ``mode='numpy'``.
  ``equilibrium`` does not currently use this code path regardless.
* A performance improvement to how ``lower_convex_hull`` computes driving force
  gives a nice speedup when calling ``equilibrium``.
  There's still a lot of room for improvement, especially for step/map calculations.
* Piecewise-defined functions are now lazily-evaluated, meaning only the values necessary
  for the given conditions will be computed. Before, all values were always computed.
  Users will notice the biggest difference when calculating phases with the magnetic model.
* Fix a small but serious bug when running tinydb v3 with pycalphad ( :issue:`30` ).
* Fix a platform-dependent crash bug when using ``binplot`` ( :issue:`31` ).
* Support for numexpr has been removed.
* The documentation on ReadTheDocs should be building properly again ( :issue:`26` ).

.. _numba: http://numba.pydata.org/

0.2.3 (2015-11-08)
------------------

This is a minor release with bug fixes and performance improvements.

* Autograd is now a required dependency. It should be automatically installed on upgrade.
* The magnetic contribution to the energy has been improved in performance.
  For some users (mainly Fe or Ni systems), the difference will be dramatic.
* Numerical stability improvements to the energy minimizer ( :issue:`23` ).
  The minimizer now solves using exact Hessians and is generally more robust.
  ``pycalphad.core.equilibrium.MIN_STEP_LENGTH`` has been removed.
  There are still issues computing dilute compositions; these will continue to be addressed.
  Please report these numerical issues if you run into them because they are difficult to find through automated testing.
* Automated testing is now enabled for Mac OSX and Windows, as well as Linux (previously enabled).
  This should help to find tricky bugs more quickly. (Note that this runs entirely on separate
  infrastructure and is not collecting information from users.)

0.2.2 (2015-10-17)
------------------

This is a minor bugfix release.

* Numerical stability improvements to the energy minimizer ( :issue:`23` ).
  If you're still getting singular matrix errors occasionally, you can try adjusting
  the value of ``pycalphad.core.equilibrium.MIN_STEP_LENGTH`` as discussed in the issue above.
  Please report these numerical issues if you run into them because they are difficult to find through automated testing.
* Fixes for the minimizer sometimes giving type conversion errors on numpy 1.10 ( :issue:`24` ).

0.2.1 (2015-09-10)
------------------

This is a minor bugfix release.

* Composition conditions are correctly constructed when the dependent component does not come
  last in alphabetical order ( :issue:`21` ).


0.2 (2015-08-23)
----------------

This is a big release and is largely incompatible with 0.1.x.
This was necessary for the move to the new equilibrium engine.
0.2.x will be the last "alpha" version of pycalphad where APIs are broken without notice.
0.3 will begin the "beta" cycle where API stability will be enforced.

* pycalphad now depends on numpy>=1.9 and xray
* New unified equilibrium computation interface with ``equilibrium`` function.
  Features point, step and map calculation for multi-phase, multi-component problems.
  Time performance is a known issue. A typical calculation will take 3-5 minutes until it's fixed.
* ``Ellipsis`` or ``...`` can be used in the phases argument of ``equilibrium`` to mean "all phases in a Database".
* ``pycalphad.eq`` is renamed to ``pycalphad.core``
* ``energy_surf`` is now deprecated in favor of the new xray-based ``calculate``.
  It's possible to convert xray Datasets to pandas DataFrames with the ``.to_dataframe()`` function.
* The ``Equilibrium`` class has been removed without deprecation. The old engine worked unreliably.
  Use the new ``equilibrium`` routine instead.
* The ``Model`` class has been streamlined. It's now much easier to modify a ``Model`` by accessing the
  ``Model.models`` member dict. Changes to ``models`` will be reflected in ``Model.ast``, ``Model.energy``, etc.
* Adding a property attribute to a subclass of ``Model`` automatically makes it available to use in the ``output``
  keyword argument of ``calculate``. This is useful for computing properties not yet defined in ``Model``.
* Experimental support for model parameter fitting is available in the ``residuals`` module.
  It requires the unlisted dependency ``lmfit`` to import.
* BUG: tdb: Sanitize sympify input and clean up pyparsing tracebacks inside parser actions.
* BUG: Always alphabetically sort components listed in interaction parameters ( :issue:`17` ).
* ENH: V0 TDB parameter support
* ENH: Model: Symbol replacement performance improvement during initialization.
* TST: Test coverage above 80%


0.1.1.post1 (2015-04-10)
------------------------

* Fixes for automated test coverage
* Add funding acknowledgment


0.1.1 (2015-04-09)
------------------

* Single-source version support with Versioneer

0.1 (2015-04-09)
----------------

* Initial public release

.. [Sundman2015] Sundman, Lu, and Ohtani, *Computational Materials Science* 101 (2015) 127-137 `doi: 10.1016/j.commatsci.2015.01.029 <http://doi.org/10.1016/j.commatsci.2015.01.029>`_
