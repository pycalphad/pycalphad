Calphad Databases
=================

Calphad database files contain model parameters for Gibbs energy and thermophysical properties of indvididual phases.
They are commonly stored and distributed in the following formats:

- Thermodynamic DataBase (``.tdb``) format (most common for open databases)
- ChemSage (``.dat``) format
- Commercial encrypted databases (not able to be read by PyCalphad)
- Emerging XML-based formats (`PyCalphad-XML <https://github.com/pycalphad/pycalphad-xml>`_, `XTDB <https://doi.org/10.1016/j.calphad.2025.102849>`_, `ThermML <https://github.com/flotang-gtt/ThermML>`_)

PyCalphad natively has ability parse databases saved with the file extension ``.tdb`` or ``.dat``.
It can be extended via a plugin system to understand other formats (see `PyCalphad-XML <https://github.com/pycalphad/pycalphad-xml>`_, which is deployed as a plugin that allows PyCalphad to understand the ``.xml`` extension).
These files are read by PyCalphad by importing and creating an instance of the ``Database`` class:

.. code-block:: python

   from pycalphad import Database
   db = Database("path/to/database.tdb")

ChemSage MQMQA calculation and export
-------------------------------------

SUBG and SUBQ models retain the elemental stoichiometry of the ChemSage pair
records. Element amounts and reference energies use the same anion-charge and
coordination weights. SUBQ interpolation counts each unordered quadruplet
once, and ternary interpolation overrides are retained.

An imported DAT can be exported with its original layout. Supported edits
include MQMG and MQMX energy coefficients, MQMZ coordination numbers, and
zeta values. Energy edits must fit the existing coefficient bases and
temperature intervals. A SUBG phase must retain one common zeta. Unsupported
edits raise an error before overwriting an existing destination.

.. code-block:: python

   from pycalphad import Database, variables as v

   db = Database("slag.dat")
   term = next(p for p in db._parameters if p["parameter_type"] == "MQMX")
   db._parameters.update(
       {"parameter": term["parameter"] + 2000 + v.T / 10},
       doc_ids=[term.doc_id],
   )
   db.to_file("slag-edited.dat", fmt="dat")
   reloaded = Database("slag-edited.dat")

``preserve_source=False`` generates legacy DAT records from supported MQMQA
models and their supported stoichiometric, CEF, or QKTO companion phases.
Atomic masses and complete endmember data must be supplied. Imported files
with named or inline H-S-Cp functions also retain their original format.
Regeneration rejects active interpolation overrides, companion-phase names
with a molar-basis suffix, and explicit lower temperature bounds other than
0.01 K. Use source-preserving export where those records are supported.
Named functions are exposed in ``Database.symbols``; supported edits preserve
the existing heat-capacity powers, interval boundaries, and continuity of the
Gibbs-energy and entropy changes.

The SUBQ quadruplet entropy uses weighted pair fractions by default when zeta
is nonuniform. Imported FactSage ``L F`` function-format files select the
ordinary-pair-fraction variant observed in the FactSage 8.3 CAS checkpoints.
This format-based selection is a compatibility assumption requiring further
review; it does not establish a universal distinction between FactSage
versions. Export that variant using its source layout.

Direct-model regressions use explicit quadruplet populations, including
recorded Thermochimica states. Their reference tool and state are identified
in the tests. Those checks and DAT round trips are separate from equilibrium
solver tests and from independent FactSage validation. In particular, the
Bragg-Williams B expression needs comparison against FactSage at common
quadruplet populations before its general correctness is established.


Obtaining Calphad Databases
---------------------------

It is increasingly common (and required by some journals) for authors to publish their database files in Calphad assessment papers.
In the case they are not published, they can usually be constructed by hand from tables of model parameters in the assessment papers.

Many database files have been indexed and made availale through various community efforts (in no particular order):

- The `TDBDB <https://avdwgroup.engin.brown.edu/>`_ can be used to search for TDB included with publications
- `NIMS <https://cpddb.nims.go.jp>`_ (registration required) provides a collection of binary and ternary databases
- `NIST Materials Data <https://materialsdata.nist.gov/handle/11256/8>`_ repository contains databases deposited by authors
- `NIST solder database <https://www.metallurgy.nist.gov/phase/solder/solder.html>`_
- `Innomat AB <https://www.innomat.se/thermodynamic-databases/>`_ provide several multi-component databases
- `MatCalc <https://www.matcalc.at/index.php/databases/open-databases>`_ provide several multi-component databases
- `LibreCalphad <https://github.com/mfrichtl/librecalphad>`_ maintained by Matt Frichtl contains a multi-component steel database
- `PhaseDiagrams.org <https://phasediagrams.org>`_ provides a browsable set of binary assessments, mostly populated by the `SGTE binary collection by Bengt Hallstedt <https://doi.org/10.1016/j.calphad.2025.102833>`_.


If you would like to perform your own Calphad assessments using PyCalphad, check out `ESPEI <https://espei.org/>`_!
