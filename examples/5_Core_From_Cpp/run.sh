#!/bin/bash
# Run the C++ program on COST507.tdb of pycalphad's tests, with the packages of $PYTHON (default: python) and this folder
# on the Python path of the embedded runtime.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
SITE=$($PY -c 'import site; print(site.getsitepackages()[0])')
DATABASE=$($PY -c 'from importlib.resources import files; print(files("pycalphad.tests.databases") / "COST507.tdb")')
PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}:$SITE ./high_throughput "${1:-$DATABASE}"
