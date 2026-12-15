#!/bin/bash
# Build the C API module (core_capi) and the C++ program (high_throughput) with the Python of $PYTHON (default: python),
# which needs pycalphad and Cython.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
config() { $PY -c "import sysconfig; print(sysconfig.get_config_var('$1') or '')"; }
INC=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
SHARED="-shared -fPIC"
[ "$(uname)" = Darwin ] && SHARED="$SHARED -undefined dynamic_lookup"
$PY -m cython -3 --cplus core_capi.pyx -o core_capi.cpp
c++ -std=c++17 -O2 $SHARED -I"$INC" core_capi.cpp -o core_capi$(config EXT_SUFFIX)
c++ -std=c++17 -O2 -I"$INC" -I. main.cpp -L"$(config LIBDIR)" -lpython$(config LDVERSION) -Wl,-rpath,"$(config LIBDIR)" \
    -o high_throughput
echo built
