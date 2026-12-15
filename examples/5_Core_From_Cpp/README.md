# pycalphad's core from a C++ program

`main.cpp` embeds the Python runtime and runs the high-throughput loop of `3_High_Throughput_Analysis` (COST507,
Al-Mg-Si-Cu, 35 compositions at 3 temperatures) through a C API. `core_capi.pyx` defines the API as `cdef public api`
functions. `core_setup` makes the phase records and the grid once. `core_equilibria` solves the compositions of one
temperature with `global_equilibria` and writes GM and the chemical potentials into arrays of the C++ program.

```bash
./build.sh   # Cython and a C++ compiler; PYTHON=/path/to/python if `python` is not the one with pycalphad
./run.sh
```
