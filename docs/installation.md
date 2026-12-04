# Installation

If Conda is not installed, follow the
[official Miniforge instructions](https://github.com/conda-forge/miniforge#install)
for your platform, then open a shell where `conda` is available.

## Released packages from PyPI

With Conda available, create an environment with your preferred Python version, install the
compilers and numerical libraries, then install PyECLOUD (and optionally PyHEADTAIL for beam tracking):

```bash
conda create -n ecloud -c conda-forge python=3.13 pip
conda activate ecloud
conda install -c conda-forge c-compiler cxx-compiler fortran-compiler
conda install -c conda-forge numpy scipy matplotlib
pip install --upgrade pyheadtail
pip install --upgrade pyecloud
```

Keep the `ecloud` environment active when installing packages and running
simulations. The compilers are used when pip builds native extensions from
source. PyHEADTAIL provides the beam dynamics functionality used for coupled
PyECLOUD–PyHEADTAIL simulations.

PyECLOUD declares its Python dependencies, including the Poisson solver package
`pypic-poisson` and the sparse solver `PyKLU`, so pip installs them automatically.
The Python import
names are `PyECLOUD`, `PyHEADTAIL`, `PyPIC` and `PyKLU`.

The sparse solver of the field solver is chosen by xobjects for the context:
on CPU [PyKLU](https://pypi.org/project/PyKLU/), chosen for its speed advantage
over SciPy's SuperLU solver, with SciPy as fallback when PyKLU is not installed;
on GPU cuDSS, with the CuPy SuperLU solvers as fallback. Set `sparse_solver` in
`simulation_parameters.input` only to force a specific solver.

For later sessions, activate the existing environment with:

```bash
conda activate ecloud
```

## Optional packages

[nafflib](https://pypi.org/project/nafflib/) provides frequency analysis for
tune and footprint studies:

```bash
pip install --upgrade nafflib
```

MPI execution requires a separate MPI runtime and `mpi4py`; see
[parallel execution](tutorials/parallel.md). Local multiprocessing does not
require these MPI dependencies.

## GPU support

PyECLOUD can run on NVIDIA GPUs through [CuPy](https://cupy.dev). The GPU
kernels are compiled at run time by xobjects, so no CUDA compiler is needed.
Install CuPy and, for the cuDSS sparse solver, `nvmath-python` in the `ecloud`
environment:

```bash
conda install -c conda-forge cupy nvmath-python "cuda-version=12.*"
```

Choose a `cuda-version` supported by both your GPU and its driver. CUDA 13 no
longer supports GPUs older than the Turing generation (compute capability
below 7.5), so keep CUDA 12 for those. Without `nvmath-python`, the field
solver falls back to the CuPy SuperLU solvers.

A simulation runs on the GPU when `use_gpu = True` in
`simulation_parameters.input`, or when the environment variable
`PYECLOUD_USE_GPU=1` is set, which overrides the input file:

```bash
PYECLOUD_USE_GPU=1 python main.py
```

GPU mode supports the `BorisMultipole` tracker and the `ECLOUD` and
`perfect_absorber` secondary emission models, with all chamber types and
field solvers. Other settings are rejected with an error when the simulation
starts. Results agree with CPU runs statistically, not bit for bit, since the
random numbers are drawn on the GPU. For PyPARIS simulations, see
[GPUs](tutorials/parallel.md#gpus) in the parallel execution guide.

## Editable installation from Git

For development, use an editable installation so imports use the files in your
checkout. First prepare the environment with the same Conda commands above and
install PyHEADTAIL. Replace the final `pip install --upgrade pyecloud` command
with the following Git checkout and editable install.

With Git installed, clone the main PyECLOUD repository:

```bash
git clone https://github.com/PyCOMPLETE/PyECLOUD.git
cd PyECLOUD
pip install -e .
```

For an existing checkout, activate `ecloud`, change to the repository root (the folder
containing `pyproject.toml`), and run:

```bash
pip install -e .
```

Pip installs the build dependencies and compiles the native extensions,
including the CPU kernels. Python source changes take effect in subsequent runs
without reinstalling. Restart running Python sessions or notebook kernels to
load your changes. Rerun `pip install -e .` after changing C, Cython, or Fortran
sources, or package dependencies. Changed C kernels are still used without
reinstalling, but are then compiled at the start of every run.

To install development test dependencies as well:

```bash
pip install -e '.[tests]'
```

The documentation has its own lightweight environment; see
[Working on the documentation](documentation.md) for build and preview commands.
