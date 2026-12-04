# Parallel execution

PyPARIS supports multiprocessing on one machine and MPI across processes that
may run on multiple machines. Choose process counts to match your available
resources and simulation configuration. The
[single-bunch tutorial](single-bunch.md) gives the corresponding launch commands.

## Local multiprocessing

The `PyPARIS.multiprocexec` launcher uses Python's multiprocessing support and
does not require an MPI installation. Its process count includes the master.

## MPI environments

MPI execution requires both an MPI runtime and the Python `mpi4py` package.
For a local Conda environment, one option is:

```bash
conda activate ecloud
conda install -c conda-forge mpi4py mpich
```

On a managed cluster, follow the site's instructions for loading its MPI module
and installing a matching `mpi4py`. Use the launcher belonging to that MPI
installation; mixing a Conda MPI runtime and a cluster launcher can cause
incompatibilities. Check what your active environment selects:

```bash
which mpiexec
python -c "from mpi4py import MPI; print(MPI.Get_library_version())"
```

The scheduler may require `srun` or another launch command instead of `mpiexec`.
PyPARIS MPI execution does not require parallel HDF5.

See the [mpi4py installation guide](https://mpi4py.readthedocs.io/en/stable/install.html)
for supported installation methods.

## CPU threads

By default each simulation process runs on one CPU core. Set
`PYECLOUD_NUM_THREADS` to parallelise the particle computations of each process
over several threads with OpenMP:

```bash
PYECLOUD_NUM_THREADS=4 python main.py
```

With `auto`, the number of threads is taken from `OMP_NUM_THREADS` if it is set,
otherwise all cores available to the process are used. HTCondor sets
`OMP_NUM_THREADS` to the number of requested CPUs, so in a submit file

```text
request_cpus = 4
environment = "PYECLOUD_NUM_THREADS=auto"
```

runs each job on its four CPUs. With PyPARIS or MPI every process uses this
many threads, so keep processes times threads within the available cores.

The gain grows with the number of macroparticles; with a few thousand there
is little to share between threads. With more than one thread the kernels are
compiled when the simulation starts, and results agree with single-thread runs
statistically, not bit for bit, since the order of some summations varies.

## GPUs

PyPARIS simulations run their e-clouds on GPUs when the environment variable
`PYECLOUD_USE_GPU=1` is set. The launcher needs the variable to place the
processes on the GPUs before the e-clouds are built, so `use_gpu` in the
e-cloud input files alone is not enough and raises an error. The processes are
distributed round-robin over the GPUs visible to the job; restrict them with
`CUDA_VISIBLE_DEVICES`.

When several processes share a GPU, the
[CUDA Multi-Process Service](https://docs.nvidia.com/deploy/mps/) (MPS) lets
their kernels run concurrently. `PyPARIS.multiprocexec` starts a private MPS
daemon for the run and stops it at the end; pass `--nomps` to run without it.
If MPS cannot be started, PyPARIS prints a warning and runs without it:

```bash
PYECLOUD_USE_GPU=1 python -m PyPARIS.multiprocexec -n 8 sim_class=PyPARIS_sim_class.Simulation.Simulation
```

MPI launchers do not start MPS. To use it, start one daemon per node before
the run and stop it afterwards, for example:

```bash
MPS_DIR=$(mktemp -d)
export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
nvidia-cuda-mps-control -d
PYECLOUD_USE_GPU=1 mpiexec -n 8 python -m PyPARIS.withmpi sim_class=PyPARIS_sim_class.Simulation.Simulation
echo quit | nvidia-cuda-mps-control
```

Keep the pipe directory on a short, node-local path: it holds Unix sockets,
whose paths are limited to about 100 characters. To choose the GPUs, set
`CUDA_VISIBLE_DEVICES` when starting the daemon, not for the run: processes
using MPS see only the daemon's GPUs, and their own `CUDA_VISIBLE_DEVICES`
would be interpreted relative to those.

On a cluster, check whether the scheduler already provides MPS. If
`CUDA_MPS_PIPE_DIRECTORY` is set when `multiprocexec` starts, it uses that
daemon instead of starting its own.
