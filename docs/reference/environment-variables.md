# Environment variables

Environment variables are read when a simulation starts. Set them for a single
run by prefixing the command, for example `PYECLOUD_USE_GPU=1 python main.py`,
or with `export` for the whole shell session.

## PyECLOUD

```{list-table}
:header-rows: 1
:widths: 35 65

* - Variable
  - Description
* - `PYECLOUD_USE_GPU`
  - `1` runs the simulation on the GPU and any other value on the CPU, overriding `use_gpu` in
    the input files. If unset, `use_gpu` decides. PyPARIS uses only this variable
    (see [GPUs](../tutorials/parallel.md#gpus)).
* - `PYECLOUD_NUM_THREADS`
  - Number of CPU threads per process, or `auto` for the value of `OMP_NUM_THREADS` if set,
    else all available cores. Unset means one thread. Ignored on the GPU
    (see [CPU threads](../tutorials/parallel.md#cpu-threads)).
```

## CUDA

```{list-table}
:header-rows: 1
:widths: 35 65

* - Variable
  - Description
* - `CUDA_VISIBLE_DEVICES`
  - GPUs available to the run, e.g. `0,2`. PyPARIS distributes its processes over them.
* - `CUDA_MPS_PIPE_DIRECTORY`
  - Directory of a running CUDA MPS daemon. When it is set, `PyPARIS.multiprocexec` uses that
    daemon instead of starting its own.
```

## Xsuite settings

PyECLOUD and PyPIC compile their CPU and GPU kernels with
[xobjects](https://github.com/xsuite/xobjects), so the Xsuite settings apply to
them as well. Some useful ones:

```{list-table}
:header-rows: 1
:widths: 35 65

* - Variable
  - Description
* - `XSUITE_PRINT_MODE`
  - `suppress` silences xobjects messages, such as those printed while compiling kernels.
* - `XSUITE_FORCE_KERNEL_COMPILATION`
  - `1` compiles the CPU kernels at run time instead of using those compiled at installation.
* - `XSUITE_CFFI_KEEP_BUILD_FILES`
  - `1` keeps the generated sources of the CPU kernels, for debugging.
* - `XSUITE_CUDA_COMPUTE_CAPABILITY`
  - Compute capability to compile the GPU kernels for, e.g. `80`. By default the one of the
    active GPU.
```

The full list, with the equivalent Python settings, is shown by
`python -c "import xobjects; help(xobjects.settings)"`.
