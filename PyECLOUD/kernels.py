# copyright ################################# #
# This file is part of the PyECLOUD Package.  #
# Copyright (c) CERN, 2011.                   #
# ########################################### #

"""Compiled kernels of PyECLOUD.

The kernels are written once in C (headers/) and compiled by xobjects for the
context of the simulation (CPU or GPU) on first use. The CPU kernels are also
compiled at installation, and that module is loaded instead when it matches the
current sources. The functions below have the interfaces of the Fortran/Cython
routines they replace, plus the context.
"""

import hashlib
from pathlib import Path
import sysconfig

import xobjects as xo

# Passed as files (not #include lines) so that the source text, and with it the
# CuPy kernel cache key, changes whenever a header changes
_sources = [Path(__file__).parent / 'headers' / name
            for name in ('boris.h', 'histograms.h', 'geom_impact_poly.h')]


_kernels = {
    "boris_step_multipole": xo.Kernel(
        args=[
            xo.Arg(xo.Int64, name="N_mp"),
            xo.Arg(xo.Int64, name="N_sub_steps"),
            xo.Arg(xo.Float64, name="Dtt"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="B_field"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="B_skew"),
            xo.Arg(xo.Int64, name="N_multipoles"),
            xo.Arg(xo.Float64, pointer=True, name="xn1"),
            xo.Arg(xo.Float64, pointer=True, name="yn1"),
            xo.Arg(xo.Float64, pointer=True, name="zn1"),
            xo.Arg(xo.Float64, pointer=True, name="vxn1"),
            xo.Arg(xo.Float64, pointer=True, name="vyn1"),
            xo.Arg(xo.Float64, pointer=True, name="vzn1"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Ex_n"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Ey_n"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Bx_n_custom"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="By_n_custom"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Bz_n_custom"),
            xo.Arg(xo.Int64, name="custom_B"),
            xo.Arg(xo.Float64, name="charge"),
            xo.Arg(xo.Float64, name="mass"),
        ],
        n_threads="N_mp",
    ),
    "compute_hist": xo.Kernel(
        args=[
            xo.Arg(xo.Int64, name="N_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="wei_mp"),
            xo.Arg(xo.Float64, name="bias_x"),
            xo.Arg(xo.Float64, name="Dx"),
            xo.Arg(xo.Int64, name="Nxg"),
            xo.Arg(xo.Float64, pointer=True, name="hist"),
        ],
        n_threads="N_mp",
    ),
    "impact_hists": xo.Kernel(
        args=[
            xo.Arg(xo.Int64, name="N_imp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="nel"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="E_eV"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="costheta"),
            xo.Arg(xo.Int64, pointer=True, const=True, name="i_seg"),
            xo.Arg(xo.Float64, name="bias_x"),
            xo.Arg(xo.Float64, name="Dx"),
            xo.Arg(xo.Int64, name="Nxg"),
            xo.Arg(xo.Float64, name="scrub_en_th"),
            xo.Arg(xo.Float64, pointer=True, name="nel_hist"),
            xo.Arg(xo.Float64, pointer=True, name="nel_hist_scrub"),
            xo.Arg(xo.Float64, pointer=True, name="energ_hist"),
            xo.Arg(xo.Float64, name="DEn"),
            xo.Arg(xo.Float64, name="En_hist_max"),
            xo.Arg(xo.Int64, name="N_En"),
            xo.Arg(xo.Float64, pointer=True, name="En_hist"),
            xo.Arg(xo.Float64, name="cos_width"),
            xo.Arg(xo.Int64, name="N_cos"),
            xo.Arg(xo.Float64, pointer=True, name="cos_hist"),
            xo.Arg(xo.Int64, name="N_seg"),
            xo.Arg(xo.Float64, pointer=True, name="nel_seg"),
            xo.Arg(xo.Float64, pointer=True, name="energ_seg"),
        ],
        n_threads="N_imp",
    ),
    "emission_hists": xo.Kernel(
        args=[
            xo.Arg(xo.Int64, name="N_emit"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="nel"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="E_eV"),
            xo.Arg(xo.Int64, pointer=True, const=True, name="i_seg"),
            xo.Arg(xo.Float64, name="bias_x"),
            xo.Arg(xo.Float64, name="Dx"),
            xo.Arg(xo.Int64, name="Nxg"),
            xo.Arg(xo.Float64, pointer=True, name="energ_hist"),
            xo.Arg(xo.Int64, name="N_seg"),
            xo.Arg(xo.Float64, pointer=True, name="energ_seg"),
            xo.Arg(xo.Float64, pointer=True, name="nel_emit_seg"),
        ],
        n_threads="N_emit",
    ),
    "is_outside_convex": xo.Kernel(
        args=[
            xo.Arg(xo.Int64, name="N_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="y_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Vx"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Vy"),
            xo.Arg(xo.Float64, name="cx"),
            xo.Arg(xo.Float64, name="cy"),
            xo.Arg(xo.Int64, name="N_edg"),
            xo.Arg(xo.Int8, pointer=True, name="flag_outside"),
        ],
        n_threads="N_mp",
    ),
    "is_outside_nonconvex": xo.Kernel(
        args=[
            xo.Arg(xo.Int64, name="N_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="y_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Vx"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Vy"),
            xo.Arg(xo.Float64, name="cx"),
            xo.Arg(xo.Float64, name="cy"),
            xo.Arg(xo.Int64, name="N_edg"),
            xo.Arg(xo.Int8, pointer=True, name="flag_outside"),
        ],
        n_threads="N_mp",
    ),
    "impact_point_and_normal": xo.Kernel(
        args=[
            xo.Arg(xo.Int64, name="N_impacts"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x_in"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="y_in"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x_out"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="y_out"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Vx"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Vy"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Nx"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="Ny"),
            xo.Arg(xo.Int64, name="N_edg"),
            xo.Arg(xo.Float64, name="resc_fac"),
            xo.Arg(xo.Float64, pointer=True, name="x_int"),
            xo.Arg(xo.Float64, pointer=True, name="y_int"),
            xo.Arg(xo.Float64, pointer=True, name="Nx_int"),
            xo.Arg(xo.Float64, pointer=True, name="Ny_int"),
            xo.Arg(xo.Int64, pointer=True, name="i_found"),
        ],
        n_threads="N_impacts",
    ),
}


def prebuilt_module_name(openmp=False):
    """Name of the serial or OpenMP CPU kernel module compiled at installation. It contains a
    hash of the sources, the xobjects headers they include and the kernel signatures, so a stale
    module is never loaded."""
    sha = hashlib.sha256()
    for source in _sources + sorted((Path(xo.__file__).parent / 'headers').glob('*.h')):
        sha.update(source.read_bytes())
    for name, kernel in _kernels.items():
        sha.update(repr((name, [(a.atype.__name__, a.pointer, a.const, a.name) for a in kernel.args])).encode())
    return ('pyecloud_kernels_omp_' if openmp else 'pyecloud_kernels_cpu_') + sha.hexdigest()[:16]


def build_prebuilt_kernels(directory, openmp=False):
    """Compile the serial or OpenMP CPU kernels into `directory` (called by setup.py at installation)."""
    xo.ContextCpu(omp_num_threads='auto' if openmp else 0).build_kernels(
        _kernels, module_name=prebuilt_module_name(openmp), containing_dir=directory, sources=_sources)


def get_kernels(context):
    """Kernels compiled for `context` (on the first call; prebuilt for CPU contexts)."""
    if 'boris_step_multipole' not in context.kernels:
        module_name = prebuilt_module_name(getattr(context, 'openmp_enabled', False))
        here = Path(__file__).parent
        if (isinstance(context, xo.ContextCpu) and not xo.settings.force_kernel_compilation
                and (here / (module_name + sysconfig.get_config_var('EXT_SUFFIX'))).exists()):
            try:
                context.kernels.update(context.kernels_from_file(module_name, _kernels, containing_dir=here))
            except ImportError:  # e.g. its OpenMP library moved with the environment
                pass
        if 'boris_step_multipole' not in context.kernels:
            context.add_kernels(sources=_sources, kernels=_kernels)
    return context.kernels


def boris_step_multipole(N_sub_steps, Dtt, B_field, B_skew, xn1, yn1, zn1, vxn1, vyn1, vzn1,
                         Ex_n, Ey_n, Bx_n, By_n, Bz_n, custom_B, charge, mass, context=xo.context_default):
    if len(xn1) > 0:
        get_kernels(context).boris_step_multipole(
            N_mp=len(xn1), N_sub_steps=N_sub_steps, Dtt=Dtt, B_field=B_field, B_skew=B_skew, N_multipoles=len(B_field),
            xn1=xn1, yn1=yn1, zn1=zn1, vxn1=vxn1, vyn1=vyn1, vzn1=vzn1, Ex_n=Ex_n, Ey_n=Ey_n,
            Bx_n_custom=Bx_n, By_n_custom=By_n, Bz_n_custom=Bz_n, custom_B=custom_B, charge=charge, mass=mass)


def compute_hist(x_mp, wei_mp, bias_x, Dx, hist, context=xo.context_default):
    if len(x_mp) > 0:
        get_kernels(context).compute_hist(N_mp=len(x_mp), x_mp=x_mp, wei_mp=wei_mp, bias_x=bias_x, Dx=Dx,
                                          Nxg=len(hist), hist=hist)


def is_outside(x_mp, y_mp, Vx, Vy, cx, cy, N_edg, convex, context=xo.context_default):
    flag_outside = context.zeros(len(x_mp), dtype='int8')
    if len(x_mp) > 0:
        kernel = get_kernels(context).is_outside_convex if convex else get_kernels(context).is_outside_nonconvex
        kernel(N_mp=len(x_mp), x_mp=x_mp, y_mp=y_mp, Vx=Vx, Vy=Vy, cx=cx, cy=cy, N_edg=N_edg, flag_outside=flag_outside)
    return flag_outside.view(bool)


def impact_point_and_normal(x_in, y_in, z_in, x_out, y_out, z_out, Vx, Vy, Nx, Ny, N_edg, resc_fac,
                            context=xo.context_default):
    N_impacts = len(x_in)
    x_int, y_int, z_int, Nx_int, Ny_int = (context.zeros(N_impacts) for _ in range(5))
    i_found = context.zeros(N_impacts, dtype='int64')
    if N_impacts > 0:
        get_kernels(context).impact_point_and_normal(
            N_impacts=N_impacts, x_in=x_in, y_in=y_in, x_out=x_out, y_out=y_out, Vx=Vx, Vy=Vy, Nx=Nx, Ny=Ny,
            N_edg=N_edg, resc_fac=resc_fac, x_int=x_int, y_int=y_int, Nx_int=Nx_int, Ny_int=Ny_int, i_found=i_found)
    return x_int, y_int, z_int, Nx_int, Ny_int, i_found
