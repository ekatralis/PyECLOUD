# copyright ################################# #
# This file is part of the PyECLOUD Package.  #
# Copyright (c) CERN, 2011.                   #
# ########################################### #

"""Compiled kernels of PyECLOUD.

The kernels are written once in C (headers/) and compiled by xobjects for the
context of the simulation (CPU or GPU) on first use. The functions below have
the interfaces of the Fortran/Cython routines they replace, plus the context.
"""

from pathlib import Path

import xobjects as xo

_sources = [Path(__file__).parent / 'headers' / name for name in ('boris.h', 'histograms.h', 'geom_impact_poly.h')]


def _scalars(ctype, *names):
    return [xo.Arg(ctype, name=name) for name in names]


def _arrays(ctype, *names, const=True):
    return [xo.Arg(ctype, pointer=True, const=const, name=name) for name in names]


_I, _D = xo.Int64, xo.Float64
_is_outside_args = (_scalars(_I, 'N_mp') + _arrays(_D, 'x_mp', 'y_mp', 'Vx', 'Vy') + _scalars(_D, 'cx', 'cy')
                    + _scalars(_I, 'N_edg') + _arrays(xo.Int8, 'flag_outside', const=False))
_kernels = {
    'boris_step_multipole': xo.Kernel(
        args=_scalars(_I, 'N_mp', 'N_sub_steps') + _scalars(_D, 'Dtt') + _arrays(_D, 'B_field', 'B_skew')
        + _scalars(_I, 'N_multipoles') + _arrays(_D, 'xn1', 'yn1', 'zn1', 'vxn1', 'vyn1', 'vzn1', const=False)
        + _arrays(_D, 'Ex_n', 'Ey_n', 'Bx_n_custom', 'By_n_custom', 'Bz_n_custom')
        + _scalars(_I, 'custom_B') + _scalars(_D, 'charge', 'mass'),
        n_threads='N_mp'),
    'compute_hist': xo.Kernel(
        args=_scalars(_I, 'N_mp') + _arrays(_D, 'x_mp', 'wei_mp') + _scalars(_D, 'bias_x', 'Dx')
        + _scalars(_I, 'Nxg') + _arrays(_D, 'hist', const=False),
        n_threads='N_mp'),
    'update_seg_impact': xo.Kernel(
        args=_scalars(_I, 'N_mp') + _arrays(_I, 'i_seg_mp') + _arrays(_D, 'wei_mp') + _scalars(_I, 'N_seg')
        + _arrays(_D, 'hist', const=False),
        n_threads='N_mp'),
    'is_outside_convex': xo.Kernel(args=_is_outside_args, n_threads='N_mp'),
    'is_outside_nonconvex': xo.Kernel(args=_is_outside_args, n_threads='N_mp'),
    'impact_point_and_normal': xo.Kernel(
        args=_scalars(_I, 'N_impacts') + _arrays(_D, 'x_in', 'y_in', 'x_out', 'y_out', 'Vx', 'Vy', 'Nx', 'Ny')
        + _scalars(_I, 'N_edg') + _scalars(_D, 'resc_fac')
        + _arrays(_D, 'x_int', 'y_int', 'Nx_int', 'Ny_int', const=False) + _arrays(_I, 'i_found', const=False),
        n_threads='N_impacts'),
}


def get_kernels(context):
    """Kernels compiled for `context` (compiled on the first call)."""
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


def update_seg_impact(i_seg_mp, wei_mp, hist, context=xo.context_default):
    if len(i_seg_mp) > 0:
        get_kernels(context).update_seg_impact(N_mp=len(i_seg_mp), i_seg_mp=i_seg_mp, wei_mp=wei_mp,
                                               N_seg=len(hist), hist=hist)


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
