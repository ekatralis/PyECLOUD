# copyright ################################# #
# This file is part of the PyECLOUD Package.  #
# Copyright (c) CERN, 2011.                   #
# ########################################### #

import cupy as cp

_boris_kernel = cp.RawKernel(r'''
extern "C" __global__
void boris_kernel_f64(
    const int     N_sub_steps,
    const int     N_multipoles,
    const double  half_qm_dt,
    const double  Dtt,
    const double* __restrict__ B_field,
    const double* __restrict__ B_skew,
    double*       __restrict__ xn1,
    double*       __restrict__ yn1,
    double*       __restrict__ zn1,
    double*       __restrict__ vxn1,
    double*       __restrict__ vyn1,
    double*       __restrict__ vzn1,
    const double* __restrict__ Ex_n,
    const double* __restrict__ Ey_n,
    const double* __restrict__ Bx_n_custom,
    const double* __restrict__ By_n_custom,
    const double* __restrict__ Bz_n_custom,
    const int     custom_B,
    const int     N_mp)
{
    int p = blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= N_mp) return;

    double Ex_np = Ex_n[p];
    double Ey_np = Ey_n[p];

    double x  = xn1[p];
    double y  = yn1[p];
    double z  = zn1[p];
    double vx = vxn1[p];
    double vy = vyn1[p];
    double vz = vzn1[p];

    for (int isub = 0; isub < N_sub_steps; ++isub) {
        double By_n = (N_multipoles > 0) ? B_field[0] : 0.0;
        double Bx_n = (N_multipoles > 0) ? B_skew[0]  : 0.0;
        double Bz_n = 0.0;

        double rexy = 1.0;
        double imxy = 0.0;

        for (int order = 1; order < N_multipoles; ++order) {
            double rexy0 = rexy;
            rexy = rexy0 * x - imxy * y;
            imxy = imxy * x + rexy0 * y;

            By_n += B_field[order] * rexy - B_skew[order] * imxy;
            Bx_n += B_field[order] * imxy + B_skew[order] * rexy;
        }

        if (custom_B) {
            Bx_n += Bx_n_custom[p];
            By_n += By_n_custom[p];
            Bz_n += Bz_n_custom[p];
        }

        double tBx  = half_qm_dt * Bx_n;
        double tBy  = half_qm_dt * By_n;
        double tBz  = half_qm_dt * Bz_n;
        double tBsq = tBx*tBx + tBy*tBy + tBz*tBz;
        double inv  = 1.0 / (1.0 + tBsq);
        double sBx  = 2.0 * tBx * inv;
        double sBy  = 2.0 * tBy * inv;
        double sBz  = 2.0 * tBz * inv;

        double vx_min = vx + half_qm_dt * Ex_np;
        double vy_min = vy + half_qm_dt * Ey_np;
        double vz_min = vz;

        double vx_prime =  vy_min*tBz - vz_min*tBy + vx_min;
        double vy_prime =  vz_min*tBx - vx_min*tBz + vy_min;
        double vz_prime =  vx_min*tBy - vy_min*tBx + vz_min;

        double vx_plus =  vy_prime*sBz - vz_prime*sBy + vx_min;
        double vy_plus =  vz_prime*sBx - vx_prime*sBz + vy_min;
        double vz_plus =  vx_prime*sBy - vy_prime*sBx + vz_min;

        vx = vx_plus + half_qm_dt * Ex_np;
        vy = vy_plus + half_qm_dt * Ey_np;
        vz = vz_plus;

        x += vx * Dtt;
        y += vy * Dtt;
        z += vz * Dtt;
    }

    xn1[p]  = x;   yn1[p]  = y;   zn1[p]  = z;
    vxn1[p] = vx;  vyn1[p] = vy;  vzn1[p] = vz;
}
''', 'boris_kernel_f64', options=('--std=c++11',))


def boris_step_multipole(N_sub_steps, Dtt, B_field, B_skew, xn1, yn1, zn1, vxn1, vyn1, vzn1,
                         Ex_n, Ey_n, Bx_n_custom, By_n_custom, Bz_n_custom, custom_B, charge, mass):
    """CUDA version of boris_cython.boris_step_multipole (one thread per particle,
    arrays updated in place)."""
    N_mp = len(xn1)
    threads_per_block = 256
    _boris_kernel(((N_mp + threads_per_block - 1) // threads_per_block,), (threads_per_block,),
                  (cp.int32(N_sub_steps), cp.int32(len(B_field)), cp.float64(0.5 * (charge / mass) * Dtt), cp.float64(Dtt),
                   B_field, B_skew, xn1, yn1, zn1, vxn1, vyn1, vzn1, Ex_n, Ey_n,
                   Bx_n_custom, By_n_custom, Bz_n_custom, cp.int32(custom_B), cp.int32(N_mp)))
