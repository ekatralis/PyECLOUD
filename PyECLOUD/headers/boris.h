// copyright ################################# //
// This file is part of the PyECLOUD Package.  //
// Copyright (c) CERN, 2011.                   //
// ########################################### //

#ifndef PYECLOUD_BORIS_H
#define PYECLOUD_BORIS_H

#include "xobjects/headers/common.h"


// Boris pusher in a multipole magnetic field (plus optional custom field),
// N_sub_steps substeps of length Dtt. Arrays are updated in place.
GPUKERN void boris_step_multipole(
    const int64_t N_mp, const int64_t N_sub_steps, const double Dtt,
    GPUGLMEM const double* B_field, GPUGLMEM const double* B_skew, const int64_t N_multipoles,
    GPUGLMEM double* xn1, GPUGLMEM double* yn1, GPUGLMEM double* zn1,
    GPUGLMEM double* vxn1, GPUGLMEM double* vyn1, GPUGLMEM double* vzn1,
    GPUGLMEM const double* Ex_n, GPUGLMEM const double* Ey_n,
    GPUGLMEM const double* Bx_n_custom, GPUGLMEM const double* By_n_custom, GPUGLMEM const double* Bz_n_custom,
    const int64_t custom_B, const double charge, const double mass)
{
    const double qm = charge / mass;

    VECTORIZE_OVER(p, N_mp);
        const double Ex_np = Ex_n[p];
        const double Ey_np = Ey_n[p];

        double vxn1p = vxn1[p];
        double vyn1p = vyn1[p];
        double vzn1p = vzn1[p];

        double xn1p = xn1[p];
        double yn1p = yn1[p];
        double zn1p = zn1[p];

        for (int64_t isub = 0; isub < N_sub_steps; isub++) {
            double rexy = 1.;
            double imxy = 0.;
            double By_n = B_field[0];
            double Bx_n = B_skew[0];
            double Bz_n = 0.;

            for (int64_t order = 1; order < N_multipoles; order++) {
                // rexy, imxy are the real and imaginary parts of (x + iy)^(n-1)
                const double rexy_0 = rexy;
                rexy = rexy_0 * xn1p - imxy * yn1p;
                imxy = imxy * xn1p + rexy_0 * yn1p;

                // Bx + iBy = sum[(k + ik')(x + iy)^(n-1)], with k, k' the (skew) strengths
                By_n += (B_field[order] * rexy - B_skew[order] * imxy);
                Bx_n += (B_field[order] * imxy + B_skew[order] * rexy);
            }

            if (custom_B) {
                Bx_n += Bx_n_custom[p];
                By_n += By_n_custom[p];
                Bz_n += Bz_n_custom[p];
            }

            const double tBx = 0.5 * qm * Dtt * Bx_n;
            const double tBy = 0.5 * qm * Dtt * By_n;
            const double tBz = 0.5 * qm * Dtt * Bz_n;
            const double tBsq = tBx * tBx + tBy * tBy + tBz * tBz;

            const double sBx = 2. * tBx / (1. + tBsq);
            const double sBy = 2. * tBy / (1. + tBsq);
            const double sBz = 2. * tBz / (1. + tBsq);

            const double vx_min = vxn1p + 0.5 * qm * Ex_np * Dtt;
            const double vy_min = vyn1p + 0.5 * qm * Ey_np * Dtt;
            const double vz_min = vzn1p;

            // v_prime = v_min + cross(v_min, tB)
            const double vx_prime = vy_min * tBz - vz_min * tBy + vx_min;
            const double vy_prime = vz_min * tBx - vx_min * tBz + vy_min;
            const double vz_prime = vx_min * tBy - vy_min * tBx + vz_min;

            // v_plus = v_min + cross(v_prime, sB)
            const double vx_plus = vy_prime * sBz - vz_prime * sBy + vx_min;
            const double vy_plus = vz_prime * sBx - vx_prime * sBz + vy_min;
            const double vz_plus = vx_prime * sBy - vy_prime * sBx + vz_min;

            vxn1p = vx_plus + 0.5 * qm * Ex_np * Dtt;
            vyn1p = vy_plus + 0.5 * qm * Ey_np * Dtt;
            vzn1p = vz_plus;

            xn1p = xn1p + vxn1p * Dtt;
            yn1p = yn1p + vyn1p * Dtt;
            zn1p = zn1p + vzn1p * Dtt;
        }

        xn1[p] = xn1p;
        yn1[p] = yn1p;
        zn1[p] = zn1p;

        vxn1[p] = vxn1p;
        vyn1[p] = vyn1p;
        vzn1[p] = vzn1p;
    END_VECTORIZE;
}

#endif // PYECLOUD_BORIS_H
