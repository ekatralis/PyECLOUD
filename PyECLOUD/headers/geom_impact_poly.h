// copyright ################################# //
// This file is part of the PyECLOUD Package.  //
// Copyright (c) CERN, 2011.                   //
// ########################################### //

// Polygonal chamber: inside/outside tests and backtracking of the impact point.
// The polygon has N_edg vertices; Vx, Vy have N_edg + 1 entries (closed polygon)
// and Nx, Ny are the edge normals.

#ifndef PYECLOUD_GEOM_IMPACT_POLY_H
#define PYECLOUD_GEOM_IMPACT_POLY_H

#include "xobjects/headers/common.h"


GPUFUN int8_t is_inside_inscribed_ellipse(const double x, const double y, const double cx, const double cy)
{
    return ((x / cx) * (x / cx) + (y / cy) * (y / cy)) <= 1.;
}


GPUKERN void is_outside_convex(
    const int64_t N_mp, GPUGLMEM const double* x_mp, GPUGLMEM const double* y_mp,
    GPUGLMEM const double* Vx, GPUGLMEM const double* Vy, const double cx, const double cy,
    const int64_t N_edg, GPUGLMEM int8_t* flag_outside)
{
    VECTORIZE_OVER(i_mp, N_mp);
        const double x = x_mp[i_mp];
        const double y = y_mp[i_mp];
        int8_t inside = is_inside_inscribed_ellipse(x, y, cx, cy);

        // Inside a convex polygon: on the inner side of all the edges
        if (!inside) {
            inside = 1;
            for (int64_t ii = 0; inside && ii < N_edg; ii++) {
                inside = ((y - Vy[ii]) * (Vx[ii + 1] - Vx[ii]) - (x - Vx[ii]) * (Vy[ii + 1] - Vy[ii])) > 0.;
            }
        }
        flag_outside[i_mp] = !inside;
    END_VECTORIZE;
}


GPUKERN void is_outside_nonconvex(
    const int64_t N_mp, GPUGLMEM const double* x_mp, GPUGLMEM const double* y_mp,
    GPUGLMEM const double* Vx, GPUGLMEM const double* Vy, const double cx, const double cy,
    const int64_t N_edg, GPUGLMEM int8_t* flag_outside)
{
    VECTORIZE_OVER(i_mp, N_mp);
        const double x = x_mp[i_mp];
        const double y = y_mp[i_mp];
        int8_t inside = is_inside_inscribed_ellipse(x, y, cx, cy);

        // Ray casting: count the edges crossed by a horizontal ray
        if (!inside) {
            for (int64_t ii = 0, jj = N_edg - 1; ii < N_edg; jj = ii++) {
                if ((Vy[ii] > y) != (Vy[jj] > y)) {
                    if (x < (Vx[jj] - Vx[ii]) * (y - Vy[ii]) / (Vy[jj] - Vy[ii]) + Vx[ii]) {
                        inside = !inside;
                    }
                }
            }
        }
        flag_outside[i_mp] = !inside;
    END_VECTORIZE;
}


// Intersection of the segments (x_in, y_in) -> (x_out, y_out) with the chamber (the
// closest crossed edge), moved back towards the inside by resc_fac, with the normal of
// the crossed edge. If no edge is found, the point is moved back by resc_fac from
// (x_out, y_out), with a zero normal and i_found = 0 as in the original implementation.
GPUKERN void impact_point_and_normal(
    const int64_t N_impacts,
    GPUGLMEM const double* x_in, GPUGLMEM const double* y_in,
    GPUGLMEM const double* x_out, GPUGLMEM const double* y_out,
    GPUGLMEM const double* Vx, GPUGLMEM const double* Vy,
    GPUGLMEM const double* Nx, GPUGLMEM const double* Ny,
    const int64_t N_edg, const double resc_fac,
    GPUGLMEM double* x_int, GPUGLMEM double* y_int,
    GPUGLMEM double* Nx_int, GPUGLMEM double* Ny_int, GPUGLMEM int64_t* i_found)
{
    VECTORIZE_OVER(i_imp, N_impacts);
        const double x_in_curr = x_in[i_imp];
        const double y_in_curr = y_in[i_imp];
        const double x_out_curr = x_out[i_imp];
        const double y_out_curr = y_out[i_imp];
        double t_min_curr = 1.;
        int64_t i_found_curr = -1;

        for (int64_t ii = 0; ii < N_edg; ii++) {
            const double den = ((y_out_curr - y_in_curr) * (Vx[ii + 1] - Vx[ii]) + (x_in_curr - x_out_curr) * (Vy[ii + 1] - Vy[ii]));
            // den == 0: segment parallel to the edge, no intersection
            // (overlapping the edge is not possible, a point on the edge is outside)
            double t_border = -2.;
            if (den != 0.) {
                t_border = ((y_out_curr - y_in_curr) * (x_in_curr - Vx[ii]) + (x_in_curr - x_out_curr) * (y_in_curr - Vy[ii])) / den;
            }

            if (t_border >= 0. && t_border <= 1.) {
                const double t_ii = (Nx[ii] * (Vx[ii] - x_in_curr) + Ny[ii] * (Vy[ii] - y_in_curr))
                                    / (Nx[ii] * (x_out_curr - x_in_curr) + Ny[ii] * (y_out_curr - y_in_curr));
                if (t_ii >= 0. && t_ii < t_min_curr) {
                    t_min_curr = t_ii;
                    i_found_curr = ii;
                }
            }
        }

        t_min_curr = resc_fac * t_min_curr;
        x_int[i_imp] = t_min_curr * x_out_curr + (1. - t_min_curr) * x_in_curr;
        y_int[i_imp] = t_min_curr * y_out_curr + (1. - t_min_curr) * y_in_curr;

        if (i_found_curr >= 0) {
            Nx_int[i_imp] = Nx[i_found_curr];
            Ny_int[i_imp] = Ny[i_found_curr];
            i_found[i_imp] = i_found_curr;
        } else {
            Nx_int[i_imp] = 0.;
            Ny_int[i_imp] = 0.;
            i_found[i_imp] = 0;
        }
    END_VECTORIZE;
}

#endif // PYECLOUD_GEOM_IMPACT_POLY_H
