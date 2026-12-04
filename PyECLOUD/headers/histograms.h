// copyright ################################# //
// This file is part of the PyECLOUD Package.  //
// Copyright (c) CERN, 2011.                   //
// ########################################### //

#ifndef PYECLOUD_HISTOGRAMS_H
#define PYECLOUD_HISTOGRAMS_H

#include "xobjects/headers/common.h"
#include "xobjects/headers/atomicadd.h"

// impact_hists and emission_hists add every electron into a few shared bins, so with
// OpenMP the threads contend on the atomic adds: run these two loops serially there.
#ifdef XO_CONTEXT_CPU_OPENMP
    #define VECTORIZE_OVER_HISTS(INDEX_NAME, COUNT) \
        for (int64_t INDEX_NAME = 0; INDEX_NAME < (COUNT); INDEX_NAME++) {
#else
    #define VECTORIZE_OVER_HISTS(INDEX_NAME, COUNT) VECTORIZE_OVER(INDEX_NAME, COUNT)
#endif


// Adds a weight to a uniform 1D histogram, sharing it linearly between the two
// closest bins (weights beyond the last bin go to the last bin, below the first are
// dropped). The bin index is computed as in the original Fortran routine (1-based).
GPUFUN void add_to_hist(const double x, const double wei, const double bias_x, const double Dx,
                        const int64_t Nxg, GPUGLMEM double* hist)
{
    const double fi = 1. + (x - bias_x) / Dx;
    const int64_t i = (int64_t)fi;
    const double hx = fi - (double)i;

    if (i >= Nxg) {
        atomicAdd(&hist[Nxg - 1], wei);
    } else if (i >= 1) {
        atomicAdd(&hist[i - 1], wei * (1. - hx));
        atomicAdd(&hist[i], wei * hx);
    }
}


GPUKERN void compute_hist(
    const int64_t N_mp, GPUGLMEM const double* x_mp, GPUGLMEM const double* wei_mp,
    const double bias_x, const double Dx, const int64_t Nxg, GPUGLMEM double* hist)
{
    VECTORIZE_OVER(p, N_mp);
        add_to_hist(x_mp[p], wei_mp[p], bias_x, Dx, Nxg, hist);
    END_VECTORIZE;
}


// Adds the weights to the bins i_seg_mp of a histogram over the chamber segments
GPUKERN void update_seg_impact(
    const int64_t N_mp, GPUGLMEM const int64_t* i_seg_mp, GPUGLMEM const double* wei_mp,
    const int64_t N_seg, GPUGLMEM double* hist)
{
    VECTORIZE_OVER(p, N_mp);
        const int64_t i = i_seg_mp[p];
        if (i >= 0 && i < N_seg) {
            atomicAdd(&hist[i], wei_mp[p]);
        }
    END_VECTORIZE;
}


// Histograms of the impacting electrons: charge, charge above the scrubbing threshold
// and energy along x, energy spectrum, and optionally the cosine of the impact angle
// (cos_hist != NULL) and the charge and energy per chamber segment (nel_seg != NULL).
GPUKERN void impact_hists(
    const int64_t N_imp, GPUGLMEM const double* x, GPUGLMEM const double* nel,
    GPUGLMEM const double* E_eV, GPUGLMEM const double* costheta, GPUGLMEM const int64_t* i_seg,
    const double bias_x, const double Dx, const int64_t Nxg, const double scrub_en_th,
    GPUGLMEM double* nel_hist, GPUGLMEM double* nel_hist_scrub, GPUGLMEM double* energ_hist,
    const double DEn, const double En_hist_max, const int64_t N_En, GPUGLMEM double* En_hist,
    const double cos_width, const int64_t N_cos, GPUGLMEM double* cos_hist,
    const int64_t N_seg, GPUGLMEM double* nel_seg, GPUGLMEM double* energ_seg)
{
    VECTORIZE_OVER_HISTS(p, N_imp);
        const double nel_p = nel[p];
        const double E_p = E_eV[p];

        add_to_hist(x[p], nel_p, bias_x, Dx, Nxg, nel_hist);
        add_to_hist(x[p], nel_p * (double)(E_p > scrub_en_th), bias_x, Dx, Nxg, nel_hist_scrub);
        add_to_hist(x[p], nel_p * E_p, bias_x, Dx, Nxg, energ_hist);
        add_to_hist((E_p > En_hist_max) ? En_hist_max : E_p, nel_p, 0., DEn, N_En, En_hist);
        if (cos_hist) {
            add_to_hist(costheta[p], nel_p, 0., cos_width, N_cos, cos_hist);
        }
        if (nel_seg && i_seg[p] >= 0 && i_seg[p] < N_seg) {
            atomicAdd(&nel_seg[i_seg[p]], nel_p);
            atomicAdd(&energ_seg[i_seg[p]], nel_p * E_p);
        }
    END_VECTORIZE;
}


// Removes the energy of the emitted electrons from the energy histograms and counts
// them per chamber segment (when nel_emit_seg != NULL)
GPUKERN void emission_hists(
    const int64_t N_emit, GPUGLMEM const double* x, GPUGLMEM const double* nel,
    GPUGLMEM const double* E_eV, GPUGLMEM const int64_t* i_seg,
    const double bias_x, const double Dx, const int64_t Nxg, GPUGLMEM double* energ_hist,
    const int64_t N_seg, GPUGLMEM double* energ_seg, GPUGLMEM double* nel_emit_seg)
{
    VECTORIZE_OVER_HISTS(p, N_emit);
        const double nel_p = nel[p];
        const double energ_p = -nel_p * E_eV[p];

        add_to_hist(x[p], energ_p, bias_x, Dx, Nxg, energ_hist);
        if (nel_emit_seg && i_seg[p] >= 0 && i_seg[p] < N_seg) {
            atomicAdd(&energ_seg[i_seg[p]], energ_p);
            atomicAdd(&nel_emit_seg[i_seg[p]], nel_p);
        }
    END_VECTORIZE;
}

#endif // PYECLOUD_HISTOGRAMS_H
