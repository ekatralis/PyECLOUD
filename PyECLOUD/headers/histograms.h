// copyright ################################# //
// This file is part of the PyECLOUD Package.  //
// Copyright (c) CERN, 2011.                   //
// ########################################### //

#ifndef PYECLOUD_HISTOGRAMS_H
#define PYECLOUD_HISTOGRAMS_H

#include "xobjects/headers/common.h"
#include "xobjects/headers/atomicadd.h"


// Adds the weights to a uniform 1D histogram, sharing each weight linearly
// between the two closest bins (weights beyond the last bin go to the last bin).
// The bin index is computed as in the original Fortran routine (1-based).
GPUKERN void compute_hist(
    const int64_t N_mp, GPUGLMEM const double* x_mp, GPUGLMEM const double* wei_mp,
    const double bias_x, const double Dx, const int64_t Nxg, GPUGLMEM double* hist)
{
    VECTORIZE_OVER(p, N_mp);
        const double fi = 1. + (x_mp[p] - bias_x) / Dx;
        const int64_t i = (int64_t)fi;
        const double hx = fi - (double)i;
        const double wei = wei_mp[p];

        if (i >= Nxg) {
            atomicAdd(&hist[Nxg - 1], wei);
        } else if (i >= 1) {  // values below the first bin are outside the histogram
            atomicAdd(&hist[i - 1], wei * (1. - hx));
            atomicAdd(&hist[i], wei * hx);
        }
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

#endif // PYECLOUD_HISTOGRAMS_H
