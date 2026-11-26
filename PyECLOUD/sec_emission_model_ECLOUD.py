# copyright ################################# #
# This file is part of the PyECLOUD Package.  #
# Copyright (c) CERN, 2011.                   #
# ########################################### #

import numpy as np
from . import electron_emission as ee
from .backend_context import build_backend_context


def _yield_kernel(xp, E, costheta, Emax, del_max, R0, E0, s, costheta_delta_scale, costheta_Emax_shift):
    # The costheta flags enter as 0/1 factors to keep the function purely elementwise
    del_max_tilde = del_max * xp.exp(0.5 * (1. - costheta) * costheta_delta_scale)
    E_max_tilde = Emax * (1. + 0.7 * (1. - costheta) * costheta_Emax_shift)

    x = E / E_max_tilde

    true_sec = del_max_tilde * (s * x) / (s - 1. + x**s)
    reflected = R0 * ((xp.sqrt(E) - xp.sqrt(E + E0)) / (xp.sqrt(E) + xp.sqrt(E + E0)))**2.

    delta = true_sec + reflected
    mask_non_zero = (delta > 0)
    ref_frac = xp.where(mask_non_zero, reflected / xp.where(mask_non_zero, delta, 1.), 0.)

    return delta, ref_frac


def yield_fun2(E, costheta, Emax, del_max, R0, E0, s, backend_context=None,
               flag_costheta_delta_scale=True, flag_costheta_Emax_shift=True):
    if backend_context is None:
        backend_context = build_backend_context(False)
    return backend_context.fuse(_yield_kernel)(
        E, costheta, Emax, del_max, R0, E0, s,
        float(flag_costheta_delta_scale), float(flag_costheta_Emax_shift))


def _emission_kernel(xp, flag_elast, vx_impact, vy_impact, vz_impact, Norm_x, Norm_y, v_impact_n,
                     vx_truesec, vy_truesec, vz_truesec, nel_emit, nel_mp_th):
    # Each impact is either an elastic reflection or a true secondary emission
    vx_elast, vy_elast = ee.specular_velocity(vx_impact, vy_impact, Norm_x, Norm_y, v_impact_n)
    # True secondaries above the threshold charge are split into n_add + 1 MPs
    n_add = xp.where(flag_elast, 0., xp.maximum(xp.ceil(nel_emit / nel_mp_th) - 1, 0.))
    return (xp.where(flag_elast, vx_elast, vx_truesec),
            xp.where(flag_elast, vy_elast, vy_truesec),
            xp.where(flag_elast, vz_impact, vz_truesec),
            n_add, nel_emit / (n_add + 1.))


class SEY_model_ECLOUD(object):

    event_types = {0: 'elast',
                   1: 'true',
                   }

    def __init__(
        self, Emax, del_max, R0,
        E_th=None, sigmafit=None, mufit=None,
        switch_no_increase_energy=0, thresh_low_energy=None, secondary_angle_distribution=None,
        E0=150., s=1.35, flag_costheta_delta_scale=True, flag_costheta_Emax_shift=True,
        use_gpu=False, backend_context=None
    ):
        self.backend_context = backend_context or build_backend_context(use_gpu)
        self.use_gpu = self.backend_context.use_gpu
        self.array_backend = self.backend_context.array_backend
        self.random_backend = self.backend_context.random_backend

        self.E_th = E_th
        self.sigmafit = sigmafit
        self.mufit = mufit
        self.switch_no_increase_energy = switch_no_increase_energy
        self.thresh_low_energy = thresh_low_energy
        self.secondary_angle_distribution = secondary_angle_distribution

        if secondary_angle_distribution is not None:
            from . import electron_emission
            self.angle_dist_func = electron_emission.get_angle_dist_func(
                secondary_angle_distribution, self.backend_context)
        else:
            self.angle_dist_func = None

        self.Emax = Emax
        self.del_max = del_max
        self.R0 = R0
        self.E0 = E0
        self.s = s
        self.flag_costheta_delta_scale = flag_costheta_delta_scale
        self.flag_costheta_Emax_shift = flag_costheta_Emax_shift

        print(('Secondary emission model: ECLOUD E0=%.4f s=%.4f' % (self.E0, self.s)))

    def SEY_model_evol(self, Dt):
        pass

    def SEY_process(self, nel_impact, E_impact_eV, costheta_impact, i_impact):
        yiel, ref_frac = yield_fun2(
            E_impact_eV, costheta_impact, self.Emax, self.del_max, self.R0, E0=self.E0, s=self.s,
            backend_context=self.backend_context,
            flag_costheta_delta_scale=self.flag_costheta_delta_scale, flag_costheta_Emax_shift=self.flag_costheta_Emax_shift)
        flag_elast = (self.random_backend.rand(len(ref_frac)) < ref_frac)
        flag_truesec = ~(flag_elast)
        nel_emit = nel_impact * yiel

        return nel_emit, flag_elast, flag_truesec

    def impacts_on_surface(self, mass, nel_impact, x_impact, y_impact, z_impact,
                           vx_impact, vy_impact, vz_impact, Norm_x, Norm_y, i_found,
                           v_impact_n, E_impact_eV, costheta_impact, nel_mp_th, flag_seg):
        xp = self.array_backend
        N_impact = len(nel_impact)

        nel_emit_tot_events, flag_elast, flag_truesec = self.SEY_process(nel_impact, E_impact_eV, costheta_impact, i_found)

        # The emitted velocities are computed for all impacts and selected per event,
        # avoiding boolean indexing (a synchronization point on GPU)
        En_truesec_eV = ee.sec_energy_hilleret_model2(
            self.switch_no_increase_energy, N_impact, self.sigmafit, self.mufit,
            self.E_th, E_impact_eV, self.thresh_low_energy,
            backend_context=self.backend_context)
        vx_truesec, vy_truesec, vz_truesec = self.angle_dist_func(N_impact, En_truesec_eV, Norm_x, Norm_y, mass)

        vx_replace, vy_replace, vz_replace, n_add, nel_replace = self.backend_context.fuse(_emission_kernel)(
            flag_elast, vx_impact, vy_impact, vz_impact, Norm_x, Norm_y, v_impact_n,
            vx_truesec, vy_truesec, vz_truesec, nel_emit_tot_events, nel_mp_th)

        i_add = self.backend_context.repeat(xp.arange(N_impact), n_add.astype(int))
        n_add_total = len(i_add)
        if n_add_total > 0:
            nel_new_MPs = nel_replace[i_add]
            x_new_MPs = x_impact[i_add]
            y_new_MPs = y_impact[i_add]
            z_new_MPs = z_impact[i_add]
            En_truesec_eV_add = ee.sec_energy_hilleret_model2(
                self.switch_no_increase_energy, n_add_total, self.sigmafit, self.mufit,
                self.E_th, E_impact_eV[i_add], self.thresh_low_energy,
                backend_context=self.backend_context)
            vx_new_MPs, vy_new_MPs, vz_new_MPs = self.angle_dist_func(
                n_add_total, En_truesec_eV_add, Norm_x[i_add], Norm_y[i_add], mass)
            i_seg_new_MPs = i_found[i_add] if flag_seg else None
        else:
            nel_new_MPs = x_new_MPs = y_new_MPs = z_new_MPs = xp.array([], dtype=float)
            vx_new_MPs = vy_new_MPs = vz_new_MPs = xp.array([], dtype=float)
            i_seg_new_MPs = xp.array([], dtype=int)

        event_type = flag_truesec
        event_info = {'extended_event_type': xp.concatenate([event_type, event_type[i_add]])}

        return nel_emit_tot_events, event_type, event_info,\
            nel_replace, x_impact, y_impact, z_impact, vx_replace, vy_replace, vz_replace, i_found,\
            nel_new_MPs, x_new_MPs, y_new_MPs, z_new_MPs, vx_new_MPs, vy_new_MPs, vz_new_MPs, i_seg_new_MPs
