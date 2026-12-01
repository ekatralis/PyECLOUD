"""Checks for the installed Fortran extensions and the xobjects kernels."""

from importlib import import_module

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.special import wofz


@pytest.mark.parametrize('name', [
    'rhocompute', 'int_field_for', 'errffor', 'boris_step', 'vectsum', 'kernels',
    'buildup_simulation', 'PyEC4PyHT',
])
def test_imports(name):
    import_module('PyECLOUD.' + name)


def test_charge_deposition_and_field_interpolation():
    from PyECLOUD import rhocompute, int_field_for

    x, y = np.array([0.25, 1.5]), np.array([0.5, 1.25])
    weights = np.array([2., 3.])
    rho = rhocompute.compute_sc_rho(x, y, weights, 0., 0., 1., 4, 4)
    assert_allclose(rho.sum(), weights.sum())
    assert_allclose(rho[0, 0], 2 * 0.75 * 0.5)
    xx, yy = np.meshgrid(np.arange(4.), np.arange(4.), indexing='ij')
    ex, ey = int_field_for.int_field(x, y, 0., 0., 1., 1., 2*xx + yy, xx - yy)
    assert_allclose(ex, 2*x + y)
    assert_allclose(ey, x - y)


def test_histograms_and_sum():
    from PyECLOUD import kernels, vectsum

    weights = np.array([2., 4., 3.])
    hist = np.zeros(4)
    kernels.compute_hist(np.array([0.25, 1.5, 2.]), weights, 0., 1., hist)
    assert_allclose(hist, [1.5, 2.5, 5., 0.])
    assert_allclose(vectsum.vectsum(weights), 9.)


def test_impact_and_emission_histograms():
    from PyECLOUD import kernels

    x, nel = np.array([0.25, 1.5, 2., 0.7, 3.2]), np.array([1., 2., 3., 10., 10.])
    E, costheta = np.array([5., 20., 60., 1., 30.]), np.array([0.1, 0.5, 0.9, 0.3, 0.6])
    i_seg = np.array([0, 2, 2, -1, 3], dtype=np.int64)
    hists = {name: np.zeros(n) for name, n in [('nel', 4), ('scrub', 4), ('energ', 4), ('En', 6),
                                               ('cos', 11), ('nel_seg', 3), ('energ_seg', 3), ('emit_seg', 3)]}
    k = kernels.get_kernels(kernels.xo.context_default)
    k.impact_hists(N_imp=5, x=x, nel=nel, E_eV=E, costheta=costheta, i_seg=i_seg,
                   bias_x=0., Dx=1., Nxg=4, scrub_en_th=10., nel_hist=hists['nel'],
                   nel_hist_scrub=hists['scrub'], energ_hist=hists['energ'],
                   DEn=10., En_hist_max=50., N_En=6, En_hist=hists['En'],
                   cos_width=0.1, N_cos=11, cos_hist=hists['cos'],
                   N_seg=3, nel_seg=hists['nel_seg'], energ_seg=hists['energ_seg'])
    k.emission_hists(N_emit=5, x=x, nel=nel, E_eV=E, i_seg=i_seg, bias_x=0., Dx=1., Nxg=4,
                     energ_hist=hists['energ'], N_seg=3, energ_seg=hists['energ_seg'],
                     nel_emit_seg=hists['emit_seg'])

    def hist(xx, w, bias, Dx, n):
        out = np.zeros(n)
        kernels.compute_hist(xx, w, bias, Dx, out)
        return out
    assert_array_equal(hists['nel'], hist(x, nel, 0., 1., 4))
    assert_array_equal(hists['scrub'], hist(x, nel * (E > 10.), 0., 1., 4))
    assert_allclose(hists['energ'], 0., atol=1e-12)  # impacts and emissions cancel
    assert_array_equal(hists['En'], hist(np.minimum(E, 50.), nel, 0., 10., 6))
    assert_array_equal(hists['cos'], hist(costheta, nel, 0., 0.1, 11))
    assert_array_equal(hists['nel_seg'], [1., 0., 5.])
    assert_array_equal(hists['energ_seg'], 0.)
    assert_array_equal(hists['emit_seg'], [1., 0., 5.])


def test_complex_error_function():
    from PyECLOUD.errffor import errf

    for z in (0j, 0.3 + 0.7j, 2 + 1j):
        real, imag = errf(z.real, z.imag)
        assert_allclose(real + 1j*imag, wofz(z), rtol=2e-6, atol=1e-10)


@pytest.mark.parametrize('backend', ['fortran', 'xobjects'])
def test_boris_constant_electric_field(backend):
    from PyECLOUD.boris_step import boris_step
    from PyECLOUD.kernels import boris_step_multipole

    state = [np.zeros(2) for _ in range(6)]
    field = [np.array([1., 2.]), np.array([-2., 3.]), np.zeros(2)]
    magnetic = [np.zeros(2) for _ in range(3)]
    dt, charge, mass = 0.1, -1., 2.
    if backend == 'fortran':
        boris_step(dt, *state, *field, *magnetic, mass, charge)
    else:
        boris_step_multipole(1, dt, np.zeros(1), np.zeros(1),
                            *state, *field[:2], *magnetic, True, charge, mass)
    expected_velocity = charge / mass * dt * np.array(field)
    assert_allclose(state[3:], expected_velocity)
    assert_allclose(state[:3], dt * expected_velocity)


def test_boris_backends_agree_in_magnetic_field():
    from PyECLOUD.boris_step import boris_step
    from PyECLOUD.kernels import boris_step_multipole

    state_f = [np.zeros(2) for _ in range(3)] + [np.array([1., 2.]) for _ in range(3)]
    state_c = [arr.copy() for arr in state_f]
    initial_speed_squared = np.sum(np.array(state_f[3:])**2, axis=0)
    zero = np.zeros(2)
    magnetic = [np.full(2, 0.2), np.full(2, 0.3), np.full(2, 0.4)]
    for _ in range(20):
        boris_step(0.1, *state_f, zero, zero, zero, *magnetic, 2., -1.)
    boris_step_multipole(20, 0.1, np.zeros(1), np.zeros(1),
                        *state_c, zero, zero, *magnetic, True, -1., 2.)
    assert_allclose(state_c, state_f, rtol=1e-13, atol=1e-14)
    assert_allclose(np.sum(np.array(state_c[3:])**2, axis=0), initial_speed_squared)


def test_polygon_classification_and_impact():
    from PyECLOUD.geom_impact_rect_fast_impact import rect_cham_geom_object

    chamber = rect_cham_geom_object(1., 0.5, flag_non_unif_sey=False)
    assert_array_equal(chamber.is_outside(np.array([0., 1.1, 0.]),
                                        np.array([0., 0., 0.6])), [False, True, True])
    zero = np.zeros(1)
    x, y, z, nx, ny, _ = chamber.impact_point_and_normal(
        zero, zero, zero, np.array([2.]), zero, zero)
    assert_allclose(x, [0.99])
    assert_allclose(y, 0.)
    assert_allclose(z, 0.)
    assert_allclose(np.abs(nx), 1.)
    assert_allclose(ny, 0.)


def _chamber(kind, **kwargs):
    from PyECLOUD.geom_impact_ellip import ellip_cham_geom_object
    from PyECLOUD.geom_impact_rect_fast_impact import rect_cham_geom_object

    if kind == 'ellip':
        return ellip_cham_geom_object(1., 0.5, flag_verbose_file=False, **kwargs)
    return rect_cham_geom_object(1., 0.5, flag_non_unif_sey=False, **kwargs)


@pytest.mark.parametrize('kind', ['ellip', 'rect'])
def test_chamber_host_copy(kind):
    import xobjects as xo

    copy = _chamber(kind).host_copy()
    assert copy.chamb_type == kind
    assert isinstance(copy.context, xo.ContextCpu)


@pytest.mark.parametrize('kind', ['ellip', 'rect'])
def test_chamber_impact_on_gpu(kind):
    pytest.importorskip('cupy')
    import xobjects as xo

    context = xo.ContextCupy()
    rng = np.random.default_rng(1)
    angle = rng.uniform(0, 2 * np.pi, 100)
    x_in, y_in = 0.3 * np.cos(angle), 0.2 * np.sin(angle)
    x_out, y_out = 1.5 * np.cos(angle), 0.8 * np.sin(angle)
    z = np.zeros(100)
    cpu = _chamber(kind).impact_point_and_normal(x_in, y_in, z, x_out, y_out, z)
    gpu = _chamber(kind, context=context).impact_point_and_normal(
        *map(context.nparray_to_context_array, (x_in, y_in, z, x_out, y_out, z)))
    for a, b in zip(cpu[:5], gpu[:5]):
        assert_allclose(context.nparray_from_context_array(b), a, rtol=1e-12, atol=1e-14)
