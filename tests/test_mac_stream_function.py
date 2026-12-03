import numpy as np
import pytest

from tensorfvm.vof_verification.stream_function import MACStreamFunction


def test_bicubic_polynomial_velocity_on_rectangular_grid():
    dx, dy = .25, .1
    x, y = np.meshgrid(np.arange(8)*dx, np.arange(6)*dy)
    psi = x**3*y**2 + .2*x*y**3
    field = MACStreamFunction(-np.diff(psi, axis=0)/dy, np.diff(psi, axis=1)/dx, dx, dy)
    x, y = np.array([0., .11, 1.75]), np.array([.47, .2, .5])
    u, v = field.velocity(x, y)
    np.testing.assert_allclose(u, -2*x**3*y-.6*x*y**2, atol=1.e-13)
    np.testing.assert_allclose(v, 3*x**2*y**2+.2*y**3, atol=1.e-13)


def test_original_face_means_recovered_by_independent_gauss_integration():
    rng = np.random.default_rng(12)
    psi = rng.normal(size=(6, 8))
    dx, dy = .25, .125
    u = -np.diff(psi, axis=0)/dy
    v = np.diff(psi, axis=1)/dx
    field = MACStreamFunction(u, v, dx, dy)
    x, y = np.meshgrid(np.arange(8)*dx, np.arange(6)*dy)
    # The tangential polynomial of the normal speed is quadratic on each face.
    offset = .5 / np.sqrt(3)
    ua, va = np.zeros_like(u), np.zeros_like(v)
    for t in (.5-offset, .5+offset):
        ua += .5*field.velocity(x[:-1], y[:-1]+t*dy)[0]
        va += .5*field.velocity(x[:, :-1]+t*dx, y[:, :-1])[1]
    np.testing.assert_allclose(ua, u, atol=2.e-13)
    np.testing.assert_allclose(va, v, atol=2.e-13)
    uh, vh = field.half_face_means()
    for half in (0, 1):
        integrated_u = np.zeros_like(u)
        integrated_v = np.zeros_like(v)
        for t in (.5-offset, .5+offset):
            s = .5*(half+t)
            integrated_u += .5*field.velocity(x[:-1], y[:-1]+s*dy)[0]
            integrated_v += .5*field.velocity(x[:, :-1]+s*dx, y[:, :-1])[1]
        np.testing.assert_allclose(uh[:,:,half], integrated_u, atol=2.e-13)
        np.testing.assert_allclose(vh[:,:,half], integrated_v, atol=2.e-13)
    with pytest.raises(ValueError, match="outside"):
        field.velocity(-dx, .25)
    u[1, 3] += .001
    with pytest.raises(ValueError, match="incompatible"):
        MACStreamFunction(u, v, dx, dy)


def test_hysing_diagnostic_removes_manufactured_gradient_and_keeps_walls():
    from scripts.compare_hysing_mac_face_speeds import compatible_fluxes, measure

    h = .125
    pressure = np.random.default_rng(6).normal(size=(16, 8))
    u = np.zeros((16, 9))
    v = np.zeros((17, 8))
    u[:, 1:-1] = np.diff(pressure,axis=1)/h
    v[1:-1] = np.diff(pressure,axis=0)/h
    uc, vc, div, correction = compatible_fluxes(u, v, h)
    assert div > 0 and correction > 0
    np.testing.assert_allclose(uc, 0, atol=4e-14)
    np.testing.assert_allclose(vc, 0, atol=4e-14)
    result = measure(u*0, v*0, np.zeros((16, 8)), h, 2)
    assert result["mixed_face_count"] == 0
    assert all(m["interface_rms_m_s"] is None and m["all_rms_m_s"] == 0 for m in result["profiles"].values())


@pytest.mark.parametrize("count", [1, 2, 3, 8])
def test_equal_strip_fluxes_sum_to_mac_means(count):
    psi = np.random.default_rng(25).normal(size=(6, 9))
    dx, dy = .1, .25
    u, v = -np.diff(psi, axis=0)/dy, np.diff(psi, axis=1)/dx
    field = MACStreamFunction(u, v, dx, dy)
    for parts, original in zip(field.subface_means(count), (u, v)):
        assert parts.shape == (*original.shape, count)
        np.testing.assert_allclose(parts.mean(axis=-1), original, atol=2.e-13)


def test_spline_quadratic_face_samples_recover_full_means_by_simpson():
    psi = np.random.default_rng(21).normal(size=(5, 7))
    u, v = -np.diff(psi, axis=0)/.125, np.diff(psi, axis=1)/.25
    field = MACStreamFunction(u, v, .25, .125)
    for values, face_mean in zip(field.quadratic_face_samples(), (u,v)):
        np.testing.assert_allclose((values[...,0] + 4*values[...,1] + values[...,2])/6, face_mean, atol=2.e-13)
