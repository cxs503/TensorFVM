import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
from scripts.verify_rt0_layered_pressure import measure
from tensorfvm.rt0_pressure import project_rt0_velocity


@pytest.mark.parametrize("method", ["elvira", "youngs"])
def test_mixed_solve_energy_identity_and_cut_layer_hydrostatics(method):
    for r in measure(pressure_reconstruction=method):
        assert r["hydrostatic_pressure_error_Pa"] < 1e-10
        assert r["hydrostatic_speed_m_s"] < 1e-12
        assert r["reference_velocity_error_m_s"] < 1e-10
        assert r["reference_pressure_error_Pa"] < 1e-7
        assert r["relative_energy_balance"] < 1e-12
        assert r["divergence_per_s"] < 1e-11
        assert 0 < r["projected_energy_ratio"] < 1


def test_projection_preserves_a_curl_and_incoming_arrays():
    rng = np.random.default_rng(1007)
    psi = np.pad(rng.uniform(size=(6, 9)), 1)
    u, v = np.diff(psi, axis=0), -np.diff(psi, axis=1)
    alpha = rng.uniform(size=(7, 10))
    inputs = [a.copy() for a in (u, v, alpha)]
    result = project_rt0_velocity(u, v, .1, .03, alpha, (1000., 1.))
    for a, old in zip((u, v, alpha), inputs):
        np.testing.assert_array_equal(a, old)
    np.testing.assert_allclose(result.u, u, atol=1e-12)
    np.testing.assert_allclose(result.v, v, atol=1e-12)
    np.testing.assert_allclose(result.pressure, 0., atol=1e-11)


def test_square_grid_rotation_and_density_units():
    from scripts.verify_plic_ellipse_pressure import ellipse

    rng = np.random.default_rng(99)
    f = ellipse(20, .31, .19)[-1]
    u, v = rng.normal(size=(20, 21)), rng.normal(size=(21, 20))
    u[:, [0, -1]], v[[0, -1]] = 0, 0
    def solve(u, v, alpha, rho, body):
        return project_rt0_velocity(u, v, .01, .05, alpha, rho, body_acceleration=body)
    ref = solve(u, v, f, (1., 1000.), (.3, -.98))
    scaled = solve(u, v, f, (.001, 1.), (.3, -.98))
    np.testing.assert_array_equal(ref.u, scaled.u)
    np.testing.assert_array_equal(ref.v, scaled.v)
    np.testing.assert_allclose(ref.pressure, scaled.pressure * 1000., atol=1e-9)
    swapped = solve(v.T, u.T, f.T, (1., 1000.), (-.98, .3))
    np.testing.assert_allclose(ref.u, swapped.v.T, atol=1e-11)
    np.testing.assert_allclose(ref.v, swapped.u.T, atol=1e-11)
    np.testing.assert_allclose(ref.pressure, swapped.pressure.T, atol=1e-8)


def test_rejects_invalid_fractions_and_nonsealed_walls():
    a, u, v = np.zeros((3, 4)), np.zeros((3, 5)), np.zeros((4, 4))
    with pytest.raises(ValueError):
        project_rt0_velocity(u, v, .01, .1, a - .1, (1., 2.))
    u[1, 0] = .1
    with pytest.raises(ValueError, match="wall"):
        project_rt0_velocity(u, v, .01, .1, a, (1., 2.))


@pytest.mark.parametrize("method", ["elvira", "youngs"])
def test_refined_projection_matches_independent_mixed_solution_on_parent_faces(method):
    for row in measure(refinement=2, pressure_reconstruction=method):
        assert row["reference_velocity_error_m_s"] < 1e-10
        assert row["reference_pressure_error_Pa"] < 1e-7
        assert row["hydrostatic_pressure_error_Pa"] < 1e-10
        assert row["hydrostatic_speed_m_s"] < 1e-12
        assert row["divergence_per_s"] < 1e-11


def test_subdivision_preserves_parent_phase_volume_and_velocity_trace():
    import torch
    from tensorfvm.rt0_pressure import _subdivide
    from tensorfvm.vof_plic import reconstruct

    rng = np.random.default_rng(439)
    a = torch.tensor(rng.uniform(size=(5, 8)))
    a[0, :3] = torch.tensor([0., 1., 1e-14], dtype=a.dtype)
    u, v = rng.normal(size=(5, 9)), rng.normal(size=(6, 8))
    n, c = reconstruct(a, method="elvira", plane_tolerance=0.)
    sub, _, uf, vf = _subdivide(a, n, c, u, v, 3)
    torch.testing.assert_close(sub.reshape(5, 3, 8, 3).mean(dim=(1, 3)), a, atol=3e-15, rtol=0)
    np.testing.assert_allclose(uf[:, ::3].reshape(5, 3, 9).mean(axis=1), u, atol=1e-15)
    np.testing.assert_allclose(vf[::3].reshape(6, 8, 3).mean(axis=2), v, atol=1e-15)
    parent_div = np.diff(u, axis=1) + np.diff(v, axis=0)
    fine_div = 3 * (np.diff(uf, axis=1) + np.diff(vf, axis=0))
    np.testing.assert_allclose(fine_div, np.repeat(np.repeat(parent_div, 3, axis=0), 3, axis=1), atol=3e-15)


@pytest.mark.parametrize("refinement", [0, 1.5, True])
def test_invalid_refinement(refinement):
    with pytest.raises(ValueError, match="refinement"):
        project_rt0_velocity(np.zeros((3, 5)), np.zeros((4, 4)), .01, .1,
                             np.zeros((3, 4)), (1., 1000.), refinement=refinement)


@pytest.mark.parametrize("refinement", [1, 2, 3])
def test_face_gradient_work_restores_cell_pressure(refinement):
    rng = np.random.default_rng(239)
    f = rng.uniform(size=(6, 9))
    pressure = rng.normal(size=f.shape)
    dt, h = .002, .13
    force = (np.diff(pressure, axis=1)/h, np.diff(pressure, axis=0)/h)
    result = project_rt0_velocity(np.zeros((6, 10)), np.zeros((7, 9)), dt, h, f, (1., 1000.),
                                  face_force_density=force, refinement=refinement)
    np.testing.assert_allclose(result.pressure, pressure-pressure.mean(), atol=1e-12)
    np.testing.assert_allclose(result.u, 0., atol=1e-14)
    np.testing.assert_allclose(result.v, 0., atol=1e-14)


@pytest.mark.parametrize("symmetric_ordering", [False, True])
def test_face_work_agrees_with_independent_dual_of_flux_restriction(symmetric_ordering):
    from scripts.verify_rt0_layered_pressure import independent_layer

    ny, nx, r = 3, 5, 2
    dt, h = .017, .1
    cut = 1.37*h
    rng = np.random.default_rng(237)
    fx, fy = rng.normal(size=(ny, nx-1)), rng.normal(size=(ny-1, nx))
    alpha = np.broadcast_to(np.clip((np.arange(ny)+1)-cut/h, 0., 1.)[:, None], (ny,nx)).copy()
    actual = project_rt0_velocity(np.zeros((ny,nx+1)), np.zeros((ny+1,nx)), dt, h, alpha, (1., 100.),
                                  face_force_density=(fx,fy), refinement=r, symmetric_ordering=symmetric_ordering)
    u, v = np.zeros((ny*r,nx*r+1)), np.zeros((ny*r+1,nx*r))
    # Construct coarse flux readout as an explicit rectangular matrix. Its
    # transpose is fixed by the discrete work pairing, including the area ratio.
    nc, nf = fx.size+fy.size, u[:,1:-1].size+v[1:-1].size
    restriction = np.zeros((nc,nf))
    for j,i in np.ndindex(fx.shape):
        for k in range(r):
            restriction[j*(nx-1)+i, (r*j+k)*(nx*r-1)+(i+1)*r-1] = 1/r
    for j,i in np.ndindex(fy.shape):
        for k in range(r):
            restriction[fx.size+j*nx+i, u[:,1:-1].size+((j+1)*r-1)*nx*r+i*r+k] = 1/r
    load = r**2 * restriction.T @ np.r_[fx.ravel(),fy.ravel()]
    z, p, _ = independent_layer(u, v, h/r, dt, cut, (1.,100.), (0.,0.), extra_load=load)
    np.testing.assert_allclose(np.r_[actual.u[:,1:-1].ravel(),actual.v[1:-1].ravel()],
                               restriction @ z, atol=1e-12)
    np.testing.assert_allclose(actual.pressure, p.reshape(ny,r,nx,r).mean(axis=(1,3)), atol=1e-10)
