from types import SimpleNamespace

import numpy as np
import torch

from scripts.hysing_initial_potential import interior_acceleration
from scripts.verify_hysing_impulse_field import disk_nodes, mac_values


def test_harmonic_field_and_ring_averages():
    coeff = np.array([.8, .03, -.02])
    for lo, hi in [(0., .75), (.75, 1.)]:
        x, y, w = disk_nodes(lo, hi)
        assert np.isclose(np.sum(w*(x*x+y*y)), .5*(hi*hi+lo*lo))
        # Φ = a*y + b*(x²-y²) + c*(3x²y-y³).
        a, b, c = coeff
        exact = np.stack((2*b*x+6*c*x*y, a-2*b*y+3*c*(x*x-y*y)),axis=-1)
        field = interior_acceleration(x, y, coeff, .98)
        np.testing.assert_allclose(field,.98*exact,atol=2e-15)
        np.testing.assert_allclose((w[...,None]*field).sum(axis=(0,1)),[0.,.98*a],atol=3e-15)


def test_sampling_respects_both_mac_face_offsets():
    dx, dy = 1/28, 1/19
    def affine(i, j):
        return 3.1 + .7*i*dx - .3*j*dy
    j, i = np.indices((38,29))
    u = affine(i,j+.5)
    j, i = np.indices((39,28))
    v = -3*affine(i+.5,j)
    solver = SimpleNamespace(dx=dx, dy=dy, u=torch.from_numpy(u), v=torch.from_numpy(v))
    x, y, _ = disk_nodes(.25,1.,4,32)
    exact = 3.1 + .7*(.5+.25*x) - .3*(.5+.25*y)
    np.testing.assert_allclose(mac_values(solver,x,y),np.stack((exact,-3*exact),axis=-1),atol=3e-15)


def test_gravity_control_retains_material_and_disables_csf_in_solver():
    from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver

    active = make_hysing_solver(1, 8, "plic", exact_disc=True)
    gravity = make_hysing_solver(1, 8, "plic", exact_disc=True, surface_tension=False)
    assert active.props.surface_tension and not gravity.props.surface_tension
    assert active.props.sigma == gravity.props.sigma == 24.5
    torch.testing.assert_close(active.alpha, gravity.alpha)
