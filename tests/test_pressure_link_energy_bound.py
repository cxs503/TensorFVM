import math

import pytest
import torch

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def make(bound, width=1.):
    return make_hysing_solver(2, 8, "plic", exact_disc=True, pressure_link_width=width,
                              pressure_parallel_paths=width is not None,
                              pressure_link_energy_bound=bound)


@pytest.mark.parametrize("value", [0., .99, float("inf"), float("nan")])
def test_invalid_energy_budget(value):
    with pytest.raises(ValueError, match="finite and at least one"):
        make(value)


def test_energy_budget_requires_link_geometry():
    with pytest.raises(ValueError, match="requires a pressure-link width"):
        make(1., width=None)


@pytest.mark.parametrize("bound", [1.,1.25,2.,10.])
def test_face_masses_meet_budget_and_preserve_unclipped_faces(bound):
    reference, limited = make(None), make(bound)
    gamma = math.sqrt(bound) + math.sqrt(bound-1.)
    for base,raw,got in zip(limited._dual_volume_face_densities(),reference._projection_face_densities(),
                            limited._projection_face_densities(),strict=True):
        assert torch.all((got >= base/gamma) & (got <= base*gamma))
        inside = (raw >= base/gamma) & (raw <= base*gamma)
        assert torch.equal(got[inside], raw[inside])
        if bound == 1.:
            assert torch.equal(got, base)
    before=limited._projection_face_densities()
    limited.set_alpha(torch.ones_like(limited.alpha))
    for old, new in zip(before,limited._projection_face_densities()):
        assert not torch.equal(old,new)
        torch.testing.assert_close(new,torch.full_like(new,1000.),atol=0.,rtol=0.)
