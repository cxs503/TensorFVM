"""A gas slab crosses an interior horizontal face in a sealed column."""
from types import SimpleNamespace

import pytest
import torch

from scripts.hysing_motion_budget import motion_budget, motion_observation


@pytest.mark.parametrize("direction", [1, -1])
def test_translating_slab(direction):
    # dy=0.5. Initially the upper half of cell 1 contains gas. Move it
    # upward by 0.125 m so that a quarter cell of gas crosses the face.
    def state(fractions, first, transfer):
        f = torch.tensor(fractions, dtype=torch.float64)[:, None]
        m = torch.zeros((*f.shape, 2), dtype=f.dtype)
        m[..., 1] = torch.tensor(first, dtype=f.dtype)[:, None]
        v = torch.full((len(f)+1, 1), 0.125, dtype=f.dtype)
        v[[0, -1]] = 0
        q = torch.zeros_like(v)
        q[2] = transfer
        if direction < 0:
            f, m, v, q = f.flip([0]), -m.flip([0]), -v.flip([0]), -q.flip([0])
        return SimpleNamespace(alpha=1-f, moments=m, v=v, dx=0.25, dy=0.5,
                               plic_flux_ledger={"gas_flux_y": q})

    states = [state([0, .5, 0, 0], [0, .125, 0, 0], 0),
              state([0, .25, .25, 0], [0, .09375, -.09375, 0], .25)]
    frames = [dict(time_s=i, motion={"slab": motion_observation(s, after_step=i>0)})
              for i, s in enumerate(states)]
    budget = motion_budget(frames, "slab")
    assert budget["face_rise_m"] == direction * .25
    assert budget["local_moment_change_m"] == -direction * .125
    assert budget["total_rise_m"] == direction * .125
    assert budget["mass_balance_defect_m"] == 0.
    assert budget["kinematic_residual_m"] == 0.
