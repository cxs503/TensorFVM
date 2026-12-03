import copy
import pickle

import pytest
import torch

from tensorfvm.two_phase_solver import TwoPhaseConfig
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def test_advected_slip_needs_material_transport():
    with pytest.raises(ValueError, match="requires PLIC material"):
        TwoPhaseConfig(advect_material_slip=True)


@pytest.mark.parametrize("half", [False, True])
def test_slip_commits_only_with_projection_and_survives_restart(half, monkeypatch):
    solver = make_hysing_solver(2, 8, "plic", exact_disc=True, material_momentum=True,
                                symmetry_half_domain=half, material_right_symmetry=half,
                                advect_material_slip=True)
    for _ in range(3):
        solver.step(.001)
    assert all(torch.isfinite(s).all() and torch.count_nonzero(s) for s in solver._material_slip)
    restart = pickle.loads(pickle.dumps(solver))
    saved = tuple(s.clone() for s in solver._material_slip)

    def fail(*args):
        raise RuntimeError("forced pressure failure")

    with monkeypatch.context() as patch:
        patch.setattr(solver, "_projection_pressure", fail)
        with pytest.raises(RuntimeError, match="forced pressure"):
            solver.step(.001)
    for actual, previous in zip(solver._material_slip, saved):
        assert torch.equal(actual, previous)
    solver.step(.001)
    restart.step(.001)
    for name in ("alpha", "p", "u", "v"):
        assert torch.equal(getattr(solver, name), getattr(restart, name))
    for a, b in zip(solver._material_slip, restart._material_slip):
        assert torch.equal(a,b)

    solver.set_alpha(solver.alpha.clone())
    assert solver._material_slip == (None, None)


def test_old_checkpoint_without_slip_state_can_continue():
    solver = make_hysing_solver(2, 4, "plic", exact_disc=True, material_momentum=True)
    original = copy.deepcopy(solver)
    del solver._material_slip
    solver.step(.001)
    original.step(.001)
    assert torch.equal(solver.p, original.p)
