import numpy as np
import pytest

pytest.importorskip("scipy.sparse")

from scripts.verify_rt0_refined_vortex_retention import initial_faces, restrict
from scripts.verify_rt0_velocity_state import measure
from tensorfvm.rt0_velocity_state import RefinedVelocityState
from tensorfvm.twophase_gap.hysing_subfaces import make_hysing_subface_solver


def test_rebase_changes_parent_flux_while_preserving_interior_circulation():
    state = RefinedVelocityState(*initial_faces(8, 4))
    change_u, change_v = initial_faces(4, 1)
    u, v = state.rebase(change_u, change_v, 2)
    coarse_u, coarse_v = restrict(u, v, 4, 2)
    np.testing.assert_allclose(coarse_u, change_u, atol=1.e-15)
    np.testing.assert_allclose(coarse_v, change_v, atol=1.e-15)
    np.testing.assert_allclose(u[::2, 1::2] - state.u[::2, 1::2],
                               (change_u[:, :-1] + change_u[:, 1:]) / 2, atol=1.e-15)
    np.testing.assert_allclose(np.diff(u, axis=1) + np.diff(v, axis=0), 0., atol=1.e-15)
    with pytest.raises(ValueError, match="grid"):
        state.rebase(change_u, change_v, 3)


def test_two_density_vortex_matches_direct_fine_solve_at_every_step():
    row = measure(4, 2, True)
    assert row["fine_velocity_peak_difference_m_s"] < 1.e-12
    assert row["pressure_peak_difference_pa"] < 1.e-9


def test_rejected_step_preserves_accepted_history(monkeypatch):
    solver = make_hysing_subface_solver(2, 8, retain_refined_velocity=True)
    solver.step(.0005)
    first = solver._accepted_velocity
    assert isinstance(first, RefinedVelocityState)
    def reject(*args):
        raise ArithmeticError("deliberately rejected")
    monkeypatch.setattr(solver, "_velocity_correction", reject)
    with pytest.raises(ArithmeticError):
        solver.step(.0005)
    assert solver._accepted_velocity is first
    assert solver._pending_velocity is None


@pytest.mark.parametrize("subfaces", [True, False])
def test_next_hysing_predictor_uses_previous_velocity_only_for_matching_start(monkeypatch, subfaces):
    import tensorfvm.twophase_gap.hysing_rt0 as module
    seen = []
    project = module.project_rt0_velocity
    def record(*args, **kwargs):
        seen.append(kwargs.get("previous_velocity"))
        return project(*args, **kwargs)
    monkeypatch.setattr(module, "project_rt0_velocity", record)
    solver = make_hysing_subface_solver(2, 8, retain_refined_velocity=True, subface_transport=subfaces)
    solver.step(.0005)
    previous = solver._accepted_velocity
    solver.step(.0005)
    solver.u[4, 3] += .001
    solver.step(.0005)
    assert seen[0] is None and seen[1] is previous and seen[2] is None
