import torch

from scripts.verify_hysing_moving_pressure import MovingPressureTrial
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def test_total_pressure_step_is_independent_of_previous_pressure():
    options = dict(solver_type=MovingPressureTrial, material_momentum=True, exact_disc=True)
    left, right = (make_hysing_solver(2, 4, "plic", **options) for _ in range(2))
    right.p += torch.arange(right.p.numel()).reshape_as(right.p)
    left.step(1e-4)
    right.step(1e-4)
    for name in ("alpha", "u", "v", "p"):
        torch.testing.assert_close(getattr(left, name), getattr(right, name), atol=0, rtol=0)
