import pytest
import torch

from scripts.verify_rt0_independent_clocks import rise_speed_budget


def test_disjoint_gas_and_changed_velocity():
    # A has one gas cell on the left. B has a half-full gas cell on the right.
    alpha = torch.tensor([[0., 1.]], dtype=torch.float64)
    other = torch.tensor([[1., .5]], dtype=torch.float64)
    faces = torch.tensor([[0., 2.], [2., 4.]], dtype=torch.float64)
    changed = faces + torch.tensor([[2., 4.]])
    budget = rise_speed_budget(alpha, faces, other, changed)
    assert budget == dict(si_m_s=1., converted_m_s=7., difference_m_s=6.,
                          velocity_field_m_s=3., gas_weights_m_s=3., closure_residual_m_s=0.)
    reversed_budget = rise_speed_budget(other, changed, alpha, faces)
    for key in ("difference_m_s", "gas_weights_m_s", "velocity_field_m_s"):
        assert reversed_budget[key] == -budget[key]


def test_empty_phase():
    alpha = torch.ones((1, 1))
    faces = torch.zeros((2, 1))
    with pytest.raises(ValueError, match="nonempty gas"):
        rise_speed_budget(alpha, faces, alpha, faces)
