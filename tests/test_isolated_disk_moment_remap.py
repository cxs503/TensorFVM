import pytest
import torch

from tensorfvm.vof_plic import translate_periodic_isolated_disk_moments, translate_periodic_moments


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("delta", [-1., -.1, .1, 1.])
def test_contained_disk_and_periodic_seams(axis, delta):
    f = torch.zeros((7, 9), dtype=torch.float64)
    m = f.new_zeros((*f.shape, 2))
    f[0, 0], f[3, 4] = .012, .007
    m[0, 0] = f[0, 0] * f.new_tensor([-.13, .24])
    m[3, 4] = f[3, 4] * f.new_tensor([.18, -.22])
    out, first = translate_periodic_isolated_disk_moments(f, m, delta, axis=axis)
    if abs(delta) == 1.:
        target, target_m = torch.roll(f, int(delta), axis), torch.roll(m, int(delta), axis)
    else:
        target, target_m = f, m.clone()
        target_m[..., 1-axis] += delta * f
    torch.testing.assert_close(out, target, rtol=0, atol=1e-15)
    torch.testing.assert_close(first, target_m, rtol=0, atol=1e-15)


def test_adjacent_mixed_donors_keep_existing_moment_remap():
    f = torch.zeros((7, 9), dtype=torch.float64)
    f[2, 2:4] = .3
    m = f.new_zeros((*f.shape, 2))
    for actual, expected in zip(translate_periodic_isolated_disk_moments(f, m, .25),
                                translate_periodic_moments(f, m, .25, 0.)):
        assert torch.equal(actual, expected)
