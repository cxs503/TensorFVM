import pytest

from scripts.verify_plic_translated_layers import fractions, translate


def test_diagonal_splits_the_square_in_half():
    alpha = fractions(16, 1., 0.)
    assert (alpha.diag() == .5).all()
    assert alpha[6, 8] == 1.
    assert alpha[8, 6] == 0.


@pytest.mark.parametrize('order', ['xy', 'yx'])
@pytest.mark.parametrize('method', ['elvira', 'lvira'])
def test_volume_fit_transports_inclined_layer(method, order):
    row = translate(32, -.35, .375, (-.25, .1875), method, order)
    assert row['max_fraction_error'] < 2e-13
