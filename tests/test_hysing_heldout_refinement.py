import pytest

from scripts.verify_hysing_heldout_refinement import predict


@pytest.mark.parametrize("order", [.1, 1., 2., 5.])
def test_nonuniform_grid_ratios_predict_fourth_solution(order):
    cells = (16,24,32,48)
    q = [1.5-4*(16/n)**order for n in cells]
    result = predict(cells,q[:3])
    assert result["order"] == pytest.approx(order)
    assert result["prediction"] == pytest.approx(q[3])


def test_nonmonotone_and_accelerating_sequences_reject_positive_order():
    assert predict((16,24,32,48), [2,3,2])["status"] == "stationary or sign change"
    assert predict((16,24,32,48), [0,1,3])["status"] == "no positive order"


def test_logarithmic_sequence_at_zero_order_boundary():
    import math
    cells = (16,24,32,48)
    assert predict(cells,[math.log(n) for n in cells[:3]])["status"] == "no positive order"
