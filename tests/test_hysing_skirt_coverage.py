import pytest

from scripts.compare_hysing_skirt_coverage import coverage


@pytest.mark.parametrize(("union","intersection","precision","recall"), [
    (.003, .003, 1., 1.), (.003, 0., None, 0.), (.006, 0., 0., 0.), (.005, .001, 1/3, 1/3),
])
def test_missed_and_spurious_area_and_empty_prediction(union,intersection,precision,recall):
    row=coverage(.003,dict(union_m2=union,common_m2=intersection,
                           geometric_jaccard=intersection/union,symmetric_difference_m2=union-intersection))
    assert row["recall"]==pytest.approx(recall)
    if precision is None:
        assert row["precision"] is None
    else:
        assert row["precision"]==pytest.approx(precision)
    assert row["extra_cm2"]+row["missed_cm2"]==pytest.approx((union-intersection)*1e4)


def test_inconsistent_areas_are_rejected():
    with pytest.raises(ValueError,match="inconsistent"):
        coverage(.001,dict(union_m2=.003,common_m2=.002,geometric_jaccard=2/3,symmetric_difference_m2=.001))
