import pytest
from scripts import verify_hysing_polygon_consensus as consensus


def test_three_rectangle_area_bounds(monkeypatch):
    def rectangles(directory, case):
        for name, left, right in [('A',0.,.75), ('B',.25,1.), ('C',.375,.625)]:
            polygon = [(left,.5), (right,.5), (right,1.), (left,1.)]
            yield name, None, [polygon], {}
    monkeypatch.setattr(consensus, 'records', rectangles)
    regions, _ = consensus.reference_regions(None, 8)
    votes = regions['full']['vote_areas_m2']
    assert votes == pytest.approx([1.5, .25, .125, .125])
    assert consensus.fixed_area_floor(votes, .25) == pytest.approx(.125)
    assert consensus.fixed_area_floor(votes, .125) == pytest.approx(1/6)
    assert consensus.fixed_area_floor(votes, 0.) == pytest.approx(.875/3)
    assert regions['skirt']['vote_areas_m2'][1:] == pytest.approx([.15625,.078125,.078125])
