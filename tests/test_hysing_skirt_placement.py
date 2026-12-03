import numpy as np
import pytest
import torch

from scripts.verify_hysing_reference_grid import cell_fractions
from scripts.verify_hysing_skirt_placement import skirt_budget


@pytest.mark.parametrize(("dx","dy","row_error","lateral"), [
    (0,0,0,0), (1,0,0,4), (0,1,4,0),
])
def test_exact_rectangle_translation_budget(dx,dy,row_error,lateral):
    h=1./16
    alpha=torch.ones((32,16),dtype=torch.float64)
    alpha[5:7,4:6]=0.
    reference=[h*(np.array([[4,5],[6,5],[6,7],[4,7],[4,5]])+[dx,dy])]
    gas=cell_fractions(reference,16,32,h,h)
    budget=skirt_budget(alpha,h,reference,gas,height_profile=True)
    bands=budget["height_profile"]
    assert len(bands)==13
    for i,band in enumerate(bands):
        sim=2 if 5<=i<7 else 0
        ref=2 if 5+dy<=i<7+dy else 0
        common=min(sim,ref)*(2-dx)/2
        assert (band["bottom_m"],band["top_m"])==(i/16,(i+1)/16)
        assert band["common_m2"]==pytest.approx(common*h*h)
        assert band["excess_m2"]==pytest.approx((sim-common)*h*h)
        assert band["missing_m2"]==pytest.approx((ref-common)*h*h)
    assert budget["row_area_mismatch_m2"]==pytest.approx(row_error*h*h)
    assert budget["lateral_placement_m2"]==pytest.approx(lateral*h*h)
    assert budget["subcell_mismatch_m2"]==pytest.approx(0.,abs=1e-13)
    assert budget["difference_m2"]==pytest.approx((row_error+lateral)*h*h)
