import numpy as np
import pytest

from scripts import verify_hysing_carrier_time_refinement as refinement


def test_three_nonmatching_time_grids_recover_signed_change(monkeypatch):
    times = np.array([2., 2.25, 2.75, 3.])
    table = np.column_stack([times, np.ones((len(times), 4))])
    monkeypatch.setattr(refinement, "records", lambda directory, case: [("control", table, [], {"ref": "same"})])
    def run(t, factor, slope):
        history = []
        for time in t:
            obs = dict(area_m2=1., circularity=1., centroid_y_m=1+slope*(time-2), rise_velocity_m_s=1.)
            history.append(dict(time_s=time, bubble=dict(centroid_bands=obs, midpoint_carrier=obs)))
        return dict(cpd=8, case_number=2, source="analytic", files_sha256={"control": {"ref": "same"}},
                    feedback_dt_factor=factor, steps=len(t)-1, paired_history=history)
    results = refinement.three_levels(None, run([2.,3.],1.,0.), run([2.,2.37,3.],.5,2.),
                                      run([2.,2.1,2.55,3.],.25,1.))
    for method in results["methods"].values():
        metrics = method["changes"]["centroid_y_m"]
        np.testing.assert_allclose(metrics["rms"], np.array([2.,1.])/np.sqrt(3))
        assert metrics["ratio"] == pytest.approx(.5)
        assert metrics["cosine"] == pytest.approx(-1.)
        assert method["changes"]["circularity"]["cosine"] is None
        assert method["changes"]["circularity"]["ratio"] is None
