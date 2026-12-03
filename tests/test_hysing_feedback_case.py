import pytest

from scripts import verify_hysing_moment_feedback as feedback


@pytest.mark.parametrize("case_number,expected", [(1, {"case_number":1}), (2, {})])
def test_material_case_has_its_own_warm_checkpoint(monkeypatch, tmp_path, case_number, expected):
    class ReachedWarmStart(Exception):
        pass

    def warm(solver, start, root, settings):
        assert solver.tp.rho_gas == (100. if case_number == 1 else 1.)
        assert solver.tp.sigma == (24.5 if case_number == 1 else 1.96)
        assert settings == dict(cpd=8, exact_disc=True, version=1, **expected)
        raise ReachedWarmStart

    monkeypatch.setattr(feedback.hysing_restart, "warm_start", warm)
    with pytest.raises(ReachedWarmStart):
        feedback.run(tmp_path, 8, 2., exact_disc=True, checkpoint_dir=tmp_path, case_number=case_number)
