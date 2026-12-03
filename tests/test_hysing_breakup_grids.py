import copy
import math

import numpy as np
import pytest

from scripts import compare_hysing_breakup_grids as breakup


def test_reintegrates_legacy_grid_samples_and_rejects_incomplete_windows(monkeypatch):
    times = [2., 2.5, 3.]
    disk = math.pi * .25**2
    table = np.array([[t, disk, .8, 1., .2] for t in times])
    refs = {g: table for g in ("TP2D", "FreeLIFE", "MooNMD")}
    hashes = {g: {"history": g} for g in refs}
    monkeypatch.setattr(breakup, "records", lambda *_: [(g, t, [], hashes[g]) for g, t in refs.items()])
    frames = [dict(time_s=t, bubble={m: dict(zip(breakup.HISTORY_FIELDS, row[1:]))
                                     for m in breakup.METHODS}) for t, row in zip(times, table)]
    methods = {m: {} for m in breakup.METHODS}
    breakup.summarize_phase_trajectories(methods, frames, refs, trajectory_start=2., trajectory_end=3.)
    for m in methods.values():
        for q in m["reference_envelope"].values():
            del q["below_rms"]
        m.update(fragments=[], errors={g: dict(area_l1_m2=0.) for g in refs}, gas_area_delta_m2=0.)
    base = dict(cpd=8, steps=2, start_s=2., end_s=3., methods=methods, initial_gas_area_m2=disk,
                reference_fragments={g: [] for g in refs}, files_sha256=hashes, source=breakup.SOURCE, paired_history=frames)
    finer = dict(base, cpd=16, feedback_dt_factor=1.)
    result = breakup.summarize(None, [base, finer])
    assert result["successive_grids"][0]["methods"]["moments"]["rise_velocity_m_s"]["rms"] == 0.
    assert result["grids"][8]["methods"]["moments"]["reference_envelope"]["area_m2"]["below_rms"] == 0.
    assert result["grids"][16]["methods"]["moments"]["peak_window_area_drift_m2"] == 0.
    changed = copy.deepcopy(finer)
    changed["methods"]["moments"]["gas_area_delta_m2"] = 1e-8
    with pytest.raises(ValueError, match="terminal gas area"):
        breakup.summarize(None, [base, changed])
    with pytest.raises(ValueError, match="complete"):
        breakup.summarize(None, [base, dict(finer, paired_history=frames[:-1])])
    with pytest.raises(ValueError, match="matching physical controls"):
        breakup.summarize(None, [base, dict(finer, feedback_dt_factor=.5)])
    corrupted = copy.deepcopy(finer)
    corrupted["methods"]["plic_donor"]["reference_envelope"]["area_m2"]["outside_rms"] += 1e-5
    with pytest.raises(ValueError, match="re-integration"):
        breakup.summarize(None, [base, corrupted])


def test_finest_field_verification_reads_the_actual_fraction(monkeypatch, tmp_path):
    import torch

    reference = torch.zeros((4, 2), dtype=torch.float64)
    reference[1, 0] = .25
    alpha = 1. - reference
    alpha[1, 1] = .5
    fractions = {name: dict(alpha=alpha, time=3.) for name in breakup.METHODS}
    checkpoint = tmp_path / "coupled.pt"
    torch.save(dict(states=fractions, steps=1, history="[2, 3]"), checkpoint)
    run = dict(cpd=1, steps=1, paired_history=[2, 3], methods={
        name: dict(errors={"TP2D": dict(area_l1_m2=.125)}) for name in breakup.METHODS})
    monkeypatch.setattr(breakup, "records", lambda *_: [("TP2D", None, [], {})])
    monkeypatch.setattr(breakup, "polygon_cell_moments", lambda *_: (reference, None))
    breakup.verify_terminal_fields(None, run, checkpoint)
    run["methods"]["moments"]["errors"]["TP2D"]["area_l1_m2"] = .124
    with pytest.raises(ValueError, match="terminal gas field"):
        breakup.verify_terminal_fields(None, run, checkpoint)
