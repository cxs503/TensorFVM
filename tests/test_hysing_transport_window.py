from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from scripts import verify_hysing_pressure_link_history as history


@dataclass
class TransportOptions:
    plic_reconstruction: str = "youngs"


@pytest.fixture
def methods(monkeypatch):
    calls = []
    solver = SimpleNamespace(time=0., tp=TransportOptions(), dx=1., dy=1., alpha=None, u=None, v=None)
    solver.stable_time_step = lambda: .02
    def step(dt):
        calls.append(solver.tp.plic_reconstruction)
        solver.time += dt
    solver.step = step
    monkeypatch.setattr(history, "make_hysing_solver", lambda *args, **kwargs: solver)
    monkeypatch.setattr(history, "bubble_metrics", lambda *args, **kwargs:
                        dict(volume=1., yc=0., circularity=1., rise_velocity=0.))
    monkeypatch.setattr(history, "records", lambda *args: [])
    monkeypatch.setattr(history, "integrated_history_errors", lambda *args: {})
    return calls


def test_restore_on_accepted_starts(methods):
    h = history.run(None, 2, 8, None, .1, transport_switch=(.03, "elvira"), transport_restore_time=.07)
    assert methods == ["youngs", "youngs", "elvira", "elvira", "youngs"]
    assert h["transport_switch"]["first_start_s"] == pytest.approx(.04)
    assert h["transport_window"]["first_restored_start_s"] == pytest.approx(.08)
    assert h["transport_window"]["steps_with_alternate_method"] == 2


def test_skip_empty_window(methods):
    with pytest.raises(ValueError, match="no accepted step starts inside"):
        history.run(None, 2, 8, None, .1, transport_switch=(.022, "elvira"), transport_restore_time=.028)
    assert methods == ["youngs", "youngs"]


def test_original_one_way_switch(methods):
    h = history.run(None, 2, 8, None, .1, transport_switch=(.03, "elvira"))
    assert methods == ["youngs", "youngs", "elvira", "elvira", "elvira"]
    assert "transport_window" not in h
    assert h["transport_switch"]["final"] == "elvira"
