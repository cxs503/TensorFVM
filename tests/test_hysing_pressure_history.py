import pytest
import torch

from scripts.verify_hysing_wall_load_history import pressure_samples
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


class Ramp:
    def __init__(self):
        self.time = 0.
        self.p = torch.zeros((2,2),dtype=torch.float64)
        self.steps = []

    def stable_time_step(self):
        return .25

    def step(self, dt):
        self.steps.append(dt)
        self.time += dt
        self.p.fill_(3*self.time)


def test_observations_interpolate_in_physical_units_without_changing_steps():
    solver=Ramp()
    units=HysingUnitScales(.5,1.,4.)
    times=[.05,.1,.125,.3]
    rows=list(pressure_samples(solver,units,times))
    assert solver.steps == pytest.approx([.25,.25,.1])
    assert [r[1]['accepted_steps'] for r in rows]==[1,1,1,3]
    assert [r[0][0,0].item() for r in rows]==pytest.approx([24*t for t in times])
    assert rows[-1][1]['right_weight']==1.


@pytest.mark.parametrize("times", [[], [0], [.1,.1], [.1,float('nan')]])
def test_observations_reject_invalid_times(times):
    with pytest.raises(ValueError):
        list(pressure_samples(Ramp(),HysingUnitScales(1.,1.,1.),times))


def test_restart_observations_follow_checkpoint():
    solver = Ramp()
    solver.step(.25)
    with pytest.raises(ValueError, match="initial solver time"):
        list(pressure_samples(solver,HysingUnitScales(1.,1.,1.),[.25]))


def test_quadratic_pressure_interpolation_bias():
    class Quadratic(Ramp):
        def step(self, dt):
            super().step(dt)
            self.p.fill_(self.time**2)

    items = pressure_samples(Quadratic(), HysingUnitScales(1.,1.,1.), [.07,.19,.5])
    for t,(field,clock) in zip([.07,.19,.5],items,strict=True):
        bias = (t-clock["left_s"])*(clock["right_s"]-t)
        assert field[0,0].item()-t*t == pytest.approx(bias,abs=1e-15)


def test_interpolation_budget_separates_endpoint_and_weight_changes():
    from scripts.verify_hysing_wall_load_history import interpolation_budget

    grid = torch.tensor([[0., 1.], [2., 3.]], dtype=torch.float64)
    def state(lo, hi, weight, step):
        return lo.lerp(hi,weight), dict(right_weight=weight,accepted_steps=step),lo,hi
    base=state(grid,3*grid,.75,2)
    only_clock=interpolation_budget(base,state(grid,3*grid,.25,2))
    assert only_clock["time_weights"]["covariance_share"]==pytest.approx(1.)
    assert only_clock["endpoint_fields"]["centered_rms_Pa"]==0.
    only_field=interpolation_budget(base,state(2*grid,4*grid,.75,3))
    assert only_field["endpoint_fields"]["covariance_share"]==pytest.approx(1.)
    assert not only_field["same_right_step"]
    assert only_field["time_weights"]["centered_rms_Pa"]==0.
    assert interpolation_budget(base,base)["time_weights"]["covariance_share"] is None
