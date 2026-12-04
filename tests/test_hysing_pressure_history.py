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
