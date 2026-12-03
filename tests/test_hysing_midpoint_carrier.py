from types import SimpleNamespace

import pytest
import torch

from scripts.verify_hysing_midpoint_slab import experiment
from scripts.verify_hysing_moment_feedback import FeedbackSolver, prepare_midpoint_carrier


@pytest.mark.parametrize("acceleration", [-.8, .8])
def test_accelerating_slab(acceleration):
    for n in (1,2,4):
        row = experiment(acceleration, n)
        assert abs(row["profiles"]["midpoint"]["centroid_error_m"]) < 1.e-12
        assert row["profiles"]["step_start"]["centroid_error_m"] == pytest.approx(-row["exact_shift_m"]/n)


def test_both_phase_fluxes_use_predicted_carrier_and_advect_old_momentum(monkeypatch):
    s = FeedbackSolver.__new__(FeedbackSolver)
    s.mode, s.material_transport = "moments", True
    s.tp = SimpleNamespace(rho_liquid=1000., rho_gas=1., momentum_advection_scheme="plic_material_fct",
                           directional_plic_momentum=False)
    s.dx, s.dy = .4, .2
    s.alpha = torch.full((3,4), .7)
    u, v = torch.zeros(3,5), torch.zeros(4,4)
    s.midpoint_carrier = (u+.125, v-.08)
    dt = .03
    volumes = (s.midpoint_carrier[0]*dt/s.dx, s.midpoint_carrier[1]*dt/s.dy)
    s.plic_flux_ledger = dict(old_gas_fraction=1.-s.alpha, gas_flux_x=.3*volumes[0], gas_flux_y=.3*volumes[1])
    seen = []

    def check(field, component, old, new, gas_flux, liquid_flux, *args, **kwargs):
        assert field is (u if component==1 else v)
        for gas, liquid, total in zip(gas_flux, liquid_flux, volumes):
            torch.testing.assert_close(gas+liquid, total)
        seen.append(component)
        return torch.zeros_like(field)

    monkeypatch.setattr("tensorfvm.material_momentum.phase_increment", check)
    s._plic_momentum_increment(u, v, dt, None, None)
    assert seen == [1,0]


def test_midpoint_prediction_retries_from_original_state():
    class Predictor:
        time = 2.
        u = v = 0.
        midpoint_carrier = None

        def step(self, dt):
            self.time += dt
            self.u += 2.*dt
            self.v -= dt

        def stable_time_step(self):
            return .25

    s = Predictor()
    dt = prepare_midpoint_carrier(s, .4)
    assert dt <= .25
    assert (s.time,s.u,s.v) == (2.,0.,0.)
    assert s.midpoint_carrier == pytest.approx((dt,-.5*dt))
