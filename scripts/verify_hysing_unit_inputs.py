"""Attribute Case 1 field discrepancies to incoming phase, velocity and pressure."""
import argparse
import json
import math
from pathlib import Path

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver

if __package__:
    from .check_hysing_centroid_feedback import compare
else:
    from check_hysing_centroid_feedback import compare


INPUTS = ("phase", "face_velocity", "pressure")
FIELDS = ("alpha", "u", "v", "p")


def allocate(values):
    """Average the signed marginal change over all six input replacement orders."""
    contributions = {}
    for index, name in enumerate(INPUTS):
        bit = 1 << index
        contributions[name] = sum(
            (values[mask]-values[mask | bit]) / (3*math.comb(2, mask.bit_count()))
            for mask in range(8) if not mask & bit
        )
    return contributions


def run(steps):
    def solver(scaled):
        return make_hysing_solver(1, 16, "plic", bubble_units=scaled, conservative_stress=True,
                                  harmonic_vertex=True, curvature="height_parabola",
                                  material_momentum=True, exact_disc=True)
    si, scaled = solver(False), solver(True)
    arms = [solver(False) for _ in range(8)]
    if si.tp.warm_start_pressure:
        raise ValueError("input substitution requires a cold pressure solve")
    speed = math.sqrt(.5*si.tp.gravity)
    clock = .5/speed
    factors = dict(alpha=1., u=speed, v=speed, p=si.tp.rho_liquid*speed**2)
    rows = []
    step = 0
    while si.time < .5:
        step += 1
        stable = si.stable_time_step()
        if not math.isclose(stable, scaled.stable_time_step()*clock, rel_tol=1e-7):
            raise ValueError("inconsistent step limits before the requested replay")
        dt = min(stable, .5-si.time)
        if step in steps:
            for mask, arm in enumerate(arms):
                arm.set_alpha((scaled.alpha if mask & 1 else si.alpha).clone())
                arm.u = scaled.u*speed if mask & 2 else si.u.clone()
                arm.v = scaled.v*speed if mask & 2 else si.v.clone()
                arm.p = scaled.p*factors["p"] if mask & 4 else si.p.clone()
                arm.time = si.time
                arm._plic_sweeps = si._plic_sweeps
                arm.step(dt)
        si.step(dt)
        scaled.step(dt/clock)
        if step not in steps:
            continue
        measurements = {}
        for field in FIELDS:
            raw = getattr(si, field)
            restored = getattr(scaled, field)*factors[field]
            if not getattr(arms[0], field).equal(raw):
                raise AssertionError(f"native SI restart changed {field}")
            diff = raw-restored
            j, i = divmod(diff.abs().argmax().item(), diff.shape[1])
            corners = [getattr(arm, field)[j,i].item() for arm in arms]
            contributions = allocate(corners)
            last = corners[-1]-restored[j,i].item()
            signed = diff[j,i].item()
            closure = sum(contributions.values())+last-signed
            if abs(closure) > 1e-13*max(1.,abs(signed)):
                raise AssertionError("signed input attribution did not close")
            measurements[field] = dict(row=j, column=i, x_m=(i+(0. if field=="u" else .5))*si.dx,
                y_m=(j+(0. if field=="v" else .5))*si.dy, si_minus_restored=signed,
                native_corner_outputs=corners, input_contributions=contributions,
                restored_input_si_step_minus_scaled_step=last, closure=closure)
        rows.append(dict(step=step, time_s=si.time, dt_s=dt, fields=measurements))
    if len(rows) != len(steps):
        raise ValueError("requested step outside the half-second trajectory")
    return dict(case=1, cells_per_diameter=16, pressure_link="arithmetic", steps=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, nargs="+", default=[47, 56, 58, 61])
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    if len(set(args.steps)) != len(args.steps) or min(args.steps) < 1:
        parser.error("step numbers must be positive and unique")
    result = run(set(args.steps))
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
