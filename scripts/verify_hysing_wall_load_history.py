"""Sample pressure loads on independent Hysing time grids without adding time steps."""
import argparse
import json
import math

from scripts.verify_rt0_independent_clocks import pressure_difference_metrics
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales
from tensorfvm.twophase_gap.wall_pressure import tank_pressure_load


def _pressure_brackets(solver, units, sample_times):
    """Interpolate the pressure between accepted states bracketing each physical time."""
    if not sample_times or not all(math.isfinite(t) and t > 0 for t in sample_times) or any(
            t1 >= t2 for t1,t2 in zip(sample_times,sample_times[1:])):
        raise ValueError("expected strictly increasing positive finite observation times")
    clock = units.length_m / units.velocity_m_s
    pressure_unit = units.density_kg_m3 * units.velocity_m_s**2
    if sample_times[0] / clock <= solver.time:
        raise ValueError("first observation must follow the initial solver time")
    end = sample_times[-1] / clock
    left = solver.p.clone()
    left_time = solver.time
    steps = 0
    for target in sample_times:
        target_time = target / clock
        while solver.time < target_time:
            left = solver.p.clone()
            left_time = solver.time
            solver.step(min(solver.stable_time_step(), end-solver.time))
            if solver.time <= left_time:
                raise ArithmeticError("pressure sampling requires an advancing clock")
            steps += 1
        span = solver.time-left_time
        weight = (target_time-left_time)/span
        value = solver.p if target_time == solver.time else left.lerp(solver.p, weight)
        info = dict(left_s=left_time*clock, right_s=solver.time*clock,
                    right_weight=weight, accepted_steps=steps)
        yield value*pressure_unit, info, left*pressure_unit, solver.p*pressure_unit


def pressure_samples(solver, units, sample_times):
    """Yield interpolated pressure and the physical times of its two endpoints."""
    for value, info, _, _ in _pressure_brackets(solver, units, sample_times):
        yield value, info


def interpolation_budget(si, scaled):
    """Decompose interpolated pressure difference using average endpoint weights."""
    p, clock, left, right = si
    q, converted, qleft, qright = scaled
    w, z = clock["right_weight"], converted["right_weight"]
    average = .5*(w+z)
    endpoints = (1-average)*(left-qleft) + average*(right-qright)
    weights = .5*(w-z)*((right-left)+(qright-qleft))
    error = p-q
    def centered(field):
        return field-field.mean()

    error_c = centered(error)
    total = error_c.square().mean().item()
    result = dict(same_right_step=clock["accepted_steps"]==converted["accepted_steps"],
                  maximum_closure_residual_Pa=(error-endpoints-weights).abs().max().item())
    if result["maximum_closure_residual_Pa"] > 1e-10*max(1.,p.abs().max().item(),q.abs().max().item()):
        raise ArithmeticError("endpoint and weight contributions fail pressure closure")
    for name,part in (("endpoint_fields", endpoints), ("time_weights", weights)):
        field=centered(part)
        result[name]=dict(centered_rms_Pa=field.square().mean().sqrt().item(),
                          covariance_share=(field*error_c).mean().item()/total if total else None)
    return result


def measure(cells, times, *, decompose=False, resolve_walls=False):
    scales = [HysingUnitScales(1.,1.,1.), HysingUnitScales(.5,.7,1000.)]
    streams = []
    for scale in scales:
        solver = make_hysing_rt0_solver(2,cells,unit_scales=scale,formulation="rt0_capillary",
                                         canonical_material_units=True, complementary_split_flux=True,
                                         face_curvature="height_circular_resolved_extension")
        streams.append(_pressure_brackets(solver, scale, times))
    dx = .5/cells
    records = []
    for t,native,converted in zip(times,*streams,strict=True):
        si,clock_si = native[:2]
        scaled,clock_scaled = converted[:2]
        error = si-scaled
        wall = tank_pressure_load(error,dx,dx,resolve_walls=resolve_walls)
        records.append(dict(time_s=t, si_clock=clock_si, scaled_clock=clock_scaled,
                            pressure_gauge=pressure_difference_metrics(error,dx), wall_residual=wall))
        if decompose:
            records[-1]["interpolation_budget"] = interpolation_budget(native,converted)
    return dict(cells_per_diameter=cells,case=2,scaled_units=dict(length_m=.5,velocity_m_s=.7,density_kg_m3=1000.),
                samples=records)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--times", type=float, nargs="+", required=True)
    parser.add_argument("--decompose", action="store_true", help="measure pressure changes due to endpoints and interpolation weights")
    parser.add_argument("--resolve-walls", action="store_true", help="report each wall load relative to the mean pressure difference")
    args=parser.parse_args()
    print(json.dumps(measure(args.cells,args.times,decompose=args.decompose,resolve_walls=args.resolve_walls),indent=2,allow_nan=False))
