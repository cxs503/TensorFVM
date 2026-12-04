"""Isolate independent step selection in the resolved-donor Hysing unit comparison."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_units import record_crossings
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def measure(cells, independent):
    scales = (HysingUnitScales(1.,1.,1.), HysingUnitScales(.5,.7,1000.))
    si, changed = [make_hysing_rt0_solver(2,cells,unit_scales=scale,formulation="rt0_capillary",
                   canonical_material_units=True,face_curvature="height_circular_resolved_extension")
                   for scale in scales]
    length, speed, rho = .5, .7, 1000.
    time_unit, pressure_unit = length/speed, rho*speed**2
    step = 0
    max_clock_difference = 0.
    peak_pressure = 0.
    crossings = {}
    while si.time < 3.:
        dt = min(si.stable_time_step(), changed.stable_time_step()*time_unit, 3.-si.time)
        si.step(dt)
        changed.step(dt/time_unit)
        step += 1
        max_clock_difference = max(max_clock_difference,abs(si.time-changed.time*time_unit))
        pressure = si.p-pressure_unit*changed.p
        centered = pressure-pressure.mean()
        peak_pressure = max(peak_pressure,centered.abs().max().item())
        record_crossings(crossings, (("alpha",si.alpha-changed.alpha,1e-8,.5,.5),
                     ("u_m_s",si.u-speed*changed.u,1e-7,0.,.5),
                     ("v_m_s",si.v-speed*changed.v,1e-7,.5,0.),
                     ("mean_free_p_Pa",centered,1e-3,.5,.5)),si,step)
    if max_clock_difference > 1e-10:
        raise ValueError("shared step did not preserve the common physical clock")
    return dict(cells_per_diameter=cells, shared_steps=step, maximum_clock_difference_s=max_clock_difference,
                terminal_time_s=si.time, converted_terminal_time_s=changed.time*time_unit,
                first_threshold_crossings=crossings, peak_centered_pressure_difference_Pa=peak_pressure,
                final_fraction_difference=(si.alpha-changed.alpha).abs().max().item(),
                final_velocity_difference_m_s=max((si.u-speed*changed.u).abs().max().item(),
                                                  (si.v-speed*changed.v).abs().max().item()),
                final_pressure_difference_Pa=pressure.abs().max().item(),
                independent_final_pressure_difference_Pa=independent["final_pressure_difference_Pa"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("endpoints",type=Path)
    p.add_argument("--cells",type=int,required=True)
    p.add_argument("--check-against",type=Path)
    args = p.parse_args()
    refs = json.loads(args.endpoints.read_bytes())
    original, = [r for r in refs if r["cells_per_diameter"] == args.cells
                 and r["face_curvature"] == "height_circular_resolved_extension"]
    result = measure(args.cells,original)
    if args.check_against:
        ref, = [r for r in json.loads(args.check_against.read_bytes()) if r["cells_per_diameter"] == args.cells]
        compare(result,ref)
    print(json.dumps(result,indent=2,allow_nan=False))
