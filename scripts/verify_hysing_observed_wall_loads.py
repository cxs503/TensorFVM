"""Cross-check sampled RT0 wall loads by quadrature on each physical boundary face."""
import argparse
import contextlib
import io
import json
import math

import numpy as np

from tensorfvm.twophase_gap.hysing_rt0 import main as trajectory_cli, make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def boundary_quadrature(p, dx, dy):
    """Integrate outward pressure traction and its moment at two Gauss points per face."""
    ny, nx = p.shape
    forces = np.zeros(3)
    for values, normal, spacing, fixed in (
        (1.5*p[:, 0]-.5*p[:, 1], (-1, 0), dy, -nx*dx/2),
        (1.5*p[:, -1]-.5*p[:, -2], (1, 0), dy, nx*dx/2),
        (1.5*p[0]-.5*p[1], (0, -1), dx, -ny*dy/2),
        (1.5*p[-1]-.5*p[-2], (0, 1), dx, ny*dy/2),
    ):
        slopes = np.gradient(values, spacing)
        for i, value in enumerate(values):
            centre = (i+.5-len(values)/2)*spacing
            for offset in (-spacing/math.sqrt(12), spacing/math.sqrt(12)):
                x,y = (fixed,centre+offset) if normal[0] else (centre+offset,fixed)
                weight = .5*spacing*(value+slopes[i]*offset)
                fx,fy = weight*normal[0],weight*normal[1]
                forces += (fx,fy,x*fy-y*fx)
    return dict(zip(("force_x_N_per_m","force_y_N_per_m","moment_about_centre_N"),forces.tolist()))


def measure(reference):
    records = []
    for scales in (HysingUnitScales(1.,1.,1.), HysingUnitScales(.5,.7,1000.)):
        options = dict(formulation="rt0_capillary", canonical_material_units=True,
                       complementary_split_flux=True, face_curvature="height_circular_resolved_extension")
        arguments = [str(reference),"--case","2","--cpd","8","--end",".1","--wall-pressure-loads",
                     "--formulation", options["formulation"],"--canonical-material-units","--complementary-split-flux",
                     "--face-curvature",options["face_curvature"],"--length-unit",str(scales.length_m),
                     "--velocity-unit",str(scales.velocity_m_s),"--density-unit",str(scales.density_kg_m3)]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            trajectory_cli(arguments)
        report = json.loads(output.getvalue())
        samples = {}
        for row in report["samples"]:
            t = row["time_s"]
            if samples.setdefault(t,row["wall_pressure_load"]) != row["wall_pressure_load"]:
                raise ArithmeticError("reference groups disagree on the sampled wall pressure load")
        if not samples:
            raise ValueError("expected reference times through 0.1 s")
        solver = make_hysing_rt0_solver(2,8,unit_scales=scales,**options)
        clock = scales.length_m/scales.velocity_m_s
        dx,dy = solver.dx*scales.length_m,solver.dy*scales.length_m
        previous = current = 0.
        right = boundary_quadrature(solver.p.numpy(),dx,dy)
        left = right
        rows = []
        for t,loads in sorted(samples.items()):
            while current < t:
                previous,left = current,right
                solver.step(solver.stable_time_step())
                current = solver.time*clock
                pressure = solver.p.numpy()*(scales.density_kg_m3*scales.velocity_m_s**2)
                right = boundary_quadrature(pressure,dx,dy)
            fraction = (t-previous)/(current-previous) if current>previous else 0.
            independent = {k:left[k]+fraction*(right[k]-left[k]) for k in loads}
            errors = {k:loads[k]-independent[k] for k in loads}
            if any(abs(v)>2e-9 for v in errors.values()):
                raise ArithmeticError("boundary quadrature disagrees with the reported physical load")
            rows.append(dict(time_s=t,load=loads,gauss_reference=independent,residual=errors))
        records.append(dict(units=vars(scales),reference_sha256=report["reference_sha256"],
                            accepted_steps=report["accepted_steps"],samples=rows))
    return records


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    args=parser.parse_args()
    print(json.dumps(measure(args.reference),indent=2,allow_nan=False))
