"""Compare polygon areas from exported binary64 vertices to nominal sectors."""
from decimal import Decimal, localcontext
import argparse
import json
import math
from pathlib import Path
import numpy as np
from tensorfvm.annular import AnnularConfig, solve

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
root = parser.parse_args().output_dir
root.mkdir(parents=True, exist_ok=True)
results = []
area_limit = 2e-14
column_limit = 1e-11
for gap in (.2, 2**-40):
    for nt in (32, 64, 128):
        nr = 16
        cfg = AnnularConfig(nr=nr, ntheta=nt, inner_radius_m=.75,
                            outer_radius_m=.75*(1+gap), pressure_gradient_pa_m=3.,
                            viscosity_pa_s=.125)
        f = solve(cfg)['fields']
        vertices = f['vertices_m']
        reference_area = np.empty((nr, nt))
        with localcontext() as ctx:
            ctx.prec = 80
            for j,i in np.ndindex(nr, nt):
                points = [tuple(map(Decimal.from_float, vertices[y,x]))
                          for y,x in ((j,i),(j+1,i),(j+1,i+1),(j,i+1))]
                twice = sum(x*v-y*u for (x,y),(u,v) in zip(points, points[1:]+points[:1]))
                if twice <= 0:
                    raise ValueError(f"nonpositive oriented polygon area in cell {(j, i)}")
                reference_area[j,i] = float(twice/2)
        dr = (cfg.outer_radius_m-cfg.inner_radius_m)/nr
        nominal = dr*(cfg.inner_radius_m+(np.arange(nr)+.5)*dr)*math.sin(2*math.pi/nt)
        actual_source = f['source_force_n_m'].reshape(nr,nt)
        c = f['diffusion_coefficient_pa_s'][:(nr+1)*nt].reshape(nr+1,nt)
        def columns(area):
            profile = np.empty((nr,nt))
            for i,k in enumerate(c.T):
                a = np.diag(k[:-1]+k[1:])-np.diag(k[1:-1],1)-np.diag(k[1:-1],-1)
                profile[:,i] = np.linalg.solve(a,cfg.pressure_gradient_pa_m*area[:,i])
            return profile
        polygon = columns(reference_area)
        ideal = columns(np.broadcast_to(nominal[:,None],reference_area.shape))
        velocity = f['axial_velocity_m_s']
        peak = velocity.max()
        area_err = float(abs(actual_source/(cfg.pressure_gradient_pa_m*reference_area)-1).max())
        column_err = float(abs(polygon-velocity).max()/peak)
        results.append(dict(gap=gap,sectors=nt,source_relative_error=area_err,
                            polygon_nominal_area_difference=float(abs(reference_area/nominal[:,None]-1).max()),
                            polygon_column_relative_error=column_err,
                            nominal_column_spread=float(np.ptp(ideal,axis=1).max()/peak),
                            source_gate=area_limit,column_gate=column_limit,passed=area_err<area_limit and column_err<column_limit))
        np.savez_compressed(root/f'area-attribution-{gap}-{nt}.npz',vertices=vertices,area=reference_area,
                            nominal_area=nominal,velocity=velocity,polygon_columns=polygon,nominal_columns=ideal)
(root/'area-attribution.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results))
failed = [row for row in results if not row['passed']]
if failed:
    raise SystemExit(f"{len(failed)} of {len(results)} annular source comparisons failed")
