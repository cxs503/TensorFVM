"""Rigid rotation of an off-axis TP2D-area disk with independent cut-area and centroid histories."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from tensorfvm.vof_verification.geometry import circle_alpha, disk_rect_area
if __package__:
    from .hysing_mac_streamfunction import MACStreamfunction
    from .hysing_material_triangles import material_triangles, triangle_inventory
    from .verify_hysing_material_transport import transport
else:
    from hysing_mac_streamfunction import MACStreamfunction
    from hysing_material_triangles import material_triangles, triangle_inventory
    from verify_hysing_material_transport import transport


def run(cpd, radius, subdivisions, smooth):
    length, h = .5, .5/cpd
    cx, cy = length/2, length/2
    orbit = .05
    area = math.pi*radius**2
    edges = np.arange(cpd+1)*h
    r = np.hypot(edges[None,:]-cx, edges[:,None]-cy)
    # Angular speed 1 rad/s throughout the exact orbit and its disk.
    t = np.clip((r-.13)/.09,0.,1.)
    psi = -.5*r**2*(1.-t*t*(3.-2.*t))
    u, v = np.diff(psi,axis=0)/h, -np.diff(psi,axis=1)/h
    velocity = MACStreamfunction(u,v,h,h) if smooth else None
    alpha = 1.-circle_alpha(cpd,cpd,length,length,(cx+orbit,cy),radius)
    points, indices, weights = material_triangles(alpha,h,h,subdivisions)
    interval = 2.*math.pi/32
    steps = max(1,math.ceil(interval*.13/(.18*h)))
    rows = []
    for k in range(33):
        angle = k*interval
        x, y = cx+orbit*math.cos(angle), cy+orbit*math.sin(angle)
        exact = disk_rect_area(x,y,radius,0.,length,0.,cy)
        obs = triangle_inventory(points,indices,weights,cy)
        vertices = points[indices]
        observed_x = float(weights@vertices[:,:,0].mean(axis=1)/weights.sum())
        rows.append(dict(time_s=angle, exact_skirt_m2=exact, measured_skirt_m2=obs['skirt_m2'],
                         error_per_disk=(obs['skirt_m2']-exact)/area,
                         centroid_error_m=math.hypot(observed_x-x,obs['gas_centroid_y_m']-y),
                         inverted_weight_share=obs['inverted_weight_share'],
                         relative_area_distortion=obs['relative_area_distortion']))
        if k < 32:
            points = transport(points,u,v,h,h,interval,steps,velocity)
    return dict(cells_per_parent_diameter=cpd,subdivisions=subdivisions,steps_per_orbit=steps*32,
                interpolation="bicubic_streamfunction" if smooth else "normal_linear",radius_m=radius,
                max_error_per_disk=max(abs(r['error_per_disk']) for r in rows),
                max_centroid_error_m=max(r['centroid_error_m'] for r in rows),observations=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpd",type=int,nargs="+",choices=(16,32,64,128),default=(16,32,64))
    p.add_argument("--subdivisions",type=int,nargs="+",default=(1,2,4))
    args = p.parse_args()
    directory = Path(__file__).resolve().parents[1]/"docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
    ref = json.loads((directory/"hysing_shape_reference.json").read_text())["cases"]["2"]["TP2D"]
    radius = math.sqrt(ref["digitized_traces"][1]["chord_closed_area_m2"]/math.pi)
    runs = [run(n,radius,m,smooth) for n in args.cpd for m in args.subdivisions for smooth in (False,True)]
    print(json.dumps(dict(source=ref["source"],runs=runs),indent=2,allow_nan=False))
