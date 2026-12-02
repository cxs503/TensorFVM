"""Compare translated periodic thin strips with freshly clipped polygons at each time."""
import json
import numpy as np
import torch

from tensorfvm.vof_plic import estimate_band_normal, translate_periodic_band
if __package__:
    from .verify_plic_parallel_band import clip, polygon_area_moment
else:
    from verify_plic_parallel_band import clip, polygon_area_moment


def reference(cells, direction, width, displacement):
    """Exact square-cell integrals of parallel strips on a periodic square."""
    square = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    normal = np.asarray(direction,dtype=float)
    norm = np.linalg.norm(normal)
    period = cells/norm
    normal /= norm
    centre = .37*period + normal@displacement
    gas = np.zeros((cells,cells))
    moments = np.zeros((*gas.shape,2))
    for j,i in np.ndindex(gas.shape):
        distance = centre - (i*normal[0]+j*normal[1])
        position = distance-period*np.round((distance-.5*normal.sum())/period)
        polygon = clip(clip(square,normal,position+.5*width),-normal,-position+.5*width)
        gas[j,i],moments[j,i] = polygon_area_moment(polygon)
    return torch.from_numpy(gas.clip(0.,1.)),torch.from_numpy(moments),torch.from_numpy(normal).expand(cells,cells,2)


def measure(direction, width, step, count, cells=12, infer_normal=False):
    f,m,n = reference(cells,direction,width,(0.,0.))
    initial = float(f.sum())
    max_area = max_moment = drift = max_sine = 0.
    identified = 0
    for k in range(1,count+1):
        normal = n
        if infer_normal:
            estimate,resolved = estimate_band_normal(f,m,periodic=True)
            mixed = (f > 1.e-12) & (f < 1.-1.e-12)
            if bool((mixed & ~resolved).any()):
                raise ValueError("an occupied interface cell has no resolved strip direction")
            max_sine = max(max_sine,float((estimate[...,0]*n[...,1]-estimate[...,1]*n[...,0]).abs().max()))
            identified += int(resolved.sum())
            normal = torch.where(resolved[...,None],estimate,estimate.new_tensor([1.,0.]))
        f,m = translate_periodic_band(f,normal,(m*normal).sum(dim=-1),*step)
        exact,expected,_ = reference(cells,direction,width,np.asarray(step)*k)
        max_area = max(max_area,float((f-exact).abs().max()))
        max_moment = max(max_moment,float((m-expected).abs().max()))
        drift = max(drift,abs(float(f.sum())-initial))
    return dict(direction=direction,width_cells=width,step_cells=step,steps=count,
                max_fraction_error=max_area,max_moment_component_error=max_moment,
                max_total_area_drift_cells=drift,inferred_normal=infer_normal,
                estimated_cell_steps=identified,max_direction_sine_error=max_sine)


if __name__ == "__main__":
    cases = [measure(n,w,d,8,infer_normal=infer) for infer in (False,True) for n in ((1,0),(0,1),(1,1),(2,-1))
             for w in (.25,.75) for d in ((.375,0.),(0.,-.25),(-.25,.375))]
    print(json.dumps(cases,indent=2,allow_nan=False))
