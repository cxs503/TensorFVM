"""Measure a nonuniform shear of periodic thin strips against independent polygon integrals."""
import json
import numpy as np
import torch

from tensorfvm.vof_plic import shear_periodic_moments
if __package__:
    from .verify_plic_band_transport import reference
    from .verify_plic_parallel_band import clip,polygon_area_moment
else:
    from verify_plic_band_transport import reference
    from verify_plic_parallel_band import clip,polygon_area_moment


def sheared_reference(cells,direction,width,edges,axis):
    # Pull the two stripe inequalities back to the receiving cell square.
    n = np.asarray(direction,dtype=float)
    norm = np.linalg.norm(n)
    period = cells/norm
    n /= norm
    square = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    gas = np.zeros((cells,cells))
    moment = np.zeros((*gas.shape,2))
    for j,i in np.ndindex(gas.shape):
        row = j if axis==1 else i
        along = 1-axis
        coeff = n.copy()
        coeff[1-along] -= n[along]*(edges[row+1]-edges[row])
        pivot = .37*period - n@np.array([i,j]) + n[along]*edges[row]
        centre = pivot-period*np.round((pivot-.5*coeff.sum())/period)
        trace = clip(clip(square,coeff,centre+.5*width),-coeff,-centre+.5*width)
        gas[j,i],moment[j,i] = polygon_area_moment(trace)
    return torch.from_numpy(gas.clip(0.,1.)),torch.from_numpy(moment)


def measure(direction,width,axis,profile,cells=16):
    f,m,_ = reference(cells,direction,width,(0.,0.))
    t = np.arange(cells+1)/cells
    if profile=="tent":
        edges = 1.-4.*np.abs(t-.5)
    elif profile=="opposed":
        edges = np.where(np.arange(cells+1)%2==0,-.375,.625)
    else:
        edges = .65*np.sin(2.*np.pi*t)
    new,first = shear_periodic_moments(f,m,edges,axis=axis)
    exact,em = sheared_reference(cells,direction,width,edges,axis)
    return dict(direction=direction,width_cells=width,axis=axis,profile=profile,
                max_fraction_error=float((new-exact).abs().max()),
                max_moment_error=float((first-em).abs().max()),
                total_area_error=float(new.sum()-f.sum()))


if __name__=="__main__":
    results=[measure(n,w,axis,profile) for n in ((1,0),(0,1),(2,-1),(1,1))
             for w in (.25,.75) for axis in (0,1) for profile in ("tent","sine","opposed")]
    print(json.dumps(results,indent=2,allow_nan=False))
