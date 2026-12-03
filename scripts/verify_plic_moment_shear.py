"""Measure a nonuniform shear of periodic thin strips against independent polygon integrals."""
import argparse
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


def face_reference(cells,direction,width,edges,axis):
    """Clip each original strip against the donor region crossing either end face."""
    square = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    n = np.array(direction,dtype=float)
    period = cells/np.linalg.norm(n)
    n /= np.linalg.norm(n)
    positive,negative = np.zeros((2,cells,cells))
    for j,i in np.ndindex(positive.shape):
        t = j if axis==1 else i
        level = .37*period - n @ [i,j]
        level -= period*np.round((level-.5*n.sum())/period)
        strip = clip(clip(square,n,level+.5*width),-n,-level+.5*width)
        # In donor coordinates the final normal position is x+d(y), or y+d(x).
        moved = np.array([1., edges[t+1]-edges[t]])
        if axis==0:
            moved = moved[::-1]
        positive[j,i],_ = polygon_area_moment(clip(strip,-moved,edges[t]-1.))
        negative[j,i],_ = polygon_area_moment(clip(strip,moved,-edges[t]))
    positive = np.roll(positive,1,axis=axis)
    return torch.from_numpy(positive),torch.from_numpy(negative)


def measure(direction,width,axis,profile,cells=16, *, centroid_bands=False, anisotropic_bands=False):
    f,m,_ = reference(cells,direction,width,(0.,0.))
    t = np.arange(cells+1)/cells
    if profile=="tent":
        edges = 1.-4.*np.abs(t-.5)
    elif profile=="opposed":
        edges = np.where(np.arange(cells+1)%2==0,-.375,.625)
    else:
        edges = .65*np.sin(2.*np.pi*t)
    ledger = {}
    new,first = shear_periodic_moments(f,m,edges,axis=axis,face_fluxes=True,flux_ledger=ledger,centroid_bands=centroid_bands, anisotropic_bands=anisotropic_bands)
    tag = "x" if axis==1 else "y"
    positive,negative = face_reference(cells,direction,width,edges,axis)
    pos = ledger["gas_positive_"+tag].narrow(axis,0,cells)
    flux = ledger["gas_flux_"+tag].narrow(axis,0,cells)
    # Exact positive area under each linear displacement.
    a,b=edges[:-1],edges[1:]
    pa,pb=np.maximum(a,0.),np.maximum(b,0.)
    throughput=.5*(pa+pb)*np.where(a*b<0., (pa+pb)/np.maximum(np.abs(a-b),1.e-30),1.)
    expected_liquid=torch.from_numpy(throughput[:,None] if axis==1 else throughput[None,:])-positive
    liquid=ledger["liquid_positive_"+tag].narrow(axis,0,cells)
    balance = new-f+ledger["gas_flux_x"].diff(dim=1)+ledger["gas_flux_y"].diff(dim=0)
    exact,em = sheared_reference(cells,direction,width,edges,axis)
    return dict(direction=direction,width_cells=width,axis=axis,profile=profile,
                max_fraction_error=float((new-exact).abs().max()),
                max_moment_error=float((first-em).abs().max()),
                max_positive_face_error=float((positive-pos).abs().max()),
                max_negative_face_error=float((negative-pos+flux).abs().max()),
                max_positive_liquid_error=float((liquid-expected_liquid).abs().max()),
                max_cell_balance_error=float(balance.abs().max()),
                total_area_error=float(new.sum()-f.sum()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centroid-bands", action="store_true")
    parser.add_argument("--anisotropic-bands", action="store_true")
    args = parser.parse_args()
    results=[measure(n,w,axis,profile,centroid_bands=args.centroid_bands, anisotropic_bands=args.anisotropic_bands) for n in ((1,0),(0,1),(2,-1),(1,1))
             for w in (.25,.75) for axis in (0,1) for profile in ("tent","sine","opposed")]
    print(json.dumps(results,indent=2,allow_nan=False))
