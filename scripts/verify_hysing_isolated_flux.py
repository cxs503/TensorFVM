"""Measure one-step transport uncertainty for a mixed cell surrounded by liquid."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from tensorfvm.vof_plic import advect_plic


def gas_strip_bounds(gas, courant):
    """Sharp bounds on gas area inside a swept strip in a unit-area donor."""
    if not 0 <= gas <= 1 or not 0 <= courant <= 1:
        raise ValueError("gas area and swept width must lie in the unit interval")
    return max(0., gas-(1.-courant)), min(gas,courant)


def centred_disk_flux(gas,courant):
    radius = math.sqrt(gas/math.pi)
    if radius > .5:
        raise ValueError("disk does not fit inside its cell")
    cut = .5-courant
    if cut >= radius:
        return 0.
    if cut <= -radius:
        return gas
    return radius**2*math.acos(cut/radius)-cut*math.sqrt(radius**2-cut**2)


def probe(gas,courant, *, isolated_disk_flux=False):
    # Recreate the measured local stencil in a liquid collar. The prescribed
    # velocity is nonzero in only one axis, making the second sweep the identity.
    alpha=torch.ones((7,7),dtype=torch.float64)
    alpha[3,3]=1.-gas
    observations={}
    for direction,(axis,sign) in {"east":("x",1),"west":("x",-1),"north":("y",1),"south":("y",-1)}.items():
        u=alpha.new_full((7,8),sign*courant if axis=="x" else 0.)
        v=alpha.new_full((8,7),sign*courant if axis=="y" else 0.)
        ledger={}
        moved=advect_plic(alpha,u,v,1.,1.,1.,order="xy" if axis=="x" else "yx",
                          flux_ledger=ledger,reconstruction="lvira_l1",split_compression=True,
                          conservative_bounds=True,direct_phase_flux=True,isolated_disk_flux=isolated_disk_flux)
        face=(3,3+int(sign>0)) if axis=="x" else (3+int(sign>0),3)
        flux=sign*float(ledger["gas_flux_"+axis][face])
        lost=float(moved[3,3]-alpha[3,3])
        if abs(flux-lost)>2e-14 or abs(float((1-moved).sum())-gas)>2e-14:
            raise ArithmeticError("face transport disagrees with donor loss or total gas")
        observations[direction]=flux
    low,high=gas_strip_bounds(gas,courant)
    disk=centred_disk_flux(gas,courant)
    if not all(low-2e-14<=f<=high+2e-14 for f in (*observations.values(),disk)):
        raise ArithmeticError("swept gas violates the sharp inventory interval")
    return dict(courant=courant,lower=low,upper=high,centred_disk=disk,observed=observations)


def integer_translation(gas, steps, *, isolated_disk_flux):
    """Move the disk by one cell using substeps and compare with its exact shift."""
    # Keep even a reconstruction moving a full cell per substep away from the boundary.
    nx = 9 + steps
    alpha = torch.ones((9, nx), dtype=torch.float64)
    alpha[4, 4] = 1. - gas
    expected = torch.roll(1. - alpha, shifts=1, dims=1)
    u = alpha.new_full((9, nx + 1), 1. / steps)
    v = alpha.new_zeros((10, nx))
    for step in range(steps):
        alpha = advect_plic(alpha, u, v, 1., 1., 1., order="xy" if step % 2 == 0 else "yx",
                            reconstruction="lvira_l1", split_compression=True, conservative_bounds=True,
                            direct_phase_flux=True, isolated_disk_flux=isolated_disk_flux)
        if abs(float((1. - alpha).sum() - expected.sum())) > 2e-14:
            raise ArithmeticError("substep gas area is not conserved")
    actual = 1. - alpha
    centre = (actual * torch.arange(nx, dtype=alpha.dtype)).sum() / actual.sum()
    mass_error = float(actual.sum() - expected.sum())
    if abs(mass_error) > 2e-14:
        raise ArithmeticError("integer-translation gas area is not conserved")
    return dict(steps=steps, courant=1./steps, displacement_in_cells=float(centre)-4.,
                misplaced_cell_area=float((actual-expected).abs().sum()/2), mass_error=mass_error)


def measure(path, *, isolated_disk_flux=False):
    raw=path.read_bytes()
    data=json.loads(raw)
    n=data["cpd"]
    alpha=torch.tensor(data["terminal_liquid_fraction"],dtype=torch.float64)
    if data["case"]!=2 or data["time_s"][-1]!=3 or alpha.shape!=(4*n,2*n):
        raise ValueError("expected a complete full-tank Case 2 field")
    cells=[]
    for j,i in torch.nonzero((alpha>1e-6)&(alpha<1-1e-6)).tolist():
        if j==0 or i==0 or j==alpha.shape[0]-1 or i==alpha.shape[1]-1:
            continue
        ring=alpha[j-1:j+2,i-1:i+2].flatten()
        if not bool((torch.cat((ring[:4],ring[5:]))==1).all()):
            continue
        gas=float(1-alpha[j,i])
        cells.append(dict(row=j,column=i,gas_fraction=gas,area_m2=gas*(.5/n)**2,
                          cases=[probe(gas,c,isolated_disk_flux=isolated_disk_flux) for c in (.125,.25,.49,.5,.51,.75)]))
    return dict(history=path.name,sha256=hashlib.sha256(raw).hexdigest(),cells_per_diameter=n,
                cell_width_m=.5/n,tank_gas_area_m2=float((1-alpha).sum())*(.5/n)**2,cells=cells)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("history",type=Path)
    p.add_argument("--isolated-disk-flux", action="store_true")
    args=p.parse_args()
    result=measure(args.history,isolated_disk_flux=args.isolated_disk_flux)
    if args.isolated_disk_flux:
        result["isolated_disk_flux"]=True
        for cell in result["cells"]:
            cell["one_cell_translation"] = {
                name: [integer_translation(cell["gas_fraction"], steps, isolated_disk_flux=enabled)
                       for steps in (1, 2, 4, 8)]
                for name, enabled in (("planar", False), ("disk", True))
            }
    print(json.dumps(result,indent=2,allow_nan=False))
