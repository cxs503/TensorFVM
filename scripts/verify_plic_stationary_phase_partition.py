"""Two recirculating reservoirs with a material interface on a zero-normal-flow face."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.vof_plic import advect_plic


def circulation(n):
    h=1./n
    x=torch.arange(n+1,dtype=torch.float64)*h
    wave=torch.sin(2*math.pi*x)
    wave[[0,n//2,n]]=0.
    psi=.03*wave[:,None]*wave[None,:]
    u=psi.diff(dim=0)/h
    v=-psi.diff(dim=1)/h
    return u,v


def trial(n,method,complementary,initial_order,steps):
    u,v=circulation(n)
    h=1./n
    dt=.27*h/max(u.abs().max().item(),v.abs().max().item())
    initial=u.new_zeros(n,n)
    initial[n//2:]=1.
    assert v[n//2].abs().max().item()==0.
    state=initial.clone()
    balance=0.
    for i in range(steps):
        order=initial_order if i%2==0 else initial_order[::-1]
        ledger={}
        new=advect_plic(state,u,v,dt,h,h,order=order,reconstruction=method,conservative_bounds=True,
                        split_compression=True,complementary_split_flux=complementary,flux_ledger=ledger)
        change=-ledger['gas_flux_x'].diff(dim=1)-ledger['gas_flux_y'].diff(dim=0)
        change+=ledger['gas_compression']+ledger['gas_bounds_change']
        balance=max(balance,(state-new-change).abs().max().item())
        state=new
    delta=state-initial
    return dict(n=n,method=method,complementary_split_flux=complementary,initial_order=initial_order,
                time_s=dt*steps,steps=steps,max_fraction_error=delta.abs().max().item(),
                changed_cells=(delta!=0.).sum().item(),absolute_area_error_m2=delta.abs().sum().item()*h*h,
                signed_area_error_m2=delta.sum().item()*h*h,max_cell_balance_error=balance)


def measure():
    return [trial(n,m,c,o,40) for n in (16,32) for m in ('youngs','elvira','lvira')
            for o in ('xy','yx') for c in (False,True)]


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    rows=measure()
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
