"""Measure simultaneous agreement of all three Hysing observables with external ranges."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.compare_hysing_reference_envelope import positive_intervals
from scripts.verify_hysing_featflow import SOURCE, records

FIELDS=("rise_velocity_m_s","centroid_y_m","circularity")


def joint_durations(times,gaps):
    """Exact durations of each three-observable outside-mask for linear signed gaps.

    gaps[observable, reference, time] is solver minus reference. Bit i is set
    when observable i lies strictly outside the range of its references.
    """
    if (gaps.shape!=(3,3,len(times)) or len(times)<2 or not np.isfinite(gaps).all()
            or not np.isfinite(times).all() or np.any(np.diff(times)<=0)):
        raise ValueError("expected finite three-by-three gaps on a strictly increasing clock")
    left,right=gaps[:,:,:-1],gaps[:,:,1:]
    field,group,interval=np.where(((left<0)&(right>0))|((left>0)&(right<0)))
    a,b=left[field,group,interval],right[field,group,interval]
    edges=np.unique(np.r_[times,times[interval]+np.diff(times)[interval]*a/(a-b)])
    dt=np.diff(edges)
    mid=edges[:-1]+.5*dt
    outside=[]
    for row in gaps:
        at_mid=np.array([np.interp(mid,times,g) for g in row])
        outside.append((at_mid>0).all(axis=0)|(at_mid<0).all(axis=0))
    masks=sum((1<<i)*v for i,v in enumerate(outside))
    duration=np.bincount(masks,weights=dt,minlength=8)
    return duration


def measure(reference,histories):
    refs=list(records(reference,2))
    results=[]
    for path in histories:
        raw=path.read_bytes()
        h=json.loads(raw)
        if h["case"]!=2 or not h.get("complementary_split_flux"):
            raise ValueError("expected complementary-flux Hysing case 2 histories")
        t=np.array(h["time_s"])
        start,end=h["comparison_start_s"],t[-1]
        if not (t[0]<=start<end and np.all(np.diff(t)>0)):
            raise ValueError("solver trajectory does not bracket the comparison")
        for group,table,_,digest in refs:
            if digest!=h["files_sha256"][group] or not table[0,0]<=start<end<=table[-1,0]:
                raise ValueError("external reference clock or digest mismatch")
        grid=np.unique(np.concatenate(([start,end],t,*[table[:,0] for _,table,_,_ in refs])))
        grid=grid[(grid>=start)&(grid<=end)]
        gaps=[]
        for col,key in zip((4,3,2),FIELDS,strict=True):
            s=np.interp(grid,t,[r[key] for r in h["observations"]])
            gaps.append([s-np.interp(grid,table[:,0],table[:,col]) for _,table,_,_ in refs])
        gaps=np.array(gaps)
        duration=joint_durations(grid,gaps)
        if abs(duration.sum()-(end-start))>1e-11:
            raise ArithmeticError("joint durations do not partition the physical interval")
        outside={}
        for i,k in enumerate(FIELDS):
            separate=sum(positive_intervals(grid,sign*gaps[i])["time_s"] for sign in (1,-1))
            joint=sum(duration[m] for m in range(8) if m&(1<<i))
            if abs(joint-separate)>1e-10:
                raise ArithmeticError("marginal disagrees with independent signed envelope integration")
            outside[k]=separate
        results.append(dict(cells_per_diameter=h["cpd"],history=path.name,sha256=hashlib.sha256(raw).hexdigest(),
                            interval_s=[start,end],outside_time_by_mask_s=duration.tolist(),
                            outside_time_by_field_s=outside,all_inside_percent=100*duration[0]/(end-start)))
    return dict(fields=FIELDS,reference_source=SOURCE,reference_sha256={g:d for g,_,_,d in refs},runs=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("histories",type=Path,nargs="+")
    a=p.parse_args()
    print(json.dumps(measure(a.reference,a.histories),indent=2,allow_nan=False))
