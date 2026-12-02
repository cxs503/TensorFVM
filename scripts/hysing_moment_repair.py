"""Conserve the aggregate first moment while making cell moments geometrically realizable."""
import math
import numpy as np
from scipy.optimize import minimize
import torch
from tensorfvm.vof_plic import cut_centered_moments, moment_aligned_normal


def aggregate_state(f, target):
    """Return realizable per-cell moments on the ray of a block's target sum.

    The extremal linear functional on each fixed-area cell is attained by
    its support half-plane. Summing the individual extremizers traces the
    boundary of the attainable aggregate (Minkowski sum).
    """
    dominant = target.abs().argmax().item()
    other = 1-dominant
    length = target.norm()
    if length==0.:
        return f.new_zeros((*f.shape,2)),True
    outward = target/length
    supporting = cut_centered_moments(f,(-outward).expand(*f.shape,2))
    if length > (supporting*outward).sum()+2.e-14:
        return supporting,False
    q = target.abs()
    ratio = float(q[other]/q[dominant])
    small = torch.minimum(f,1.-f)
    small = small[small>0.]
    if small.numel()==0:
        return supporting,bool(length<=2.e-14)
    # Sum support moments directly in one octant. For every fixed fraction
    # mx' = -s*my', so the aggregate residual has positive derivative.
    base = .5*small*(1.-small)
    scale = (2.*small).sqrt()/3.
    lo,hi = 0.,1.
    slope = ratio
    for _ in range(56):
        if slope==0. or slope==1.:
            break
        triangle = small<.5*slope
        z = math.sqrt(slope)
        mx = torch.where(triangle,small*(.5-scale*z),base-slope*slope/24.)
        my = torch.where(triangle,small*(.5-scale/z),slope/12.)
        residual = float(my.sum()-ratio*mx.sum())
        derivative = float(torch.where(triangle,.5*(small/slope)*(scale/z),1./12.).sum())*(1.+ratio*slope)
        if derivative==0.:
            break
        step = residual/derivative
        if abs(step)<=2.e-15 or hi-lo<=4.e-15:
            break
        if residual<0.:
            lo=slope
        else:
            hi=slope
        candidate = slope-step
        slope = candidate if lo<candidate<hi else .5*(lo+hi)
    n = torch.ones_like(target)
    n[dominant] = -1.
    n[other] = -slope
    n *= target.sign()
    extrema = cut_centered_moments(f,n.expand(*f.shape,2))
    maximum = extrema.sum(dim=tuple(range(f.ndim))).norm()
    if length>maximum+2.e-14:
        return extrema,False
    scale = (length/maximum.clamp_min(torch.finfo(f.dtype).tiny)).clamp_max(1.)
    return extrema*scale,True


def project_moments(f, target):
    """Euclidean projection of 2-D moments onto the fixed-fraction bodies (NumPy)."""
    small = np.minimum(f,1.-f)
    x,y = np.abs(target).T
    major,minor = np.maximum(x,y),np.minimum(x,y)
    # The radial half-plane direction gives a fast inside test and brackets
    # the closest boundary normal together with the target's own direction.
    ratio = np.divide(minor,major,out=np.zeros_like(f),where=major>0.)
    product = 12.*small*(1.-small)
    trapezoid = ratio*product/(1.+np.sqrt(1.+product*ratio**2))
    scale = np.sqrt(2.*small)/3.
    offset = .5*(1.-ratio)
    denominator = offset+np.sqrt(offset**2+4.*ratio*scale**2)
    root = np.divide(2.*scale,denominator,out=np.zeros_like(f),where=denominator>0.)
    radial = np.where(trapezoid<=2.*small,trapezoid,root**2)
    cap = np.where(radial<=2.*small,.5*small*(1.-small)-radial**2/24.,
                   small*(.5-scale*np.sqrt(radial)))
    result = target.copy()
    result[small==0.] = 0.
    outside = (small>0.) & (major>cap)
    if not outside.any():
        return result
    a,b = major[outside],minor[outside]
    fsmall = small[outside]
    scale = scale[outside]
    base = .5*fsmall*(1.-fsmall)
    lo = np.minimum(ratio[outside],radial[outside])
    hi = np.maximum(ratio[outside],radial[outside])
    slope = .5*(lo+hi)
    for _ in range(64):
        # The support curve has mx' = -s * my'. A Newton step normal
        # to that curve gives the Euclidean projection of the outside point.
        safe = np.maximum(slope,2.*fsmall)
        z = np.sqrt(safe)
        triangle = slope>2.*fsmall
        mx = np.where(triangle,fsmall*(.5-scale*z),base-slope*slope/24.)
        my = np.where(triangle,fsmall*(.5-scale/z),slope/12.)
        residual = (b-my)-slope*(a-mx)
        derivative = (a-mx)+(1.+slope**2)*np.where(triangle,.5*(fsmall/safe)*(scale/z),1./12.)
        step = np.divide(residual,derivative,out=np.zeros_like(slope),where=derivative>0.)
        settled = (residual==0.) | (hi-lo<=4.e-15) | ((derivative>0.) & (abs(step)<=2.e-15))
        if settled.all():
            break
        lo = np.where(residual>0.,slope,lo)
        hi = np.where(residual<=0.,slope,hi)
        newton = slope+step
        candidate = np.where((newton>lo)&(newton<hi)&(derivative>0.),newton,.5*(lo+hi))
        slope = np.where(settled,slope,candidate)
    first = np.where(x[outside]>=y[outside],mx,my)
    second = np.where(x[outside]>=y[outside],my,mx)
    result[outside] = np.column_stack((first,second))*np.sign(target[outside])
    return result


def closest_state(f,m,fallback):
    """Minimize squared displacement subject to realizability and the block sum."""
    values = m.detach().cpu().numpy()
    fraction = f.detach().cpu().numpy()
    target = values.sum(axis=0)
    def dual(shift):
        z = values+shift
        p = project_moments(fraction,z)
        cost = np.sum(z*p-.5*p*p) - shift@target
        return cost,p.sum(axis=0)-target
    opt = minimize(dual,np.zeros(2),jac=True,method="L-BFGS-B",
                   options=dict(ftol=0.,gtol=1e-14,maxiter=120))
    result = project_moments(fraction,values+opt.x)
    residual = target-result.sum(axis=0)
    # Remove optimizer tolerance using any cell that can absorb the residual.
    # Otherwise use the constructive feasible state with the same block sum.
    moved = result+residual
    feasible = np.max(np.abs(project_moments(fraction,moved)-moved),axis=1)<1e-14
    if not feasible.any():
        return fallback
    result[np.flatnonzero(feasible)[0]] += residual
    candidate = torch.as_tensor(result,dtype=m.dtype,device=m.device)
    if (candidate-m).square().sum()>(fallback-m).square().sum():
        return fallback
    return candidate


def repair(f,m,*,closest=False):
    """Repair the smallest resolved square blocks, rechecking larger blocks if needed."""
    normal = moment_aligned_normal(f,m,f.new_tensor([1.,0.]).expand_as(m))
    bound = cut_centered_moments(f,normal).norm(dim=-1)
    length = m.norm(dim=-1)
    bad = length>bound+8*torch.finfo(f.dtype).eps
    result = m.clone()
    levels = []
    block = 2
    while bool(bad.any()):
        fixed = []
        for j,i in torch.unique(bad.nonzero()//block,dim=0).tolist():
            sl = (slice(j*block,(j+1)*block),slice(i*block,(i+1)*block))
            cells = f[sl]
            original = result[sl]
            pending = bad[sl]
            # Try to keep the admissible cells in the block fixed.
            for mask in (pending,torch.ones_like(pending)):
                selected = cells[mask]
                target = original[mask].sum(0)
                if selected.numel()==0:
                    continue
                candidate,ok = aggregate_state(selected,target)
                if not ok:
                    continue
                # Radial projection is nearest along each cell's original
                # moment direction. Retain as much as a conservative blend
                # with a second admissible block state permits.
                x = original[mask]
                n = moment_aligned_normal(selected,x,x.new_tensor([1.,0.]).expand_as(x))
                cap = cut_centered_moments(selected,n).norm(dim=-1)
                projected = x*(cap/x.norm(dim=-1).clamp_min(1.e-300)).clamp_max(1.)[:,None]
                base = projected.sum(0)
                diff = target-base
                dist = diff.norm()
                # The diamond spanned by the four axial cut moments contains
                # a disk of this radius. The block admits the sum of the disks.
                radius = float((.5*selected*(1.-selected)).sum())/math.sqrt(2.)
                if dist>0. and float(target.norm())<radius:
                    unit = diff/dist
                    centre = float(base@unit)
                    travel = -centre+math.sqrt(max(0.,centre**2+radius**2-float(base@base)))
                    if travel>dist:
                        alternative,feasible = aggregate_state(selected,base+travel*unit)
                        if feasible:
                            weight = dist/travel
                            candidate = (1.-weight)*projected+weight*alternative
                if closest:
                    candidate = closest_state(selected,x,candidate)
                original[mask] = candidate
                fixed.append(int(pending.sum()))
                bad[sl] = False
                break
        levels.append(dict(block_cells=block,repaired_blocks=len(fixed),repaired_cells=sum(fixed)))
        if block>=max(f.shape):
            break
        block *= 2
    # Put roundoff-sized boundary excesses back on the realizable surface
    # before these moments are reused as reconstruction inputs.
    normal = moment_aligned_normal(f,result,f.new_tensor([1.,0.]).expand_as(result))
    cap = cut_centered_moments(f,normal).norm(dim=-1)
    radius = result.norm(dim=-1)
    rounding = (~bad) & (radius>cap) & (radius<=cap+64*torch.finfo(f.dtype).eps)
    result[rounding] *= (cap[rounding]/radius[rounding])[:,None]
    return result,levels,int(bad.sum())
