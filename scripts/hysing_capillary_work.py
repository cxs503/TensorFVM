"""Match affine capillary work on each separated interior interface band of a CPU MAC grid."""
import numpy as np
import torch
from scipy import ndimage


def matched_forces(alpha,balanced,target,dx,dy,*,diagnostics=None):
    """Preserve the balanced field locally while matching six affine-force constraints.

    The isotropic part is a discrete scalar-pressure gradient. The remaining
    adjustment minimizes the squared correction weighted by inverse interface
    gradient magnitude. Work on each disjoint interior band independently.
    """
    values=alpha.detach().numpy()
    gradients=(np.diff(values,axis=1)/dx,np.diff(values,axis=0)/dy)
    # Use the same mixed-cell cutoff that defines a reconstructed facet.
    eps=1.e-12
    active=(values>eps) & (values<1.-eps)
    active[:,:-1] |= abs(gradients[0])*dx>eps
    active[:,1:] |= abs(gradients[0])*dx>eps
    active[:-1] |= abs(gradients[1])*dy>eps
    active[1:] |= abs(gradients[1])*dy>eps
    band=ndimage.binary_dilation(active,structure=np.ones((3,3),dtype=bool))
    labels,_=ndimage.label(band,structure=np.ones((3,3),dtype=bool))
    face_labels=(np.maximum(labels[:,:-1],labels[:,1:]),np.maximum(labels[:-1],labels[1:]))
    result=[f.detach().numpy().copy() for f in balanced]
    goal=[f.detach().numpy() for f in target]
    height,width=values.shape
    applied=wall=degenerate=0
    for label,box in enumerate(ndimage.find_objects(labels),1):
        rows,cols=box
        if rows.start==0 or cols.start==0 or rows.stop==height or cols.stop==width:
            wall+=1
            continue
        # A cell band owns both bounding faces. Offsets give coordinates in
        # a common physical basis, important on stretched meshes.
        sites=[(slice(rows.start,rows.stop),slice(cols.start-1,cols.stop)),
               (slice(rows.start-1,rows.stop),slice(cols.start,cols.stop))]
        length=max((rows.stop-rows.start)*dy,(cols.stop-cols.start)*dx)
        arrays=[]
        for k,(region,index) in enumerate(zip(sites,face_labels)):
            mask=index[region]==label
            y,x=np.nonzero(mask)
            x=(x+region[1].start+(1. if k==0 else .5)-.5*(cols.start+cols.stop))*dx/length
            y=(y+region[0].start+(.5 if k==0 else 1.)-.5*(rows.start+rows.stop))*dy/length
            basis=np.stack((np.ones_like(x),x,y))
            grad=gradients[k][region][mask]
            residual=basis@(goal[k][region][mask]-result[k][region][mask])
            arrays.append((basis,grad,residual,mask))
        trace=sum(data[0][k+1]@data[1] for k,data in enumerate(arrays))
        trace_scale=sum(np.abs(data[1]).sum() for data in arrays)
        pressure=(sum(data[2][k+1] for k,data in enumerate(arrays))/trace
                  if abs(trace)>1.e-12*trace_scale else 0.)
        corrections=[]
        for basis,grad,residual,_ in arrays:
            weight=abs(grad)
            adjustment=pressure*grad
            remaining=residual-basis@adjustment
            gram=(basis*weight)@basis.T
            coeff=np.linalg.lstsq(gram,remaining,rcond=1.e-12)[0]
            adjustment+=weight*(coeff@basis)
            # A degenerate narrow interface can lack independent support for
            # an affine direction. Keep the original field on that band.
            if np.linalg.norm(basis@adjustment-residual)>1.e-10*(1.+np.linalg.norm(residual)):
                break
            corrections.append(adjustment)
        if len(corrections)==2:
            applied+=1
            for k,region in enumerate(sites):
                result[k][region][arrays[k][3]]+=corrections[k]
        else:
            degenerate+=1
    if diagnostics is not None:
        diagnostics.update(applied_bands=applied,wall_bands=wall,degenerate_bands=degenerate,
                           force_change_l1=float(sum(np.abs(f-b.detach().numpy()).sum() for f,b in zip(result,balanced)))*dx*dy)
    return tuple(torch.from_numpy(f) for f in result)
