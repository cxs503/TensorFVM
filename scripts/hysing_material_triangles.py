"""Piecewise-affine material elements from a two-dimensional PLIC fraction field."""
import numpy as np
import torch

from tensorfvm.vof_plic import _triangle_gas_fraction, reconstruct


def signed_areas(vertices):
    a = vertices[:,1]-vertices[:,0]
    b = vertices[:,2]-vertices[:,0]
    return .5*(a[:,0]*b[:,1]-a[:,1]*b[:,0])


def material_triangles(alpha, dx, dy, subdivisions):
    """Tessellate the part of each subcell on the gas side of its PLIC segment."""
    if subdivisions < 1:
        raise ValueError("use at least one material subdivision")
    normal, cut = reconstruct(alpha, method="youngs", plane_tolerance=0.)
    normal, cut, liquid = normal.numpy(), cut.numpy(), alpha.numpy()
    j, i = np.where(liquid < 1.)
    corners = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    triangles = []
    for by in range(subdivisions):
        for bx in range(subdivisions):
            local = (corners+[bx,by])/subdivisions
            margins = normal[j,i]@local.T-cut[j,i,None]
            inside = (margins >= 0.) | (liquid[j,i,None] == 0.)
            full = inside.all(axis=1)
            offsets = np.column_stack((i[full],j[full]))
            squares = local[None,:,:]+offsets[:,None,:]
            triangles.extend((squares[:,[0,1,2]],squares[:,[0,2,3]]))
            for k in np.flatnonzero(inside.any(axis=1) & ~full):
                polygon = []
                for a in range(4):
                    b = (a+1)%4
                    if inside[k,a]:
                        polygon.append(local[a])
                    if inside[k,a] != inside[k,b]:
                        t = margins[k,a]/(margins[k,a]-margins[k,b])
                        polygon.append(local[a]+t*(local[b]-local[a]))
                polygon = np.asarray(polygon)+[i[k],j[k]]
                triangles.append(np.stack((np.broadcast_to(polygon[0], polygon[1:-1].shape),
                                           polygon[1:-1],polygon[2:]),axis=1))
    patches = np.concatenate(triangles)*[dx,dy]
    areas = signed_areas(patches)
    valid = areas > 0.
    points, indices = np.unique(patches[valid].reshape(-1,2),axis=0,return_inverse=True)
    return points, indices.reshape(-1,3), areas[valid]


def triangle_inventory(points, indices, weights, cut_y):
    """Integrate the material area across the cut using affine triangle images."""
    vertices = points[indices]
    heights = torch.from_numpy(-vertices[:,:,1])
    share = _triangle_gas_fraction(*heights.unbind(dim=1), -cut_y).numpy()
    area = signed_areas(vertices)
    return dict(gas_m2=float(weights.sum()), skirt_m2=float(weights@share),
                gas_centroid_y_m=float(weights@vertices[:,:,1].mean(axis=1)/weights.sum()),
                inverted_weight_share=float(weights[area<=0.].sum()/weights.sum()),
                relative_area_distortion=float(np.abs(area-weights).sum()/weights.sum()))
