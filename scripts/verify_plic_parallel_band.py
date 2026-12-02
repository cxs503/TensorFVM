"""Check two-plane moment inversion against polygon clipping and polygon first moments."""
import json
import numpy as np
import torch

from tensorfvm.vof_plic import band_plane_constants, reconstruct, shared_band_apertures, shared_gas_apertures
if __package__:
    from .verify_hysing_plic_components import inventory_from_faces
    from .verify_hysing_reference_grid import polygon_face_apertures
else:
    from verify_hysing_plic_components import inventory_from_faces
    from verify_hysing_reference_grid import polygon_face_apertures


def clip(vertices, normal, cut):
    result = []
    for i, point in enumerate(vertices):
        previous = vertices[i-1]
        a,b = previous @ normal-cut, point @ normal-cut
        if (a <= 0.) != (b <= 0.):
            result.append(previous + a/(a-b)*(point-previous))
        if b <= 0.:
            result.append(point)
    return result


def polygon_area_moment(vertices):
    if len(vertices) < 3:
        return 0.,np.zeros(2)
    points = np.array(vertices)-.5
    following = np.roll(points,-1,axis=0)
    cross = points[:,0]*following[:,1]-points[:,1]*following[:,0]
    return .5*cross.sum(), (cross @ (points+following))/6.


def measure():
    square = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    rows = []
    for degrees in (0.,17.,43.,71.,90.,124.,179.,235.):
        rad = np.deg2rad(degrees)
        n = np.array([np.cos(rad),np.sin(rad)])
        for width in (.02,.125,.25,.5,1.):
            for shift in (-.48,-.25,0.,.25,.48):
                centre = n.sum()*.5+shift
                lo,hi = centre-.5*width,centre+.5*width
                native = clip(clip(square,n,hi),-n,-lo)
                area,moment = polygon_area_moment(native)
                if 1.e-12 < area < 1.-1.e-12:
                    rows.append((n,lo,hi,area,moment@n))
    normals = torch.from_numpy(np.stack([r[0] for r in rows]))
    area,mom = [torch.tensor([r[i] for r in rows],dtype=torch.float64) for i in (3,4)]
    low,high = band_plane_constants(area,normals,mom)
    errors = []
    for (n,lo,hi,area,mom),lower,upper in zip(rows,low.tolist(),high.tolist()):
        fitted = clip(clip(square,n,upper),-n,-lower)
        value,moment = polygon_area_moment(fitted)
        overlap = clip(clip(fitted,n,hi),-n,-lo)
        common,_ = polygon_area_moment(overlap)
        errors.append([abs(value-area),abs(moment@n-mom),abs(value+area-2*common)])
    worst = np.max(errors,axis=0)
    return dict(cases=len(rows),max_area_error=worst[0],max_projected_moment_error=worst[1],
                max_symmetric_difference=worst[2])


def strip_control():
    cells = 12
    square = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    results = []
    for degrees in (0.,17.,43.,90.):
        rad = np.deg2rad(degrees)
        n = np.array([np.cos(rad),np.sin(rad)])
        n[np.abs(n)<1.e-15] = 0.
        normals = torch.from_numpy(n).expand(cells,cells,2)
        for width in (.25,.5,1.,2.):
            for shift in (0.,.25):
                centre = .5*cells*n.sum()+shift
                lo,hi = centre-.5*width,centre+.5*width
                whole = clip(clip(cells*square,n,hi),-n,-lo)
                gas,moments = np.zeros((cells,cells)),np.zeros((cells,cells))
                for j,i in np.ndindex(gas.shape):
                    offset = i*n[0]+j*n[1]
                    fragment = clip(clip(square,n,hi-offset),-n,offset-lo)
                    gas[j,i],moment = polygon_area_moment(fragment)
                    moments[j,i] = moment@n
                f = torch.from_numpy(gas.clip(0.,1.))
                low,high = band_plane_constants(f,normals,torch.from_numpy(moments))
                dual = shared_band_apertures(f,normals,low,high)
                alpha = 1.-f
                single = shared_gas_apertures(alpha,*reconstruct(alpha,plane_tolerance=0.))
                native = polygon_face_apertures([np.asarray(whole).tolist()],cells,cells,1.,1.)
                row = dict(rotation_deg=degrees,width_cells=width,offset_cells=shift)
                for name,faces in (("youngs",single),("band",dual),("native",native)):
                    x,y = [np.asarray(q) for q in faces]
                    budget = inventory_from_faces(f.numpy(),1.,x,y,(1.e-8,))[0]
                    row[name] = dict(components=budget["count"],detached_fraction=budget["detached_m2"]/budget["total_m2"],
                                     max_aperture_error=max(np.max(abs(x-native[0])),np.max(abs(y-native[1]))))
                results.append(row)
    return results


if __name__ == "__main__":
    print(json.dumps(dict(geometry=measure(),strips=strip_control()),indent=2,allow_nan=False))
