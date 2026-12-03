"""Compare MAC transport of phase area and donor-centred moments with independently clipped polygons."""
import argparse
import json
import numpy as np
import torch

from tensorfvm.vof_plic import moment_face_transfers
if __package__:
    from .verify_plic_parallel_band import clip,polygon_area_moment
else:
    from verify_plic_parallel_band import clip,polygon_area_moment


def measure(*, centroid_bands=False, anisotropic_bands=False):
    rng = np.random.default_rng(318)
    square = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    samples = 192
    endpoints = rng.uniform(-1.,1.,(samples,2))
    fields = np.zeros((samples,2))
    first = np.zeros((samples,2,2))
    expected = np.zeros((samples,2,3))
    for j,(bottom,top) in enumerate(endpoints):
        shear = top-bottom
        for donor in (0,1):
            angle = rng.uniform(-np.pi,np.pi)
            normal = np.array([np.cos(angle),np.sin(angle)])
            polygon = clip(square,normal,.5*normal.sum()+rng.uniform(-.45,.45))
            fields[j,donor],first[j,donor] = polygon_area_moment(polygon)
            if donor==0:
                swept = clip(polygon,np.array([-1.,-shear]),bottom-1.)
            else:
                swept = clip(polygon,np.array([1.,shear]),-bottom)
            area,mom = polygon_area_moment(swept)
            expected[j,donor] = [area,*mom]
    rows = []
    for axis in (0,1):
        f = torch.from_numpy(fields)
        m = torch.from_numpy(first)
        disp = torch.zeros((samples,3,2),dtype=f.dtype)
        disp[:,1] = torch.from_numpy(endpoints)
        if axis==0:
            f,m,disp = f.T,m.transpose(0,1).flip((-1,)),disp.transpose(0,1)
        flux = moment_face_transfers(f,m,disp,axis=axis,detect_bands=False,centroid_bands=centroid_bands, anisotropic_bands=anisotropic_bands)
        for donor,sign in enumerate(("positive","negative")):
            area,mom = flux[sign],flux[sign+"_donor_moment"]
            if axis==0:
                area,mom = area.T,mom.transpose(0,1).flip((-1,))
            err = np.concatenate((area.numpy(),mom[:,0].numpy()),axis=1)-expected[:,donor]
            rows.append(dict(axis=axis,sign=sign,faces=samples,max_area_error=float(abs(err[:,0]).max()),
                             max_normal_moment_error=float(abs(err[:,1]).max()),max_tangent_moment_error=float(abs(err[:,2]).max())))
    return dict(seed=318,opposed_faces_per_axis=int(np.sum(np.prod(endpoints,axis=1)<0.)),runs=rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centroid-bands", action="store_true")
    parser.add_argument("--anisotropic-bands", action="store_true")
    args = parser.parse_args()
    print(json.dumps(measure(centroid_bands=args.centroid_bands, anisotropic_bands=args.anisotropic_bands),indent=2,allow_nan=False))
