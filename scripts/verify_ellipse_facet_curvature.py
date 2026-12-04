"""Check rotating elliptical interfaces against analytic cell-integrated curvature."""
import argparse
import json
import math

import numpy as np
from tensorfvm.two_phase_curvature import adaptive_height_curvature, facet_normal_curvature

if __package__:
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_reference_grid import polygon_cell_moments


def ellipse_segments(n, radii, angle, centre):
    """Split the rotated ellipse at every Cartesian face crossing."""
    centre = np.asarray(centre)
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    matrix = rotation @ np.diag(radii)
    bounds = [0.,2.*np.pi]
    for origin,(c,s) in zip(centre,matrix):
        levels = (np.arange(n+1)/n-origin)/np.hypot(c,s)
        offset = np.arccos(levels[abs(levels)<=1.])
        phase = np.arctan2(s,c)
        bounds.extend((phase+offset)%(2*np.pi))
        bounds.extend((phase-offset)%(2*np.pi))
    bounds = np.unique(bounds)
    mid = .5*(bounds[1:]+bounds[:-1])
    def points(t):
        return centre+np.stack((np.cos(t),np.sin(t)),axis=-1) @ matrix.T
    i,j = np.floor(points(mid)*n).astype(int).T
    return points, matrix, bounds, (j,i)


def ellipse_arcs(n, radii, angle, *, centre=(.487, .493)):
    """Integrate arc length and tangent turning angle between Cartesian face crossings."""
    points, _, bounds, (j,i) = ellipse_segments(n, radii, angle, centre)
    a,b = radii
    mid = .5*(bounds[1:]+bounds[:-1])
    half = .5*np.diff(bounds)
    nodes,weights = np.polynomial.legendre.leggauss(12)
    t = mid[:,None]+half[:,None]*nodes
    speed = np.hypot(a*np.sin(t),b*np.cos(t))
    length,turn = np.zeros((2,n,n))
    np.add.at(length,(j,i),half*(speed @ weights))
    # The ellipse tangent turns by the circle parameter angle plus a bounded
    # offset. Taking differences of this unwrapped angle also handles a full
    # turn inside one cell without cancellation at the atan2 branch cut.
    sine, cosine = np.sin(bounds), np.cos(bounds)
    offset = np.arctan2((a-b)*sine*cosine, a*sine**2+b*cosine**2)
    np.add.at(turn, (j,i), np.diff(bounds) + np.diff(offset))
    return points,length,turn


def run(n,ratio,angle,vertices,include_heights=False, include_baselines=False, weighted_frame=False):
    radii=(.28,.28/ratio)
    points,length,turn = ellipse_arcs(n,radii,np.deg2rad(angle))
    boundary = points(np.arange(vertices)*(2.*np.pi/vertices))
    gas,m = polygon_cell_moments([boundary.tolist()],n,n,1./n,1./n)
    arc = length>1.e-13
    exact = -turn[arc]/length[arc]
    methods = {}
    def record(name, curvature):
        error = abs(curvature.numpy()[arc]-exact)
        methods[name] = dict(relative_l1=float((length[arc]*error).sum()/turn.sum()),
                             integrated_turn_error_rad=float(abs((length[arc]*curvature.numpy()[arc]).sum()+turn.sum())))

    for name,moments,aligned,radius in (("elvira",None,False,2),("aligned",-m,True,2),
                                        ("elvira_local",None,False,1),("aligned_local",-m,True,1)):
        curvature = facet_normal_curvature(1.-gas,1./n,1./n,preserve_enclosed=True,
                                           phase_moments=moments,align_moment_normals=aligned,facet_radius=radius)
        record(name,curvature)
    if include_baselines:
        from tensorfvm.two_phase_curvature import height_function_curvature
        from tensorfvm.two_phase_vof import interface_curvature, smooth_alpha
        liquid = 1.-gas
        record("divergence", interface_curvature(smooth_alpha(liquid, 3), 1./n, 1./n))
        record("height_function", height_function_curvature(liquid, 1./n, 1./n))
    if include_heights:
        methods_to_run = ["height_facet", "height_variational", "height_parabola", "height_bracketed"]
        if weighted_frame:
            methods_to_run.append("height_weighted_parabola")
        for name in methods_to_run:
            coverage = {}
            curvature = adaptive_height_curvature(1.-gas,1./n,1./n,facet_fallback=True,
                                                  variational=name=="height_variational",coverage=coverage,
                                                  weighted_frame=name=="height_weighted_parabola",
                                                  parabola_fallback=name=="height_parabola", bracketed=name=="height_bracketed")
            record(name,curvature)
            graph = coverage["used_graph"].numpy()[arc]
            weighted = length[arc]*abs(curvature.numpy()[arc]-exact)/turn.sum()
            methods[name].update(graph_arc_fraction=float(length[arc][graph].sum()/length.sum()),
                                 graph_relative_l1=float(weighted[graph].sum()),
                                 fallback_relative_l1=float(weighted[~graph].sum()))
            if name == "height_facet":
                for label,moment_data,aligned in (("enclosed_fallback",None,False),("moment_fallback",-m,True)):
                    fitted=facet_normal_curvature(1.-gas,1./n,1./n,preserve_enclosed=True,
                                                  phase_moments=moment_data,align_moment_normals=aligned)
                    record(label,curvature.where(coverage["used_graph"],fitted))
    return dict(cells=n,axis_ratio=ratio,angle_deg=angle,vertices=vertices,
                integrated_turn_rad=float(turn.sum()),methods=methods)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells",type=int,nargs="+",default=[32,64,128])
    parser.add_argument("--ratios",type=float,nargs="+",default=[1.,2.,4.])
    parser.add_argument("--angles",type=float,nargs="+",default=[0.,31.])
    parser.add_argument("--vertices",type=int,default=4096)
    parser.add_argument("--weighted-frame",action="store_true",help="include weighted-frame and baseline height reconstructions")
    parser.add_argument("--heights",action="store_true",help="also compare the two local graph curvature closures")
    parser.add_argument("--baselines",action="store_true",help="include smoothed divergence and fixed height functions")
    args=parser.parse_args()
    if min(args.cells)<8 or args.vertices<8 or any(not math.isfinite(r) or r<1. for r in args.ratios) or not all(map(math.isfinite,args.angles)):
        parser.error("supply finite angles, major-to-minor axis ratios at least one and at least eight cells and vertices")
    print(json.dumps([run(n,r,angle,args.vertices,args.heights or args.weighted_frame,args.baselines,args.weighted_frame) for n in args.cells for r in args.ratios for angle in args.angles],indent=2,allow_nan=False))
