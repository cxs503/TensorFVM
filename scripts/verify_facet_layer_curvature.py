"""Compare curvature fits on the inner and outer faces of an exact annulus."""

import argparse
import json

from tensorfvm.two_phase_curvature import facet_normal_curvature
from tensorfvm.two_phase_vof import balanced_csf_face_forces
from tensorfvm.vof_verification.geometry import circle_alpha


def annulus_errors(n, thickness_cells):
    h = 1.0 / n
    centre = (0.5 + 0.31 * h, 0.5 - 0.23 * h)
    outer = 0.25
    inner = outer - thickness_cells * h
    if not 0 < inner < outer:
        raise ValueError("annulus thickness must be positive and smaller than the outer radius")
    disk = circle_alpha(n, n, centre=centre, radius=outer)
    hole = circle_alpha(n, n, centre=centre, radius=inner)
    alpha = disk - hole
    # Unit surface tension. Crossing inward increases the pressure at both
    # boundaries, first into the liquid ring and then into the gas core.
    pressure = disk / outer + hole / inner
    px, py = pressure.diff(dim=1) / h, pressure.diff(dim=0) / h
    result = {}
    for name in ("facet_normal", "oriented_facet", "component_facet"):
        curvature = facet_normal_curvature(
            alpha, h, h, oriented=name == "oriented_facet",
            preserve_enclosed=name == "component_facet",
        )
        errors = {}
        for label, field, exact in (("outer", disk, 1 / outer), ("inner", hole, -1 / inner)):
            mixed = (field > 1.e-6) & (field < 1.0 - 1.e-6)
            relative = curvature[mixed] / exact - 1.0
            errors[label] = dict(
                cells=int(mixed.sum()),
                exact_curvature=exact,
                relative_bias=float(relative.mean()),
                relative_rms=float(relative.square().mean().sqrt()),
                wrong_sign_cells=int((relative <= -1).sum()),
            )
        fx, fy = balanced_csf_face_forces(alpha, 1.0, h, h, curvature=name)
        residual = (fx - px).square().sum() + (fy - py).square().sum()
        scale = px.square().sum() + py.square().sum()
        errors["relative_face_force_l2"] = float((residual / scale).sqrt())
        fx, fy = balanced_csf_face_forces(alpha, 1.0, h, h, curvature=name,
                                          mixed_cell_weighting=True)
        residual = (fx - px).square().sum() + (fy - py).square().sum()
        errors["mixed_cell_face_force_l2"] = float((residual / scale).sqrt())
        result[name] = errors
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--thickness-cells", nargs="+", type=float, default=[2., 3., 4.])
    args = parser.parse_args()
    results = [
        dict(cells=n, thickness_cells=t, measurements=annulus_errors(n, t))
        for n in args.cells for t in args.thickness_cells
    ]
    print(json.dumps(results, indent=2, allow_nan=False))
