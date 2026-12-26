"""Compare coarse half-face velocities with restricted fine Hysing terminal fields."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import dctn, idctn
import torch

from tensorfvm.vof_plic import linear_half_face_velocities
from tensorfvm.vof_verification.stream_function import MACStreamFunction
if __package__:
    from .hysing_restart import read_checkpoint
else:
    from hysing_restart import read_checkpoint


def compatible_fluxes(u, v, h):
    """Remove the discrete divergence residual by a Neumann projection with fixed wall fluxes."""
    ny, nx = v.shape[0]-1, u.shape[1]-1
    div = (np.diff(u, axis=1) + np.diff(v, axis=0))/h
    if np.any(u[:, [0, -1]]) or np.any(v[[0, -1], :]):
        raise ValueError("expected a closed tank with zero wall-normal speed")
    kx = np.sin(np.pi*np.arange(nx)/(2*nx))
    ky = np.sin(np.pi*np.arange(ny)/(2*ny))
    eigen = -4/h**2*(kx[None, :]**2 + ky[:, None]**2)
    eigen[0, 0] = 1.
    coeff = dctn(div, type=2, norm="ortho")/eigen
    coeff[0, 0] = 0.
    phi = idctn(coeff, type=2, norm="ortho")
    uc, vc = u.copy(), v.copy()
    uc[:, 1:-1] -= np.diff(phi, axis=1)/h
    vc[1:-1, :] -= np.diff(phi, axis=0)/h
    correction = max(np.abs(uc-u).max(), np.abs(vc-v).max())
    return uc, vc, float(np.abs(div).max()), float(correction)


def measure(u, v, alpha, fine_h, stride):
    ny, nx = alpha.shape
    if stride < 2 or stride % 2 or nx % stride or ny % stride:
        raise ValueError("stride must be even and divide both dimensions")
    ufaces = u[:, ::stride].reshape(ny//stride, stride, nx//stride+1)
    vfaces = v[::stride].reshape(ny//stride+1, nx//stride, stride)
    targets = (np.stack([a.mean(1) for a in np.split(ufaces, 2, axis=1)], axis=-1),
               np.stack([a.mean(2) for a in np.split(vfaces, 2, axis=2)], axis=-1))
    U, V, div, change = compatible_fluxes(ufaces.mean(1), vfaces.mean(2), fine_h*stride)
    liquid = alpha.reshape(ny//stride, stride, nx//stride, stride).mean(axis=(1, 3))
    mixed = (liquid > 1.e-6) & (liquid < 1.-1.e-6)
    left = np.pad(mixed, ((0, 0), (1, 0)))
    right = np.pad(mixed, ((0, 0), (0, 1)))
    bottom = np.pad(mixed, ((1, 0), (0, 0)))
    top = np.pad(mixed, ((0, 1), (0, 0)))
    interface = (left | right, bottom | top)
    limited = linear_half_face_velocities(torch.from_numpy(U), torch.from_numpy(V))
    spline = MACStreamFunction(U, V, fine_h*stride, fine_h*stride)
    results = {}
    for name, profiles in (("mean", (U[..., None], V[..., None])),
                           ("limited", [x.numpy() for x in limited]), ("bicubic", spline.half_face_means())):
        errors = [a-b for a, b in zip(profiles, targets)]
        all_faces = np.concatenate([e.ravel() for e in errors])
        cut = np.concatenate([e[m].ravel() for e, m in zip(errors, interface)])
        results[name] = dict(all_rms_m_s=float(np.sqrt(np.mean(all_faces**2))),
                             interface_rms_m_s=float(np.sqrt(np.mean(cut**2))) if cut.size else None)
    return dict(stride=stride, fine_divisions_per_diameter=.5/fine_h,
                coarse_divisions_per_diameter=.5/(fine_h*stride), mixed_face_count=int(sum(a.sum() for a in interface)),
                max_input_divergence_s_inv=div, max_speed_correction_m_s=change, profiles=results)


def evaluate(report_path, checkpoint):
    raw = report_path.read_bytes()
    report = json.loads(raw)
    state = read_checkpoint(checkpoint)
    if state is None or state["steps"] != report["steps"] or json.loads(state["history"]) != report["paired_history"]:
        raise ValueError("checkpoint must reproduce the accepted trajectory history")
    results = {}
    for name in ("plic_donor", "moments", "reconstructed_moments"):
        s = state["states"][name]
        n = report["cpd"]
        if s["time"] != 3. or s["alpha"].shape != (4*n, 2*n):
            raise ValueError("expected terminal fields at 3 s on the Hysing grid")
        results[name] = [measure(s["u"].numpy(), s["v"].numpy(), s["alpha"].numpy(), .5/n, k)
                         for k in (2, 4, 8)]
    return dict(time_s=3., cells_per_diameter=n, report_sha256=hashlib.sha256(raw).hexdigest(),
                trajectory_steps=state["steps"], profiles_by_transport=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.report, args.checkpoint), indent=2, allow_nan=False))
