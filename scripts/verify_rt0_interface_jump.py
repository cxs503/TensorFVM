"""Recover Laplace pressure, oblique interface work and the linear rigid-lid restoring acceleration."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorfvm.rt0_interface import jump_force
from tensorfvm.rt0_pressure import project_rt0_velocity
from tensorfvm.vof_plic import cut_area, cut_centered_moments


def line_work():
    """Intersect y = height + slope*x with each square and integrate on the segment."""
    nx, ny, h = 11, 9, .1
    height, slope = .163, .46
    y, x = np.indices((ny, nx)) * h
    normal = torch.tensor([-slope, 1.], dtype=torch.float64).expand(ny, nx, 2)
    alpha = cut_area(normal[..., 0], normal[..., 1], torch.from_numpy((height + slope*x - y)/h))
    first, second = cut_centered_moments(alpha, normal, include_second=True)
    rng = np.random.default_rng(64)
    q = rng.normal(size=(ny+1, nx+1))
    u, v = rng.normal(size=(ny, nx+1)), rng.normal(size=(ny+1, nx))
    u[:, [0,-1]] = 0.
    v[[0,-1]] = 0.
    fx, fy = jump_force(q, alpha.numpy(), first.numpy(), second[..., 1].numpy(), h)
    weak = h*h*(np.sum(fx*u[:,1:-1])+np.sum(fy*v[1:-1]))
    integral = 0.
    for j, i in np.ndindex(ny, nx):
        left = max(i*h, (j*h-height)/slope)
        right = min((i+1)*h, ((j+1)*h-height)/slope)
        if left >= right:
            continue
        # Bilinear q times an RT0 trace is cubic on the oblique segment.
        for t in (-1/np.sqrt(3.), 1/np.sqrt(3.)):
            px = .5*(right+left+(right-left)*t)
            a, b = px/h-i, (height+slope*px)/h-j
            pressure = ((1-b)*((1-a)*q[j,i]+a*q[j,i+1])
                        + b*((1-a)*q[j+1,i]+a*q[j+1,i+1]))
            normal_work = slope*((1-a)*u[j,i]+a*u[j,i+1])-((1-b)*v[j,i]+b*v[j+1,i])
            integral += .5*(right-left)*pressure*normal_work
    return dict(weak_work_W_m=weak, segment_work_W_m=integral, absolute_error_W_m=abs(weak-integral))


def constant_jump(refinement):
    n, jump = 16, 7.84
    rng = np.random.default_rng(702)
    alpha = rng.uniform(size=(n, n))
    result = project_rt0_velocity(np.zeros((n,n+1)), np.zeros((n+1,n)), .01, 1/n,
                                  alpha, (1.,1000.), refinement=refinement,
                                  interface_pressure_jump=np.full((n+1,n+1),jump))
    exact = jump*(alpha-alpha.mean())
    return dict(refinement=refinement, pressure_error_Pa=float(abs(result.pressure-exact).max()),
                velocity_m_s=float(max(abs(result.u).max(),abs(result.v).max())))


def restoring(cells, refinement, density_ratio):
    length = .1
    h, depth = length/cells, length*.375
    sigma, amplitude, liquid = 1.96, 1e-5, 1000.
    gas, k = liquid/density_ratio, 2*np.pi/length
    alpha = np.broadcast_to(np.clip(depth/h-np.arange(cells), 0., 1.)[:,None], (cells,cells)).copy()
    x = np.arange(cells+1)*h
    q = np.broadcast_to(sigma*k*k*amplitude*np.cos(k*x), (cells+1,cells+1))
    dt = .001
    projected = project_rt0_velocity(np.zeros((cells,cells+1)), np.zeros((cells+1,cells)), dt, h,
                                     alpha, (gas,liquid), refinement=refinement, interface_pressure_jump=q)
    mode = np.diff(np.sin(k*x))/(k*h)
    acceleration = projected.v[round(depth/h)]/dt
    measured = -float(acceleration@mode/(mode@mode))/amplitude
    exact = sigma*k**3/(liquid/np.tanh(k*depth)+gas/np.tanh(k*(length-depth)))
    return dict(cells=cells,refinement=refinement,density_ratio=density_ratio,
                exact_omega_squared_s2=exact,measured_omega_squared_s2=measured,
                relative_error=abs(measured-exact)/exact,
                off_mode_acceleration_m_s2=float(np.max(abs(acceleration+measured*amplitude*mode))))


def measure():
    return dict(oblique_work=line_work(), static_jump=[constant_jump(r) for r in (1,2)],
                restoring=[restoring(n,r,d) for d in (2.,1000.) for r in (1,2) for n in (16,32,64)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
