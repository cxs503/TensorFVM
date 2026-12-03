"""Verify the coupled RT0 Stokes step against a decaying vortex and an independent stress stencil."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.verify_rt0_layered_pressure import independent_layer
from tensorfvm.rt0_pressure import project_rt0_velocity
from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver


def vortex(cells, steps):
    h, end, nu = 1./cells, .4, .1
    dt = end/steps
    y, x = np.indices((cells+1,cells+1))*h
    psi = np.sin(np.pi*x)*np.sin(np.pi*y) / np.pi
    psi[[0,-1]] = 0.
    psi[:,[0,-1]] = 0.
    initial_u, initial_v = np.diff(psi,axis=0)/h, -np.diff(psi,axis=1)/h
    u, v = initial_u, initial_v
    alpha = np.ones((cells,cells))
    for _ in range(steps):
        result = project_rt0_velocity(u,v,dt,h,alpha,(1.,10.), dynamic_viscosities=(0.,10.*nu),
                                      no_slip_lids=False)
        u,v = result.u,result.v
    # Symmetric (1,1) mode: the mass symbol equals (2+cos(kh))/3
    # on both components, while divergence-free stress reduces to the Laplacian.
    discrete_rate = nu*8.*np.sin(np.pi*h/2.)**2/h**2 / ((2+np.cos(np.pi*h))/3.)
    continuum_rate = 2*np.pi**2*nu
    symbol = (1+dt*discrete_rate)**(-steps)
    exact = np.exp(-end*continuum_rate)
    amplitude = (np.sum(u*initial_u)+np.sum(v*initial_v))/(np.sum(initial_u**2)+np.sum(initial_v**2))
    return dict(cells=cells,steps=steps,dt_s=dt,end_s=end,measured_amplitude=float(amplitude),
                backward_euler_amplitude=float(symbol),exact_amplitude=float(exact),spatial_rate_error_per_s=float(abs(discrete_rate-continuum_rate)),
                temporal_amplitude_error=float(abs(amplitude-np.exp(-end*discrete_rate))),
                continuum_amplitude_error=float(abs(amplitude-exact)),max_mode_error_m_s=float(max(
                    abs(u-symbol*initial_u).max(),abs(v-symbol*initial_v).max())),
                pressure_max_Pa=float(abs(result.pressure).max()))


def mixed(no_slip, mu, density_scale, *, planar=False):
    nx, ny, h, dt = 5, 7, .1, .013
    gas, liquid = 1./density_scale, 1000./density_scale
    mg, ml = np.array(mu)/density_scale
    height = h*2.37
    alpha = np.broadcast_to(np.clip(np.arange(ny)[:,None]+1-height/h,0,1),(ny,nx)).copy()
    rng = np.random.default_rng(91)
    u, v = np.zeros((ny,nx+1)), np.zeros((ny+1,nx))
    u[:,1:-1] = rng.normal(size=(ny,nx-1))
    v[1:-1] = rng.normal(size=(ny-1,nx))
    result = project_rt0_velocity(u,v,dt,h,alpha,(gas,liquid),dynamic_viscosities=(mg,ml),
                                  no_slip_lids=no_slip, planar_viscous_stress=planar)
    _, _, mass = independent_layer(u,v,h,dt,height,(gas,liquid),(0.,0.))
    native = TwoPhaseSolver(GridConfig(nx=nx,ny=ny,length=nx*h,height=ny*h,inlet_velocity=0.,
                                      cylinder_radius=0.), TwoPhaseConfig(enabled=True,rho_gas=gas,rho_liquid=liquid,
                                      mu_gas=mg,mu_liquid=ml,conservative_viscous_stress=True,
                                      harmonic_vertex_viscosity=True,hysing_walls=True,free_slip_lids=not no_slip,
                                      plic_vertex_fraction=planar,planar_shear_viscosity=planar,
                                      plic_normal_viscosity=planar,plic_reconstruction="elvira" if planar else "youngs",
                                      sealed_pressure_gauge=True,top_atmosphere=False,side_outlet=False))
    native.set_alpha(torch.from_numpy(alpha))
    w = np.r_[u[:,1:-1].ravel(),v[1:-1].ravel()]
    nu = u[:,1:-1].size
    stress, div = np.zeros_like(mass), np.zeros((nx*ny,len(w)))
    for col in range(len(w)):
        x, y = torch.zeros_like(native.u), torch.zeros_like(native.v)
        if col < nu:
            j,i = divmod(col,nx-1)
            x[j,1+i] = 1.
        else:
            j,i = divmod(col-nu,nx)
            y[j+1,i] = 1.
        fx,fy = native._hysing_stress_forces(x,y)
        stress[:,col] = -np.r_[fx.numpy().ravel(),fy.numpy().ravel()]
        div[:,col] = (x.diff(dim=1)+y.diff(dim=0)).numpy().ravel()
    B = div[1:]
    system = np.block([[mass+dt*stress, -B.T],[-B,np.zeros((len(B),len(B)))]])
    solution = np.linalg.solve(system,np.r_[mass@w,np.zeros(len(B))])
    pressure = np.r_[0.,solution[len(w):]].reshape(ny,nx)*h/dt
    z = np.r_[result.u[:,1:-1].ravel(),result.v[1:-1].ravel()]
    loss = (w-z)@mass@(w-z)
    dissipation = 2*dt*z@stress@z
    initial = w@mass@w
    return dict(no_slip_lids=no_slip,viscosities_Pa_s=list(mu),density_unit_kg_m3=density_scale,
                velocity_error_m_s=float(abs(z-solution[:len(w)]).max()),
                pressure_error_Pa=float(density_scale*abs(result.pressure-(pressure-pressure.mean())).max()),
                projected_energy_ratio=float((z@mass@z)/initial),dissipation_fraction=float(dissipation/initial),
                relative_energy_balance=float(abs(initial-z@mass@z-loss-dissipation)/initial),
                divergence_per_s=float(abs(div@z).max()/h))


def measure():
    return dict(vortex=[vortex(n,k) for n in (8,16,32) for k in (2,4,8,16)],
                mixed=[mixed(w,m,d) for w in (True,False) for m in ((.1,10.),(10.,.1),(0.,10.)) for d in (1.,1000.)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
