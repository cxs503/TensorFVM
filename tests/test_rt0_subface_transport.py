import pytest
import torch

pytest.importorskip("scipy.sparse")

from scripts.verify_rt0_layered_pressure import measure
from tensorfvm.twophase_gap.hysing_subfaces import make_hysing_subface_solver


def test_independent_dense_layer_pressure_matches_each_ordered_strip():
    rows=measure(2,retain_subfaces=True)
    assert len(rows)==12
    assert max(z['subface_velocity_error_m_s'] for z in rows)<1.e-10
    assert max(z['subface_departure_from_mean_m_s'] for z in rows)>.1


@pytest.mark.parametrize("subfaces, expected_flux", [(True, -.1), (False, 0.)])
def test_opposing_subface_speeds_have_zero_parent_volume_flux(subfaces, expected_flux):
    s=make_hysing_subface_solver(2,8,subface_transport=subfaces)
    # The wet half of a vertically cut face moves up. Its dry half moves down.
    # The integrated volume flux vanishes and the gas transfer is -0.5*u*dt/h.
    j,i=12,6
    a=torch.zeros_like(s.alpha)
    a[:,:i]=1.
    a[:,i]=.5
    s.set_alpha(a)
    strips_u=s.u.new_zeros((*s.u.shape,2))
    strips_v=s.v.new_zeros((*s.v.shape,2))
    strips_v[1:-1,i,0]=1.
    strips_v[1:-1,i,1]=-1.
    s._accepted_profiles=(strips_u,strips_v)
    dt=.2*s.dx
    s._advect_vof(dt)
    assert s.plic_flux_ledger['gas_flux_y'][j,i].item()==pytest.approx(expected_flux,abs=1e-14)
    if subfaces:
        assert s.stable_time_step(cfl=.01)<=.01*s.dx


def test_rejected_projection_keeps_last_accepted_subface_velocities(monkeypatch):
    s=make_hysing_subface_solver(2,8)
    s.step(.0005)
    last=s._accepted_profiles
    assert last is not None
    u,v=s._plic_transport_velocities(s.u,s.v)
    assert u is last[0] and v is last[1]
    assert torch.count_nonzero(u[...,0]-u[...,1])>0
    def reject(*args):
        raise ArithmeticError('rejected test projection')
    monkeypatch.setattr(s,'_velocity_correction',reject)
    with pytest.raises(ArithmeticError):
        s.step(.0005)
    assert s._accepted_profiles is last
    assert s._pending_profiles is None
    u,v=s._plic_transport_velocities(s.u,s.v)
    assert u is last[0] and v is last[1]
    s.u[3,2]+=1.
    replaced,_=s._plic_transport_velocities(s.u,s.v)
    torch.testing.assert_close(replaced[...,0],s.u)
    torch.testing.assert_close(replaced[...,1],s.u)


@pytest.mark.parametrize("directional, edge_change", [(False, 0.), (True, .1)])
def test_projected_opposing_streams_exchange_tangential_momentum(directional, edge_change):
    solver = make_hysing_subface_solver(2, 8, directional_momentum=directional)
    solver.set_alpha(torch.ones_like(solver.alpha))
    mid = solver.alpha.shape[0] // 2
    solver.u[mid:mid+4, 1:-1] = 1.
    strips_u = solver.u.unsqueeze(-1).expand(-1, -1, 2)
    strips_v = solver.v.new_zeros((*solver.v.shape, 2))
    strips_v[1:-1, :, 0] = 1.
    strips_v[1:-1, :, 1] = -1.
    solver._accepted_profiles = (strips_u, strips_v)
    dt = .2 * solver.dy
    old_gas = 1. - solver.alpha
    solver._advect_vof(dt)
    solver.plic_flux_ledger["old_gas_fraction"] = old_gas
    du, _ = solver._plic_momentum_increment(solver.u, solver.v, dt, None, None)
    expected = torch.zeros_like(du[:, 4])
    expected[[mid-1, mid+4]] = edge_change
    expected[[mid, mid+3]] = -edge_change
    torch.testing.assert_close(du[:, 4], expected, atol=1.e-13, rtol=0.)
    assert torch.all(solver.alpha == 1.)
