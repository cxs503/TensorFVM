"""Transient conduction against exact storage and two-volume exchange balances."""
import numpy as np
import pytest

from tensorfvm.cht.energy import solve_transient_conduction


@pytest.mark.parametrize("theta", [.5, 1.])
def test_heat_storage_matches_integrated_boundary_and_source(theta):
    dx, dy = np.array([.1, .2, .7]), np.array([.3, .7])
    volume = np.outer(dy, dx)
    capacity = np.array([[2., 3., 4.], [1., 2., 1.]])
    time = np.array([0., .003, .01, .1])
    source = np.array([[1., -3., 0.], [4., 7., -2.]])
    influx = np.array([2., 5.])
    bc = {"east": {"type": "neumann", "values": influx}}
    result = solve_transient_conduction(dx, dy, 3., capacity, bc, time, 258., source=source,
                                        contact_resistance_y=.3, theta=theta)
    stored = np.sum((result - result[0]) * capacity * volume, axis=(1, 2))
    expected = time * (np.dot(influx, dy) + np.sum(source * volume))
    np.testing.assert_allclose(stored, expected, atol=1e-12, rtol=0)


def test_insulated_two_cell_contact_recovers_exact_relaxation_rate():
    # Widths .4/.6, k=2/3, capacities 5/10. The face conductance is
    # 1/(.2/2+.3+.3/3)=2, masses are 2 and 6, hence decay rate 4/3.
    errors = []
    for steps in (10, 20, 40):
        times = np.linspace(0, 1., steps+1)
        history = solve_transient_conduction([.4, .6], [1.], [2., 3.], [5., 10.],
                                             {}, times, [3., -1.], contact_resistance_x=.3)
        exact = np.exp(-4/3 * times[:, None]) * [3., -1.]
        errors.append(abs(history[:, 0] - exact).max())
    assert errors[0] / errors[1] > 3.9
    assert errors[1] / errors[2] > 3.9
    assert errors[-1] < 1.1e-4


def test_vertical_layered_conduction_matches_rotated_horizontal_solution():
    widths = [.2, .3, .5]
    k = np.array([1., 4., 2.])
    initial = np.array([2., 0., 1.])
    hot = {"type": "robin", "values": 3., "film_coefficient": 2.}
    cold = {"type": "dirichlet", "values": -1.}
    times = [0., .01, .1]
    horizontal = solve_transient_conduction(widths, [1.], k, 1., {"west": hot, "east": cold},
                                            times, initial, contact_resistance_x=.1)
    vertical = solve_transient_conduction([1.], widths, 9., 1., {"south": hot, "north": cold},
                                          times, initial[:, None], conductivity_y=k[:, None],
                                          contact_resistance_y=.1)
    np.testing.assert_allclose(vertical[:, :, 0], horizontal[:, 0, :], atol=1e-13, rtol=0)


@pytest.mark.parametrize("ky", [0., -1., np.nan, np.inf])
def test_invalid_directional_conductivity(ky):
    with pytest.raises(ValueError, match="conductivity_y"):
        solve_transient_conduction([1.], [1.], 1., 1., {}, [0., 1.], 0., conductivity_y=ky)


@pytest.mark.parametrize("theta", [.5, .75, 1.])
def test_mixed_wall_power_history_closes_every_nonuniform_step(theta):
    dx, dy = np.array([.2, .8]), np.array([.4, .6])
    bc = {"west": {"types": ["dirichlet", "adiabatic"], "values": [2., 0.]},
          "north": {"types": ["robin", "neumann"], "values": [3., -2.],
                    "film_coefficient": 4.}}
    times = np.array([0., .001, .05, .1])
    temp, walls = solve_transient_conduction(dx, dy, 2., 3., bc, times, 1., source=.7,
                                             conductivity_y=5., theta=theta, return_wall_power=True)
    np.testing.assert_allclose(walls["west"][0], [8., 0.])
    np.testing.assert_allclose(walls["north"][0], [2.*dx[0]/(.3/5.+1/4.), -2.*dx[1]])
    for side in ("south", "east"):
        np.testing.assert_array_equal(walls[side], np.zeros((len(times), 2)))
    net = sum(power.sum(axis=1) for power in walls.values()) + .7
    stored = (np.diff(temp, axis=0)*3.*np.outer(dy, dx)).sum(axis=(1, 2))
    np.testing.assert_allclose(stored, np.diff(times)*((1-theta)*net[:-1]+theta*net[1:]), atol=1e-13)


@pytest.mark.parametrize("theta", [.5, .75, 1.])
def test_time_dependent_face_signals_match_each_step_storage(theta):
    time = np.array([.1, .105, .13, .2])
    calls = []
    def north(t):
        calls.append(t)
        return [3.*t, 1.-t]
    bc = {"north": {"types": ["neumann", "robin"], "values": north, "film_coefficient": 2.},
          "south": {"type": "dirichlet", "values": lambda t: t*t}}
    t, power = solve_transient_conduction([.4, .6], [1.], 1., 2., bc, time, 0.,
                                          theta=theta, return_wall_power=True)
    assert calls == time.tolist()
    np.testing.assert_allclose(power["north"][:,0], .4*3.*time)
    np.testing.assert_allclose(power["north"][:,1], .6*(1.-time-t[:,0,1]))
    np.testing.assert_allclose(power["south"], 2*np.array([.4,.6])*(time[:,None]**2-t[:,0]))
    net = sum(side.sum(axis=1) for side in power.values())
    stored = 2*np.diff(t[:,0], axis=0) @ np.array([.4,.6])
    np.testing.assert_allclose(stored, np.diff(time)*((1-theta)*net[:-1]+theta*net[1:]), atol=1e-14)


@pytest.mark.parametrize("theta", [.5, 1.])
def test_periodic_two_rows_integrate_seam_and_interior_separately(theta):
    time = np.array([0., .01, .03, .1])
    dy = np.array([.3, .7])
    ky = np.array([[1.], [4.]])
    capacity = np.array([[2.], [3.]])
    source = np.array([[2.], [-1.]])
    t, wall = solve_transient_conduction([1.], dy, 1., capacity, {}, time, [[1.], [3.]],
                    theta=theta, conductivity_y=ky, contact_resistance_y=.4,
                    source=source, periodic_y=True, return_wall_power=True)
    resistance = .15+.35/4
    delta = t[:, 1, 0]-t[:, 0, 0]
    np.testing.assert_allclose(wall["south"][:, 0], delta/resistance)
    np.testing.assert_array_equal(wall["north"], -wall["south"])
    into_lower = wall["south"][:, 0]+delta/(resistance+.4)
    power = np.column_stack((into_lower, -into_lower))+source.ravel()*dy
    stored = np.diff(t[:, :, 0], axis=0)*(dy*capacity.ravel())
    np.testing.assert_allclose(stored, np.diff(time)[:, None]*((1-theta)*power[:-1]+theta*power[1:]))


@pytest.mark.parametrize("theta", [.5, 1.])
def test_varying_generation_integrates_over_nonuniform_steps(theta):
    time = np.array([.1, .11, .15, .4])
    volume = np.outer([.3, .7], [.25, .75])
    capacity = np.array([[3., 1.], [2., 4.]])
    pattern = np.array([[1., 3.], [-4., 2.]])
    samples = []
    def heating(t):
        samples.append(t)
        return (1+t**2)*pattern

    history = solve_transient_conduction([.25,.75], [.3,.7], 2., capacity, {}, time, 0.,
                        source=heating, periodic_y=True, theta=theta)
    np.testing.assert_array_equal(samples, time)
    stored = np.sum(np.diff(history, axis=0)*capacity*volume, axis=(1,2))
    power = (1+time**2)*(pattern*volume).sum()
    np.testing.assert_allclose(stored, np.diff(time)*((1-theta)*power[:-1]+theta*power[1:]))
    with pytest.raises(ValueError, match="source must be finite"):
        solve_transient_conduction([1.], [1.], 1., 1., {}, time, 0., source=lambda t: np.nan)


def test_initial_wall_heat_pulse_with_insulated_ambient():
    # Cell capacity 3, wall capacity 1, half-cell conductance 4.
    time = np.linspace(0., .6, 601)
    bc = {"west":dict(type="robin", values=0., film_coefficient=0.,
                      wall_areal_heat_capacity=1., initial_wall_temperature=4.)}
    u, powers = solve_transient_conduction([1.],[1.],2.,3.,bc,time,0.,return_wall_power=True)
    cell = u[:,0,0]
    flux = powers["west"][:,0]
    wall = cell + flux/4
    decay = np.exp(-16*time/3)
    np.testing.assert_allclose(cell, 1-decay, atol=1e-6)
    np.testing.assert_allclose(wall, 1+3*decay, atol=3e-6)
    np.testing.assert_allclose(3*cell+wall, 4., atol=1e-12)
    np.testing.assert_allclose(3*np.diff(cell), np.diff(time)*(flux[:-1]+flux[1:])/2, atol=1e-13)


@pytest.mark.parametrize("theta", [.5,1.])
def test_mixed_wall_storage_tracks_nonuniform_steps_and_forcing(theta):
    dx, dy = np.array([.25,.75]), np.array([.4,.6])
    time = np.array([0.,.01,.03,.08,.11])
    volume = np.outer(dy, dx)
    ambient = lambda t: np.array([2.+t, 4.-t])
    source = lambda t: 1.-2*t
    spec = dict(types=["robin","robin"], values=ambient, film_coefficient=[2.,5.],
                wall_areal_heat_capacity=[3.,0.], initial_wall_temperature=[4.,0.])
    u, power = solve_transient_conduction(dx,dy,2.,3.,{"west":spec},time,0.,source=source,
                                          theta=theta,return_wall_power=True,periodic_y=True)
    q = power["west"]
    wall = u[:,:,0]+q*dx[0]/(4*dy)
    air = np.array([ambient(t) for t in time])
    incoming = (air-wall)*np.array([2.,5.])*dy
    def integral(rate):
        return np.diff(time)*((1-theta)*rate[:-1]+theta*rate[1:])
    np.testing.assert_allclose(3*dy[0]*np.diff(wall[:,0]),integral((incoming-q)[:,0]),atol=1e-12)
    np.testing.assert_allclose(incoming[:,1],q[:,1],atol=1e-12)
    energy = 3*(u*volume).sum(axis=(1,2))
    np.testing.assert_allclose(np.diff(energy),integral(q.sum(axis=1)+source(time)),atol=1e-12)


@pytest.mark.parametrize("side", ["west","east","south","north"])
@pytest.mark.parametrize("wall_type",["robin","dirichlet"])
def test_second_order_wall_with_adjacent_material_contact(side,wall_type):
    # Prescribe an initial linear inward flux across two unequal, dissimilar cells.
    d1,d2,k1,k2,contact = .2,.63,1.7,4.3,.28
    wall, q0, slope = 2.,1.8,-.7
    mean1 = wall-(q0*d1/2+slope*d1**2/6)/k1
    interface = wall-(q0*d1+slope*d1**2/2)/k1-contact*(q0+slope*d1)
    mean2 = interface-((q0+slope*d1)*d2/2+slope*d2**2/6)/k2
    widths,k,u = np.array([d1,d2]), np.array([k1,k2]), np.array([mean1,mean2])
    if side in ("east","north"):
        widths,k,u = widths[::-1],k[::-1],u[::-1]
    area = .8
    if side in ("west","east"):
        dx,dy = widths,[area]
        opts = dict(contact_resistance_x=contact)
    else:
        dx,dy = [area],widths
        u = u[:,None]
        opts = dict(contact_resistance_y=contact,conductivity_y=k[:,None])
        k = 1.
    times = np.array([0., .002, .008, .02])
    bc = {side:dict(type="robin",values=0.,film_coefficient=0.,wall_areal_heat_capacity=3.,
                    initial_wall_temperature=wall)}
    if wall_type == "dirichlet":
        bc = {side:dict(type="dirichlet",values=wall)}
        opts["dirichlet_flux_order"] = 2
    t,power = solve_transient_conduction(dx,dy,k,1.,bc,times,u,wall_flux_order=2,
                                         return_wall_power=True,**opts)
    q = power[side][:,0]
    np.testing.assert_allclose(q[0],area*q0,atol=1e-13)
    net = (t*np.outer(dy,dx)).sum(axis=(1,2))
    np.testing.assert_allclose(np.diff(net),np.diff(times)*(q[:-1]+q[1:])/2,atol=1e-13)


@pytest.mark.parametrize("theta",[.5,1.])
def test_nonuniform_bulk_sink_balances_wall_storage(theta):
    dx,dy = np.array([.2,.8]),np.array([.4,.6])
    volume = np.outer(dy,dx)
    c = np.array([[1.,1.5],[2.,1.2]])
    loss = np.array([[0.,3.],[.4,1.7]])
    bc = {"west":dict(type="robin",values=2.,film_coefficient=1.3,wall_areal_heat_capacity=.7)}
    time = np.array([0.,.01,.05,.15])
    fields,powers = solve_transient_conduction(dx,dy,1.,c,bc,time,0.,source=.8,theta=theta,
                                                heat_loss_coefficient=loss,return_wall_power=True)
    stage = (1-theta)*fields[:-1]+theta*fields[1:]
    west = powers["west"].sum(axis=1)
    expected = (1-theta)*west[:-1]+theta*west[1:]+((.8-loss*stage)*volume).sum(axis=(1,2))
    np.testing.assert_allclose((np.diff(fields,axis=0)*volume*c).sum(axis=(1,2)),np.diff(time)*expected,atol=1e-13)


@pytest.mark.parametrize("loss",[-1.,float("inf"),float("nan"),1j])
def test_invalid_bulk_loss(loss):
    from tensorfvm.cht.energy import solve_harmonic_conduction
    with pytest.raises(ValueError,match="heat_loss_coefficient"):
        solve_transient_conduction([1.],[1.],1.,1.,{},[0.,1.],0.,heat_loss_coefficient=loss)
    with pytest.raises(ValueError,match="heat_loss_coefficient"):
        solve_harmonic_conduction([1.],[1.],1.,1.,{},3.,heat_loss_coefficient=loss)


@pytest.mark.parametrize("theta",[.5,1.])
def test_interior_power_closes_each_graded_periodic_cell(theta):
    dx,dy = np.array([.2,.3,.5]),np.array([.35,.65])
    volume = np.outer(dy,dx)
    c = np.array([[1.,2.,1.5],[2.,.5,1.]])
    times = np.array([0.,.01,.05,.12])
    initial = np.array([[1.,0.,2.],[-.4,1.3,.7]])
    source = lambda t: np.array([1.,2.,-1.])*t
    fields,walls,power = solve_transient_conduction(dx,dy,2.,c,
            {"west":dict(type="neumann",values=.3)},times,initial,source=source,
            contact_resistance_x=.17,contact_resistance_y=.12,theta=theta,conductivity_y=3.,
            periodic_y=True,heat_loss_coefficient=.4,return_wall_power=True,return_interior_power=True)
    qx = np.concatenate((walls["west"][:,:,None],power["x"],-walls["east"][:,:,None]),axis=2)
    qy = np.concatenate((walls["south"][:,None,:],power["y"],-walls["north"][:,None,:]),axis=1)
    net = -np.diff(qx,axis=2)-np.diff(qy,axis=1)+volume*(np.stack([source(t) for t in times])[:,None,:]-.4*fields)
    np.testing.assert_allclose(c*volume*np.diff(fields,axis=0),np.diff(times)[:,None,None]*
                               ((1-theta)*net[:-1]+theta*net[1:]),rtol=0.,atol=1e-14)


def test_single_cell_optional_interior_output():
    u,power = solve_transient_conduction([.3],[.8],1.,1.,{},[0.,1.],2.,return_interior_power=True)
    np.testing.assert_allclose(u,2.)
    assert power["x"].shape==(2,1,0) and power["y"].shape==(2,0,1)


@pytest.mark.parametrize("theta",[.5,1.])
def test_offgrid_source_and_flux_jumps(theta):
    times = np.array([0.,.04,.09,.13])
    jumps = [.031,.09]
    flux = lambda t: 1.4 if t<jumps[0] else -.3
    source = lambda t: .5 if t<jumps[1] else 2.
    field,walls = solve_transient_conduction([1.],[1.],1.,2.,{"east":dict(type="neumann",values=flux)},
            times,.3,theta=theta,source=source,load_jump_times=jumps,return_wall_power=True)
    heat = (1.4*np.minimum(times,jumps[0])-.3*np.maximum(times-jumps[0],0.)
            +.5*np.minimum(times,jumps[1])+2*np.maximum(times-jumps[1],0.))
    np.testing.assert_allclose(field[:,0,0],.3+.5*heat,atol=1e-14)
    np.testing.assert_allclose(walls["east"][:,0],[flux(t) for t in times])


@pytest.mark.parametrize("jumps",[[0.],[1.],[.3,.3],[np.nan]])
def test_invalid_conduction_jump_times(jumps):
    with pytest.raises(ValueError,match="load_jump_times"):
        solve_transient_conduction([1.],[1.],1.,1.,{},[0.,1.],0.,load_jump_times=jumps)


@pytest.mark.parametrize("theta",[.5,1.])
def test_interval_face_heat_balances_cells_across_unreported_jumps(theta):
    dx,dy = np.array([.2,.3,.5]),np.array([.35,.65])
    c = np.array([1.,2.,.7])
    times = np.array([0.,.05,.12])
    jumps = [.018,.037,.09]
    flux = lambda t: 1.2 if t<jumps[0] else -.3
    source = lambda t: .8 if t<jumps[1] else -.2
    bc = {"west":dict(type="robin",values=lambda t:1. if t<jumps[2] else 2.,
                      film_coefficient=[1.,2.],wall_areal_heat_capacity=[0.,.6]),
          "east":dict(type="neumann",values=flux)}
    field,heat = solve_transient_conduction(dx,dy,1.,c,bc,times,.4,theta=theta,periodic_y=True,
            source=source,load_jump_times=jumps,return_face_heat=True)
    w,q = heat["wall"],heat["interior"]
    x = np.concatenate((w["west"][:,:,None],q["x"],-w["east"][:,:,None]),axis=2)
    y = np.concatenate((w["south"][:,None,:],q["y"],-w["north"][:,None,:]),axis=1)
    generated = .8*np.minimum(times,jumps[1])-.2*np.maximum(times-jumps[1],0.)
    volume = np.outer(dy,dx)
    np.testing.assert_allclose(np.diff(field,axis=0)*volume*c+np.diff(x,axis=2)+np.diff(y,axis=1),
               np.diff(generated)[:,None,None]*volume,atol=1e-14)
    np.testing.assert_allclose(w["east"],np.diff(1.2*np.minimum(times,jumps[0])-.3*np.maximum(times-jumps[0],0.))[:,None]*dy)


def test_rannacher_after_jump_matches_explicit_restarts_and_heat():
    times = [0.,.06,.12]
    jump = .025
    opts = dict(source=lambda t:1+t,heat_loss_coefficient=.8,return_face_heat=True)
    def solve(grid,init,west,**kw):
        return solve_transient_conduction([.4,.6],[1.],2.,1.3,
            {"west":dict(type="dirichlet",values=west)},grid,init,**opts,**kw)
    fields,heat = solve(times,0.,lambda t:1. if t<jump else -.3,rannacher=True,load_jump_times=[jump])
    a,qa = solve([0.,jump/2,jump],0.,1.,theta=1.)
    b,qb = solve([jump,(jump+.06)/2,.06],a[-1],-.3,theta=1.)
    c,qc = solve([.06,.12],b[-1],-.3)
    np.testing.assert_allclose(fields[1:],c,atol=1e-14)
    for group in heat:
        for key,v in heat[group].items():
            np.testing.assert_allclose(v[0],qa[group][key].sum(0)+qb[group][key].sum(0),atol=1e-14)
            np.testing.assert_allclose(v[1],qc[group][key][0],atol=1e-14)


def test_rannacher_rejects_incompatible_theta_and_collapsed_midpoint():
    for times,theta,reason in (([0.,1.],1.,"theta"),([1.,np.nextafter(1.,2.)],.5,"midpoint")):
        with pytest.raises(ValueError,match=reason):
            solve_transient_conduction([1.],[1.],1.,1.,{},times,0.,theta=theta,rannacher=True)


def test_monotone_theta_single_cell_stiff_cooling_uses_consistent_heat():
    opts = dict(dx=[1.],dy=[1.],conductivity=5.,volumetric_heat_capacity=1.,
                bc={"west":dict(type="dirichlet",values=0.)},time=[0.,.01,1.],initial_temperature=1.,
                return_face_heat=True)
    raw,_ = solve_transient_conduction(**opts)
    safe,heat = solve_transient_conduction(**opts,monotone_theta=True)
    assert raw[-1,0,0]<0.
    np.testing.assert_allclose(safe[:,0,0],[1.,.95/1.05,0.],atol=2e-15)
    np.testing.assert_allclose(safe[1:,0,0]-safe[:-1,0,0],heat["wall"]["west"][:,0],atol=2e-15)


def test_monotone_theta_rejects_negative_storing_wall_coupling():
    bc = {"west":dict(type="robin",values=0.,film_coefficient=2.,wall_areal_heat_capacity=1.)}
    with pytest.raises(ValueError,match="off-diagonal"):
        solve_transient_conduction([.5,.5],[1.],1.,1.,bc,[0.,.01],1.,wall_flux_order=2,monotone_theta=True)


def test_fixed_temperature_quadratic_flux_uses_graded_cell_means_on_each_side():
    dx, dy = np.array([.1,.3,.6]), np.array([.2,.45,.35])
    x, y = np.cumsum(dx)-dx/2, np.cumsum(dy)-dy/2
    mean_x = x**2+dx**2/12
    mean_y = y**2+dy**2/12
    initial = mean_x+mean_y[:,None]+x+2*y[:,None]
    west, south = mean_y+2*y, mean_x+x
    bc = {side:dict(type="dirichlet",values=values) for side,values in
          (("west",west),("east",west+2),("south",south),("north",south+3))}
    _,power = solve_transient_conduction(dx,dy,2.,1.,bc,[0.,.001],initial,
        conductivity_y=3.,dirichlet_flux_order=2,return_wall_power=True)
    for side,exact in (("west",-2*dy),("east",6*dy),("south",-6*dx),("north",12*dx)):
        np.testing.assert_allclose(power[side][0],exact,atol=2e-14)


@pytest.mark.parametrize("rannacher", [False, True])
def test_layered_plate_cell_heat_at_switched_heating_rate(rannacher, record_property):
    dx, dy = np.array([.25,.75]), np.array([.25,.5])
    k, capacity, loss = np.array([1.,3.]), np.array([2.,4.]), np.array([.5,2.])
    volume = np.outer(dy,dx)
    jump, stop = .125, .5
    # A unit negative flux requires a positive temperature jump at the contact.
    initial = np.array([.125,.5])
    def rise(t):
        return min(t,jump)-2*max(t-jump,0.)
    def source(t):
        return capacity*(1. if t < jump else -2.)+loss*(initial+rise(t))
    bc = {"west":dict(type="dirichlet",values=rise),
          "east":dict(type="dirichlet",values=lambda t: .625+rise(t))}
    fields, faces, cell = solve_transient_conduction(
        dx,dy,k,capacity,bc,[0.,stop],initial,source=source,contact_resistance_x=.125,
        heat_loss_coefficient=loss,load_jump_times=[jump],rannacher=rannacher,
        return_face_heat=True,return_cell_heat=True)
    # Crank-Nicolson integrates piecewise linear T exactly. Rannacher uses
    # two right-endpoint half steps on each segment of this output interval.
    area = jump**2/2 + jump*(stop-jump)-(stop-jump)**2
    if rannacher:
        area += (jump**2-2*(stop-jump)**2)/4
    expected_bulk = -volume*loss*(stop*initial+area)
    storage = volume*capacity*rise(stop)
    cut = faces["interior"]["x"][0,:,0]
    face_input = np.column_stack((faces["wall"]["west"][0]-cut,cut+faces["wall"]["east"][0]))
    errors = dict(final_K=np.max(abs(fields[-1]-initial-rise(stop))),
                  interface_J=np.max(abs(cut+dy*stop)),
                  bulk_J=np.max(abs(cell["bulk"][0]-expected_bulk)),
                  source_J=np.max(abs(cell["source"][0]-(storage-expected_bulk))),
                  budget_J=np.max(abs(volume*capacity*(fields[-1]-fields[0])
                                      -face_input-cell["source"][0]-cell["bulk"][0])))
    for name,error in errors.items():
        record_property(name,float(error))
        assert error < 1e-13


def test_cell_heat_static_source_and_monotone_sink():
    fields, heat = solve_transient_conduction([.5],[.25],1.,1.,{},[0.,.01,1.],2.,
        source=1.,heat_loss_coefficient=10.,monotone_theta=True,return_cell_heat=True)
    np.testing.assert_allclose(heat["source"][:,0,0], .125*np.array([.01,.99]))
    np.testing.assert_allclose(.125*np.diff(fields,axis=0),heat["source"]+heat["bulk"],atol=1e-15)


@pytest.mark.parametrize("rannacher", [False, True])
def test_switched_bulk_ambient_keeps_plate_heater_separate(rannacher, record_property):
    dx, dy = np.array([.25,.75]), np.array([.5,1.])
    volume = np.outer(dy,dx)
    x = np.cumsum(dx)-dx/2
    initial = 305.+x
    capacity, loss = np.array([2.,3.]), np.array([1.,2.])
    pattern = np.array([[1.,-.5],[-1.,.5]])
    def excess(t):
        return pattern*(1. if t < .125 else -2.)
    fields, faces, cell = solve_transient_conduction(
        dx,dy,1.,capacity,{"west":dict(type="dirichlet",values=lambda t: 305.+t),
                            "east":dict(type="dirichlet",values=lambda t: 306.+t)},
        [0.,.5],initial,heat_loss_coefficient=loss,source=lambda t: capacity-loss*excess(t),
        bulk_ambient_temperature=lambda t: initial+t+excess(t),load_jump_times=[.125],
        rannacher=rannacher,return_face_heat=True,return_cell_heat=True)
    bulk = -.625*pattern*loss*volume
    stored = .5*capacity*volume
    west = faces["wall"]["west"][0]
    east = faces["wall"]["east"][0]
    cut = faces["interior"]["x"][0,:,0]
    inward = np.column_stack((west-cut,cut+east))
    errors = dict(final_K=np.max(abs(fields[-1]-initial-.5)),
                  bulk_J=np.max(abs(cell["bulk"][0]-bulk)),
                  source_J=np.max(abs(cell["source"][0]-(stored-bulk))),
                  budget_J=np.max(abs(capacity*volume*(fields[-1]-fields[0])
                                      -inward-cell["source"][0]-cell["bulk"][0])))
    for name,error in errors.items():
        record_property(name,float(error))
        assert error < 2e-13


def test_sub_ulp_heater_drives_wall_and_bulk_heat(record_property):
    # One cell with unit capacity, west conductance 2, ambient conductance 3.
    # A single CN step gives the exact discrete mean excess dt*P/(2+5*dt).
    power, dt = 2.**-50, .25
    _, face, cell = solve_transient_conduction(
        [1.],[1.],1.,1.,{"west":dict(type="dirichlet",values=305.)},[0.,dt],305.,
        source=power,heat_loss_coefficient=3.,bulk_ambient_temperature=305.,
        return_face_heat=True,return_cell_heat=True)
    mean = dt/(2+5*dt)
    scaled = np.array([face["wall"]["west"].item(),cell["bulk"].item(),cell["source"].item()])/power
    error = max(abs(scaled-dt*np.array([-2*mean,-3*mean,1.])))
    record_property("heat_error_divided_by_heater_power_s",float(error))
    assert error < 1e-15


def test_bulk_reference_preserves_mixed_storing_wall_and_flux_values():
    def run(base):
        wall = dict(types=["robin","neumann"],values=lambda t: [base+t, .75],
                    film_coefficient=2.,wall_areal_heat_capacity=[1.,0.],
                    initial_wall_temperature=base+.25)
        return solve_transient_conduction([.5,.5],[.5,.5],1.,1.,{"west":wall},[0.,.125,1.],base,
            heat_loss_coefficient=1.,bulk_ambient_temperature=base+.5,monotone_theta=True,
            return_wall_power=True,return_cell_heat=True)
    absolute,wall,cell = run(305.)
    relative,reference,expected = run(0.)
    np.testing.assert_allclose(absolute-305.,relative,atol=3e-14,rtol=0)
    for key in reference:
        np.testing.assert_allclose(wall[key],reference[key],atol=1e-14)
    for key in expected:
        np.testing.assert_allclose(cell[key],expected[key],atol=1e-14)


@pytest.mark.parametrize("steps", [4, 8, 16, 32])
def test_relative_cell_restart_under_sub_ulp_heating(steps, record_property):
    # A unit cell exchanges heat with a fixed wall and an ambient reservoir.
    # Its temperature excess divided by P solves v'+5v=1, initially v=0.
    base, power, duration = 305., 2.**-50, .5
    times = np.linspace(0., duration, steps+1)
    opts = dict(dx=[1.],dy=[1.],conductivity=1.,volumetric_heat_capacity=1.,
                bc={"west":dict(type="dirichlet",values=base)},source=power,
                heat_loss_coefficient=3.,bulk_ambient_temperature=base,
                cell_temperature_reference=base,return_face_heat=True,return_cell_heat=True)
    full, face, cell = solve_transient_conduction(time=times,initial_temperature=0.,**opts)
    state = full[0]
    accumulated = np.zeros(3)
    for start, stop in zip(times,times[1:]):
        field, f, c = solve_transient_conduction(time=[start,stop],initial_temperature=state,**opts)
        state = field[-1]
        accumulated += [f["wall"]["west"].item(),c["bulk"].item(),c["source"].item()]
    np.testing.assert_array_equal(state,full[-1])
    expected_heat = [face["wall"]["west"].sum(),cell["bulk"].sum(),cell["source"].sum()]
    restart_error = max(abs(accumulated-expected_heat))/power
    dt = duration/steps
    ratio = (1-2.5*dt)/(1+2.5*dt)
    discrete = (1-ratio**steps)/5
    exact = -np.expm1(-5*duration)/5
    end = state.item()/power
    # Each loss receives its conductance fraction of the integrated excess.
    discrete_heats = np.array([-2*(duration-discrete)/5,-3*(duration-discrete)/5,duration])
    discrete_error = max(abs(end-discrete), max(abs(accumulated/power-discrete_heats)))
    for name,value in (("restart_error_divided_by_power",restart_error),
                       ("discrete_error_divided_by_power",discrete_error),
                       ("continuum_end_error_divided_by_power",abs(end-exact))):
        record_property(name,float(value))
    assert max(restart_error,discrete_error) < 5e-15
    assert abs(end-exact) < .1*dt**2


def test_relative_cell_reference_with_default_zero_ambient():
    args = dict(dx=[.25,.75],dy=[.5],conductivity=2.,volumetric_heat_capacity=1.,
                bc={"west":dict(type="robin",values=306.,film_coefficient=2.,
                                wall_areal_heat_capacity=.5,initial_wall_temperature=304.)},
                time=[0.,.0625,.25],heat_loss_coefficient=.5,return_cell_heat=True)
    absolute, heat = solve_transient_conduction(initial_temperature=[305.,306.],**args)
    relative, shifted = solve_transient_conduction(initial_temperature=[0.,1.],cell_temperature_reference=305.,**args)
    np.testing.assert_allclose(relative,absolute-305.,rtol=0,atol=2e-13)
    np.testing.assert_allclose(shifted["bulk"],heat["bulk"],rtol=0,atol=1e-13)


@pytest.mark.parametrize("steps", [4, 8, 16, 32])
def test_storing_wall_relative_restart_matches_two_capacity_solution(steps, record_property):
    # Unit cell and wall capacities, half-cell conductance 2 W/K. Mean
    # excess is conserved, while the cell-wall difference decays at 4/s.
    amplitude = 2.**-50
    times = np.linspace(0., .5, steps+1)
    opts = dict(dx=[1.],dy=[1.],conductivity=1.,volumetric_heat_capacity=1.,
                bc={"west":dict(type="robin",values=305.,film_coefficient=0.,
                                wall_areal_heat_capacity=1.,initial_wall_temperature=305.)},
                cell_temperature_reference=305.,return_face_heat=True,return_storing_wall_state=True)
    initial_wall = {"west":np.array([-amplitude])}
    fields, faces, walls = solve_transient_conduction(time=times,initial_temperature=amplitude,
                                                     initial_storing_wall_state=initial_wall,**opts)
    state, wall = fields[0], initial_wall
    heat = 0.
    for start,end in zip(times,times[1:]):
        field, face, history = solve_transient_conduction(time=[start,end],initial_temperature=state,
                                                         initial_storing_wall_state=wall,**opts)
        state = field[-1]
        wall = {"west":history["west"][-1]}
        heat += face["wall"]["west"].item()
    np.testing.assert_array_equal(state,fields[-1])
    np.testing.assert_array_equal(wall["west"],walls["west"][-1])
    expected = np.exp(-4*times[-1])
    cell_end,wall_end = state.item()/amplitude, wall["west"].item()/amplitude
    errors = dict(continuum_end_scaled=max(abs(cell_end-expected),abs(wall_end+expected)),
                  continuum_heat_scaled=abs(heat/amplitude-(expected-1)),
                  restart_heat_scaled=abs(heat-faces["wall"]["west"].sum())/amplitude,
                  storage_balance_scaled=abs(cell_end+wall_end))
    for name,error in errors.items():
        record_property(name,float(error))
    assert max(errors["continuum_end_scaled"],errors["continuum_heat_scaled"]) < (.5/steps)**2
    assert max(errors["restart_heat_scaled"],errors["storage_balance_scaled"]) < 1e-14


def test_storing_wall_state_preserves_active_face_order_and_absolute_temperatures():
    bc = {"west":dict(types=["robin","neumann","robin"],values=[305.,0.,305.],
                      film_coefficient=1.,wall_areal_heat_capacity=[1.,0.,2.])}
    opts = dict(dx=[.5],dy=[.25,.5,.25],conductivity=1.,volumetric_heat_capacity=1.,bc=bc,
                bulk_ambient_temperature=305.,return_storing_wall_state=True)
    restart = {"west":[304.,307.]}
    full,walls = solve_transient_conduction(time=[0.,.1,.2],initial_temperature=305.,
                                            initial_storing_wall_state=restart,**opts)
    np.testing.assert_array_equal(walls["west"][0],restart["west"])
    split,end = solve_transient_conduction(time=[.1,.2],initial_temperature=full[1],
                                           initial_storing_wall_state={"west":walls["west"][1]},**opts)
    np.testing.assert_allclose(split[-1],full[-1],atol=1e-13,rtol=0)
    np.testing.assert_allclose(end["west"][-1],walls["west"][-1],atol=1e-13,rtol=0)
    for invalid in ({"west":[305.]},{"east":[305.]}):
        with pytest.raises(ValueError):
            solve_transient_conduction(time=[0.,.1],initial_temperature=305.,initial_storing_wall_state=invalid,**opts)


@pytest.mark.parametrize("rannacher", [False, True])
def test_storing_wall_heat_with_switched_reservoir(rannacher,record_property):
    # Two independent wall faces: g=2 and h=4 per unit area, Cwall=3.
    # Tcell rises then falls. Twall=Tcell+1/2, so material flux stays +1.
    heights = np.array([.25,.75])
    jump = .125
    times = np.array([0.,.25,.5])
    def rise(t):
        return min(t,jump)-2*max(t-jump,0.)
    def slope(t):
        return 1. if t<jump else -2.
    wall = dict(type="robin",wall_areal_heat_capacity=3.,film_coefficient=4.,
                values=lambda t: 305.5+rise(t)+(3*slope(t)+1)/4,
                initial_wall_temperature=305.5)
    _,faces,ledger = solve_transient_conduction([1.],heights,1.,1.,{"west":wall},times,0.,
        source=lambda t: slope(t)-1,cell_temperature_reference=305.,load_jump_times=[jump],
        rannacher=rannacher,return_face_heat=True,return_storing_wall_heat=True)
    storage = 3*heights*np.diff([rise(t) for t in times])[:,None]
    transfer = heights*np.diff(times)[:,None]
    wall_heat = ledger["west"]
    errors = dict(ambient_J=np.max(abs(wall_heat["ambient"]-storage-transfer)),
                  material_J=np.max(abs(wall_heat["material"]-transfer)),
                  storage_J=np.max(abs(wall_heat["storage"]-storage)),
                  wall_balance_J=np.max(abs(wall_heat["ambient"]-wall_heat["material"]-wall_heat["storage"])))
    np.testing.assert_array_equal(wall_heat["material"],faces["wall"]["west"])
    for name,error in errors.items():
        record_property(name,float(error))
        assert error < 5e-14


def test_storing_wall_heat_static_mixed_face_with_second_order_flux():
    west = dict(types=["neumann","robin"],values=[.5,2.],film_coefficient=1.,
                wall_areal_heat_capacity=[0.,3.],initial_wall_temperature=.75)
    _,heat = solve_transient_conduction([.25,.75],[.25,.75],2.,3.,{"west":west},[0.,.01,.125],
        [0.,.25],wall_flux_order=2,return_storing_wall_heat=True)
    wall = heat["west"]
    assert set(heat)=={"west"} and wall["storage"].shape==(2,1)
    np.testing.assert_allclose(wall["ambient"]-wall["material"],wall["storage"],rtol=0.,atol=2e-15)


@pytest.mark.parametrize("rannacher", [False, True])
def test_applied_wall_heater_switches_independently_of_film(rannacher,record_property):
    heights = np.array([.25,.75])
    film_flux = np.array([.5,-.75])
    jump = .125
    times = np.array([0.,.25,.5])
    def rise(t):
        return min(t,jump)-2*max(t-jump,0.)
    def slope(t):
        return 1. if t<jump else -2.
    # Material receives 1 W/m² from the warmer wall. Signed film flux
    # differs by row. The independent heater supplies the remaining power.
    wall = dict(type="robin",wall_areal_heat_capacity=3.,film_coefficient=4.,
                values=lambda t: 305.5+rise(t)+film_flux/4,initial_wall_temperature=305.5,
                wall_heater_flux=lambda t: 3*slope(t)+1-film_flux)
    fields,ledger = solve_transient_conduction([1.],heights,1.,1.,{"west":wall},times,0.,
        source=lambda t: slope(t)-1,cell_temperature_reference=305.,load_jump_times=[jump],
        rannacher=rannacher,return_storing_wall_heat=True)
    trajectory = np.array([rise(t) for t in times])
    transfer = heights*np.diff(times)[:,None]
    storage = 3*heights*np.diff(trajectory)[:,None]
    film = transfer*film_flux
    wall_heat = ledger["west"]
    expected = dict(heater=storage+transfer-film,ambient=film,storage=storage,material=transfer)
    errors = {name+"_J":np.max(abs(wall_heat[name]-value)) for name,value in expected.items()}
    errors["wall_balance_J"] = np.max(abs(wall_heat["heater"]+wall_heat["ambient"]
                                          -wall_heat["material"]-wall_heat["storage"]))
    errors["temperature_K"] = np.max(abs(fields-trajectory[:,None,None]))
    for name,error in errors.items():
        record_property(name,float(error))
        assert error < 5e-14


def test_static_wall_heater_on_mixed_north_faces_without_film():
    wall = dict(types=["robin","neumann","robin"],values=0.,film_coefficient=0.,
                wall_areal_heat_capacity=[1.,0.,2.],wall_heater_flux=[3.,-1.])
    fields,ledger = solve_transient_conduction([.25,.25,.5],[.25],1.,2.,{"north":wall},
        [0.,.25],0.,return_storing_wall_heat=True)
    heat = ledger["north"]
    np.testing.assert_allclose(heat["heater"],[[.25*.25*3,-.25*.5]])
    np.testing.assert_array_equal(heat["ambient"],0.)
    np.testing.assert_allclose(heat["storage"]+heat["material"],heat["heater"],atol=2e-15)
    np.testing.assert_allclose((fields[-1]*np.array([.25,.25,.5])*.25*2).sum(),heat["material"].sum())


@pytest.mark.parametrize("spec", [dict(type="neumann",values=0.,wall_heater_flux=1.),
                                  dict(type="robin",values=0.,film_coefficient=0.,
                                       wall_areal_heat_capacity=1.,wall_heater_flux=lambda t: np.nan)])
def test_invalid_storing_wall_heater(spec):
    with pytest.raises(ValueError,match="wall_heater_flux"):
        solve_transient_conduction([1.],[1.],1.,1.,{"west":spec},[0.,1.],0.)


def test_symmetric_slab_ramp_and_hold_wall_heat(record_property):
    """Compare each wall's integrated inward heat with the unit slab series."""
    ramp_end, end = .04, .09
    wave = np.pi*np.arange(1, 80, 2)

    def ramp_storage(t):
        # Integrating the temperature over the unit slab gives the linear
        # lift, the integrated steady lag, and the decaying odd sine modes.
        return (t-1/12+np.sum(8*np.exp(-wave**2*t)/wave**4))/ramp_end

    stored = [0., ramp_storage(ramp_end), ramp_storage(end)-ramp_storage(end-ramp_end)]
    reference = np.diff(stored)/2
    wall = dict(type="dirichlet", values=lambda t: min(t/ramp_end, 1.))
    for phase, value in zip(("ramp", "hold"), reference):
        record_property(f"{phase}_wall_reference_J_m2", value)
    errors = []
    for n, steps_per_phase in ((12, 32), (24, 64), (48, 128), (48, 256)):
        times = np.r_[np.linspace(0., ramp_end, steps_per_phase+1),
                      np.linspace(ramp_end, end, steps_per_phase+1)[1:]]
        state, heat = solve_transient_conduction(
            np.full(n, 1/n), [1.], 1., 1., {"west": wall, "east": wall},
            times, 0., theta=.5, return_face_heat=True)
        prefix = f"n{n}_steps{steps_per_phase}"
        wall_inputs = np.array([heat["wall"][side][:, 0].reshape(2, steps_per_phase).sum(axis=1)
                                for side in ("west", "east")])
        error = np.max(abs(wall_inputs-reference), axis=0)
        for phase, value in zip(("ramp", "hold"), error):
            record_property(f"{prefix}_{phase}_wall_error_J_m2", value)
        uptake = np.diff(state[::steps_per_phase, 0].mean(axis=1))
        balance = np.max(abs(uptake-wall_inputs.sum(axis=0)))
        record_property(f"{prefix}_balance_J_m2", balance)
        assert balance < 1e-12
        errors.append(error)
    for coarse, fine in zip(errors[:2], errors[1:3]):
        assert np.all(coarse > 3*fine)
    assert np.all(errors[-1] < .01*reference)
    assert np.all(abs(errors[-1]-errors[-2]) < .05*errors[-1])


def test_equal_effusivity_layers_ramp_and_hold_interface_heat(record_property):
    """Identical wall drives produce a nonzero flux at the material interface."""
    ramp_end, end = .04, .09
    # y = integral(dx/k) ranges from 0 to 1. With k*C=1, T_t=T_yy
    # and the physical rightward heat flux equals -T_y in both materials.
    y = .25
    wave = np.pi*np.arange(1, 80, 2)

    def ramp_heat(t):
        # Time integral of -T_y at the interface for a continuing unit-amplitude
        # ramp. The undamped cosine sum equals 1/24-y**2/4+y**3/6.
        transient = np.sum(4*np.cos(wave*y)*np.exp(-wave**2*t)/wave**4)
        return (t*(.5-y)-(1/24-y**2/4+y**3/6)+transient)/ramp_end

    reference = np.diff([0., ramp_heat(ramp_end), ramp_heat(end)-ramp_heat(end-ramp_end)])
    wall = dict(type="dirichlet", values=lambda t: min(t/ramp_end, 1.))
    for phase, expected in zip(("ramp", "hold"), reference):
        record_property(f"{phase}_interface_reference_J_m2", expected)
    errors = []
    for n, steps in ((12, 32), (24, 64), (48, 128), (48, 256)):
        times = np.r_[np.linspace(0., ramp_end, steps+1), np.linspace(ramp_end, end, steps+1)[1:]]
        middle = n//2
        k = np.repeat([2., 2/3], middle)
        capacity = 1/k
        field, heat = solve_transient_conduction(
            np.full(n, 1/n), [1.], k, capacity, {"west": wall, "east": wall},
            times, 0., theta=.5, return_face_heat=True)
        through = heat["interior"]["x"][:, 0, middle-1].reshape(2, steps).sum(axis=1)
        west = heat["wall"]["west"][:, 0].reshape(2, steps).sum(axis=1)
        uptake = np.diff(field[::steps, 0, :middle] @ capacity[:middle])/n
        balance = np.max(abs(west-through-uptake))
        error = abs(through-reference)
        prefix = f"n{n}_steps{steps}"
        record_property(f"{prefix}_left_layer_balance_J_m2", balance)
        for phase, value in zip(("ramp", "hold"), error):
            record_property(f"{prefix}_{phase}_interface_error_J_m2", value)
        assert balance < 1e-12
        errors.append(error)
    for coarse, fine in zip(errors[:2], errors[1:3]):
        assert np.all(coarse > 3*fine)
    assert np.all(errors[-1] < .015*abs(reference))
    assert np.all(abs(errors[-1]-errors[-2]) < .05*errors[-1])


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("rannacher", [False, True])
def test_interval_interior_heat_preserves_small_contrast(axis, rannacher, record_property):
    # Two unit volumes of unit heat capacity, separated by conductance g.
    # Their initial contrast is exactly one ulp of the common temperature.
    base = 2.**10
    jump = np.spacing(base)
    g = 2.**-60
    duration = 1.5
    exact = .5*jump*(-np.expm1(-2*g*duration))
    widths = [1., 1.]
    initial = np.array([[base+jump, base]])
    dx, dy = widths, [1.]
    if axis == "y":
        dx, dy = dy, dx
        initial = initial.T
    _, ledger = solve_transient_conduction(
        dx, dy, g, 1., {}, [0., duration], initial, rannacher=rannacher, return_face_heat=True)
    measured = ledger["interior"][axis].item()
    error = abs(measured/exact-1.)
    record_property("relative_heat_error", error)
    assert error < 1e-14


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("theta", [.5, .75])
def test_periodic_seam_heat_for_a_ramping_small_contrast(direction, theta, record_property):
    # Manufacture an exactly linear two-cell solution. Both faces carry
    # g*jump*t; the sources supply storage plus the heat lost by each row.
    base, g = 1024., 1.
    jump = direction*np.spacing(base)
    # Keep the matrix coupling small relative to storage while retaining
    # unit face conductance. Both endpoint temperatures are representable.
    capacity = 2.**60
    def source(t):
        transfer = 2*g*jump*t
        return [[-transfer], [capacity*jump+transfer]]
    temp, face = solve_transient_conduction(
        [1.], [1., 1.], g, capacity, {}, [0., 1.], base, source=source,
        theta=theta, periodic_y=True, return_face_heat=True)
    assert temp[-1, 1, 0]-temp[-1, 0, 0] == jump
    # The theta rule applied to the linear instantaneous power on [0,1].
    expected = theta*g*jump
    interior = face["interior"]["y"].item()
    south, north = (face["wall"][s].item() for s in ("south", "north"))
    record_property("relative_stage_heat_error", abs(south/expected-1))
    assert interior == -expected
    assert south == expected and north == -expected


@pytest.mark.parametrize("kind", ["dirichlet", "robin"])
@pytest.mark.parametrize("direction", [-1, 1])
def test_integrated_wall_heat_for_small_temperature_ramp(kind, direction, record_property):
    # West half-cell resistance = 1/2, and the optional film adds 1/2.
    # A compensating source keeps the cell at the prescribed initial state.
    base = 1024.
    jump = direction*np.spacing(base)
    g = 2. if kind == "dirichlet" else 1.
    spec = {"type": kind, "values": lambda t: base+jump*t}
    if kind == "robin":
        spec["film_coefficient"] = 2.
    temperature, heat = solve_transient_conduction(
        [1.], [1.], 1., 2.**60, {"west": spec}, [0., 1.], base,
        source=lambda t: -g*jump*t, return_face_heat=True)
    np.testing.assert_array_equal(temperature[:, 0, 0], base)
    expected = .5*g*jump
    measured = heat["wall"]["west"].item()
    record_property("relative_heat_error", abs(measured/expected-1))
    assert measured == expected


def test_storing_wall_small_film_heat_balances_applied_cooling(record_property):
    base = 1024.
    jump = np.spacing(base)
    film = 2.
    spec = dict(type="robin", film_coefficient=film, wall_areal_heat_capacity=2.**60,
                initial_wall_temperature=base, values=lambda t: base+jump*t,
                wall_heater_flux=lambda t: -film*jump*t)
    _, ledger = solve_transient_conduction(
        [1.], [1.], 1., 2.**60, {"west": spec}, [0., 1.], base,
        return_storing_wall_heat=True)
    heat = ledger["west"]
    expected = .5*film*jump
    record_property("relative_film_heat_error", abs(heat["ambient"].item()/expected-1))
    assert heat["ambient"].item() == expected
    assert heat["heater"].item() == -expected
    assert heat["material"].item() == heat["storage"].item() == 0.


@pytest.mark.parametrize("moving", ["ambient", "cell"])
@pytest.mark.parametrize("direction", [-1, 1])
def test_bulk_heat_for_small_temperature_ramp(moving, direction, record_property):
    # For a unit volume, Q_bulk = H * integral(T_ambient - T_cell) dt.
    # Prescribe either a stationary cell or a stationary reservoir.
    base, capacity, h = 1024., 2.**60, 2.
    slope = direction*np.spacing(base)
    if moving == "ambient":
        ambient = lambda t: base + t*slope
        source = lambda t: -h*t*slope
        cell_rise = 0.
    else:
        ambient = base
        source = lambda t: capacity*slope + h*t*slope
        cell_rise = slope
    field, heat = solve_transient_conduction(
        [1.], [1.], 1., capacity, {}, [0., 1.], base, source=source,
        heat_loss_coefficient=h, bulk_ambient_temperature=ambient,
        cell_temperature_reference=0., return_cell_heat=True)
    assert field[-1,0,0] - base == cell_rise
    expected = .5*h*(slope if moving == "ambient" else -slope)
    actual = heat["bulk"].item()
    record_property("relative_bulk_heat_error", abs(actual/expected-1))
    assert actual == expected
    if moving == "ambient":
        assert actual + heat["source"].item() == 0.


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("relative", [False, True])
def test_transient_contact_traces_follow_two_volume_decay(vertical, relative, record_property):
    # Per unit area, the two isolated volumes have capacities 1 and 1.5.
    # The common heat flux relaxes their difference exponentially.
    widths = [.25, .75]
    r_left, contact_r, r_right = .25/(2*2), .3125, .75/2
    resistance = r_left + contact_r + r_right
    k, c = np.array([[2., 1.]]), np.array([[4., 2.]])
    datum = 0. if relative else 290.
    initial = datum + np.array([[3., 0.]])
    opts = dict(bulk_ambient_temperature=290., cell_temperature_reference=290. if relative else None)
    if vertical:
        dx, dy, kx, c, initial = [.7], widths, 5., c.T, initial.T
        opts.update(conductivity_y=k.T, contact_resistance_y=contact_r)
    else:
        dx, dy, kx = widths, [.7], k
        opts.update(contact_resistance_x=contact_r)
    errors = []
    for steps in (8, 16, 32):
        times = np.linspace(0., .5, steps+1)
        result = solve_transient_conduction(dx, dy, kx, c, {}, times, initial,
                                            return_interior_power=steps==32, return_interior_traces=True, **opts)
        axis = "y" if vertical else "x"
        a, b = result[-1][axis]
        difference = 3*np.exp(-times*(1 + 1/1.5)/resistance)
        flux = difference/resistance
        # Cell temperatures follow from constant total energy and this difference.
        expected_a = datum + 1.2 + .6*difference - r_left*flux
        expected_b = datum + 1.2 - .4*difference + r_right*flux
        error = max(np.max(abs(a[:,0,0]-expected_a)), np.max(abs(b[:,0,0]-expected_b)))
        errors.append(error)
        record_property(f"max_trace_error_k_steps_{steps}", float(error))
        if steps == 32:
            np.testing.assert_allclose(a-b, contact_r*result[1][axis]/.7, rtol=0., atol=1e-13)
    assert errors[-1] < 1e-4
    assert max(b/a for a, b in zip(errors, errors[1:])) < .26


def test_resistive_periodic_seam_decay_and_heat(record_property):
    times = np.linspace(0., .25, 65)
    temperature, wall, heat = solve_transient_conduction(
        [.75], [.5,.5], 1., 2., {}, times, [[1.],[-1.]], conductivity_y=[[2.],[1.]],
        periodic_y=True, contact_resistance_y=.125, periodic_contact_resistance_y=.625,
        return_wall_power=True, return_face_heat=True)
    exact = np.exp(-6*times)
    temp_error = np.max(abs(temperature[:,0,0]-exact))
    power_error = np.max(abs(wall["south"][:,0]+1.5*exact))
    # Integrate -1.5 exp(-6t) over the complete observation interval.
    heat_error = abs(heat["wall"]["south"].sum() + .25*(1-exact[-1]))
    for name, error in (("temperature_error_k",temp_error), ("power_error_w",power_error),
                        ("heat_error_j",heat_error)):
        record_property(name, float(error))
    assert temp_error < 2e-5 and power_error < 3e-5 and heat_error < 1e-5


@pytest.mark.parametrize("relative", [False, True])
def test_periodic_seam_trace_history(relative, record_property):
    datum = 0. if relative else 290.
    errors = []
    for steps in (16, 32, 64):
        times = np.linspace(0., .25, steps+1)
        _, traces = solve_transient_conduction(
            [.75], [.5,.5], 1., 2., {}, times, datum+np.array([[1.],[-1.]]),
            conductivity_y=[[2.],[1.]], periodic_y=True, contact_resistance_y=.125,
            periodic_contact_resistance_y=.625, return_periodic_traces=True,
            bulk_ambient_temperature=290., cell_temperature_reference=290. if relative else None)
        mode = np.exp(-6*times)
        assert traces["north"].shape == traces["south"].shape == (steps+1, 1)
        error = max(np.max(abs(traces["north"][:,0]-(datum-.5*mode))),
                    np.max(abs(traces["south"][:,0]-(datum+.75*mode))))
        record_property(f"max_trace_error_k_steps_{steps}", float(error))
        errors.append(error)
    assert errors[-1] < 1.3e-5
    assert max(b/a for a,b in zip(errors, errors[1:])) < .26


def test_insulated_periodic_seam_transient_limit(record_property):
    # Removing the seam leaves one link of conductance 2 between unit
    # areal capacities. The antisymmetric temperatures decay as exp(-4t).
    times = np.linspace(0., .25, 65)
    field, wall, heat, traces = solve_transient_conduction(
        [.75], [.5,.5], 1., 2., {}, times, [[1.],[-1.]], conductivity_y=[[2.],[1.]],
        periodic_y=True, contact_resistance_y=.125, periodic_contact_resistance_y=np.inf,
        return_periodic_traces=True, return_wall_power=True, return_face_heat=True)
    exact = np.exp(-4*times)
    error = max(np.max(abs(traces["north"][:,0]+exact)), np.max(abs(traces["south"][:,0]-exact)))
    record_property("max_trace_error_k", float(error))
    assert error < 8e-6
    for side, row in (("north",-1), ("south",0)):
        np.testing.assert_array_equal(traces[side], field[:,row,:])
        assert not np.any(wall[side]) and not np.any(heat["wall"][side])


def test_mixed_periodic_seam_jump_below_temperature_spacing(record_property):
    # At every column, the last and first row temperatures differ by -2 K.
    # Force each pair to steady equilibrium despite its individual seam.
    r = np.array([0., 1e-16, .625, np.inf])
    g = 1/(.375+r)
    source = np.stack((4*(2+g), -4*(2+g)))
    field = np.broadcast_to([[301.], [299.]], source.shape)
    _, traces, jump = solve_transient_conduction(
        [.15,.3,.35,.2], [.5,.5], 1., 2., {}, [0.,.07,.2], field,
        source=source, conductivity_y=[[2.],[1.]], periodic_y=True, contact_resistance_y=.125,
        periodic_contact_resistance_y=r, return_periodic_traces=True, return_periodic_jump=True)
    expected = np.array([0., -2e-16/(.375+1e-16), -1.25, -2.])
    np.testing.assert_allclose(jump, np.broadcast_to(expected, jump.shape), rtol=1e-12, atol=0.)
    np.testing.assert_array_equal(traces["north"][:, 1], traces["south"][:, 1])
    record_property("tiny_jump_relative_error", float(np.max(abs(jump[:, 1]/expected[1]-1))))
    record_property("insulated_jump_error_K", float(np.max(abs(jump[:, -1]-expected[-1]))))


@pytest.mark.parametrize("driven", ["west", "east"])
def test_internal_insulator_fixed_wall_step(driven, record_property):
    # Dirichlet step on a half-metre rod with zero flux at its far end.
    # Integrate the sine modes over each finite volume to compare cell means.
    samples = np.array([.01, .04, .12])
    length = .5
    wave = (np.arange(64)+.5)*np.pi/length
    decay = np.exp(-samples[:, None]*wave**2)
    exact_heat = length-(2/length)*(decay/wave**2).sum(axis=1)
    previous = None
    for n in (16, 32, 64):
        mid, dx = n//2, 1/n
        steps = 12*n
        time = np.linspace(0., .12, steps+1)
        idx = np.rint(samples*steps/.12).astype(int)
        k = np.repeat([1., 3.], mid)
        if driven == "east":
            k = k[::-1]
        contacts = np.zeros((1, n-1))
        contacts[:, mid-1] = np.inf
        bc = {s: dict(type="dirichlet", values=float(s == driven)) for s in ("west", "east")}
        field, heat = solve_transient_conduction(np.full(n, dx), [1.], k, k, bc, time, 0.,
            contact_resistance_x=contacts, rannacher=True, return_face_heat=True)
        wall, interior = heat["wall"], heat["interior"]["x"][:, 0]
        cuts = np.column_stack((wall["west"], interior, -wall["east"]))
        balance = abs(dx*k*np.diff(field[:, 0], axis=0)+np.diff(cuts, axis=1)).max()
        np.testing.assert_array_equal(interior[:, mid-1], 0.)
        u = field[idx, 0]
        if driven == "east":
            u = u[:, ::-1]
        np.testing.assert_allclose(u[:, mid:], 0., atol=1e-13, rtol=0.)
        x = (np.arange(mid)+.5)*dx
        exact = 1-(2/length)*(decay/wave*np.sinc(wave*dx/(2*np.pi))) @ np.sin(wave[:, None]*x)
        error = np.array([abs(u[:, :mid]-exact).max(), abs(wall[driven][:, 0].cumsum()[idx-1]-exact_heat).max()])
        for key, val in zip(("field_K", "uptake_J_m2", "cell_balance_J_m2"), (*error, balance)):
            record_property(f"n{n}_{key}", float(val))
        assert balance < 1e-12
        if previous is not None:
            assert np.all(previous > 3*error)
        previous = error


@pytest.mark.parametrize("driven", ["west", "east", "south", "north"])
def test_second_order_wall_with_insulated_next_face(driven):
    # A uniform source with one fixed wall and an insulated opposite face
    # has an exact quadratic profile. Its cell mean is Q*d²/(3*k) above
    # the wall, independent of the temperature beyond the open contact.
    x_normal = driven in ("west", "east")
    forward = driven in ("west", "south")
    widths = np.array([.3, .7])
    dx, dy = (widths, [1.]) if x_normal else ([1.], widths)
    d = widths[0 if forward else -1]
    exact = np.zeros(2)
    exact[0 if forward else -1] = 9*d**2/(3*2)
    source = np.zeros(2)
    source[0 if forward else -1] = 9.
    shape = (len(dy), len(dx))
    opposite = dict(west="east", east="west", north="south", south="north")[driven]
    bc = {driven: dict(type="dirichlet", values=0.), opposite: dict(type="dirichlet", values=0.)}
    contact = {"contact_resistance_x" if x_normal else "contact_resistance_y": np.inf}
    field, heat = solve_transient_conduction(dx, dy, 2., 1., bc, [0., .05], exact.reshape(shape),
        source=source.reshape(shape), dirichlet_flux_order=2, return_face_heat=True, **contact)
    np.testing.assert_allclose(field[-1], exact.reshape(shape), atol=1e-14)
    np.testing.assert_allclose(heat["wall"][driven], -9*d*.05, atol=1e-14)
