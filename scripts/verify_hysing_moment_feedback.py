"""Feed phase fluxes into dual momentum transport and projection during Hysing breakup."""
import copy
import argparse
import json
import math
from pathlib import Path
from dataclasses import replace

import numpy as np
import torch
from tensorfvm.two_phase_solver import TwoPhaseSolver, dual_donor_increment
from tensorfvm.two_phase_vof import balanced_csf_face_forces,facet_surface_stress_forces,sharp_facet_pressure_forces
from tensorfvm.twophase_gap import make_hysing_solver
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics

if __package__:
    from .verify_hysing_reference_spread import area_envelope_budget, row_constrained_area_budget, SKIRT_CUT_M
    from .hysing_vertical_transport import vertical_transport_distance
    from .hysing_motion_budget import motion_observation, motion_budget
    from . import hysing_restart
    from .verify_hysing_component_mass import component_inventory
    from .hysing_capillary_work import matched_forces
    from .hysing_moment_repair import repair
    from .verify_hysing_featflow import records, SOURCE, polygon_gas_loop, satellite_offsets, summarize_phase_trajectories, observe as observe_bubble
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_moment_history import plic_moments
    from .verify_hysing_moment_step import trial
    from .verify_hysing_reference_grid import fraction_overlap, polygon_cell_moments
    from .verify_hysing_satellite_sampling import satellite_windows, window_inventory, window_step_fluxes, summarize_window_fluxes
else:
    from verify_hysing_reference_spread import area_envelope_budget, row_constrained_area_budget, SKIRT_CUT_M
    from hysing_vertical_transport import vertical_transport_distance
    from hysing_motion_budget import motion_observation, motion_budget
    import hysing_restart
    from verify_hysing_component_mass import component_inventory
    from hysing_capillary_work import matched_forces
    from hysing_moment_repair import repair
    from verify_hysing_featflow import records, SOURCE, polygon_gas_loop, satellite_offsets, summarize_phase_trajectories, observe as observe_bubble
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_moment_history import plic_moments
    from verify_hysing_moment_step import trial
    from verify_hysing_reference_grid import fraction_overlap, polygon_cell_moments
    from verify_hysing_satellite_sampling import satellite_windows, window_inventory, window_step_fluxes, summarize_window_fluxes


def terminal_reflection_budget(gas, references, cell_area):
    """Compare an observed field and its area-preserving lateral mirror average."""
    symmetric = 0.5 * (gas + gas.flip(-1))
    errors = {}
    for group, observed in references.items():
        raw = float((gas - observed).abs().sum()) * cell_area
        projected = float((symmetric - observed).abs().sum()) * cell_area
        errors[group] = dict(raw_m2=raw, symmetric_m2=projected, change_m2=projected - raw)
    return dict(projection_l1_m2=float((symmetric - gas).abs().sum()) * cell_area,
                gas_area_change_m2=float((symmetric - gas).sum()) * cell_area,
                references=errors)


def terminal_rise_observations(alpha, velocity, moments, dx, dy, time, histories):
    """Compare cell-average and subcell observations on one accepted state."""
    result = {}
    for label, supplied in (("cell_centre", None), ("subcell", moments)):
        row = bubble_metrics(alpha, dx, dy, vertical_face_velocity=velocity,
                             centered_gas_moments=supplied, compute_circularity=False)
        result[label] = {"centroid_y_m": row["yc"], "rise_velocity_m_s": row["rise_velocity"]}
    published = {}
    for group, table in histories.items():
        if not table[0, 0] <= time <= table[-1, 0]:
            raise ValueError("published data must cover the observation time")
        published[group] = {"centroid_y_m": float(np.interp(time, table[:, 0], table[:, 3])),
                            "rise_velocity_m_s": float(np.interp(time, table[:, 0], table[:, 4]))}
    result["published"] = published
    return result


def advance_phase_moments(gas, moments, u, v, dt, h, subcycles, **transport_options):
    """Advance at frozen MAC velocity and return the integrated signed gas transfer per face."""
    total_flux = {}
    for _ in range(subcycles):
        fluxes = {}
        _, _, (raw, target) = trial(
            gas, moments, u, v, dt / subcycles, h,
            limited_fluxes=fluxes, **transport_options,
        )
        gas = raw.clamp(0., 1.)
        moments, _, pending = repair(gas, target, closest=True)
        if pending:
            raise ValueError(f"unresolved phase moment constraints in {pending} cells")
        if total_flux:
            for axis, flux in fluxes.items():
                total_flux[axis] += flux
        else:
            total_flux = fluxes
    return gas, moments, total_flux


class FeedbackSolver(TwoPhaseSolver):
    affine_phase_velocity = False
    phase_subcycles = 1
    affine_component = None
    uniform_residual = False
    centroid_bands = False
    transport_donor_moment = False
    donor_normal_method = "youngs"
    reconstruct_transport_moments = False
    reconstruction_weight = 1.
    donor_relaxation_time_s = None
    mode = "baseline"
    moments = None
    corrected = False
    multidimensional = False
    throughflow = False
    material_transport = False
    moment_curvature = False
    align_moment_normals = False
    match_work = False

    midpoint_carrier = None

    def _material_carrier_velocity(self, u, v):
        return (u, v) if self.midpoint_carrier is None else self.midpoint_carrier

    def _advect_vof(self,dt):
        if self.mode!="moments":
            return super()._advect_vof(dt)
        donor = self.moments
        if self.reconstruct_transport_moments:
            donor = plic_moments(self.alpha, method=self.donor_normal_method)
            weight = self.reconstruction_weight
            if self.donor_relaxation_time_s is not None:
                weight = -math.expm1(-dt/self.donor_relaxation_time_s)
            if weight != 1.:
                donor = torch.lerp(self.moments, donor, weight)
        gas, moments, total_flux = advance_phase_moments(
            1. - self.alpha, donor,
            *self._material_carrier_velocity(self.u, self.v), dt, self.dx, self.phase_subcycles,
            transport_donor_moment=self.transport_donor_moment, uniform_residual=self.uniform_residual,
            centroid_bands=self.centroid_bands,
            affine_velocity=self.affine_phase_velocity, affine_faces=self.affine_component == "faces",
            affine_source=self.affine_component == "source",
        )
        self.plic_flux_ledger.update(gas_flux_x=total_flux[1], gas_flux_y=total_flux[0])
        self.alpha=1.-gas
        self.moments=moments
        self._update_properties()

    def _csf_face_forces(self):
        if self.mode!="moments" or not self.moment_curvature:
            return super()._csf_face_forces()
        if self.tp.csf_balance=="sharp_facet":
            return sharp_facet_pressure_forces(self.alpha,self.props.sigma,self.dx,self.dy,phase_moments=-self.moments,
                    align_moment_normals=self.align_moment_normals,facet_radius=self.tp.csf_facet_radius)
        if self.tp.csf_balance=="facet_stress":
            return facet_surface_stress_forces(self.alpha,self.props.sigma,self.dx,self.dy,
                    phase_moments=-self.moments,align_moment_normals=self.align_moment_normals)
        balanced=balanced_csf_face_forces(self.alpha,self.props.sigma,self.dx,self.dy,
            smoothing=self.tp.csf_smoothing,curvature=self.tp.csf_curvature,
            right_angle_sidewalls=self.tp.csf_right_angle_sidewalls,
            mixed_cell_weighting=self.tp.csf_mixed_cell_weighting,phase_moments=-self.moments,
            align_moment_normals=self.align_moment_normals,facet_radius=self.tp.csf_facet_radius)
        if self.match_work:
            stress=facet_surface_stress_forces(self.alpha,self.props.sigma,self.dx,self.dy,
                    phase_moments=-self.moments,align_moment_normals=self.align_moment_normals)
            budget={}
            forces=matched_forces(self.alpha,balanced,stress,self.dx,self.dy,diagnostics=budget)
            if hasattr(self,"work_history"):
                self.work_history.append(dict(start_s=self.time,**budget))
            return forces
        return balanced

    def _mass_transport_step(self,dt):
        previous=self.moments
        try:
            return super()._mass_transport_step(dt)
        except Exception:
            self.moments=previous
            raise
        finally:
            self.midpoint_carrier = None

    def _plic_momentum_increment(self,u,v,dt,rho_u,rho_v):
        if self.mode=="baseline" or self.material_transport:
            return super()._plic_momentum_increment(u,v,dt,rho_u,rho_v)
        liquid,gas=self.tp.rho_liquid,self.tp.rho_gas
        gx,gy=(self.plic_flux_ledger[k] for k in ("gas_flux_x","gas_flux_y"))
        mx=liquid*(u*(dt/self.dx)-gx)+gas*gx
        my=liquid*(v*(dt/self.dy)-gy)+gas*gy
        return (dual_donor_increment(u,1,mx,my,rho_u,corrected=self.corrected,multidimensional=self.multidimensional,throughflow=self.throughflow),
                dual_donor_increment(v,0,mx,my,rho_v,corrected=self.corrected,multidimensional=self.multidimensional,throughflow=self.throughflow))


def prepare_midpoint_carrier(solver, dt):
    """Predict a projected half-step from the original state for each trial duration."""
    while True:
        predictor = copy.deepcopy(solver)
        predictor.step(.5*dt)
        limit = predictor.stable_time_step()
        if dt <= limit:
            solver.midpoint_carrier = (predictor.u, predictor.v)
            return dt
        dt = min(.9*limit, .9*dt)
        if solver.time+dt == solver.time:
            raise ValueError("midpoint carrier cannot advance within its stability limit")


def fragment_areas(gas,h):
    """Report detached gas and the gas below the observation threshold separately."""
    rows=component_inventory(1.-gas,h,h,(.01,.1,.5),4)
    return [dict(threshold=row["threshold"],count=len(row["components"]),
                 detached_m2=sum(c["area_m2"] for c in row["components"][1:]),
                 excluded_m2=row["excluded_gas_m2"]) for row in rows]


def state_difference(a, b):
    """Paired phase, pressure (modulo its gauge) and staggered velocity differences."""
    dp = a.p-b.p
    return dict(area_l1_m2=float((a.alpha-b.alpha).abs().sum())*a.dx*a.dy,
                pressure_rms_pa=float((dp-dp.mean()).square().mean().sqrt()),
                peak_face_velocity_m_s=max(float((getattr(a,k)-getattr(b,k)).abs().max()) for k in ("u","v")))


def run(directory,n,start,corrected=False,moment_curvature=False,align_moment_normals=False,facet_radius=2,surface_stress=False,match_work=False,paired_forces=False,sharp_jump=False,paired_momentum=False,multidimensional=False,throughflow=False,material_transport=False,paired_phase=False,exact_disc=False,exact_start_moments=False,checkpoint_dir=None,phase_curvature="height_facet",transport_donor_moment=False,window_fluxes=False,uniform_residual=False,affine_phase_velocity=False,affine_component=None,phase_subcycles=1,trajectory_start=None,compare_reconstructed_transport=False,donor_volume_fit=None,feedback_dt_factor=1.,reconstruction_weight=None,donor_relaxation_time_s=None,compare_facet_gravity=False,compare_viscous_sdirk2=False,feedback_pressure_rtol=1e-10,compare_centroid_bands=False,motion_balance=False,compare_midpoint_carrier=False,case_number=2):
    settings = dict(n=n,start=start,corrected=corrected,moment_curvature=moment_curvature,
                    align_moment_normals=align_moment_normals,facet_radius=facet_radius,surface_stress=surface_stress,
                    match_work=match_work,paired_forces=paired_forces,sharp_jump=sharp_jump,paired_momentum=paired_momentum,
                    multidimensional=multidimensional,throughflow=throughflow,material_transport=material_transport,
                    paired_phase=paired_phase,exact_disc=exact_disc,exact_start_moments=exact_start_moments)
    if case_number not in (1, 2):
        raise ValueError("choose Hysing case 1 or 2")
    case_settings = {"case_number": case_number} if case_number != 2 else {}
    settings.update(case_settings)
    if compare_midpoint_carrier:
        if not (compare_centroid_bands and material_transport):
            raise ValueError("midpoint carrier requires centroid bands and material momentum transport")
        settings["compare_midpoint_carrier"] = True
    if motion_balance:
        if not compare_centroid_bands:
            raise ValueError("motion balance requires the paired centroid-band experiment")
        settings["motion_balance"] = True
    if compare_centroid_bands:
        if not paired_phase:
            raise ValueError("centroid-band comparison requires paired phase transport")
        settings["compare_centroid_bands"] = True
    if not 0. < feedback_dt_factor <= 1.:
        raise ValueError("feedback time-step factor must be in (0, 1]")
    if feedback_dt_factor != 1.:
        settings["feedback_dt_factor"] = feedback_dt_factor
    if trajectory_start is not None and (not paired_phase or not start <= trajectory_start < 3.):
        raise ValueError("trajectory interval requires a paired phase run covering the requested start")
    if not isinstance(phase_subcycles, int) or phase_subcycles < 1:
        raise ValueError("phase subcycles must be a positive integer")
    if donor_volume_fit is not None:
        if donor_volume_fit not in ("lvira", "elvira", "height_quadratic", "height_clipped"):
            raise ValueError("donor volume fit requires lvira, elvira, height_quadratic or height_clipped")
        settings["donor_volume_fit"] = donor_volume_fit
        compare_reconstructed_transport = True
    if compare_facet_gravity:
        if not paired_phase:
            raise ValueError("facet gravity comparison requires paired phase")
        if compare_facet_gravity not in (True, "length_weighted"):
            raise ValueError("unknown facet gravity comparison")
        settings["compare_facet_gravity"] = compare_facet_gravity
    if compare_viscous_sdirk2:
        if not paired_phase:
            raise ValueError("SDIRK2 comparison requires paired phase")
        settings["compare_viscous_sdirk2"] = True
    if donor_relaxation_time_s is not None:
        if reconstruction_weight is not None or not math.isfinite(donor_relaxation_time_s) or donor_relaxation_time_s <= 0:
            raise ValueError("select one positive finite donor relaxation time or a reconstruction weight")
        settings["donor_relaxation_time_s"] = donor_relaxation_time_s
        compare_reconstructed_transport = True
    if reconstruction_weight is not None:
        if not 0. < reconstruction_weight < 1.:
            raise ValueError("partial donor reconstruction weight must be in (0, 1)")
        settings["reconstruction_weight"] = reconstruction_weight
        compare_reconstructed_transport = True
    if compare_reconstructed_transport:
        if not paired_phase:
            raise ValueError("reconstructed transport comparison requires paired phase")
        settings["compare_reconstructed_transport"] = True
    if phase_subcycles != 1:
        settings["phase_subcycles"] = phase_subcycles
    if affine_component is not None:
        if affine_phase_velocity or affine_component not in ("faces", "source"):
            raise ValueError("select one affine transport component or the full affine velocity")
        settings["affine_component"] = affine_component
    if affine_phase_velocity:
        settings["affine_phase_velocity"] = True
    if uniform_residual:
        settings["uniform_residual"] = True
    if window_fluxes:
        if not paired_phase:
            raise ValueError("window flux measurement requires paired phase transport")
        settings["window_fluxes"] = True
    if transport_donor_moment:
        settings["transport_donor_moment"] = True
    if phase_curvature!="height_facet":
        if not paired_phase:
            raise ValueError("the common phase curvature requires paired phase transport")
        settings["phase_curvature"] = phase_curvature
    if exact_start_moments and (start != 0. or not exact_disc):
        raise ValueError("exact initial gas moments require --start 0 and --exact-disc")
    if paired_phase and any((paired_momentum, paired_forces, match_work, sharp_jump, surface_stress,
                             moment_curvature, align_moment_normals)):
        raise ValueError("paired phase transport uses common height/facet curvature and momentum")
    base=make_hysing_solver(case_number,n,"plic",solver_type=FeedbackSolver,mass_momentum=True,exact_disc=exact_disc,conservative_stress=True,
                            harmonic_vertex=True,flux_corrected_momentum=True,implicit_viscous_stress=True,
                            pressure_preconditioner="amg")
    initial_gas_area = float((1.-base.alpha).sum())*base.dx*base.dy
    restart_format = 1
    if checkpoint_dir is not None:
        hysing_restart.warm_start(base,start,checkpoint_dir,dict(cpd=n,exact_disc=exact_disc,version=restart_format,**case_settings))
    else:
        for boundary in (1.5,2.,2.5):
            if boundary<=start:
                advance(base,boundary)
                if boundary==1.5:
                    base.tp.csf_curvature="component_facet"
        while base.time<start:
            base.step(min(start-base.time,base.stable_time_step()))
    pressure_options = {}
    if feedback_pressure_rtol != base.tp.pressure_rtol:
        base.tp = replace(base.tp, pressure_rtol=feedback_pressure_rtol)
        pressure_options["feedback_pressure_rtol"] = feedback_pressure_rtol
        settings.update(pressure_options)
    keys=["baseline","plic_donor","moments"]
    if paired_forces:
        keys.append("balanced_moments")
    if paired_momentum:
        keys.append("alternate_momentum")
    solvers={key:copy.deepcopy(base) for key in keys}
    for key,s in solvers.items():
        s.mode="moments" if key in ("balanced_moments","alternate_momentum") else key
        s.affine_phase_velocity = affine_phase_velocity
        s.phase_subcycles = phase_subcycles
        s.affine_component = affine_component
        if (affine_phase_velocity or affine_component) and s.mode=="moments":
            s.tp.plic_linear_face_flux = True  # include the face endpoints in the CFL limit
        s.uniform_residual = uniform_residual
        s.transport_donor_moment = transport_donor_moment
        s.corrected=(not corrected if key=="alternate_momentum" and not multidimensional else corrected)
        s.material_transport=material_transport and (key in ("moments","balanced_moments") or
                                                    (paired_phase and key=="plic_donor"))
        if paired_phase and key in ("moments", "plic_donor"):
            s.tp.csf_curvature = phase_curvature
        if s.material_transport:
            s.tp.momentum_advection_scheme = "plic_material_fct"
        s.multidimensional=material_transport or throughflow or (multidimensional and key!="alternate_momentum")
        s.throughflow=material_transport or (throughflow and key!="alternate_momentum")
        s.match_work=match_work and key in ("moments","alternate_momentum")
        if match_work:
            s.work_history=[]
        s.moment_curvature=moment_curvature or align_moment_normals or match_work
        s.align_moment_normals=align_moment_normals
        if s.mode=="moments":
            if exact_start_moments:
                from tensorfvm.vof_verification.geometry import circle_cell_moments
                gas,s.moments = circle_cell_moments(s.nx,s.ny,s.nx*s.dx,s.ny*s.dy,(.5,.5),.25)
                torch.testing.assert_close(gas,1.-base.alpha)
            else:
                s.moments=plic_moments(base.alpha)
            s.tp.csf_facet_radius=facet_radius
            if sharp_jump and key!="balanced_moments":
                s.tp.csf_balance="sharp_facet"
            if surface_stress and key!="balanced_moments":
                s.tp.csf_balance="facet_stress"
    if compare_centroid_bands:
        solvers["centroid_bands"] = copy.deepcopy(solvers["moments"])
        solvers["centroid_bands"].centroid_bands = True
    if compare_midpoint_carrier:
        solvers["midpoint_carrier"] = copy.deepcopy(solvers["centroid_bands"])
    if compare_reconstructed_transport:
        solvers["reconstructed_moments"] = copy.deepcopy(solvers["moments"])
        solvers["reconstructed_moments"].reconstruct_transport_moments = True
        if donor_volume_fit:
            solvers["volume_fit_moments"] = copy.deepcopy(solvers["reconstructed_moments"])
            solvers["volume_fit_moments"].donor_normal_method = donor_volume_fit
        if reconstruction_weight is not None or donor_relaxation_time_s is not None:
            fitted = solvers["volume_fit_moments" if donor_volume_fit else "reconstructed_moments"]
            solvers["blended_moments"] = copy.deepcopy(fitted)
            if reconstruction_weight is not None:
                solvers["blended_moments"].reconstruction_weight = reconstruction_weight
            solvers["blended_moments"].donor_relaxation_time_s = donor_relaxation_time_s
    if compare_facet_gravity:
        for name in ("plic_donor", "moments"):
            facet = copy.deepcopy(solvers[name])
            facet.tp.plic_gravity_potential = True
            solvers[name + "_facet_gravity"] = facet
            if compare_facet_gravity == "length_weighted":
                weighted = copy.deepcopy(facet)
                weighted.tp.plic_gravity_potential = "length_weighted"
                solvers[name + "_length_gravity"] = weighted
    if compare_viscous_sdirk2:
        for name in ("plic_donor", "moments"):
            trial_solver = copy.deepcopy(solvers[name])
            trial_solver.tp.viscous_sdirk2 = True
            solvers[name + "_sdirk2"] = trial_solver
    native_records = list(records(directory,case_number))
    reference={g:(polygon_cell_moments(traces,base.nx,base.ny,base.dx,base.dy),hashes)
               for g,_,traces,hashes in native_records}
    histories = {group: history for group, history, _, _ in native_records}
    snapshots=[]
    record_history=paired_forces or paired_momentum or paired_phase
    if record_history:
        native_tp=next(traces for group,_,traces,_ in native_records if group=="TP2D")
        native=[polygon_gas_loop(points) for points in native_tp]
    windows = satellite_windows(native_tp,reference["TP2D"][0][0],base.dx,reference["TP2D"][0][1]) if paired_phase else []
    def observe():
        state={}
        for key,s in solvers.items():
            inventory=component_inventory(s.alpha,s.dx,s.dy,(.1,.5),4,
                                          gas_moments=s.moments if s.mode=="moments" else None)
            state[key]=[dict(threshold=row["threshold"],count=len(row["components"]),
                             detached_m2=sum(c["area_m2"] for c in row["components"][1:]),
                             satellites=satellite_offsets(native,row["components"])) for row in inventory]
        frame=dict(time_s=solvers["baseline"].time,methods=state)
        if window_fluxes:
            frame["window_fluxes"] = {key:window_step_fluxes(1.-s.alpha,windows,s.dx,
                s.plic_flux_ledger if snapshots else None) for key,s in solvers.items() if s.mode in ("plic_donor", "moments")}
        if paired_phase:
            frame["bubble"] = {key:observe_bubble(s.alpha,s.dx,s.dy,s.v) for key,s in solvers.items()}
        if motion_balance:
            frame["motion"] = {key: motion_observation(solvers[key], after_step=bool(snapshots))
                               for key in ("moments", "centroid_bands")}
        if paired_momentum or paired_phase:
            alternate = "plic_donor" if paired_phase else "alternate_momentum"
            difference = "phase_difference" if paired_phase else "momentum_difference"
            frame[difference] = state_difference(solvers["moments"], solvers[alternate])
        snapshots.append(frame)
    from contextlib import nullcontext
    path = None
    if checkpoint_dir is not None:
        settings.update(version=restart_format,files_sha256={g:r[1] for g,r in reference.items()})
        path = hysing_restart.checkpoint_path(checkpoint_dir,"coupled",settings)
    with hysing_restart.checkpoint_lock(path) if path is not None else nullcontext():
        state = hysing_restart.read_checkpoint(path) if path is not None else None
        steps=0
        peak_divergence=dict.fromkeys(solvers,0.)
        if state is not None:
            for key,s in solvers.items():
                hysing_restart.restore(s,state["states"][key])
            steps=state["steps"]
            peak_divergence=state["peak_divergence"]
            snapshots=json.loads(state["history"])
        elif record_history:
            observe()
        while solvers["baseline"].time<3.:
            time = solvers["baseline"].time
            stable = min(s.stable_time_step() for s in solvers.values())
            dt = min(3. - time, feedback_dt_factor * stable)
            if time + dt == time:
                raise ValueError("feedback time step cannot advance the solver clock")
            if compare_midpoint_carrier:
                dt = prepare_midpoint_carrier(solvers["midpoint_carrier"], dt)
            for key,s in solvers.items():
                step=s.step(dt)
                peak_divergence[key]=max(peak_divergence[key],step["continuity"])
            steps+=1
            if record_history:
                observe()
            if path is not None and (steps%8==0 or solvers["baseline"].time==3.):
                hysing_restart.write_checkpoint(path,dict(states={key:hysing_restart.pack(s) for key,s in solvers.items()},
                    history=json.dumps(snapshots,allow_nan=False), steps=steps,peak_divergence=peak_divergence))
    output={}
    ordered = torch.stack([state[0] for state, _ in reference.values()]).sort(dim=0).values
    skirt_rows = round(SKIRT_CUT_M / base.dy)
    for key,s in solvers.items():
        f=1.-s.alpha
        m=s.moments if s.mode=="moments" else plic_moments(s.alpha)
        errors={g:dict(area_l1_m2=float((f-a).abs().sum())*s.dx**2,
                       moment_l1_m3=float((m-b).abs().sum())*s.dx**3,
                       skirt=fraction_overlap(f,a,s.dx,s.dy)["skirt"]) for g,((a,b),_) in reference.items()}
        output[key]=dict(errors=errors,fragments=fragment_areas(f,s.dx),peak_divergence_per_s=peak_divergence[key],
                         gas_area_delta_m2=float((base.alpha-s.alpha).sum())*s.dx**2,
                         max_velocity_difference_from_baseline_m_s=max(float((getattr(s,k)-getattr(solvers["baseline"],k)).abs().max()) for k in ("u","v")))
        if compare_midpoint_carrier and key in ("centroid_bands", "midpoint_carrier"):
            rows = f.sum(dim=1).detach().cpu().numpy()
            output[key]["vertical_gas_area_by_row_m2"] = (rows*s.dx*s.dy).tolist()
            output[key]["vertical_transport"] = {
                group: vertical_transport_distance(rows, target.sum(dim=1).detach().cpu().numpy(), s.dy)
                for group, ((target, _), _) in reference.items()
            }
        output[key]["terminal_area_envelope"] = {
            "full": area_envelope_budget(f, ordered, s.dx*s.dy),
            "skirt": area_envelope_budget(f[:skirt_rows], ordered[:, :skirt_rows], s.dx*s.dy),
        }
        output[key]["terminal_reflection"] = terminal_reflection_budget(
            f, {group: state[0] for group, (state, _) in reference.items()}, s.dx * s.dy)
        output[key]["row_constrained_area"] = row_constrained_area_budget(f, ordered, s.dx*s.dy)
        if paired_phase:
            output[key]["terminal_rise_observations"] = terminal_rise_observations(
                s.alpha, s.v, m, s.dx, s.dy, s.time, histories)
            output[key]["satellite_windows"] = window_inventory(f,windows,s.dx,m)
            if window_fluxes and s.mode in ("plic_donor", "moments"):
                output[key]["window_flux_budget"] = summarize_window_fluxes(snapshots,key)
    if compare_centroid_bands:
        output["centroid_bands"]["difference_from_moments"] = state_difference(solvers["centroid_bands"], solvers["moments"])
    if compare_midpoint_carrier:
        output["midpoint_carrier"]["difference_from_centroid_bands"] = state_difference(
            solvers["midpoint_carrier"], solvers["centroid_bands"])
    if motion_balance:
        for key in ("moments", "centroid_bands"):
            output[key]["motion_budget"] = motion_budget(snapshots, key)
    reference_holdout = None
    if paired_phase:
        reference_holdout = summarize_phase_trajectories(output, snapshots, histories, trajectory_start=trajectory_start)
    for key,s in solvers.items():
        if s.match_work:
            output[key]["work_history"]=s.work_history
    profile_output = {}
    if compare_midpoint_carrier:
        profile_output["reference_gas_area_by_row_m2"] = {
            group: (target.sum(dim=1)*base.dx*base.dy).tolist() for group, ((target, _), _) in reference.items()
        }
    return dict(cpd=n,**case_settings,**profile_output,**pressure_options,compare_viscous_sdirk2=compare_viscous_sdirk2,compare_facet_gravity=compare_facet_gravity,donor_relaxation_time_s=donor_relaxation_time_s,reconstruction_weight=reconstruction_weight,feedback_dt_factor=feedback_dt_factor,donor_volume_fit=donor_volume_fit,compare_reconstructed_transport=compare_reconstructed_transport,phase_subcycles=phase_subcycles,affine_component=affine_component,affine_phase_velocity=affine_phase_velocity,uniform_residual=uniform_residual,transport_donor_moment=transport_donor_moment,phase_curvature=phase_curvature if paired_phase else None,exact_start_moments=exact_start_moments,exact_disc=exact_disc,initial_gas_area_m2=initial_gas_area,paired_phase=paired_phase,reference_holdout=reference_holdout,material_transport=material_transport,throughflow=throughflow or material_transport,multidimensional=multidimensional or throughflow or material_transport,paired_momentum=paired_momentum,sharp_jump=sharp_jump,paired_history=snapshots,match_work=match_work,surface_stress=surface_stress,facet_radius=facet_radius,corrected_momentum=corrected,moment_curvature=moment_curvature or align_moment_normals,aligned_normals=align_moment_normals,start_s=start,end_s=solvers["baseline"].time,steps=steps,methods=output,
                source=SOURCE,reference_fragments={g:fragment_areas(r[0][0],base.dx) for g,r in reference.items()},
                files_sha256={g:r[1] for g,r in reference.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--feedback-pressure-rtol", type=float, default=1e-10, help="relative pressure residual tolerance after the common warm start")
    parser.add_argument("--case", type=int, choices=(1, 2), default=2, help="Hysing material properties and independent reference group")
    parser.add_argument("--cpd",type=int,default=16)
    parser.add_argument("--start",type=float,default=2.95)
    parser.add_argument("--trajectory-start", type=float, help="first time for paired trajectory error integration (s)")
    relaxation = parser.add_mutually_exclusive_group()
    relaxation.add_argument("--donor-relaxation-time-s",type=float,help="relax carried moments toward reconstructed donors with a physical time constant")
    relaxation.add_argument("--reconstruction-weight",type=float,help="compare an interior convex blend of carried and reconstructed donor moments")
    parser.add_argument("--feedback-dt-factor",type=float,default=1.,help="fraction of the common stable time step after the warm start")
    parser.add_argument("--donor-volume-fit",choices=("elvira","lvira","height_quadratic","height_clipped"),help="compare fitted donor moments with Youngs and transported moments on common steps")
    parser.add_argument("--compare-facet-gravity", nargs="?", const=True, default=False, choices=("length_weighted",),
                        help="compare cell and facet gravity from the same warm state, optionally adding length-weighted facets")
    parser.add_argument("--compare-reconstructed-transport",action="store_true",help="add a matched branch that rebuilds donor moments from current native PLIC fractions")
    parser.add_argument("--phase-subcycles",type=int,default=1,help="moment-transport substeps per coupled pressure and momentum update")
    affine = parser.add_mutually_exclusive_group()
    affine.add_argument("--affine-component",choices=("faces","source"),help="isolate one affine term with the same endpoint CFL rule as the full model")
    affine.add_argument("--affine-phase-velocity",action="store_true",help="reconstruct transverse face speeds and couple the affine velocity sources in moment transport")
    parser.add_argument("--uniform-residual",action="store_true",help="represent unresolved moment density with a uniform residual")
    parser.add_argument("--window-fluxes",action="store_true",help="integrate signed boundary transfers around the original terminal satellites on every accepted step")
    parser.add_argument("--donor-tangent",action="store_true",help="carry transverse donor moments on the low-order part of limited phase fluxes")
    parser.add_argument("--corrected-momentum",action="store_true",help="apply bounded dual flux correction in both experimental branches")
    parser.add_argument("--moment-curvature",action="store_true",help="orient surface tension facets with the transported phase moments")
    parser.add_argument("--aligned-moment-curvature",action="store_true",help="weight the moment orientation by its alignment with ELVIRA")
    parser.add_argument("--facet-radius",type=int,choices=(1,2),default=2,help="curvature fit radius in the phase-moment branch")
    force=parser.add_mutually_exclusive_group()
    force.add_argument("--match-work",action="store_true",help="match affine facet-stress work on interior interface bands")
    force.add_argument("--sharp-jump",action="store_true",help="apply a sharp capillary pressure jump between unlike phase centres")
    force.add_argument("--surface-stress",action="store_true",help="use the conservative facet stress in the phase-moment branch")
    parser.add_argument("--paired-forces",action="store_true",help="include a balanced moment branch on the same steps and record detached gas at each endpoint")
    parser.add_argument("--compare-midpoint-carrier", action="store_true", help="use a projected half-step carrier for both phase fluxes in a matched material-momentum branch")
    parser.add_argument("--motion-balance", action="store_true", help="audit vertical gas transport and time-integrated subcell rise speed")
    parser.add_argument("--compare-centroid-bands", action="store_true", help="evolve a matched coupled branch with centroid-oriented conservative band fluxes")
    parser.add_argument("--checkpoint-dir",type=Path,help="resume complete common steps and share warm starts on this machine")
    parser.add_argument("--exact-start-moments",action="store_true",help="initialize transported gas moments from the exact Hysing disk at rest")
    parser.add_argument("--exact-disc",action="store_true",help="initialize the gas area by disk/cell intersection in the common warm start")
    parser.add_argument("--phase-curvature",choices=("height_facet","height_variational","height_parabola", "height_bracketed"),default="height_facet",
                        help="common curvature closure for the paired phase experiment")
    parser.add_argument("--paired-phase",action="store_true",help="compare native PLIC and moment transport with common height/facet curvature and momentum")
    parser.add_argument("--paired-momentum",action="store_true",help="compare corrected and donor momentum with identical phase and force schemes on common steps")
    parser.add_argument("--material-momentum",action="store_true",help="transport fitted gas and liquid velocities separately against bounded mixture FCT")
    parser.add_argument("--throughflow-momentum",action="store_true",help="mix overdrawn donor transfers, optionally paired against the unsplit FCT control")
    parser.add_argument("--multidimensional-momentum",action="store_true",help="use transverse prediction and one unsplit limiting budget, optionally paired against the selected control")
    parser.add_argument("--compare-viscous-sdirk2", action="store_true")
    args=parser.parse_args()
    if args.cpd<8 or args.cpd%8 or not 0.<=args.start<3.:
        parser.error("use a multiple of eight cells per diameter and a start time in [0,3)")
    print(json.dumps(run(args.directory,args.cpd,args.start,args.corrected_momentum,args.moment_curvature,args.aligned_moment_curvature,args.facet_radius,args.surface_stress,args.match_work,args.paired_forces,args.sharp_jump,args.paired_momentum,args.multidimensional_momentum,args.throughflow_momentum,args.material_momentum,args.paired_phase,args.exact_disc,args.exact_start_moments,args.checkpoint_dir,args.phase_curvature,args.donor_tangent,args.window_fluxes,args.uniform_residual,args.affine_phase_velocity,args.affine_component,args.phase_subcycles,args.trajectory_start,args.compare_reconstructed_transport,args.donor_volume_fit,args.feedback_dt_factor,args.reconstruction_weight,args.donor_relaxation_time_s,args.compare_facet_gravity,args.compare_viscous_sdirk2,args.feedback_pressure_rtol,args.compare_centroid_bands,args.motion_balance,args.compare_midpoint_carrier,args.case),indent=2,allow_nan=False))
