"""Coupled RT0 Stokes pressure and capillary projection for sealed Hysing benchmark cases."""
from copy import copy
from functools import partial

import torch

from tensorfvm.rt0_pressure import project_rt0_velocity
from tensorfvm.plic_pressure import project_plic_velocity
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, hysing_si_materials, make_hysing_solver
from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.two_phase_vof import TwoPhaseProperties


class MovingPressureTrial(TwoPhaseSolver):
    """Sealed explicit benchmark, using the original momentum and capillary forces."""

    def __init__(self, *args, normalize_density=False, projection=project_plic_velocity, **kwargs):
        super().__init__(*args, **kwargs)
        self.normalize_density = normalize_density
        self.projection = projection

    def _projection_step(self, dt):
        # A total-pressure projection needs a pressure-free predictor.
        # The parent step then adds the returned total pressure to zero.
        previous = self.p
        self.p = torch.zeros_like(previous)
        try:
            return super()._projection_step(dt)
        except Exception:
            self.p = previous
            raise
        finally:
            self._trial_velocity = None

    def _projection_pressure(self, u_star, v_star, dt):
        scale = self.props.rho_liquid if self.normalize_density else 1.
        result = self.projection(
            u_star.numpy(), v_star.numpy(), dt, self.dx, self.alpha,
            (self.props.rho_gas / scale, self.props.rho_liquid / scale), order=2,
        )
        u, v = torch.from_numpy(result.u), torch.from_numpy(result.v)
        divergence = (u.diff(dim=1) / self.dx + v.diff(dim=0) / self.dy).abs().max().item()
        if not divergence < 1e-6:
            raise ArithmeticError(f"projected divergence {divergence} at step start {self.time}")
        self.cg_diagnostics = dict(converged=True, iterations=1, residual=divergence)
        self._trial_velocity = (u, v)
        return torch.from_numpy(result.pressure) * scale

    def _velocity_correction(self, u_star, v_star, dp, dt):
        return self._trial_velocity


class RT0PressureTrial(MovingPressureTrial):
    retain_subfaces = False

    def __init__(self, *args, refinement=1, planar_viscous_stress=False, match_transport_normal=False, **kwargs):
        self.match_transport_normal = match_transport_normal
        self.planar_viscous_stress = planar_viscous_stress
        self.refinement = refinement
        self._rt0_face_force = None
        self._rt0_viscosities = None
        super().__init__(*args, projection=self._project_rt0, **kwargs)

    def _project_rt0(self, u, v, dt, spacing, fraction, densities, *, order, **projection_options):
        # Replace the explicit uniform interior gravity kick with the
        # integrated load on the RT0 face basis, including support at walls.
        tentative = v.copy()
        tentative[1:-1] += dt * self.tp.gravity
        return project_rt0_velocity(u, tentative, dt, spacing, fraction, densities,
                                    body_acceleration=(0., -self.tp.gravity), refinement=self.refinement,
                                    face_force_density=self._rt0_face_force, dynamic_viscosities=self._rt0_viscosities,
                                    planar_viscous_stress=self.planar_viscous_stress, retain_subfaces=self.retain_subfaces,
                                    pressure_reconstruction=self.tp.plic_reconstruction if self.match_transport_normal else "elvira",
                                    **projection_options)


class CapillaryWorkTrial(RT0PressureTrial):
    """Apply the native continuum surface force as work on the RT0 test faces."""

    def _csf_face_forces(self):
        fu, fv = super()._csf_face_forces()
        self._rt0_face_force = None if fu is None else (fu.numpy(), fv.numpy())
        return None, None


class ImplicitStressWorkTrial(CapillaryWorkTrial):
    """Advance viscous stress in the RT0 projection using the original step controller."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rt0_viscosities = (self.props.mu_gas, self.props.mu_liquid)

    def _hysing_stress_forces(self, u, v, viscosities=None):
        # This trial uses the same step limits as the explicit control; the
        # actual stress enters once through the coupled velocity operator.
        return 0., 0.


class SpecificStressWorkTrial(ImplicitStressWorkTrial):
    """Assemble viscous and capillary loads per liquid density before face operations."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, normalize_density=True, **kwargs)
        scale = self.props.rho_liquid
        self._rt0_viscosities = (self.props.mu_gas / scale, self.props.mu_liquid / scale)

    def _specific_surface_tension(self):
        return self.props.sigma / self.props.rho_liquid

    def _csf_face_forces(self):
        if self.props.surface_tension and self.props.sigma:
            fu, fv = self._balanced_csf_face_forces(self._specific_surface_tension())
            self._rt0_face_force = (fu.numpy(), fv.numpy())
        else:
            self._rt0_face_force = None
        return None, None


class SpecificClockTrial(SpecificStressWorkTrial):
    """Evaluate the same step limits with material coefficients per liquid density."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        p = self.props
        scale = p.rho_liquid
        self.clock_properties = TwoPhaseProperties(
            1., p.rho_gas / scale, p.mu_liquid / scale, p.mu_gas / scale,
            p.sigma / scale, p.surface_tension,
        )

    def stable_time_step(self, cfl=0.4, capillary_safety=0.5, viscous_safety=0.25):
        # The estimator only reads the current velocity, interface and materials.
        # Keep physical-unit fields intact for stress, momentum and diagnostics.
        clock = copy(self)
        clock.props = self.clock_properties
        clock.rho_field = clock.props.density(self.alpha)
        clock.mu_field = clock.props.viscosity(self.alpha)
        return TwoPhaseSolver.stable_time_step(clock, cfl, capillary_safety, viscous_safety)


class CanonicalMaterialTrial(SpecificClockTrial):
    """Use the published material ratios before converting output density units."""

    def __init__(self, *args, materials_si, scales, **kwargs):
        super().__init__(*args, **kwargs)
        rho = materials_si.rho_liquid
        visc_scale = scales.velocity_m_s * scales.length_m
        tension_scale = scales.velocity_m_s**2 * scales.length_m
        self.clock_properties = TwoPhaseProperties(
            1., materials_si.rho_gas / rho,
            (materials_si.mu_liquid / rho) / visc_scale,
            (materials_si.mu_gas / rho) / visc_scale,
            (materials_si.sigma / rho) / tension_scale, materials_si.surface_tension,
        )
        self._rt0_viscosities = self.clock_properties.mu_gas, self.clock_properties.mu_liquid

    def _material_transport_densities(self):
        return self.clock_properties.rho_gas, self.clock_properties.rho_liquid

    def _specific_surface_tension(self):
        return self.clock_properties.sigma

    def _project_rt0(self, u, v, dt, spacing, fraction, densities, *, order):
        return super()._project_rt0(u, v, dt, spacing, fraction,
                                    self._material_transport_densities(), order=order)


def make_hysing_rt0_solver(case_number, cells_per_diameter, *, unit_scales=None, planar_viscous_stress=False,
                           canonical_material_units=False):
    """Construct the verified CPU Hysing configuration in SI or supplied computational units.

    The initial gas disc is integrated geometrically. Material momentum is
    transported in the relative frame, with liquid-density-normalized RT0
    stresses, capillary work and step estimates. Use hysing_unit_scales to
    convert the resulting computational fields to physical quantities. Set
    canonical_material_units to form specific coefficients directly from SI.
    """
    factory = SpecificClockTrial
    if canonical_material_units:
        factory = partial(CanonicalMaterialTrial, materials_si=hysing_si_materials(case_number),
                          scales=unit_scales or HysingUnitScales(1., 1., 1.))
    return make_hysing_solver(
        case_number, cells_per_diameter, "plic", solver_type=partial(factory, planar_viscous_stress=planar_viscous_stress),
        exact_disc=True, material_momentum=True, relative_material_momentum=True,
        conservative_stress=True, harmonic_vertex=True, curvature="height_parabola",
        unit_scales=unit_scales,
    )


def main(argv=None):
    """Sample the coupled solver against independently supplied SI trajectories."""
    import argparse
    import hashlib
    import json
    from pathlib import Path

    from .hysing_standard import compare_hysing_trajectory

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("reference", type=Path, help="Hysing SI trajectory reference JSON")
    parser.add_argument("--case", type=int, choices=(1, 2), required=True)
    parser.add_argument("--cpd", type=int, required=True, help="cells per initial bubble diameter")
    parser.add_argument("--end", type=float, default=3., help="last requested physical sample time (s)")
    parser.add_argument("--length-unit", type=float, default=1.)
    parser.add_argument("--velocity-unit", type=float, default=1.)
    parser.add_argument("--planar-viscous-stress", action="store_true", help="reconstruct planar traction viscosities")
    parser.add_argument("--canonical-material-units", action="store_true",
                        help="form specific coefficients directly from the published SI materials")
    parser.add_argument("--density-unit", type=float, default=1.)
    args = parser.parse_args(argv)
    if args.cpd < 4 or not 0. <= args.end <= 3.:
        parser.error("use at least four cells per diameter and an end time in [0, 3] s")
    scales = HysingUnitScales(args.length_unit, args.velocity_unit, args.density_unit)
    raw = args.reference.read_bytes()
    reference = json.loads(raw)
    solver = make_hysing_rt0_solver(args.case, args.cpd, unit_scales=scales,
                                    planar_viscous_stress=args.planar_viscous_stress,
                                    canonical_material_units=args.canonical_material_units)
    samples = compare_hysing_trajectory(solver, reference["cases"][str(args.case)], args.end)
    report = dict(case=args.case, cells_per_diameter=args.cpd, requested_end_s=args.end,
                          unit_scales=vars(scales), source=reference["source"],
                          reference_sha256=hashlib.sha256(raw).hexdigest(),
                          accepted_steps=len(solver.history),
                          solver_time_s=solver.time * (scales.length_m / scales.velocity_m_s),
                          samples=samples)
    if args.canonical_material_units:
        report["canonical_material_units"] = True
    if args.planar_viscous_stress:
        report["planar_viscous_stress"] = True
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
