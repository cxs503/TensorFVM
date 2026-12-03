"""Measure a total-pressure PLIC projection on moving Hysing Case 2 fractions."""
import argparse
import json
from copy import copy
from functools import partial
from pathlib import Path

import torch

from scripts.compare_hysing_shape_units import summarize
from scripts.verify_hysing_units import compare
from tensorfvm.bounded_plic_pressure import project_bounded_plic_velocity
from tensorfvm.rt0_pressure import project_rt0_velocity
from tensorfvm.plic_pressure import project_plic_velocity
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales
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
    def __init__(self, *args, refinement=1, **kwargs):
        self.refinement = refinement
        self._rt0_face_force = None
        self._rt0_viscosities = None
        super().__init__(*args, projection=self._project_rt0, **kwargs)

    def _project_rt0(self, u, v, dt, spacing, fraction, densities, *, order):
        # Replace the explicit uniform interior gravity kick with the
        # integrated load on the RT0 face basis, including support at walls.
        tentative = v.copy()
        tentative[1:-1] += dt * self.tp.gravity
        return project_rt0_velocity(u, tentative, dt, spacing, fraction, densities,
                                    body_acceleration=(0., -self.tp.gravity), refinement=self.refinement,
                                    face_force_density=self._rt0_face_force, dynamic_viscosities=self._rt0_viscosities)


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

    def _csf_face_forces(self):
        if self.props.surface_tension and self.props.sigma:
            fu, fv = self._balanced_csf_face_forces(self.props.sigma / self.props.rho_liquid)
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


def trial_solver(model):
    if model == "rt0_specific_clock":
        return SpecificClockTrial
    if model == "rt0_specific_stokes":
        return SpecificStressWorkTrial
    if model in ("rt0_stokes", "rt0_subcells2_stokes"):
        return partial(ImplicitStressWorkTrial, refinement=2 if model == "rt0_subcells2_stokes" else 1)
    if model == "arithmetic":
        return TwoPhaseSolver
    if model in ("rt0_capillary", "rt0_subcells2_capillary"):
        return partial(CapillaryWorkTrial, refinement=2 if model == "rt0_subcells2_capillary" else 1)
    if model in ("rt0", "rt0_subcells2"):
        return partial(RT0PressureTrial, refinement=2 if model == "rt0_subcells2" else 1)
    return partial(
        MovingPressureTrial, normalize_density=(model == "plic_normalized"),
        projection=project_bounded_plic_velocity if model == "plic_bounded" else project_plic_velocity,
    )


def study(reference, cells, duration, model, *, density_unit=1000., relative_momentum=False):
    row = compare(
        2, cells, duration, "plic", exact_disc=True, material_momentum=True,
        conservative_stress=True, harmonic_vertex=True, curvature="height_parabola",
        unit_scales=HysingUnitScales(1., 1., density_unit), audit_fields=True,
        relative_material_momentum=relative_momentum,
        continue_on_step_mismatch=True, solver_type=trial_solver(model),
    )
    report = dict(passed=row["passed"], exact_disc=True, vof_scheme="plic", runs=[row])
    independent = summarize(report, reference, include_failed=True)
    result = dict(model=model, run=row, reference=independent)
    if relative_momentum:
        result["relative_material_momentum"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--cells", required=True, type=int)
    parser.add_argument("--duration", required=True, type=float)
    parser.add_argument("--model", required=True, choices=("arithmetic", "plic", "plic_normalized", "plic_bounded", "rt0", "rt0_subcells2", "rt0_capillary", "rt0_subcells2_capillary", "rt0_stokes", "rt0_subcells2_stokes", "rt0_specific_stokes", "rt0_specific_clock"))
    parser.add_argument("--check-against", type=Path)
    parser.add_argument("--density-unit", type=float, default=1000.)
    parser.add_argument("--relative-momentum", action="store_true")
    args = parser.parse_args()
    result = study(args.reference, args.cells, args.duration, args.model, density_unit=args.density_unit,
                   relative_momentum=args.relative_momentum)
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare as compare_archive
        rows = json.loads(args.check_against.read_text())
        matching = [
            row for row in rows if row["model"] == args.model
            and row["run"]["cells_per_diameter"] == args.cells
            and row["run"]["requested_duration_s"] == args.duration
            and row["run"]["unit_scales"]["density_kg_m3"] == args.density_unit
            and row.get("relative_material_momentum", False) == args.relative_momentum
        ]
        if len(matching) != 1:
            parser.error("expected one matching archived trajectory")
        compare_archive(result, matching[0])
    print(json.dumps(result, indent=2, allow_nan=False))
