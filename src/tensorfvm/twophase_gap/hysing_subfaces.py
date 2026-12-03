"""Use projected half-face velocities for phase transport on a parent Hysing mesh."""
from dataclasses import replace

import torch

from .hysing_rt0 import ImplicitStressWorkTrial
from .hysing_standard import make_hysing_solver


class SubfaceStressSolver(ImplicitStressWorkTrial):
    """Couple a 2×2 RT0 Stokes pressure grid to the parent PLIC phase flux."""

    retain_subfaces = True

    def __init__(self, mesh, config):
        if config.plic_linear_face_flux or config.momentum_advection_scheme != "plic_material_fct":
            raise ValueError("use material PLIC transport with piecewise-constant half-face speeds")
        super().__init__(mesh, replace(config, plic_half_face_velocities=True), refinement=2)
        self._accepted_profiles = None
        self._pending_profiles = None

    def _project_rt0(self, *args, **kwargs):
        result = super()._project_rt0(*args, **kwargs)
        self._pending_profiles = (torch.from_numpy(result.subface_u), torch.from_numpy(result.subface_v))
        return result

    def _projection_step(self, dt):
        try:
            stats = super()._projection_step(dt)
            self._accepted_profiles = self._pending_profiles
            return stats
        finally:
            self._pending_profiles = None

    def _plic_transport_velocities(self, u, v):
        if self._accepted_profiles is not None:
            strips_u, strips_v = self._accepted_profiles
            if torch.equal(u, strips_u.mean(dim=-1)) and torch.equal(v, strips_v.mean(dim=-1)):
                return strips_u, strips_v
        # A prescribed initial or replacement field carries only parent means.
        return u.unsqueeze(-1).expand(-1, -1, 2), v.unsqueeze(-1).expand(-1, -1, 2)


def make_hysing_subface_solver(case_number, cells_per_diameter, *, unit_scales=None):
    return make_hysing_solver(case_number, cells_per_diameter, "plic", solver_type=SubfaceStressSolver,
                              exact_disc=True, material_momentum=True, conservative_stress=True,
                              harmonic_vertex=True, curvature="height_parabola", unit_scales=unit_scales)
