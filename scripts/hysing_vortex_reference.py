"""Independent material-contour reference for the reversing Rider–Kothe velocity."""
import math

import numpy as np
from scipy.integrate import solve_ivp

if __package__:
    from .verify_hysing_reference_grid import cell_fractions
else:
    from verify_hysing_reference_grid import cell_fractions


def material_contour(case, time_s, vertices):
    """Integrate the steady streamlines up to the exact modulation integral."""
    if vertices < 16 or not 0. <= time_s <= case.duration:
        raise ValueError("use at least 16 vertices and a time in the vortex period")
    theta = np.arange(vertices) * (2.*math.pi/vertices)
    start = np.array(case.metadata["centre"])[:, None] + case.metadata["radius"] * np.array(
        [np.cos(theta), np.sin(theta)])
    # Reflection about T/2 gives the same material location on the return leg.
    phase = min(time_s, case.duration-time_s)
    tau = case.duration/math.pi * math.sin(math.pi*phase/case.duration)

    def rhs(_, points):
        x, y = points.reshape(2, -1)
        return np.array([-np.sin(math.pi*x)**2 * np.sin(2.*math.pi*y),
                         np.sin(2.*math.pi*x) * np.sin(math.pi*y)**2]).ravel()

    if tau == 0.:
        return start.T
    sol = solve_ivp(rhs, (0.,tau), start.ravel(), method="DOP853", rtol=2e-12, atol=2e-14,
                    t_eval=[tau])
    if not sol.success:
        raise ValueError(sol.message)
    return sol.y[:, -1].reshape(2, -1).T


def reference_observations(case, cells, vertices, initial):
    if vertices < 32 or vertices % 2:
        raise ValueError("reference refinement needs an even count of at least 32 vertices")
    h = case.lx / cells
    reference = {}
    checks = []
    for quarter in (1, 2):
        t = quarter*case.duration/4
        line = material_contour(case, t, vertices)
        # Uniformly spaced labels are nested. The coarse polygon connects every
        # second converged vertex, isolating piecewise-linear contour error.
        fine = cell_fractions([line], cells, cells, h, h)
        coarse = cell_fractions([line[::2]], cells, cells, h, h)
        reference[quarter] = fine
        shifted = line-line[0]
        next_vertex = np.roll(shifted, -1, axis=0)
        polygon_area = .5*abs(float((shifted[:,0]*next_vertex[:,1] -
                                    shifted[:,1]*next_vertex[:,0]).sum()))
        grid_area = float(fine.sum())*h*h
        checks.append(dict(time_s=t, vertices=vertices, polygon_area_m2=polygon_area,
                           grid_area_m2=grid_area,
                           doubled_vertex_difference_m2=float((fine-coarse).abs().sum())*h*h,
                           area_error_m2=abs(grid_area-math.pi*case.metadata["radius"]**2)))
    reference[3], reference[4] = reference[1], initial
    return reference, checks
