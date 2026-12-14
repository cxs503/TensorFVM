"""Discrete, opt-in wall loads for the native two-fluid VOF momentum step.

Sf is outward from the fluid (into the solid on a hull). The reported force
acts on the solid. Pressure is the projected, owner-extrapolated modified
pressure plus the face hydrostatic head. With SST, subtracting 2 rho k/3
from the pressure and adding it as modeled isotropic stress gives the same
combined normal traction. The viscous part is the negative of the actual
implicit wall-diffusion contribution to the momentum predictor, not a new
post-processed wall law. This diagnostic is not a full momentum-budget or
validated physical force extraction on an arbitrary mesh.
"""

FORCE_METHOD = "native-vof-discrete-wall-traction/0.1"


def select_force_faces(mesh, boundaries, names):
    """Select nonempty, distinct, impermeable no-slip patches explicitly."""
    if not isinstance(names, (list, tuple)) or any(
        not isinstance(name, str) or not name for name in names
    ):
        raise ValueError("force_patches must be a list of patch names")
    if len(set(names)) != len(names):
        raise ValueError("force_patches must not contain duplicates")
    out = {}
    for name in names:
        if name not in boundaries or boundaries[name].kind != "wall":
            raise ValueError(f"force patch {name!r} must be a configured wall")
        ids = mesh.patch_faces(name)
        if not len(ids) or min(ids) < mesh.n_internal_faces or max(ids) >= mesh.n_faces:
            raise ValueError(f"force patch {name!r} has invalid boundary faces")
        out[name] = ids
    return out


def wall_traction(xp, sf, gh, rho, p_reduced, conductance, predicted, wall_velocity, k=None):
    """Return per-face forces [N] using the native step's actual coefficients.

    ``predicted`` is the implicit momentum solution before pressure projection.
    The full vector diffusion term is retained, including any normal component.
    ``k`` is the new SST cell value; ``p_reduced`` already includes 2 rho k/3.
    """
    n = len(sf)
    vectors = (sf, predicted, wall_velocity)
    scalars = (gh, rho, p_reduced, conductance)
    if not n or any(a.shape != (n, 3) for a in vectors) or any(
        a.shape != (n,) for a in scalars
    ):
        raise ValueError("wall force arrays must have consistent nonempty face dimensions")
    if any(not bool(xp.isfinite(a).all()) for a in (*vectors, *scalars)):
        raise ValueError("nonfinite wall-force inputs")
    area = xp.linalg.norm(sf, axis=1)
    if bool((area <= 0).any()) or bool((rho <= 0).any()) or bool((conductance < 0).any()):
        raise ValueError("nonpositive wall area/density or negative conductance")
    isotropic = xp.zeros_like(rho)
    if k is not None:
        if k.shape != (n,) or not bool(xp.isfinite(k).all()) or bool((k < 0).any()):
            raise ValueError("invalid SST k on force patch")
        isotropic = 2.0 / 3.0 * rho * k
    hydrostatic = (rho * gh)[:, None] * sf
    modified = p_reduced[:, None] * sf
    pressure = modified + hydrostatic
    turbulent_normal = isotropic[:, None] * sf
    mechanical_pressure = pressure - turbulent_normal
    viscous = conductance[:, None] * (predicted - wall_velocity)
    normal = sf / area[:, None]
    viscous_normal = xp.sum(viscous * normal, axis=1)[:, None] * normal
    return dict(pressure=pressure, mechanical_pressure=mechanical_pressure,
                turbulent_normal=turbulent_normal, hydrostatic=hydrostatic,
                modified_pressure=modified, viscous=viscous,
                viscous_normal=viscous_normal, viscous_tangential=viscous-viscous_normal)


def summarize_wall_traction(xp, sf, gh, rho, p_reduced, conductance, predicted, wall_velocity, k=None):
    """JSON-safe patch loads; positive towing drag denotes force opposite +x."""
    faces = wall_traction(xp, sf, gh, rho, p_reduced, conductance, predicted, wall_velocity, k)
    result = {name + "_force_N": [float(v) for v in values.sum(axis=0)]
              for name, values in faces.items()}
    pressure, viscous = result["pressure_force_N"], result["viscous_force_N"]
    total = [a+b for a, b in zip(pressure, viscous)]
    area = float(xp.linalg.norm(sf, axis=1).sum())
    closure = float(xp.linalg.norm(sf.sum(axis=0))) / area
    result.update(total_force_N=total, pressure_drag_N=-pressure[0],
                  viscous_drag_N=-viscous[0], total_drag_N=-total[0],
                  patch_area_m2=area, patch_closure_fraction=closure, faces=len(sf))
    return result
