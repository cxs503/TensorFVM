"""Vertical displacement of gas from signed face transfers and local first moments."""


def motion_observation(solver, *, after_step):
    # A horizontal-face transfer is a signed fraction of one cell area.
    from tensorfvm.twophase_gap.hysing_gate import bubble_metrics

    row = bubble_metrics(solver.alpha, solver.dx, solver.dy, vertical_face_velocity=solver.v,
                         centered_gas_moments=solver.moments, compute_circularity=False)
    cell_area = solver.dx * solver.dy
    local = float(solver.moments[..., 1].sum()) * cell_area * solver.dy
    transport = 0.
    if after_step:
        faces = solver.plic_flux_ledger["gas_flux_y"]
        if faces[0].abs().max() > 1e-14 or faces[-1].abs().max() > 1e-14:
            raise ValueError("sealed tank required for the closed-face moment balance")
        transport = float(faces[1:-1].sum()) * cell_area * solver.dy
    return dict(area_m2=row["volume"], height_m=row["yc"], rise_m_s=row["rise_velocity"],
                local_moment_m3=local, face_transfer_m3=transport)


def motion_budget(history, method):
    """Normalize the extensive balance by the initial gas area for a sealed 2-D tank."""
    from math import fsum

    rows = [frame["motion"][method] for frame in history]
    start, end = rows[0], rows[-1]
    area = start["area_m2"]
    face_rise = fsum(row["face_transfer_m3"] for row in rows[1:]) / area
    local_rise = (end["local_moment_m3"] - start["local_moment_m3"]) / area
    total = (end["height_m"] * end["area_m2"] - start["height_m"] * area) / area
    velocity = fsum((b["time_s"] - a["time_s"]) * 0.5 *
                    (a["motion"][method]["rise_m_s"] + b["motion"][method]["rise_m_s"])
                    for a, b in zip(history, history[1:]))
    step_defects = [(b["height_m"]*b["area_m2"] - a["height_m"]*a["area_m2"]
                     - b["face_transfer_m3"] - (b["local_moment_m3"]-a["local_moment_m3"])) / area
                    for a, b in zip(rows, rows[1:])]
    return dict(max_step_mass_balance_defect_m=max(abs(value) for value in step_defects),
                face_rise_m=face_rise, local_moment_change_m=local_rise, total_rise_m=total,
                mass_balance_defect_m=total-face_rise-local_rise, integrated_rise_speed_m=velocity,
                kinematic_residual_m=end["height_m"]-start["height_m"]-velocity)
