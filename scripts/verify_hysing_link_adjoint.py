"""Check projected Hysing force sensitivities for PLIC pressure links."""
import argparse
import json
from pathlib import Path

from scripts.hysing_initial_potential import acceleration
from scripts.verify_hysing_force_balance import decompose
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def measure():
    rows = []
    for case in (1, 2):
        for n in (8, 16):
            for width in (None, 0., .5, 1.):
                s = make_hysing_solver(case, n, "plic", pressure_link_width=width,
                                       material_momentum=True, conservative_stress=True,
                                       harmonic_vertex=True, curvature="height_parabola", exact_disc=True)
                ref = acceleration(2, s.tp.rho_gas/s.tp.rho_liquid, s.tp.gravity)
                release = decompose(s)
                second = decompose(s)
                rows.append(dict(case=case, cells_per_diameter=n, pressure_link_width=width,
                                 potential_acceleration_m_s2=ref["acceleration_m_s2"],
                                 release_gravity_minus_potential_m_s2=(
                                     release["projected_m_s2"]["gravity"] - ref["acceleration_m_s2"]),
                                 steps=[release, second]))
    return rows


if __name__ == "__main__":
    from scripts.check_hysing_centroid_feedback import compare
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against", type=Path)
    a = p.parse_args()
    result = measure()
    if a.check_against:
        compare(result, json.loads(a.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
