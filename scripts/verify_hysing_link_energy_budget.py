"""Check the pressure-link energy budget on a frozen disk and on evolving Case 2."""
import argparse
import json
from pathlib import Path

from scripts.verify_hysing_projection_energy import measure as energy_gain
from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_polygon_consensus import measure as polygon_consensus
from scripts.verify_hysing_trajectory_spread import measure as spread


def spectra():
    rows = []
    for bound in (1., 1.25, 2., 4.):
        for n in (8, 16, 32):
            row = energy_gain(2,n,'parallel',energy_bound=bound)
            if row['max_bulk_energy_ratio'] > bound + 2e-8:
                raise ValueError("independent pressure projection exceeds the requested bound")
            rows.append(dict(bound=bound, **row))
    return rows


def trajectories(directory, reference):
    cases = []
    for n in (8,16):
        history, = json.loads((directory/f"energy_bound_shape_{n}.json").read_text())
        report = json.loads((directory/f"energy_bound_units_{n}_3.json").read_text())
        fields, = report["runs"]
        if (history["case"] != 2 or history["cpd"] != n or not history["mirrored_half"] or
                history["time_s"][-1] != 3. or not history["pressure_parallel_paths"] or
                history["pressure_link_width"] != 1. or history["pressure_link_energy_bound"] != 1.25 or
                report["pressure_link_energy_bound"] != 1.25 or fields["cells_per_diameter"] != n or
                fields["case"] != 2 or fields["time_s"] != 3. or not report["pressure_parallel_paths"]
                or report["pressure_link_width"] != 1. or report.get("symmetry_half_domain",False) or
                fields["unit_scales"] != dict(length_m=1.,velocity_m_s=1.,density_kg_m3=1000.)):
            raise ValueError("unexpected unit scales, mesh, time or pressure rule")
        cases.append((history, fields))
    histories = [history for history, _ in cases]
    polygon = polygon_consensus(reference, histories, 8)
    compare(polygon_consensus(reference,histories,16),polygon)
    velocities = spread(reference,histories)["runs"]
    reference_data = json.loads((directory/"case2_parallel_pressure_evolution.json").read_text())
    if any(h["files_sha256"]!=reference_data["reference_hashes"] for h in histories):
        raise ValueError("baseline reference files changed")
    rows = []
    for (h,unit),profile,curve in zip(cases,polygon['comparisons'],velocities,strict=True):
        rows.append(dict(cells=h['cpd'],energy_bound=h['pressure_link_energy_bound'],
                         speed_rms_to_mean_m_s=curve['fields']['rise_velocity_m_s']['solver_to_mean_rms'],
                         skirt=profile['regions']['skirt'],unit_gate=unit['passed'],
                         max_errors=unit['max_conversion_errors'],
                         native_speed_m_s=h['observations'][-1]['rise_velocity_m_s']))
    return dict(reference_hashes=reference_data["reference_hashes"],
                unrestricted=[r for r in reference_data["rows"] if r["parallel"]], limited=rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="study",required=True)
    frozen=subs.add_parser('spectra')
    moving=subs.add_parser('trajectory')
    moving.add_argument('directory',type=Path)
    moving.add_argument('reference',type=Path)
    for sub in (frozen,moving):
        sub.add_argument('--check-against',type=Path)
    args=p.parse_args()
    report=spectra() if args.study=='spectra' else trajectories(args.directory,args.reference)
    if args.check_against:
        compare(report,json.loads(args.check_against.read_text()))
    print(json.dumps(report, indent=2, allow_nan=False))
