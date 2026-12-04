"""Measure how moving an exact resting circle relative to the mesh affects discrete equilibrium."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_resting_disc import run


def measure(*, fourth_order_jump=False, smooth_jump=False, graph_vertices=False, cubic_graph_vertices=False):
    formulations = ("rt0_matched_specific_jump",) if fourth_order_jump or smooth_jump or graph_vertices or cubic_graph_vertices else ("rt0_matched_specific_clock", "rt0_matched_specific_jump")
    rows = []
    for cells in (8, 16, 24):
        for formulation in formulations:
            for ox, oy in ((0., 0.), (.25, .375), (-.25, .375), (.5, .5)):
                h = run(2, cells, 2, 1., True, formulation=formulation, offset_cells=(ox, oy),
                        fourth_order_jump=fourth_order_jump, smooth_jump=smooth_jump, graph_vertices=graph_vertices, cubic_graph_vertices=cubic_graph_vertices)
                final = h[-1]
                rows.append(dict(cells=cells, formulation=formulation, offset_cells_xy=[ox, oy],
                                 centre_m=[.5 + ox*.5/cells, .5 + oy*.5/cells],
                                 terminal_jump_error_percent=100.*(final['jump_pa']/7.84 - 1.),
                                 peak_speed_mm_s=1000.*final['peak_face_speed_m_s'], history=h))
    control = run(2, 16, 2, 1., False, formulation="rt0_matched_specific_jump", offset_cells=(.25,.375),
                  fourth_order_jump=fourth_order_jump, smooth_jump=smooth_jump, graph_vertices=graph_vertices, cubic_graph_vertices=cubic_graph_vertices)
    for obs in control:
        if any(abs(obs[key]) > 1.e-12 for key in ("jump_pa", "peak_face_speed_m_s", "gas_area_change_m2")):
            raise ValueError("zero-surface-tension control drifted")
    return dict(case=2, pressure_refinement=2, dt_s=.00025, steps=40, reference_jump_pa=7.84,
                reference_speed_m_s=0., **({"cubic_graph_vertices":True} if cubic_graph_vertices else {}), **({"graph_vertices":True} if graph_vertices else {}), **({"smooth_jump": True} if smooth_jump else {}), **({"fourth_order_jump": True} if fourth_order_jump or smooth_jump else {}), rows=rows, unforced_offset_control=control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smooth-jump", action="store_true")
    parser.add_argument("--fourth-order-jump", action="store_true")
    parser.add_argument("--check-against", type=Path)
    parser.add_argument("--cubic-graph-vertices", action="store_true")
    parser.add_argument("--graph-vertices", action="store_true")
    args = parser.parse_args()
    result = measure(fourth_order_jump=args.fourth_order_jump, smooth_jump=args.smooth_jump, graph_vertices=args.graph_vertices, cubic_graph_vertices=args.cubic_graph_vertices)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
