"""Separate reference spread, skirt volume and skirt placement in matched full-tank histories."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_polygon_consensus import measure as polygon_consensus
from scripts.verify_hysing_trajectory_spread import measure as trajectory_spread


def measure(reference, paths):
    histories = [json.loads(path.read_text()) for path in paths]
    keys = [(h["cpd"], h["model"]) for h in histories]
    if len(set(keys)) != len(keys) or any(h.get("mirrored_half") for h in histories):
        raise ValueError("expected distinct full-tank trajectories")
    speeds = trajectory_spread(reference, histories)["runs"]
    polygons = polygon_consensus(reference, histories)["comparisons"]
    return [
        dict(cells=n, model=model, speed_mm_s={k:1000*v for k,v in speed["fields"]["rise_velocity_m_s"].items()},
             skirt_cm2={k.removesuffix("_m2"):10000*v for k,v in polygon["regions"]["skirt"].items()})
        for (n, model), speed, polygon in zip(keys, speeds, polygons)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("references", type=Path)
    p.add_argument("histories", nargs="+", type=Path)
    p.add_argument("--check-against", type=Path)
    a = p.parse_args()
    result = measure(a.references, a.histories)
    if a.check_against:
        compare(result, json.loads(a.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
