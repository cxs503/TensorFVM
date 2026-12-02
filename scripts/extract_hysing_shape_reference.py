"""Extract 3 s contour measurements from a local checkout of Lethe."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import subprocess


# Common horizontal cell face for the Hysing refinement study, in metres.
SKIRT_CUT_M = 13 / 16


def donor_band_slices(dx, dy):
    """Return the two mirror-image boxes on a grid aligned with their boundaries."""
    def face(x, h):
        index = round(x / h)
        if not math.isclose(index*h, x, abs_tol=1.e-14, rel_tol=0.):
            raise ValueError("donor band edges must coincide with mesh faces")
        return index

    left = slice(face(.125, dx), face(.25, dx))
    right = slice(face(.75, dx), face(.875, dx))
    rows = slice(face(SKIRT_CUT_M, dy), face(SKIRT_CUT_M+.125, dy))
    return rows, left, right


def polygon_area(points):
    return 0.5 * abs(sum(x0*y1 - y0*x1 for (x0, y0), (x1, y1)
                         in zip(points, points[1:] + points[:1])))


def chord_closed_length(trace):
    return sum(math.dist(start, end) for start, end in zip(trace, trace[1:] + trace[:1]))


def area_below_cut(trace, cut):
    clipped = []
    for start, end in zip(trace, trace[1:] + trace[:1]):
        x0, y0 = start
        x1, y1 = end
        if (y0 < cut) != (y1 < cut):
            clipped.append((x0 + (cut-y0) * (x1-x0)/(y1-y0), cut))
        if y1 < cut:
            clipped.append(end)
    return polygon_area(clipped)


def read_traces(contents):
    reader = csv.DictReader(io.StringIO(contents))
    traces = {col: [] for col in reader.fieldnames if col.startswith("x")}
    for row in reader:
        for col, trace in traces.items():
            x, y = row[col], row["y" + col[1:]]
            if x or y:
                trace.append((float(x), float(y)))
    return list(traces.values())


def measure(contents):
    traces = read_traces(contents)
    points = [point for trace in traces for point in trace]
    xs, ys = zip(*points)
    summary = []
    for trace in traces:
        # Digitized traces may leave a small endpoint gap. Close it by a
        # straight chord and expose the gap alongside the enclosed area.
        area = polygon_area(trace)
        perimeter = chord_closed_length(trace)
        summary.append(dict(chord_closed_length_m=perimeter, chord_closed_area_m2=area, area_below_cut_m2=area_below_cut(trace, SKIRT_CUT_M),
                            endpoint_gap_m=math.dist(trace[0], trace[-1])))
    perimeter = sum(loop["chord_closed_length_m"] for loop in summary)
    # Hysing starts from a disk of diameter 0.5 m and conserves area.
    circularity = math.pi * .5 / perimeter
    # Retain both digitized endpoints of every trace when thinning vertices.
    # The resulting decrease in polygon length measures sampling sensitivity.
    decimated = {}
    for stride in (2, 4):
        length = sum(chord_closed_length(trace[:-1:stride] + trace[-1:]) for trace in traces)
        decimated[str(stride)] = dict(contour_length_m=length,
                                      circularity_at_initial_area=math.pi*.5/length)
    return dict(samples=len(points), contour_length_m=perimeter, decimated=decimated,
                circularity_at_initial_area=circularity,
                bounds_m=dict(x_min=min(xs), x_max=max(xs), y_min=min(ys), y_max=max(ys)),
                digitized_traces=sorted(summary, key=lambda v: -v["chord_closed_area_m2"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lethe_checkout", type=Path)
    root = parser.parse_args().lethe_checkout
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    cases = {"1": {}, "2": {}}
    for case, group in [("1", "ZKR"), ("2", "TP2D"), ("2", "FreeLIFE"), ("2", "MooNMD")]:
        path = Path(f"examples/multiphysics/rising-bubble/reference_contour/case{case}_contour_{group}.csv")
        contents = subprocess.check_output(["git", "-C", str(root), "show", f"{commit}:{path}"], text=True)
        data = measure(contents)
        cases[case][group] = dict(source=f"https://github.com/chaos-polymtl/lethe/blob/{commit}/{path}", **data)
    print(json.dumps(dict(time_s=3., skirt_cut_m=SKIRT_CUT_M, cases=cases), indent=2, allow_nan=False))
