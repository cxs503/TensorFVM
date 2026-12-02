"""Extract SI trajectory samples from a pinned Lethe checkout without running its example."""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess


SOURCE = "examples/multiphysics/rising-bubble/rising-bubble.py"


def extract(checkout):
    revision = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    source = subprocess.check_output(["git", "-C", checkout, "show", f"{revision}:{SOURCE}"], text=True)
    arrays = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.startswith(("x_ref_", "y_ref_", "x_vel_", "y_vel_")):
                arrays[name] = ast.literal_eval(node.value)
    cases = {}
    for case, groups in [("1", ("H", "ZKR")), ("2", ("TP2D", "FreeLIFE", "MooNMD"))]:
        cases[case] = {}
        for group in groups:
            curves = {}
            for key, prefix in [("centroid_y_m", "ref"), ("rise_velocity_m_s", "vel")]:
                times = arrays[f"x_{prefix}_{group}"]
                values = arrays[f"y_{prefix}_{group}"]
                if len(times) != len(values):
                    raise ValueError(f"unpaired samples for {group} {key}")
                curves[key] = list(zip(times, values))
            cases[case][group] = curves
    return dict(source=f"https://github.com/chaos-polymtl/lethe/blob/{revision}/{SOURCE}#L94-L128",
                paper="https://doi.org/10.1002/fld.1934",
                description="SI time and observable pairs in Lethe source order. H is Hysing et al. (2009) and ZKR is Zahedi, Kronbichler and Kreiss (2012).",
                cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lethe_checkout", type=Path)
    report = json.dumps(extract(parser.parse_args().lethe_checkout), indent=1, allow_nan=False)
    # Keep the two numbers of each measured sample together in the archive.
    print(re.sub(r"\[\n +([-+.0-9eE]+),\n +([-+.0-9eE]+)\n +\]", r"[\1, \2]", report))
