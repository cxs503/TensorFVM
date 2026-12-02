"""Repeat the atmospheric dam and wave benchmarks and the sealed rising-bubble benchmark."""
import argparse
import json

from tensorfvm.verification.twophase_vof_verification import (
    BubbleRiseConfig, DamBreakConfig, run_bubble_rise_verification, run_dam_break_verification,
)
from tensorfvm.vof_free_surface_verification import StokesWaveConfig, run_stokes_wave


def dam(nx):
    cfg = DamBreakConfig(nx=nx, ny=nx//2, max_time=.5)
    r = run_dam_break_verification(cfg)
    keys = ("config", "steps", "final_time", "mean_front_error", "max_front_error",
            "mass_drift", "pass_front", "front_samples")
    row = {k: r[k] for k in keys}
    n = len(r["history"])
    row["samples"] = [dict(**r["surge_front"][i], height_m=r["column_height"][i]["height"])
                      for i in (0, n//4, n//2, 3*n//4, -1)]
    return row


def bubble(cpd):
    r = run_bubble_rise_verification(BubbleRiseConfig(cells_per_diameter=cpd, end_time=2.))
    return {k: v for k, v in r.items() if k != "centroid_history"}


def wave(n):
    r = run_stokes_wave(StokesWaveConfig(nx=n, ny=n, n_periods=3., amplitude=.03))
    return dict(cells=n, amplitude_m=.03,
                **{k: v for k, v in r.items() if k not in ("surface_history", "amplitude_history")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=("dam", "bubble", "wave"), default=["dam", "bubble", "wave"])
    args = parser.parse_args()
    settings = dict(dam=(dam, (48, 120)), bubble=(bubble, (8, 16)), wave=(wave, (32, 64)))
    rows = {}
    for name in args.cases:
        measure, grids = settings[name]
        rows[name] = [measure(n) for n in grids]
    print(json.dumps(rows, indent=2, allow_nan=False))
