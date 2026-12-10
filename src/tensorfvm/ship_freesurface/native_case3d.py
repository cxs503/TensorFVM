"""Run a fixed-hull water/air case with the native CPU finite-volume solver."""

import argparse
import json
from pathlib import Path

import numpy as np

from tensorfvm.native_vof3d import Boundary, FluidPair, PolyhedralVOF
from tensorfvm.openfoam_polymesh import read_polymesh
from tensorfvm.vof_sst3d import SSTInlet


def run(case, config, output):
    """Load a polyMesh and JSON settings and write fields in original cell order."""
    settings = json.loads(Path(config).read_text())
    end = float(settings["end_time"])
    interval = float(settings["write_interval"])
    max_dt = float(settings["max_dt"])
    cfl = float(settings.get("cfl", 0.55))
    if (
        not np.isfinite([end, interval, max_dt, cfl]).all()
        or min(end, interval, max_dt) <= 0
        or not 0 < cfl <= 1
    ):
        raise ValueError("positive finite time controls and CFL in (0, 1] required")
    mesh = read_polymesh(case)
    bc = {name: Boundary(**fields) for name, fields in settings["boundaries"].items()}
    solver = PolyhedralVOF(
        mesh,
        bc,
        initial_velocity=settings["initial_velocity"],
        waterline=settings.get("waterline", 0.0),
        fluids=FluidPair(**settings.get("fluids", {})),
        pressure_rtol=settings.get("pressure_rtol", 1e-9),
        compression=settings.get("compression", 1.0),
        momentum_scheme=settings.get("momentum_scheme", "upwind"),
        sst=SSTInlet(**settings["sst"]) if "sst" in settings else None,
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "settings.json").write_text(json.dumps(settings, indent=2))
    index = 0
    with (output / "history.jsonl").open("w", buffering=1) as history:
        while solver.time < end:
            index += 1
            target = min(index * interval, end)
            while solver.time < target:
                remaining = target - solver.time
                dt = min(max_dt, solver.stable_dt(cfl), remaining)
                diagnostics = solver.step(dt)
                diagnostics.update(
                    step=solver.iterations, max_speed=float(np.linalg.norm(solver.U, axis=1).max())
                )
                history.write(json.dumps(diagnostics, allow_nan=False) + "\n")
                if dt == remaining:
                    solver.time = target
            np.save(output / f"alpha-{index:03}.npy", solver.alpha)
            print(f"t={target:g} s, step {solver.iterations}, output {index}", flush=True)
    pressure = solver.p.copy()
    extra = {}
    if solver.sst is not None:
        pressure -= 2 / 3 * solver.rho * solver.sst.k
        extra = dict(
            k=solver.sst.k,
            omega=solver.sst.omega,
            nu_t_lagged=solver.sst.nu_t,
            modified_p_rgh=solver.p,
        )
    np.savez_compressed(
        output / "final.npz",
        alpha=solver.alpha,
        U=solver.U,
        p_rgh=pressure,
        flux=solver.flux,
        time=solver.time,
        **extra,
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="case or constant/polyMesh directory")
    parser.add_argument(
        "settings", help="JSON with time controls, velocity, fluids and named patches"
    )
    parser.add_argument("output", help="new output directory")
    args = parser.parse_args()
    run(args.case, args.settings, args.output)


if __name__ == "__main__":
    main()
