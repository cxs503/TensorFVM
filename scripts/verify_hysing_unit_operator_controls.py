"""Pair SI and rescaled Hysing steps and substitute selected native operator outputs."""
import argparse
import json
import math
from unittest.mock import patch

import torch

import verify_hysing_units as units
from tensorfvm import two_phase_curvature

SCALES = {"density": (1., 1., 1000.), "velocity": (1., .7, 1.), "combined": (.5, .7, 1000.)}
MODES = ("independent", "curvature", "transport", "both")


def run(component, cells, mode, *, case=1, duration=3., pressure_link_width=None, parallel_paths=False):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive and finite")
    scales = units.HysingUnitScales(*SCALES[component])
    create = units.make_hysing_solver
    curvature = two_phase_curvature.adaptive_height_curvature
    pending = {}
    counts = dict(curvature=0, transport=0)

    def pair(name, scaled, values, restore):
        # restore multiplies a computational result into SI. Curvature has
        # dimensions of inverse length and transport returns velocity increments.
        if not scaled:
            if name in pending:
                raise ValueError(f"unpaired SI {name} in this step")
            pending[name] = values
            return values
        native = pending.pop(name)
        if len(native) != len(values) or any(a.shape != b.shape for a, b in zip(native, values)):
            raise ValueError(f"{name} field shapes differ")
        counts[name] += 1
        if mode in (name, "both"):
            return tuple(a / restore for a in native)
        return values

    def instrument(*args, **kwargs):
        solver = create(*args, **kwargs)
        scaled = kwargs["unit_scales"] is not None
        transport = solver._plic_momentum_increment
        step = solver.step

        def velocity_increment(*args, **kwargs):
            return pair("transport", scaled, transport(*args, **kwargs), scales.velocity_m_s)

        def interface_curvature(*args, **kwargs):
            value = curvature(*args, **kwargs)
            return pair("curvature", scaled, (value,), 1. / scales.length_m)[0]

        def advance(dt):
            with patch.object(two_phase_curvature, "adaptive_height_curvature", interface_curvature):
                return step(dt)

        solver.step = advance
        solver._plic_momentum_increment = velocity_increment
        return solver

    with patch.object(units, "make_hysing_solver", instrument):
        result = units.compare(
            case, cells, duration, "plic", pressure_link_width=pressure_link_width,
            pressure_parallel_paths=parallel_paths, conservative_stress=True, harmonic_vertex=True,
            material_momentum=True, exact_disc=True, curvature="height_parabola",
            audit_fields=True, continue_on_step_mismatch=True, unit_scales=scales)
    if pending or any(x != result["steps"] for x in counts.values()):
        raise ValueError("expected one paired evaluation of each operator per accepted step")
    return dict(component=component, mode=mode, paired_calls=counts, run=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("component", choices=SCALES)
    p.add_argument("cells", type=int, choices=(8, 16))
    p.add_argument("mode", choices=MODES)
    p.add_argument("--case", type=int, choices=(1, 2), default=1)
    p.add_argument("--duration", type=float, default=3.)
    p.add_argument("--pressure-link-width", type=float)
    p.add_argument("--parallel-paths", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    data = run(args.component, args.cells, args.mode, case=args.case, duration=args.duration,
               pressure_link_width=args.pressure_link_width, parallel_paths=args.parallel_paths)
    print(json.dumps(data, indent=2, allow_nan=False))
