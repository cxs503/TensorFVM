"""Compare Case 2 unit systems on a shared schedule bounded by both stability estimates."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_complementary_matched_clock import BUBBLE, SI, differences, make


def run(complementary, fraction):
    native = make(SI, complementary)
    converted = make(BUBBLE, complementary)
    time_unit = BUBBLE.length_m / BUBBLE.velocity_m_s
    samples = []
    maximum_clock_error = maximum_step_ratio = 0.0
    converted_limited_steps = 0
    while native.time < 3.0:
        native_limit = native.stable_time_step()
        converted_limit = converted.stable_time_step() * time_unit
        dt = min(3.0 - native.time, fraction * min(native_limit, converted_limit))
        converted_limited_steps += converted_limit < native_limit
        maximum_step_ratio = max(maximum_step_ratio, dt / native_limit, dt / converted_limit)
        native.step(dt)
        converted.step(dt / time_unit)
        maximum_clock_error = max(maximum_clock_error, abs(native.time - converted.time * time_unit))
        if native.time >= (len(samples) + 1) * 0.25:
            samples.append(dict(time_s=native.time, **differences(native, converted)))
    if (maximum_step_ratio > fraction + 1e-14 or maximum_clock_error > 1e-11
            or native._plic_sweeps != converted._plic_sweeps or len(samples) != 12):
        raise ArithmeticError("shared time steps failed the stability or physical clock check")
    return dict(complementary_split_flux=complementary, stable_step_fraction=fraction,
                steps=native._plic_sweeps, converted_limited_steps=converted_limited_steps,
                maximum_clock_error_s=maximum_clock_error, maximum_step_ratio=maximum_step_ratio,
                samples=samples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    rows = [run(mode, fraction) for mode in (False, True) for fraction in (1.0, 0.5)]
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows, indent=2, allow_nan=False))
