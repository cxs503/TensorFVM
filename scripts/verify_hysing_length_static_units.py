"""Compare 24/32-cell facet-length pressure jumps with the exact circular Laplace law."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_weighted_static_circle import trajectory

METHOD = "height_circular_length_extension"
UNITS = ((1.,1.,1.),(.5,.7,1000.))


def measure():
    # Published Case 2 properties: initial diameter 0.5 m, liquid density
    # 1000 kg/m³, gravity 0.98 m/s², surface tension 1.96 N/m.
    jump = 1.96 / .25
    inertial = 1000. * .98 * .5
    rows = []
    for cells in (24,32):
        for offset in ((0.,0.),(.5,.5)):
            native, other = [trajectory(2,cells,units,offset,METHOD) for units in UNITS]
            if native["expected_jump_Pa"] != jump or other["expected_jump_Pa"] != jump:
                raise ArithmeticError("independent Laplace reference disagrees with the circular control")
            samples = []
            for si, converted in zip(native["samples"],other["samples"],strict=True):
                if si["time_s"] != converted["time_s"]:
                    raise ArithmeticError("static pressure samples must share a physical time")
                diff = abs(si["jump_Pa"] - converted["jump_Pa"])
                samples.append(dict(time_s=si["time_s"], si_jump_Pa=si["jump_Pa"],
                                    converted_jump_Pa=converted["jump_Pa"],
                                    si_relative_error=(si["jump_Pa"]-jump)/jump,
                                    converted_relative_error=(converted["jump_Pa"]-jump)/jump,
                                    unit_difference_Pa=diff, unit_difference_over_inertial=diff/inertial,
                                    si_peak_speed_m_s=si["peak_speed_m_s"],
                                    converted_peak_speed_m_s=converted["peak_speed_m_s"]))
            rows.append(dict(cells=cells,offset_cells=offset,samples=samples))
    zero = trajectory(2,32,UNITS[1],(.5,.5),METHOD,False)
    if any(s["jump_Pa"] != 0. or s["peak_speed_m_s"] != 0. for s in zero["samples"]):
        raise ArithmeticError("the unforced circle should remain at rest")
    return dict(case=2, reference_jump_Pa=jump, reference_inertial_pressure_Pa=inertial,
                zero_tension=zero, runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure()
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
