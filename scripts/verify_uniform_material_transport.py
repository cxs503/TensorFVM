"""Transport periodic fluid layers parallel to their interfaces with constant velocity."""
import argparse
import json
from pathlib import Path

import torch
from tensorfvm.material_momentum import periodic_phase_increment


def uniform_layer(dtype, component, speed, gas_density, liquid_density, relative):
    # The interface has zero normal speed. Every stripe retains its phase
    # fraction, and each phase has the same constant tangential velocity.
    stripe = torch.arange(13 if component == 0 else 9, dtype=dtype)
    fraction = ((-7 * stripe) % 23) / 22
    fraction = (fraction[None, :] if component == 0 else fraction[:, None]).expand(9, 13)
    fx = fraction.new_zeros((9, 14))
    fy = fraction.new_zeros((10, 13))
    face = fx if component == 1 else fy
    field = torch.full_like(face, speed)
    crossing = fraction[:, :1] if component == 1 else fraction[:1, :]
    gas = [fx, fy]
    liquid = [fx, fy]
    gas[1-component] = (0.375 * crossing).expand_as(face)
    liquid[1-component] = 0.375 - gas[1-component]
    change = periodic_phase_increment(field, component, fraction, fraction,
                                      gas, liquid, gas_density, liquid_density,
                                      relative_momentum=relative)
    return float(change.abs().max())


def measure():
    rows = []
    for dtype in (torch.float32, torch.float64):
        for component in (0, 1):
            for speed in (.7, 7000.):
                for gas, liquid in ((1., 1000.), (.001, 1.)):
                    args = dtype, component, speed, gas, liquid
                    rows.append(dict(dtype=str(dtype), component=component, speed=speed,
                                     gas_density=gas, liquid_density=liquid,
                                     original_max_error=uniform_layer(*args, False),
                                     relative_max_error=uniform_layer(*args, True)))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    rows = measure()
    if args.check_against and rows != json.loads(args.check_against.read_text()):
        raise ValueError("constant layer transport differs from archive")
    print(json.dumps(rows, indent=2, allow_nan=False))
