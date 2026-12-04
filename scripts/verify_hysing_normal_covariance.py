"""Check oriented PLIC normals under exact tank-grid and phase transformations."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from tensorfvm.vof_plic import reconstruct


def measure(paths):
    rows = []
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(raw)
        alpha = torch.tensor(data["terminal_liquid_fraction"], dtype=torch.float64)
        if data["case"] != 2 or data["time_s"][-1] != 3.0:
            raise ValueError("expected a complete Case 2 field")
        mask = (alpha > 1e-6) & (alpha < 1 - 1e-6)
        padded = torch.nn.functional.pad(alpha[None,None], (1,1,1,1), mode="replicate")[0,0]
        patches = padded.unfold(0,3,1).unfold(1,3,1).flatten(-2)
        neighbours = torch.cat((patches[..., :4], patches[..., 5:]), dim=-1)
        constant_ring = neighbours.amax(-1) == neighbours.amin(-1)
        normal, _ = reconstruct(alpha, method="lvira_l1")
        def fitted(field):
            return reconstruct(field, method="lvira_l1")[0]
        transforms = {
            "phase_swap": -fitted(1 - alpha),
            "horizontal_reflection": fitted(alpha.flip(1)).flip(1) * alpha.new_tensor([-1,1]),
            "transpose": fitted(alpha.T).transpose(0,1).flip(-1),
        }
        metrics = {}
        for name, transformed in transforms.items():
            all_errors = (transformed - normal).norm(dim=-1)
            errors = all_errors[mask]
            metrics[name] = dict(maximum_normal_difference=float(errors.max()),
                                 maximum_with_nonconstant_ring=float(all_errors[mask & ~constant_ring].max()),
                                 count_above_1e_6=int((errors > 1e-6).sum()))
        rows.append(dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                         cells_per_diameter=data["cpd"], mixed_cells=int(mask.sum()), constant_neighbour_rings=int((constant_ring & mask).sum()), metrics=metrics))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path,nargs="+")
    print(json.dumps(measure(parser.parse_args().histories),indent=2,allow_nan=False))
