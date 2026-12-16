"""Post-run numerical parity, independent of the PyTorch flow process."""
from hashlib import sha256
import json
from pathlib import Path

from .foundation_suboff import difference
from .standalone_audit import RE, audit, read_grid, read_state
from .standalone_mesh import PATCH


def _checked(root):
    info = json.loads((root/'run.json').read_text())
    if 'binary_sha256' not in info and info.get('schema') != 'tensorfvm.torch-suboff/v1':
        raise ValueError('unknown run format')
    grid, case = root/'mesh.grid', root/'solution'
    for path, key in ((grid, 'grid'), (case/'state.bin', 'state'), (case/'history.csv', 'history')):
        if sha256(path.read_bytes()).hexdigest() != info[key+'_sha256']:
            raise ValueError(f'changed {key} in {root}')
    result = audit(grid, case)
    if info['Re_L'] != RE or info['steps'] != result['step']:
        raise ValueError('Re or iteration mismatch')
    return result, info


def compare_runs(root, reference):
    root, reference = Path(root), Path(reference)
    if root.resolve() == reference.resolve():
        raise ValueError('expected an independent run')
    test, _ = _checked(root)
    ref, provenance = _checked(reference)
    if (test['grid_sha256'] != ref['grid_sha256'] or test['step'] != ref['step']):
        raise ValueError('need identical grid and iteration count')
    mesh = read_grid(root/'mesh.grid')
    states = [read_state(path/'solution/state.bin', mesh)[1] for path in (reference, root)]
    wall = mesh['neighbor'] == PATCH['wall']
    internal = mesh['neighbor'] >= 0
    fields = {}
    for key in ('U', 'p', 'k', 'omega', 'nut', 'phi', 'yPlus', 'nutw'):
        mask = internal if key == 'phi' else wall if key in ('yPlus', 'nutw') else slice(None)
        fields[key] = difference(*(s[key][mask] for s in states))
    fields['wall_Cp'] = difference(*(2*s['p'][mesh['owner'][wall]] for s in states))
    errors = {k: difference(v, test['drag'][k])['relative_l2_percent'] for k, v in ref['drag'].items()}
    passed = (test['numerically_converged'] and ref['numerically_converged'] and
              all(x < 3 for x in errors.values()) and
              all(f['relative_l2_percent'] < 3 for f in fields.values()))
    backend = provenance.get('backend', 'standalone-cpp')
    return dict(reference_backend=backend, reference_device=provenance.get('device', 'cpu'),
                reference_state_sha256=provenance['state_sha256'], reference_drag=ref['drag'],
                reference_converged=ref['numerically_converged'], fields=fields,
                drag_error_percent=errors, same_mesh_passed=passed)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    report = compare_runs(args.candidate, args.reference)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report['same_mesh_passed'] else 2)
