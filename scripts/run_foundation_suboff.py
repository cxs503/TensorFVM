#!/usr/bin/env python3
"""Build and run TensorFVM's Foundation-12 backend on a trusted SUBOFF case."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tensorfvm.foundation_suboff import LOG, compare, stage, wall_report  # noqa: E402


def run(reference, case, ranks, serial_env, mpi_env):
    stage(reference, case, ranks)
    build = case / 'build'
    source = Path(__file__).resolve().parents[1] / 'backends/foundation12'
    shutil.copytree(source, build / 'foundation12', ignore=shutil.ignore_patterns('linux*'))
    env = dict(os.environ, TMPDIR=str(build), TFVM_BIN=str(build))

    def execute(log, launcher, *args):
        command = ([launcher] if launcher else []) + list(map(str, args))
        print('+', *command, flush=True)
        with (case / log).open('x') as output:
            subprocess.run(command, cwd=case, env=env, check=True,
                           stdout=output, stderr=subprocess.STDOUT)

    execute('log.wmake', serial_env, 'wmake', build / 'foundation12')
    binary = build / 'tensorFvmSteady'
    if ranks == 1:
        execute(LOG, serial_env, binary, '-case', case)
    else:
        execute('log.decomposePar', mpi_env, 'decomposePar', '-case', case)
        execute(LOG, mpi_env, 'mpirun', '--mca', 'btl', 'self,vader,tcp',
                '--bind-to', 'core', '-np', ranks, binary, '-parallel', '-case', case)
        execute('log.reconstructPar', mpi_env, 'reconstructPar', '-case', case, '-latestTime')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path, help='completed foamRun reference')
    parser.add_argument('--case', required=True, type=Path, help='new case directory or completed run for --audit-only')
    parser.add_argument('--ranks', default=1, type=int)
    parser.add_argument('--serial-env', default='', help='optional executable that activates Foundation 12 for wmake and serial runs')
    parser.add_argument('--mpi-env', default='', help='optional executable that activates Foundation 12 and Open MPI')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--wall-report', action='store_true', help='reintegrate wall force, export CSV and polygon maps (needs matplotlib)')
    args = parser.parse_args()
    case, reference = args.case.resolve(), args.reference.resolve()
    if not args.audit_only:
        run(reference, case, args.ranks, args.serial_env, args.mpi_env)
    elif (case == reference or not (case / LOG).is_file()
          or reference in case.parents or case in reference.parents):
        parser.error('audit requires a separate TensorFVM case containing its solver log')
    target = case / 'parity.json'
    # An interrupted or rejected re-audit must not leave an old pass visible.
    target.write_text(json.dumps(dict(shared_library_parity_passed=False,
                                      failed=['audit_incomplete']))+'\n')
    result = compare(reference, case)
    if args.wall_report:
        wall_report(reference, case, result)
    temp = target.with_suffix('.json.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temp.replace(target)
    print(target)
    print('Cd components:', result['tensorfvm']['drag'])
    print('Relative errors (%):', result['drag_error_percent'])
    print('Failed gates:', result['failed'])
    return 0 if result['shared_library_parity_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
