"""Run an existing benchmark and record actual Python common-operator calls.

Usage: python benchmarks/trace_common_operators.py --output trace.json -- path.py [args]
Single-process Python tracing; not a timing profiler or native kernel counter.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import sys

MODULES = {"tensorfvm.local_linalg", "tensorfvm.sparse_linalg"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("benchmark script required")
    counts = Counter()
    def profile(frame, event, arg):
        if event == "call":
            module = frame.f_globals.get("__name__")
            if module in MODULES:
                caller = frame.f_back
                counts[(module, frame.f_code.co_name,
                        caller.f_globals.get("__name__", "") if caller else "",
                        caller.f_code.co_name if caller else "")] += 1
    old_argv, old_path, old_profile = sys.argv, sys.path[:], sys.getprofile()
    success = False
    try:
        sys.argv = command
        sys.path.insert(0, str(Path(command[0]).resolve().parent))
        sys.setprofile(profile)
        try:
            runpy.run_path(command[0], run_name="__main__")
            success = True
        except SystemExit as exc:
            success = exc.code is None or exc.code == 0
            if not success:
                raise
    finally:
        sys.setprofile(old_profile)
        sys.argv = old_argv
        sys.path[:] = old_path
        Path(args.output).write_text(json.dumps(dict(command=command,
            completed=success, scope="main Python thread only; not timing evidence",
            calls=[dict(module=m,function=f,caller_module=cm,caller_function=cf,count=n)
                   for (m,f,cm,cf),n in sorted(counts.items())]),indent=2))


if __name__ == "__main__":
    main()
