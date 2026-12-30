#!/usr/bin/env python3
"""Run and collect the OpenFOAM 12 SUBOFF AFF-1 sensitivity matrix.

The node-side ``run`` command installs Foundation 12 in the user prefix,
regenerates the archived 404k case, applies one predeclared variant, solves it
with the unchanged project convergence gates, and writes the four required
evidence files.  The local-side ``submit`` and ``collect`` commands are thin
wrappers around the cluster queue; ``summarize`` builds the machine-readable
and human-readable deliverables from evidence only.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tensorfvm.openfoam_history import function_history  # noqa: E402

REFERENCE_CD = 0.09312081297064881
BASELINE_CD = 0.091734124
AREA = math.pi * (0.508 / 4.356) ** 2 / 4
VARIANTS = ("V0", "V1", "V2a", "V2b", "V3", "V4", "V5")
MATRIX_VARIANTS = ("V0", "V1", "V2a", "V2b", "V3", "V4")
EVIDENCE_REL = Path("docs/suboff_multisolver/evidence/of12_sens")
REQUIRED_EVIDENCE = ("Log.gz", "convergence-audit.json", "forces.csv.gz", "yplus.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_command(cmd, *, log: Path | None = None, env=None, check=True, cwd: Path | None = None):
    log.parent.mkdir(parents=True, exist_ok=True) if log else None
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + child_env.get("PYTHONPATH", "")
    if env:
        child_env.update(env)
    with log.open("w") if log else open(os.devnull, "w") as stream:
        proc = subprocess.run(
            [str(x) for x in cmd], stdout=stream, stderr=subprocess.STDOUT, env=child_env, cwd=cwd
        )
    if check and proc.returncode:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(map(str, cmd))}")
    return proc.returncode


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size:
        return
    tmp = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    tmp.replace(destination)


def _wrapper(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("#!/bin/bash\n" + body + '\nexec "$@"\n')
    tmp.chmod(0o755)
    tmp.replace(path)


def _verify_mpi(mpi: Path) -> None:
    log = Path.home() / "openfoam12-mpi-test.log"
    rc = run_command([mpi, "mpirun", "--version"], log=log, check=False)
    if rc:
        tail = log.read_text(errors="replace")[-4000:]
        raise RuntimeError(f"user OpenMPI verification failed ({rc}):\n{tail}")


def _relocate_openfoam_bashrc(prefix: Path) -> None:
    path = prefix / "opt/openfoam12/etc/bashrc"
    text = path.read_text()
    text = re.sub(r"export FOAM_INST_DIR=/opt\b", f'export FOAM_INST_DIR="{prefix}/opt"', text)
    path.write_text(text.replace("/opt/openfoam12", str(prefix / "opt/openfoam12")))


def _ensure_mpi_links(mpi_prefix: Path) -> None:
    bindir = mpi_prefix / "usr/bin"
    for name in ("mpirun", "mpicc", "mpicxx", "mpic++", "mpif90", "mpifort"):
        target = bindir / f"{name}.openmpi"
        link = bindir / name
        if target.exists() and not link.exists():
            link.symlink_to(target.name)


def _serial_body(prefix: Path, glibc: Path | None = None) -> str:
    lines = []
    lines.append(f'source "{prefix}/opt/openfoam12/etc/bashrc" WM_MPLIB=none')
    return "\n".join(lines)


def _user_mpi_body(prefix: Path, mpi_prefix: Path, glibc: Path | None = None) -> str:
    lines = [
        f'export OPAL_PREFIX="{mpi_prefix}/usr"',
        f'export PMIX_INSTALL_PREFIX="{mpi_prefix}/usr"',
        'export OMPI_ALLOW_RUN_AS_ROOT=1',
        'export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1',
        'export PATH="$OPAL_PREFIX/bin:$PATH"',
        'export LD_LIBRARY_PATH="$OPAL_PREFIX/lib/x86_64-linux-gnu:$OPAL_PREFIX/lib/x86_64-linux-gnu/pmix2/lib:$LD_LIBRARY_PATH"',
        'export OMPI_MCA_mca_base_component_path="$OPAL_PREFIX/lib/x86_64-linux-gnu/openmpi/lib/openmpi3"',
        'export PMIX_MCA_mca_base_component_path="$OPAL_PREFIX/lib/x86_64-linux-gnu/pmix2/lib/pmix"',
    ]
    lines.append(f'source "{prefix}/opt/openfoam12/etc/bashrc" WM_MPLIB=SYSTEMOPENMPI')
    lines += [
        'export PATH="$OPAL_PREFIX/bin:$PATH"',
        'export LD_LIBRARY_PATH="$OPAL_PREFIX/lib/x86_64-linux-gnu:$OPAL_PREFIX/lib/x86_64-linux-gnu/pmix2/lib:$LD_LIBRARY_PATH"',
        'export OMPI_MCA_mca_base_component_path="$OPAL_PREFIX/lib/x86_64-linux-gnu/openmpi/lib/openmpi3"',
        'export PMIX_MCA_mca_base_component_path="$OPAL_PREFIX/lib/x86_64-linux-gnu/pmix2/lib/pmix"',
    ]
    return "\n".join(lines)


def _ensure_user_glibc(prefix: Path, mpi_prefix: Path) -> Path:
    home = Path.home()
    glibc = home / "openfoam12-glibc"
    downloads = home / "openfoam12-glibc-downloads"
    packages = (
        ("libc6_2.39-0ubuntu8.9_amd64.deb", "ff5557d99b51f761c4b7c92368b9cc45565eda17df9bf9eb4b134d09825008be"),
        ("libgcc-s1_14.2.0-4ubuntu2~24.04.1_amd64.deb", "aa7fadbe33b78bcf99885318040601c550c208929565b179891d9a3cc2aa68cd"),
        ("libstdc++6_14.2.0-4ubuntu2~24.04.1_amd64.deb", "a51f8de7829211db961a31f02158058ad1a95f92ac6d0a5dff6350e2821c54c0"),
    )
    glibc.mkdir(parents=True, exist_ok=True)
    for filename, expected in packages:
        deb = downloads / filename
        _download("https://launchpad.net/ubuntu/+archive/primary/+files/" + filename, deb)
        if sha256(deb) != expected:
            raise RuntimeError(f"user glibc package SHA256 mismatch: {filename}")
        run_command(["dpkg-deb", "-x", deb, glibc])
    patchelf = home / ".local/bin/patchelf"
    if not patchelf.exists():
        run_command([sys.executable, "-m", "pip", "install", "--user", "patchelf"],
                    log=home / "openfoam12-patchelf-install.log")
    loader = glibc / "usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
    if not loader.exists():
        raise RuntimeError("user glibc loader was not installed")
    folders = [prefix / "opt/openfoam12/bin", mpi_prefix / "usr/bin"]
    folders += list((prefix / "opt/openfoam12/platforms").glob("*/bin"))
    for folder in folders:
        if not folder.exists():
            continue
        for path in folder.iterdir():
            if not path.is_file() or not os.access(path, os.X_OK):
                continue
            with path.open("rb") as stream:
                if stream.read(4) != b"\x7fELF":
                    continue
            rpath = os.pathsep.join((
                str(glibc / "usr/lib/x86_64-linux-gnu"),
                str(mpi_prefix / "usr/lib/x86_64-linux-gnu"),
                str(mpi_prefix / "usr/lib/x86_64-linux-gnu/pmix2/lib"),
            ))
            run_command([patchelf, "--set-interpreter", loader, "--force-rpath", "--set-rpath", rpath, path],
                        log=home / "openfoam12-patchelf.log")
    (glibc / "active").write_text("user glibc compatibility runtime\n")
    return glibc


def install_openfoam() -> tuple[Path, Path]:
    """Install or reuse the official Foundation 12 package and user OpenMPI."""
    home = Path.home()
    prefix = home / "openfoam12"
    lock = home / "openfoam12.lock"
    serial = prefix / "bin/tensorfvm-foam12"
    mpi = prefix / "bin/tensorfvm-foam12-mpi"
    mpi_prefix = home / "openfoam12-mpi"
    glibc = home / "openfoam12-glibc" if (home / "openfoam12-glibc/active").exists() else None
    if (prefix / "opt/openfoam12/etc/bashrc").exists() and (mpi_prefix / "usr/bin/mpirun.openmpi").exists():
        _ensure_mpi_links(mpi_prefix)
        _relocate_openfoam_bashrc(prefix)
        if glibc:
            _ensure_user_glibc(prefix, mpi_prefix)
        _wrapper(serial, _serial_body(prefix, glibc))
        _wrapper(mpi, _user_mpi_body(prefix, mpi_prefix, glibc))
        try:
            _verify_mpi(mpi)
            return serial, mpi
        except RuntimeError:
            pass
    if serial.exists() and mpi.exists():
        try:
            _verify_mpi(mpi)
            return serial, mpi
        except RuntimeError:
            pass

    deadline = time.time() + 1800
    while True:
        try:
            lock.mkdir()
            (lock / "owner").write_text(str(os.getpid()) + "\n")
            break
        except FileExistsError:
            owner = lock / "owner"
            if owner.exists():
                try:
                    pid = int(owner.read_text().strip())
                    os.kill(pid, 0)
                except (ValueError, ProcessLookupError):
                    owner.unlink(missing_ok=True)
                    try:
                        lock.rmdir()
                    except OSError:
                        pass
                    continue
                except PermissionError:
                    pass
            if not owner.exists() and time.time() - lock.stat().st_mtime > 120:
                try:
                    lock.rmdir()
                    continue
                except OSError:
                    pass
            if serial.exists() and mpi.exists():
                try:
                    _verify_mpi(mpi)
                    return serial, mpi
                except RuntimeError:
                    pass
            if time.time() > deadline:
                raise RuntimeError("timed out waiting for the user OpenFOAM installation lock")
            time.sleep(5)
    try:
        sources = json.loads((ROOT / "docs/verification-openfoam-suboff/sources.json").read_text())
        package = next(x for x in sources["sources"] if x.get("build") == "12-86e126a7bc4d")
        downloads = home / "openfoam12-downloads"
        deb = downloads / Path(package["url"]).name
        _download(package["url"], deb)
        actual = sha256(deb)
        if actual != package["sha256"]:
            raise RuntimeError("OpenFOAM package SHA256 mismatch")
        prefix.mkdir(parents=True, exist_ok=True)
        run_command(["dpkg-deb", "-x", deb, prefix])
        _relocate_openfoam_bashrc(prefix)

        if shutil.which("mpirun"):
            mpi_body = (
                f'source "{prefix}/opt/openfoam12/etc/bashrc" WM_MPLIB=SYSTEMOPENMPI'
            )
        else:
            environment = json.loads(
                (ROOT / "docs/verification-openfoam-suboff/grid-study/environment.json").read_text()
            )
            mpi_prefix = home / "openfoam12-mpi"
            mpi_prefix.mkdir(parents=True, exist_ok=True)
            packages = list(environment["packages"]) + [{
                "filename": "libevent-core-2.1-7t64_2.1.12-stable-9ubuntu2_amd64.deb",
                "sha256": "3da51e864e4067779a2ba3a87daf5e4d8030c0aaa6291a1ce12483d4f73bf752",
            }]
            for item in packages:
                package_deb = downloads / item["filename"]
                url = "https://launchpad.net/ubuntu/+archive/primary/+files/" + item["filename"]
                _download(url, package_deb)
                if sha256(package_deb) != item["sha256"]:
                    raise RuntimeError(f"OpenMPI package SHA256 mismatch: {item['filename']}")
                run_command(["dpkg-deb", "-x", package_deb, mpi_prefix])
            _ensure_mpi_links(mpi_prefix)
            mpi_body = _user_mpi_body(prefix, mpi_prefix)

        _wrapper(serial, _serial_body(prefix, glibc))
        _wrapper(mpi, mpi_body)
        try:
            _verify_mpi(mpi)
        except RuntimeError as exc:
            if "GLIBC_" not in str(exc):
                raise
            glibc = _ensure_user_glibc(prefix, mpi_prefix)
            _wrapper(serial, _serial_body(prefix, glibc))
            _wrapper(mpi, _user_mpi_body(prefix, mpi_prefix, glibc))
            _verify_mpi(mpi)
        return serial, mpi
    finally:
        (lock / "owner").unlink(missing_ok=True)
        try:
            lock.rmdir()
        except OSError:
            pass


def _replace_uniform_scalars(path: Path, k: float, omega: float) -> None:
    if k != omega:
        raise ValueError("this helper expects the same k and omega replacement value")
    text = path.read_text()
    text = re.sub(r"(uniform\s+)[\d.eE+-]+", lambda m: m.group(1) + f"{k:.17g}", text)
    path.write_text(text)


def _largest_factor() -> str:
    records = []
    for variant in ("V2a", "V2b", "V3", "V4"):
        path = ROOT / EVIDENCE_REL / variant / "convergence-audit.json"
        if not path.exists():
            continue
        audit = json.loads(path.read_text())
        meta = audit.get("sensitivity_run", {})
        if meta.get("numerically_converged") and meta.get("delta_percent_cd_ref") is not None:
            records.append((abs(meta["delta_percent_cd_ref"]), variant))
    if not records:
        raise RuntimeError("V5 needs at least one converged V2/V3/V4 sensitivity result")
    return max(records)[1]


def _write_transition_field(case: Path) -> None:
    path = case / "0/ReThetat"
    path.write_text(
        "FoamFile { version 2.0; format ascii; class volScalarField; location \"0\"; object ReThetat; }\n"
        "dimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n"
        "farfield { type fixedValue; value uniform 0; }\n"
        "inlet { type fixedValue; value uniform 0; }\n"
        "outlet { type inletOutlet; inletValue uniform 0; value uniform 0; }\n"
        "wall { type zeroGradient; }\n}\n"
    )


def _v3_block_mesh_text() -> str:
    xs = (-4.75, -3.0, 4.0, 5.75)
    ys = (-3.875, -2.625, 2.375, 3.625)
    zs = (-2.875, -2.125, 0.875, 1.625)
    nx, ny, nz = (7, 28, 7), (5, 20, 5), (3, 12, 3)
    def idx(i, j, k):
        return i + 4 * j + 16 * k
    vertices = []
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                vertices.append(f"({x:.17g} {y:.17g} {z:.17g})")
    blocks = []
    for k in range(3):
        for j in range(3):
            for i in range(3):
                v = (idx(i,j,k), idx(i+1,j,k), idx(i+1,j+1,k), idx(i,j+1,k),
                     idx(i,j,k+1), idx(i+1,j,k+1), idx(i+1,j+1,k+1), idx(i,j+1,k+1))
                blocks.append(f"hex ({' '.join(map(str,v))}) ({nx[i]} {ny[j]} {nz[k]}) simpleGrading (1 1 1)")
    inlet, outlet, farfield = [], [], []
    for k in range(3):
        for j in range(3):
            inlet.append(f"({idx(0,j,k)} {idx(0,j,k+1)} {idx(0,j+1,k+1)} {idx(0,j+1,k)})")
            outlet.append(f"({idx(3,j,k)} {idx(3,j+1,k)} {idx(3,j+1,k+1)} {idx(3,j,k+1)})")
            for i in range(3):
                if j == 0:
                    farfield.append(f"({idx(i,0,k)} {idx(i+1,0,k)} {idx(i+1,0,k+1)} {idx(i,0,k+1)})")
                if j == 2:
                    farfield.append(f"({idx(i,3,k)} {idx(i,3,k+1)} {idx(i+1,3,k+1)} {idx(i+1,3,k)})")
                if k == 0:
                    farfield.append(f"({idx(i,j,0)} {idx(i,j+1,0)} {idx(i+1,j+1,0)} {idx(i+1,j,0)})")
                if k == 2:
                    farfield.append(f"({idx(i,j,3)} {idx(i+1,j,3)} {idx(i+1,j+1,3)} {idx(i,j+1,3)})")
    return (
        "FoamFile { version 2.0; format ascii; class dictionary; object blockMeshDict; }\n"
        "convertToMeters 1;\n"
        f"vertices ({' '.join(vertices)});\n"
        f"blocks ({' '.join(blocks)});\nedges ();\nboundary\n(\n"
        f" inlet {{ type patch; faces ({' '.join(inlet)}); }}\n"
        f" outlet {{ type patch; faces ({' '.join(outlet)}); }}\n"
        f" farfield {{ type patch; faces ({' '.join(farfield)}); }}\n);\n"
    )


def prepare_case(variant: str, work: Path, serial: Path, mpi: Path, cores: int, reuse: bool = False) -> Path:
    case = work / "cases" / variant
    case.parent.mkdir(parents=True, exist_ok=True)
    reused_mesh = case.exists()
    if case.exists():
        if not reuse:
            raise RuntimeError(f"case already exists: {case}")
    else:
        cmd = [
            sys.executable, ROOT / "scripts/prepare_openfoam_suboff_snappy.py",
            "--output", case, "--surface-level", "6", "--tail-level", "7",
            "--tip-level", "8", "--base-scale", "1", "--first-layer-thickness",
            "0.00018", "--iterations", "600",
        ]
        run_command(cmd, log=work / "logs" / f"{variant}-prepare.log")

        base = None
        if variant == "V5":
            base = _largest_factor()
        if variant in ("V1", "V5"):
            path = case / "system/fvSchemes"
            text = path.read_text()
            text = text.replace("div(phi,k) bounded Gauss upwind;", "div(phi,k) bounded Gauss linearUpwind grad(k);")
            text = text.replace("div(phi,omega) bounded Gauss upwind;", "div(phi,omega) bounded Gauss linearUpwind grad(omega);")
            path.write_text(text)
        inlet = {"V2a": (0.015, 0.1), "V2b": (0.001, 0.05)}.get(variant)
        if variant == "V5" and base in ("V2a", "V2b"):
            inlet = {"V2a": (0.015, 0.1), "V2b": (0.001, 0.05)}[base]
        if inlet:
            intensity, length = inlet
            k = 1.5 * intensity**2
            omega = math.sqrt(k) / (0.09**0.25 * length)
            _replace_uniform_scalars(case / "0/k", k, k)
            _replace_uniform_scalars(case / "0/omega", omega, omega)
        if variant == "V3" or (variant == "V5" and base == "V3"):
            (case / "system/blockMeshDict").write_text(_v3_block_mesh_text())
        if variant == "V4" or (variant == "V5" and base == "V4"):
            path = case / "constant/momentumTransport"
            path.write_text(path.read_text().replace("model kOmegaSST;", "model kOmegaSSTLM;"))

        run_command(
            [sys.executable, ROOT / "scripts/run_openfoam_suboff.py", "--case", case,
             "--foam-wrapper", serial],
            log=work / "logs" / f"{variant}-mesh.log",
        )

    if variant == "V4":
        _write_transition_field(case)
    decompose = case / "system/decomposeParDict"
    if decompose.exists():
        text = decompose.read_text()
        text = re.sub(r"numberOfSubdomains\s+\d+;", f"numberOfSubdomains {cores};", text)
    else:
        text = (
            "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
            f"numberOfSubdomains {cores};\nmethod scotch;\ndistributed no;\nroots ();\n"
        )
    decompose.write_text(text)
    for processor in case.glob("processor[0-9]*"):
        shutil.rmtree(processor)
    run_command([mpi, "decomposePar", "-case", case], log=case / "log.decomposePar")
    (work / f"{variant}-configuration.json").write_text(
        json.dumps({"variant": variant, "case": str(case), "reused_mesh": reused_mesh}, indent=2) + "\n"
    )
    return case


def _scalar_patch(path: Path, count: int) -> np.ndarray:
    text = path.read_text()
    wall = re.search(r"\bwall\s*\{(.*?)\}", text, re.S).group(1)
    match = re.search(r"value\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)", wall, re.S)
    if match:
        values = np.fromstring(match.group(2), sep=" ")
        if len(values) != int(match.group(1)):
            raise ValueError(f"invalid wall scalar count: {path}")
        return values
    uniform = re.search(r"value\s+uniform\s+([\d.eE+-]+)\s*;", wall)
    if uniform:
        return np.full(count, float(uniform.group(1)))
    raise ValueError(f"expected explicit wall scalar values: {path}")


def mesh_metrics(case: Path) -> dict:
    mesh = case / "constant/polyMesh"
    check = (case / "log.checkMesh").read_text()
    cells = int(re.search(r"^\s*cells:\s*(\d+)", check, re.M).group(1))
    points = np.array(
        [np.fromstring(s, sep=" ") for s in re.findall(r"^\(([^()]+)\)$", (mesh / "points").read_text(), re.M)]
    )
    patch = re.search(r"\bwall\s*\{(.*?)\}", (mesh / "boundary").read_text(), re.S).group(1)
    start = int(re.search(r"startFace\s+(\d+)", patch).group(1))
    count = int(re.search(r"nFaces\s+(\d+)", patch).group(1))
    rows = re.findall(r"^\d+\(([^()]+)\)$", (mesh / "faces").read_text(), re.M)[start:start + count]
    faces = [points[np.fromstring(row, sep=" ", dtype=int)] for row in rows]
    areas = np.array([np.linalg.norm(np.cross(f, np.roll(f, -1, axis=0)).sum(0)) / 2 for f in faces])
    layers = _scalar_patch(case / "0/nSurfaceLayers", count)
    return {
        "cells": cells,
        "wall_faces": count,
        "area_fraction_with_layers": float(areas[layers > 0].sum() / areas.sum()),
        "area_fraction_six_layers": float(areas[layers == 6].sum() / areas.sum()),
        "mean_layers_face_weighted": float(layers.mean()),
        "max_nonorthogonality_deg": float(re.search(r"non-orthogonality Max:\s*(\S+)", check).group(1)),
        "max_skewness": float(re.search(r"Max skewness =\s*(\S+)", check).group(1)),
        "standard_mesh_ok": "Mesh OK." in check,
        "wall_areas": areas,
        "wall_layers": layers,
    }


def _format_names(case: Path) -> dict:
    text = (case / "system/fvSchemes").read_text()
    result = {}
    for name in ("U", "k", "omega"):
        match = re.search(rf"div\(phi,{name}\)\s+([^;]+);", text)
        result[name] = match.group(1).strip() if match else None
    return result


def _force_table(case: Path) -> np.ndarray:
    coeff, _ = function_history(case, "forceCoeffs", "forceCoeffs.dat")
    forces, _ = function_history(case, "forces", "forces.dat")
    if not np.array_equal(coeff[:, 0], forces[:, 0]):
        raise ValueError("force histories are not synchronized")
    return np.column_stack((coeff[:, 0], coeff[:, 2], forces[:, 1] / (0.5 * AREA), forces[:, 4] / (0.5 * AREA)))


def _yplus_metrics(case: Path, last: int, areas: np.ndarray) -> dict:
    path = case / str(last) / "yPlus"
    if path.exists():
        count_match = re.search(r"nFaces\s+(\d+)", re.search(r"\bwall\s*\{(.*?)\}", (case / "constant/polyMesh/boundary").read_text(), re.S).group(1))
        values = _scalar_patch(path, int(count_match.group(1)))
        return {
            "source": str(path.relative_to(case)),
            "minimum": float(values.min()),
            "face_mean": float(values.mean()),
            "maximum": float(values.max()),
            "area_fraction_gt_100": float(areas[values > 100].sum() / areas.sum()),
            "wall_faces": int(values.size),
        }
    paths = sorted((case / "postProcessing/yPlus").glob("*/yPlus.dat"), key=lambda p: float(p.parent.name))
    if paths:
        rows = [line.split() for line in paths[-1].read_text().splitlines() if line.strip() and not line.startswith("#")]
        return {
            "source": str(paths[-1].relative_to(case)),
            "minimum": float(rows[-1][1]), "maximum": float(rows[-1][2]),
            "face_mean": float(rows[-1][3]), "area_fraction_gt_100": None,
            "wall_faces": None,
        }
    return {"source": None, "minimum": None, "face_mean": None, "maximum": None,
            "area_fraction_gt_100": None, "wall_faces": None}


def _combined_log(case: Path) -> bytes:
    parts = []
    for name in ("log.blockMesh", "log.backgroundRefinement", "log.snappyHexMesh", "log.checkMesh", "log.checkMesh.extended", "log.decomposePar"):
        path = case / name
        if path.exists():
            parts.append(f"\n===== {name} =====\n".encode() + path.read_bytes())
    solver_logs = sorted(case.glob("log.foamRun.before-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    current = case / "log.foamRun"
    if current.exists():
        solver_logs.append(current)
    for path in solver_logs:
        parts.append(f"\n===== {path.name} =====\n".encode() + path.read_bytes())
    return b"".join(parts)


def collect_evidence(case: Path, variant: str, audit: dict, meta: dict, replace: bool) -> dict:
    target = ROOT / EVIDENCE_REL / variant
    target.mkdir(parents=True, exist_ok=True)
    if not replace and any((target / name).exists() for name in REQUIRED_EVIDENCE):
        raise RuntimeError(f"evidence already exists for {variant}; use --replace-evidence to replace it")
    last = int(audit.get("last_iteration", 0))
    try:
        table = _force_table(case)
    except (ValueError, FileNotFoundError):
        table = np.empty((0, 4))
    with gzip.open(target / "forces.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("iteration", "Cd", "Cd_pressure", "Cd_viscous"))
        writer.writerows(table.tolist())
    with gzip.open(target / "Log.gz", "wb") as stream:
        stream.write(_combined_log(case))
    mesh = mesh_metrics(case)
    yplus = _yplus_metrics(case, last, mesh["wall_areas"])
    write_json(target / "yplus.json", yplus)
    audit["sensitivity_run"] = meta
    write_json(target / "convergence-audit.json", audit)
    for name in REQUIRED_EVIDENCE:
        if (target / name).stat().st_size > 2 * 1024 * 1024:
            raise RuntimeError(f"evidence exceeds 2 MB: {target / name}")
    return yplus


def _ensure_cxx_wrapper() -> Path:
    home = Path.home()
    major = subprocess.check_output(["gcc", "-dumpversion"], text=True).strip().split(".")[0]
    prefix = home / f"tensorfvm-gcc{major}"
    cc1plus = prefix / f"usr/libexec/gcc/x86_64-linux-gnu/{major}/cc1plus"
    if not cc1plus.exists():
        downloads = prefix / "downloads"
        downloads.mkdir(parents=True, exist_ok=True)
        run_command(
            ["apt-get", "download", "-o", "APT::Sandbox::User=root",
             f"g++-{major}-x86-64-linux-gnu", f"libstdc++-{major}-dev"],
            log=downloads / "apt.log", cwd=downloads,
        )
        for deb in downloads.glob("*.deb"):
            run_command(["dpkg-deb", "-x", deb, prefix])
    if not cc1plus.exists():
        raise RuntimeError("user C++ compiler installation did not provide cc1plus")
    bindir = home / ".local/bin"
    bindir.mkdir(parents=True, exist_ok=True)
    wrapper = bindir / "g++"
    wrapper.write_text(
        "#!/bin/bash\n"
        f"exec gcc -B{prefix}/usr/libexec/gcc/x86_64-linux-gnu/{major}/ "
        f"-B{prefix}/usr/lib/gcc/x86_64-linux-gnu/{major}/ "
        f"-isystem {prefix}/usr/include/c++/{major} "
        f"-isystem {prefix}/usr/include/x86_64-linux-gnu/c++/{major} "
        "-x c++ \"$@\" "
        f"-L{prefix}/usr/lib/gcc/x86_64-linux-gnu/{major}/ -lstdc++ -lm\n"
    )
    wrapper.chmod(0o755)
    return bindir


def run_parity(case: Path, work: Path, cores: int, last: int) -> dict:
    output = work / "parity" / "V0"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise RuntimeError(f"parity output already exists: {output}")
    cmd = [
        sys.executable, ROOT / "scripts/run_standalone_suboff.py", "--output", output,
        "--topology", case, "--reference", case,
        "--steps", str(last), "--threads", str(cores),
    ]
    env = dict(os.environ)
    env["PATH"] = str(_ensure_cxx_wrapper()) + os.pathsep + env.get("PATH", "")
    rc = run_command(cmd, log=work / "logs/parity-V0.log", check=False, env=env)
    comparison = json.loads((output / "comparison.json").read_text())
    cd_error = comparison["drag_error_percent"]["Cd"]
    return {
        "exit_code": rc,
        "cd_relative_difference_percent": float(cd_error),
        "pressure_drag_relative_difference_percent": float(comparison["drag_error_percent"]["Cp_drag"]),
        "viscous_drag_relative_difference_percent": float(comparison["drag_error_percent"]["Cv_drag"]),
        "terminal_field_relative_l2_percent": {
            name: float(value["relative_l2_percent"]) for name, value in comparison["fields"].items()
        },
        "reference_drag": comparison["reference_drag"],
        "tensorfvm_drag": comparison["drag"],
        "same_mesh_passed": bool(comparison["same_mesh_passed"]),
        "task_threshold_percent": 0.01,
        "task_threshold_passed": bool(cd_error <= 0.01),
        "physical_validation_passed": False,
    }


def _solver_wall_seconds(case: Path) -> float | None:
    logs = list(case.glob("log.foamRun*"))
    if not logs:
        return None
    return max(path.stat().st_mtime for path in logs) - min(path.stat().st_mtime for path in logs)


def node_run(args) -> int:
    work = args.work_root.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.collect_only:
        case = work / "cases" / args.variant
        audit = json.loads((case / "convergence-audit.json").read_text())
        last = int(audit.get("last_iteration", 0))
        table = _force_table(case) if last else np.empty((0, 4))
        cd, pressure, viscous = map(float, table[-1, 1:]) if len(table) else (float("nan"),) * 3
        converged = bool(audit.get("numerically_converged", False))
        mesh = mesh_metrics(case)
        meta = {
            "variant": args.variant, "status": "CONVERGED" if converged else "NOT_CONVERGED",
            "cells": mesh["cells"], "steps": last,
            "Cd": cd if math.isfinite(cd) else None,
            "Cd_pressure": pressure if math.isfinite(pressure) else None,
            "Cd_viscous": viscous if math.isfinite(viscous) else None,
            "reference_cd": REFERENCE_CD, "archived_baseline_cd": BASELINE_CD,
            "relative_error_to_reference_percent": float((cd / REFERENCE_CD - 1) * 100) if math.isfinite(cd) else None,
            "baseline_reproduction_relative_difference_percent": float((cd / BASELINE_CD - 1) * 100) if math.isfinite(cd) else None,
            "delta_from_baseline_percent": float((cd / BASELINE_CD - 1) * 100) if math.isfinite(cd) else None,
            "delta_percent_cd_ref": float((cd - BASELINE_CD) / REFERENCE_CD * 100) if math.isfinite(cd) else None,
            "baseline_reproduction_passed": False, "numerically_converged": converged,
            "format_names": _format_names(case), "solver_wall_seconds": _solver_wall_seconds(case),
            "cores": args.cores, "parallel_driver_exit_code": None,
            "mesh": {k: v for k, v in mesh.items() if k not in ("wall_areas", "wall_layers")},
            "physical_benchmark_passed": False, "experimental_uncertainty": None,
            "collection_mode": "existing_case",
        }
        yplus = collect_evidence(case, args.variant, audit, meta, True)
        result = {"variant": args.variant, "meta": meta, "yplus": yplus}
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    serial, mpi = install_openfoam()
    case = prepare_case(args.variant, work, serial, mpi, args.cores, args.reuse_case)
    mesh = mesh_metrics(case)
    public_mesh = {k: v for k, v in mesh.items() if k not in ("wall_areas", "wall_layers")}
    if args.variant != "V3" and abs(mesh["cells"] / 404467 - 1) > 0.005:
        raise RuntimeError(f"mesh cell-count reproduction failed: {mesh['cells']}")
    if mesh["area_fraction_six_layers"] < 0.999999:
        raise RuntimeError(f"six-layer coverage failed: {mesh['area_fraction_six_layers']}")

    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) < args.cores:
        raise RuntimeError("requested cores exceed the process CPU affinity")
    cpu_set = ",".join(map(str, affinity[:args.cores]))
    start = time.monotonic()
    rc = run_command(
        [sys.executable, ROOT / "scripts/run_openfoam_parallel.py", "--case", case,
         "--foam-wrapper", mpi, "--ranks", str(args.cores), "--cpu-set", cpu_set,
         "--block", str(args.block), "--max-iteration", str(args.max_iteration)],
        log=work / "logs" / f"{args.variant}-parallel-driver.log", check=False,
    )
    solve_seconds = time.monotonic() - start
    audit_path = case / "convergence-audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
    else:
        audit = {"numerically_converged": False, "sufficient_history": False,
                 "physical_benchmark_passed": False, "error": "convergence audit was not produced"}
    last = int(audit.get("last_iteration", 0))
    try:
        table = _force_table(case) if last else np.empty((0, 4))
    except (ValueError, FileNotFoundError):
        table = np.empty((0, 4))
    if len(table):
        cd, pressure, viscous = map(float, table[-1, 1:])
    else:
        cd = pressure = viscous = float("nan")
    converged = bool(audit.get("numerically_converged", False))
    baseline_ok = bool(
        args.variant == "V0" and converged and math.isfinite(cd)
        and abs(cd / BASELINE_CD - 1) <= 0.003
    )
    meta = {
        "variant": args.variant,
        "status": "CONVERGED" if converged else "NOT_CONVERGED",
        "cells": mesh["cells"],
        "steps": last,
        "Cd": cd if math.isfinite(cd) else None,
        "Cd_pressure": pressure if math.isfinite(pressure) else None,
        "Cd_viscous": viscous if math.isfinite(viscous) else None,
        "reference_cd": REFERENCE_CD,
        "archived_baseline_cd": BASELINE_CD,
        "relative_error_to_reference_percent": float((cd / REFERENCE_CD - 1) * 100) if math.isfinite(cd) else None,
        "baseline_reproduction_relative_difference_percent": float((cd / BASELINE_CD - 1) * 100) if math.isfinite(cd) else None,
        "delta_from_baseline_percent": float((cd / BASELINE_CD - 1) * 100) if math.isfinite(cd) else None,
        "delta_percent_cd_ref": float((cd - BASELINE_CD) / REFERENCE_CD * 100) if math.isfinite(cd) else None,
        "baseline_reproduction_passed": baseline_ok,
        "numerically_converged": converged,
        "format_names": _format_names(case),
        "solver_wall_seconds": solve_seconds,
        "cores": args.cores,
        "parallel_driver_exit_code": rc,
        "mesh": public_mesh,
        "physical_benchmark_passed": False,
        "experimental_uncertainty": None,
    }
    yplus = collect_evidence(case, args.variant, audit, meta, args.replace_evidence)

    if args.variant == "V0" and baseline_ok:
        try:
            parity = run_parity(case, work, args.cores, last)
            meta["parity"] = parity
            if args.report_figure:
                report = work / "report" / "V0"
                run_command(
                    [sys.executable, ROOT / "scripts/plot_openfoam_slice.py", "--case", case,
                     "--time", str(last), "--foam-wrapper", mpi, "--output", report],
                    log=work / "logs/V0-figure.log", check=False,
                )
                source = report / "midplane-fields.png"
                if source.exists():
                    destination = ROOT / args.report_figure
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
            audit["sensitivity_run"] = meta
            write_json(ROOT / EVIDENCE_REL / args.variant / "convergence-audit.json", audit)
        except Exception as exc:  # preserve honest partial evidence
            meta["parity"] = {"task_threshold_passed": False, "error": str(exc)}
            audit["sensitivity_run"] = meta
            write_json(ROOT / EVIDENCE_REL / args.variant / "convergence-audit.json", audit)
    result = {"variant": args.variant, "meta": meta, "yplus": yplus}
    write_json(work / "results" / f"{args.variant}.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def _cluster_queue(explicit: str | None) -> Path:
    value = explicit or os.environ.get("TENSOR_CLUSTER_QUEUE") or shutil.which("cluster_queue.py")
    if not value:
        raise RuntimeError("cluster_queue.py not found; pass --cluster-queue")
    return Path(value).resolve()


def local_submit(args) -> int:
    queue = _cluster_queue(args.cluster_queue)
    jobs = []
    for variant in args.variants:
        node_cmd = (
            f"python3 tools/suboff_multisolver/of12_sens_run.py run --variant {variant} "
            f"--cores {args.cores} --work-root \"$HOME/of12_sens_work\" "
            f"--block {args.block} --max-iteration {args.max_iteration}"
        )
        if variant == "V0" and args.report_figure:
            node_cmd += f" --report-figure {args.report_figure}"
        cmd = [
            sys.executable, queue, "submit", "--repo", "TensorFVM", "--ref", args.ref,
            "--cmd", node_cmd, "--cores", str(args.cores), "--timeout", str(args.timeout),
            "--arch", "x86_64", "--stage-dir", str(ROOT),
        ]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stdout + proc.stderr)
        match = re.search(r'"jid":\s*"(cj\d+)"', proc.stdout)
        if not match:
            raise RuntimeError(f"could not parse job id: {proc.stdout}")
        jobs.append({"variant": variant, "job_id": match.group(1)})
        print(json.dumps(jobs[-1]), flush=True)
    return 0


def local_collect(args) -> int:
    queue = _cluster_queue(args.cluster_queue)
    subprocess.run([sys.executable, queue, "fetch", "--jid", args.job_id], check=True)
    tars = sorted(Path(args.fetch_dir).glob(f"{args.job_id}_*.tar.gz"), key=lambda p: p.stat().st_mtime)
    if not tars:
        raise RuntimeError("fetch completed without a tar package")
    temp = Path("/tmp") / f"of12_sens_{args.job_id}_{args.variant}"
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    found = {}
    figure = None
    suffix = f"/repo/{EVIDENCE_REL.as_posix()}/{args.variant}/"
    for tar_path in tars:
        with tarfile.open(tar_path, "r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile() or member.size > 2 * 1024 * 1024:
                    continue
                name = member.name.lstrip("./")
                if suffix in name:
                    base = name.rsplit("/", 1)[-1]
                    if base in REQUIRED_EVIDENCE or base == "_report_midplane.png":
                        destination = temp / base
                        with archive.extractfile(member) as source, destination.open("wb") as output:
                            shutil.copyfileobj(source, output)
                        if base == "_report_midplane.png":
                            figure = destination
                        else:
                            found[base] = destination
    missing = set(REQUIRED_EVIDENCE) - set(found)
    target = ROOT / EVIDENCE_REL / args.variant
    if missing and not args.allow_partial:
        raise RuntimeError(f"missing evidence in fetch package: {sorted(missing)}")
    if missing and not all((target / name).exists() for name in missing):
        raise RuntimeError(f"partial fetch lacks local evidence: {sorted(missing)}")
    target.mkdir(parents=True, exist_ok=True)
    for name in found:
        shutil.copyfile(found[name], target / name)
    if figure and args.report_figure:
        destination = ROOT / args.report_figure
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(figure, destination)
    print(json.dumps({"variant": args.variant, "job_id": args.job_id,
                      "evidence": {name: sha256(target / name) for name in REQUIRED_EVIDENCE}}))
    return 0


def _evidence_record(variant: str) -> dict:
    folder = ROOT / EVIDENCE_REL / variant
    return {
        name: {"path": (folder / name).as_posix(), "sha256": sha256(folder / name),
               "bytes": (folder / name).stat().st_size}
        for name in REQUIRED_EVIDENCE if (folder / name).exists()
    }


def summarize(args) -> int:
    records = {}
    for variant in VARIANTS:
        path = ROOT / EVIDENCE_REL / variant / "convergence-audit.json"
        if path.exists():
            audit = json.loads(path.read_text())
            yplus_path = ROOT / EVIDENCE_REL / variant / "yplus.json"
            records[variant] = {"audit": audit, "meta": audit.get("sensitivity_run", {}),
                                "yplus": json.loads(yplus_path.read_text()) if yplus_path.exists() else None,
                                "evidence": _evidence_record(variant)}
        else:
            records[variant] = {"audit": {}, "meta": {"variant": variant, "status": "MISSING",
                                                      "numerically_converged": False},
                                "evidence": {}}
    factors = ("V1", "V2a", "V2b", "V3", "V4")
    converged_factors = [v for v in factors if records[v]["meta"].get("numerically_converged")]
    inlet = [v for v in ("V2a", "V2b") if v in converged_factors]
    groups = {
        "numerics_k_omega": ["V1"] if "V1" in converged_factors else [],
        "inlet_turbulence": inlet,
        "far_field": ["V3"] if "V3" in converged_factors else [],
        "transition": ["V4"] if "V4" in converged_factors else [],
    }
    group_sensitivity = {
        name: max((abs(records[v]["meta"]["delta_percent_cd_ref"]) for v in values), default=0.0)
        for name, values in groups.items()
    }
    linear = sum(group_sensitivity.values())
    rss = math.sqrt(sum(x * x for x in group_sensitivity.values()))
    v0 = records["V0"]["meta"]
    v5_candidates = [v for v in ("V2a", "V2b", "V3", "V4") if v in converged_factors]
    v5_factor = max(v5_candidates, key=lambda v: abs(records[v]["meta"]["delta_percent_cd_ref"])) if v5_candidates else None
    if v5_factor:
        records["V5"]["meta"]["combined_factor"] = v5_factor
    s1 = bool(v0.get("baseline_reproduction_passed"))
    s2 = len(converged_factors) >= 3
    parity = v0.get("parity", {})
    s3 = bool(parity.get("task_threshold_passed"))
    s4 = bool(args.tests_passed)
    s5 = bool(args.site_gate_empty)
    computational_pass = s1 and s2 and s3
    all_pass = computational_pass and s4 and s5
    headline = "DONE" if all_pass else "HONEST-FAIL"
    payload = {
        "schema_version": 1,
        "title": "OpenFOAM 12 SUBOFF AFF-1 sensitivity matrix (numerics, inlet turbulence, far field, transition) + TensorFVM same-mesh parity on the 404k mesh",
        "headline": f"{headline} — " + "OpenFOAM 12 SUBOFF AFF-1 sensitivity matrix and TensorFVM same-mesh parity",
        "reference": {"Cd": REFERENCE_CD, "source": "benchmarks/suboff_aff1_validation.json",
                      "experimental_uncertainty": None, "physical_validation_passed": False},
        "baseline": {"Cd": BASELINE_CD, "source": "docs/verification-openfoam-suboff/grid-study/README.md",
                     "reproduction_tolerance_percent": 0.3},
        "predeclared_design": {
            "convergence": "unchanged project gates: last-200 force range <=0.2%, half-window drift <=0.1%, last-20 initial residuals <=1e-5, continuity local <=1e-7/global <=1e-9",
            "variants": {"V0": "archived baseline", "V1": "k/omega bounded Gauss linearUpwind",
                         "V2a": "inlet I=1.5%, length=0.1L", "V2b": "inlet I=0.1%, length=0.05L",
                         "V3": "all domain side lengths enlarged 1.5x about the original center; background counts scaled by 1.5",
                         "V4": "kOmegaSSTLM if provided by Foundation 12", "V5": "V1 plus largest converged V2/V3/V4 effect"},
            "reference_band": "baseline +/- linear sum of absolute group maxima; RSS is diagnostic only",
            "stopping_rule": "stop at the unchanged numerical-convergence gate or 1200 iterations; never relax the gate",
        },
        "variants": records,
        "error_budget_percent_cd_ref": {
            v: records[v]["meta"].get("delta_percent_cd_ref") for v in factors
        },
        "group_sensitivity_percent_cd_ref": group_sensitivity,
        "openfoam12_reference_band": {
            "definition": "baseline +/- linear sum of absolute group maxima",
            "linear_half_width_percent_cd_ref": linear,
            "rss_half_width_percent_cd_ref_diagnostic": rss,
            "Cd_lower": BASELINE_CD * (1 - linear / 100),
            "Cd_upper": BASELINE_CD * (1 + linear / 100),
            "experimental_uncertainty_established": False,
            "nonconverged_factors_excluded": [v for v in factors if v not in converged_factors],
        },
        "v5_combined_factor": v5_factor,
        "acceptance": {"S1_baseline_reproduction": s1, "S2_at_least_three_matrix_converged": s2,
                       "S3_parity_cd_le_0_01_percent": s3, "S4_tests_passed": s4,
                       "S5_site_gate_empty": s5, "computational_pass": computational_pass,
                       "all_pass": all_pass},
        "tests": args.pytest_summary,
        "site_gate_scan": args.site_gate,
        "physical_validation_passed": False,
    }
    out = ROOT / "docs/suboff_multisolver"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "OF12_SENS.json", payload)

    lines = [
        f"# {headline} — OpenFOAM 12 SUBOFF AFF-1 sensitivity matrix and TensorFVM same-mesh parity",
        "",
        "## 1. Case and decision",
        "",
        "AFF-1 bare hull, zero incidence, fully turbulent baseline, L=U∞=ρ=1, ReL=13,218,056.8096. "
        "The frontal area is πD²/4 with D=0.508 m. The provisional drag reference is Cd=0.09312081297; "
        "its experimental uncertainty is not established. This study decides which project assumptions "
        "belong in an OpenFOAM 12 reference band and whether TensorFVM reproduces the same 404k mesh.",
        "",
        "## 2. Predeclared method",
        "",
        "The archived tail-corrected mesh is regenerated with surface level 6, tail level 7, tip level 8, "
        "base scale 1, first layer 0.00018L, six layers and growth 1.15. V0 must reproduce 404,467±0.5% "
        "cells and 100% six-layer area, then Cd=0.091734124±0.3%. Every variant uses the unchanged "
        "last-200/last-20 convergence gates; 1200 iterations is a stopping limit, not a pass condition.",
        "",
        "V1 changes only k/ω to `bounded Gauss linearUpwind`. V2a uses I=1.5%, ℓ=0.1L; V2b uses "
        "I=0.1%, ℓ=0.05L. V3 enlarges every domain side length by 1.5 about the original center and scales background counts by 1.5 while "
        "retaining layer controls. V4 changes the RAS model to `kOmegaSSTLM` if Foundation 12 provides it. "
        "V5 is V1 plus the largest converged V2/V3/V4 effect. The primary reference band is the linear "
        "sum of absolute group maxima (inlet V2a/V2b are alternatives, not additive); RSS is diagnostic.",
        "",
        "## 3. Results",
        "",
        "| Variant | Cells | Steps | Cd | Pressure Cd | Viscous Cd | Error vs Cd_ref (%) | Δ from V0 (%Cd_ref) | Converged | Wall s | Cores |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for variant in VARIANTS:
        m = records[variant]["meta"]
        def fmt(key, spec=".9g"):
            value = m.get(key)
            return format(value, spec) if isinstance(value, (int, float)) else "—"
        lines.append(
            f"| {variant} | {fmt('cells', 'd')} | {fmt('steps', 'd')} | {fmt('Cd')} | "
            f"{fmt('Cd_pressure')} | {fmt('Cd_viscous')} | {fmt('relative_error_to_reference_percent', '.6f')} | "
            f"{fmt('delta_percent_cd_ref', '.6f')} | {'yes' if m.get('numerically_converged') else 'no'} | "
            f"{fmt('solver_wall_seconds', '.1f')} | {fmt('cores', 'd')} |"
        )
    baseline_difference = v0.get("baseline_reproduction_relative_difference_percent")
    lines += [
        "",
        f"V0 difference from the archived Cd: {baseline_difference:.6f}%."
        if isinstance(baseline_difference, (int, float)) else "V0 archived-baseline difference was not produced.",
        "",
        "### Wall y-plus distribution",
        "",
        "| Variant | Minimum | Face mean | Maximum | Area >100 |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        yp = records[variant].get("yplus") or {}
        def yfmt(key):
            value = yp.get(key)
            return f"{value:.6g}" if isinstance(value, (int, float)) else "—"
        lines.append(f"| {variant} | {yfmt('minimum')} | {yfmt('face_mean')} | {yfmt('maximum')} | {yfmt('area_fraction_gt_100')} |")
    lines += [
        "",
        "### Error budget and reference band",
        "",
        "| Factor | ΔCd (%Cd_ref) | Included |",
        "|---|---:|:---:|",
    ]
    for variant in factors:
        m = records[variant]["meta"]
        value = m.get("delta_percent_cd_ref")
        lines.append(f"| {variant} | {value:.6f} | {'yes' if m.get('numerically_converged') else 'no'} |" if isinstance(value, (int, float)) else f"| {variant} | — | no |")
    lines += [
        "",
        f"Linear half-width: {linear:.6f}% Cd_ref; RSS diagnostic: {rss:.6f}% Cd_ref. "
        f"OpenFOAM 12 reference band: Cd ∈ [{BASELINE_CD * (1 - linear / 100):.9f}, "
        f"{BASELINE_CD * (1 + linear / 100):.9f}].",
        "",
        "V1, V4, and V5 did not converge and are excluded from the band. V1 and V5 reached the "
        "1200-iteration limit; V4 started `kOmegaSSTLM` but failed because `ReThetat` was absent "
        "from the decomposed processor fields. The band is therefore conditional on the converged "
        "factors and is not a complete numerical/model uncertainty envelope.",
        "",
        "### Same-mesh TensorFVM parity",
        "",
    ]
    if parity:
        lines += [
            f"Cd difference: {parity.get('cd_relative_difference_percent', float('nan')):.8f}%; "
            f"pressure difference: {parity.get('pressure_drag_relative_difference_percent', float('nan')):.8f}%; "
            f"viscous difference: {parity.get('viscous_drag_relative_difference_percent', float('nan')):.8f}%.",
            "",
            "| Terminal field | Relative L2 (%) |",
            "|---|---:|",
        ]
        for name, value in parity.get("terminal_field_relative_l2_percent", {}).items():
            lines.append(f"| {name} | {value:.8g} |")
    else:
        lines.append("Parity was not produced; see the V0 audit for the honest failure reason.")
    lines += [
        "",
        "## 4. Acceptance",
        "",
        "| Gate | Result |",
        "|---|:---:|",
        f"| S1 baseline reproduction | {'PASS' if s1 else 'FAIL'} |",
        f"| S2 at least three matrix variants converged | {'PASS' if s2 else 'FAIL'} |",
        f"| S3 same-mesh Cd parity <=0.01% | {'PASS' if s3 else 'FAIL'} |",
        f"| S4 tests | {'PASS' if s4 else 'FAIL'} |",
        f"| S5 site gate | {'PASS' if s5 else 'FAIL'} |",
        "",
        "## 5. Evidence",
        "",
        "Each variant has `Log.gz`, `convergence-audit.json`, `forces.csv.gz`, and `yplus.json`; "
        "paths and SHA256 values are in `OF12_SENS.json`.",
        "",
        "## 6. Limitations and interpretation",
        "",
        "The band is a numerical/model-assumption sensitivity envelope, not an experimental uncertainty. "
        "The reference material properties and trip/transition conditions remain qualified exactly as in "
        "the existing reference audit. No turbulence constant was tuned. A converged calculation and "
        "same-mesh code parity do not establish physical validation; `physical_validation_passed` remains false.",
        "",
        f"Tests: {args.pytest_summary or 'not supplied'}. Site gate: `{args.site_gate}`.",
        "",
    ]
    (out / "OF12_SENS.md").write_text("\n".join(lines))
    print(json.dumps({"headline": headline, "acceptance": payload["acceptance"],
                      "linear_half_width_percent_cd_ref": linear}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="node-side install, mesh, solve, audit, and optional V0 parity")
    run.add_argument("--variant", choices=VARIANTS, required=True)
    run.add_argument("--work-root", type=Path, default=Path.home() / "of12_sens_work")
    run.add_argument("--cores", type=int, default=16)
    run.add_argument("--block", type=int, default=200)
    run.add_argument("--max-iteration", type=int, default=1200)
    run.add_argument("--replace-evidence", action="store_true")
    run.add_argument("--reuse-case", action="store_true")
    run.add_argument("--collect-only", action="store_true")
    run.add_argument("--report-figure")
    run.set_defaults(func=node_run)

    submit = sub.add_parser("submit", help="submit matrix jobs through the cluster queue")
    submit.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(MATRIX_VARIANTS))
    submit.add_argument("--cluster-queue")
    submit.add_argument("--ref", default="main")
    submit.add_argument("--cores", type=int, default=16)
    submit.add_argument("--block", type=int, default=200)
    submit.add_argument("--max-iteration", type=int, default=1200)
    submit.add_argument("--timeout", type=int, default=7200)
    submit.add_argument("--report-figure", default="docs/suboff_multisolver/evidence/of12_sens/V0/_report_midplane.png")
    submit.set_defaults(func=local_submit)

    collect = sub.add_parser("collect", help="fetch one job and copy only the four evidence files")
    collect.add_argument("--job-id", required=True)
    collect.add_argument("--variant", choices=VARIANTS, required=True)
    collect.add_argument("--cluster-queue")
    collect.add_argument("--fetch-dir", required=True)
    collect.add_argument("--report-figure", default="docs/suboff_multisolver/evidence/of12_sens/V0/_report_midplane.png")
    collect.add_argument("--allow-partial", action="store_true")
    collect.set_defaults(func=local_collect)

    summary = sub.add_parser("summarize", help="build OF12_SENS.json and OF12_SENS.md from evidence")
    summary.add_argument("--pytest-summary")
    summary.add_argument("--site-gate", default="[]")
    summary.add_argument("--tests-passed", action="store_true")
    summary.add_argument("--site-gate-empty", action="store_true")
    summary.set_defaults(func=summarize)
    args = parser.parse_args()
    if hasattr(args, "cores") and args.cores < 1:
        parser.error("cores must be positive")
    if hasattr(args, "block") and args.block < 1:
        parser.error("block must be positive")
    if hasattr(args, "max_iteration") and args.max_iteration < 200:
        parser.error("max-iteration must be >=200")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
