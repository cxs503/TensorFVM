#!/usr/bin/env python3
"""Cluster driver for the SUBOFF AFF-1 19-tap Cp multisolver study.

This file only adds the requested study artifacts.  It deliberately keeps all
large meshes and fields in the cluster job directory and archives compact,
hashable evidence under docs/suboff_multisolver/evidence/cp_taps.
"""
from __future__ import annotations

import argparse
import concurrent.futures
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
import time
import urllib.request

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "suboff_multisolver"))
from tensorfvm.openfoam_case import header  # noqa: E402
from tensorfvm.suboff_geometry import radius, SOURCE_SHA256  # noqa: E402
from cp_taps_extract import compare_walls, project_taps, read_hull_wall, read_taps  # noqa: E402

REFERENCE_NAME = "experimental_data__exp_cp_hull_bare_table1_huang1992.csv"
REFERENCE_SHA256 = "bf1b0f43331a5483f334da27e6c43148e22e2145c62f0b3bd2fc87ce730a63a5"
REFERENCE_URL = "https://zenodo.org/api/records/22692726/files/" + REFERENCE_NAME + "/content"
D_OVER_L = 0.508 / 4.356
TRIP_X_L = 0.425 * D_OVER_L
TRIP_RADIUS_L = 0.000625 * D_OVER_L
TRIP_DIAMETER_L = 2 * TRIP_RADIUS_L
RE_L = 12_000_000.0
NU = 1.0 / RE_L
VARIANT_NAMES = ("T0", "T1", "T2")
RUNTIME_PACKAGES = [
    dict(filename="libc6_2.39-0ubuntu8.14_amd64.deb",
         url="https://archive.ubuntu.com/ubuntu/pool/main/g/glibc/libc6_2.39-0ubuntu8.14_amd64.deb",
         sha256="d8a19cfaa7f524f8027ba84763c984c2ca1667cc73f22c8bf9b9f8160e1019b6"),
    dict(filename="libstdc++6_14.2.0-4ubuntu2~24.04.2_amd64.deb",
         url="https://archive.ubuntu.com/ubuntu/pool/main/g/gcc-14/libstdc++6_14.2.0-4ubuntu2~24.04.2_amd64.deb",
         sha256="6bbdae98df0b6ecaa52f552a6c09669f9b36421fa7f1062b364b08eef4caf82d"),
    dict(filename="libgcc-s1_14.2.0-4ubuntu2~24.04.2_amd64.deb",
         url="https://archive.ubuntu.com/ubuntu/pool/main/g/gcc-14/libgcc-s1_14.2.0-4ubuntu2~24.04.2_amd64.deb",
         sha256="7f73898296df2842701361260233d9938c7d3b4a8bbdf358db315ad7f156f193"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(command, *, log: Path | None = None, env=None, check=True):
    log = Path(log) if log else None
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as stream:
            proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
    else:
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, env=env)
    if check and proc.returncode:
        tail = log.read_text(errors="replace")[-4000:] if log else (proc.stdout or "")[-4000:]
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(map(str, command))}\n{tail}")
    return proc



def _adjust_openfoam_bashrc(prefix: Path, home: Path) -> None:
    bashrc = prefix / "etc" / "bashrc"
    text = bashrc.read_text().replace("export FOAM_INST_DIR=/opt", f"export FOAM_INST_DIR={home / 'openfoam12' / 'opt'}")
    text = text.replace("/opt/openfoam12", str(prefix))
    tmp = bashrc.with_suffix(".bashrc.tmp")
    tmp.write_text(text)
    tmp.replace(bashrc)


def _download_verified(url: str, path: Path, expected: str) -> None:
    if path.is_file() and sha256(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=180) as response, path.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    if sha256(path) != expected:
        raise RuntimeError(f"checksum mismatch for {path.name}")


def _ensure_openfoam(prefix: Path, home: Path) -> None:
    if (prefix / "etc" / "bashrc").is_file() and list((prefix / "platforms").glob("*/bin/foamRun")):
        _adjust_openfoam_bashrc(prefix, home)
        return
    sources = json.loads((ROOT / "docs/verification-openfoam-suboff/sources.json").read_text())
    source = next(item for item in sources["sources"] if "openfoam12" in item.get("url", ""))
    deb = home / source["url"].rsplit("/", 1)[-1]
    _download_verified(source["url"], deb, source["sha256"])
    (home / "openfoam12").mkdir(parents=True, exist_ok=True)
    run(["dpkg-deb", "-x", str(deb), str(home / "openfoam12")])
    _adjust_openfoam_bashrc(prefix, home)
    if not list((prefix / "platforms").glob("*/bin/foamRun")):
        raise RuntimeError("Foundation 12 extraction did not produce a platform bin/foamRun")


def _ensure_mpi(home: Path) -> Path:
    root = home / "openfoam12-mpi"
    mpi = root / "usr"
    if (mpi / "bin/mpicc").is_file() and list((mpi / "lib/x86_64-linux-gnu").glob("libmpi.so*")):
        return mpi
    root.mkdir(parents=True, exist_ok=True)
    environment = json.loads((ROOT / "docs/verification-openfoam-suboff/grid-study/environment.json").read_text())
    for package in environment["packages"]:
        filename = package["filename"]
        url = "https://launchpad.net/ubuntu/+archive/primary/+files/" + filename
        deb = home / "openfoam12-debs" / filename
        _download_verified(url, deb, package["sha256"])
        run(["dpkg-deb", "-x", str(deb), str(root)])
    for name in ("mpicc", "mpicxx", "mpiCC", "mpifort", "mpirun", "mpiexec"):
        source = mpi / "bin" / f"{name}.openmpi"
        target = mpi / "bin" / name
        if source.is_file() and not target.exists():
            target.symlink_to(source.name)
    if not (mpi / "bin/mpicc").is_file() or not list((mpi / "lib/x86_64-linux-gnu").glob("libmpi.so*")):
        raise RuntimeError("Open MPI extraction did not produce mpicc/libmpi")
    return mpi


def _ensure_runtime(home: Path) -> Path:
    root = home / "openfoam12-runtime"
    libdir = root / "usr/lib/x86_64-linux-gnu"
    loader = libdir / "ld-linux-x86-64.so.2"
    if loader.is_file() and (libdir / "libstdc++.so.6").is_file():
        return loader
    root.mkdir(parents=True, exist_ok=True)
    for package in RUNTIME_PACKAGES:
        deb = home / "openfoam12-debs" / package["filename"]
        _download_verified(package["url"], deb, package["sha256"])
        run(["dpkg-deb", "-x", str(deb), str(root)])
    if not loader.is_file() or not (libdir / "libstdc++.so.6").is_file():
        raise RuntimeError("Ubuntu 24.04 runtime extraction did not produce loader/libstdc++")
    return loader


def install_openfoam() -> Path:
    """Install hash-pinned Foundation 12 and Open MPI under $HOME/openfoam12."""
    home = Path.home()
    prefix = home / "openfoam12" / "opt" / "openfoam12"
    lock = home / "openfoam12.lock"
    while True:
        try:
            lock.mkdir(exist_ok=False)
            break
        except FileExistsError:
            time.sleep(10)
    try:
        _ensure_openfoam(prefix, home)
        _ensure_mpi(home)
        _ensure_runtime(home)
        return prefix
    finally:
        lock.rmdir()


def make_wrapper(work: Path, prefix: Path) -> Path:
    home = Path.home()
    mpi = home / "openfoam12-mpi" / "usr"
    runtime_libdir = home / "openfoam12-runtime" / "usr/lib/x86_64-linux-gnu"
    platform = prefix / "platforms/linux64GccDPInt32Opt"
    wrapper = work / "foam12"
    wrapper.write_text(
        "#!/bin/bash\n"
        f"export WM_PROJECT=OpenFOAM WM_PROJECT_VERSION=12 WM_PROJECT_DIR='{prefix}' WM_PROJECT_INST_DIR='{home / 'openfoam12/opt'}'\n"
        f"export WM_THIRD_PARTY_DIR='{prefix / 'thirdparty'}' FOAM_ETC='{prefix / 'etc'}' FOAM_TUTORIALS='{prefix / 'tutorials'}'\n"
        "export WM_ARCH=linux64 WM_ARCH_OPTION=64 WM_COMPILER=Gcc WM_COMPILER_TYPE=system WM_PRECISION=DP WM_PRECISION_OPTION=DP WM_LABEL_SIZE=32 WM_COMPILE_OPTION=Opt WM_OSTYPE=POSIX\n"
        "export WM_MPLIB=SYSTEMOPENMPI FOAM_MPI=openmpi-system\n"
        f"export MPI_ARCH_PATH='{mpi}' OPAL_PREFIX='{mpi}' PMIX_INSTALL_PREFIX='{mpi}'\n"
        f"export OMPI_MCA_mca_base_component_path='{mpi / 'lib/x86_64-linux-gnu/openmpi/lib/openmpi3'}'\n"
        f"export PMIX_MCA_mca_base_component_path='{mpi / 'lib/x86_64-linux-gnu/pmix2/lib/pmix'}'\n"
        f"export PATH='{platform / 'bin'}:{prefix / 'bin'}:{mpi / 'bin'}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH'\n"
        f"export LD_LIBRARY_PATH='{platform / 'lib'}:{platform / 'lib/openmpi-system'}:{prefix / 'thirdparty/platforms/linux64GccDPInt32/lib'}:{prefix / 'thirdparty/platforms/linux64GccDPInt32/lib/openmpi-system'}:{mpi / 'lib/x86_64-linux-gnu'}:{mpi / 'lib/x86_64-linux-gnu/pmix2/lib'}:{mpi / 'lib/x86_64-linux-gnu/openmpi/lib'}:{runtime_libdir}:$LD_LIBRARY_PATH'\n"
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n"
        "exe=$(command -v \"$1\") || exit 127\n"
        "shift\n"
        f"exec '{runtime_libdir / 'ld-linux-x86-64.so.2'}' --library-path \"$LD_LIBRARY_PATH\" \"$exe\" \"$@\"\n")
    wrapper.chmod(0o755)
    return wrapper

def _stl_triangles(x, azimuth):
    r = radius(x)
    points = np.stack(np.broadcast_arrays(
        x[:, None], r[:, None] * np.cos(azimuth), r[:, None] * np.sin(azimuth)), axis=2)
    triangles = []
    for i in range(len(x) - 1):
        for j in range(len(azimuth)):
            k = (j + 1) % len(azimuth)
            for tri in (np.array([points[i, j], points[i + 1, j], points[i + 1, k]]),
                        np.array([points[i, j], points[i + 1, k], points[i, k]])):
                normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                norm = np.linalg.norm(normal)
                if norm < 1e-18:
                    continue
                if np.dot(normal[1:], tri.mean(0)[1:]) < 0:
                    tri = tri[[0, 2, 1]]
                    normal = -normal
                triangles.append((normal / norm, tri))
    return triangles


def _write_stl(path: Path, name: str, triangles) -> None:
    with path.open("w") as stream:
        stream.write(f"solid {name}\n")
        for normal, tri in triangles:
            stream.write("facet normal " + " ".join(f"{v:.16g}" for v in normal) + "\nouter loop\n")
            for point in tri:
                stream.write("vertex " + " ".join(f"{v:.16g}" for v in point) + "\n")
            stream.write("endloop\nendfacet\n")
        stream.write(f"endsolid {name}\n")


def split_trip_stl(case: Path) -> dict:
    """Split the mother surface at the exact trip-wire band limits."""
    folder = case / "constant" / "triSurface"
    base = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 257)))
    x = np.unique(np.r_[base, TRIP_X_L - TRIP_RADIUS_L, TRIP_X_L + TRIP_RADIUS_L])
    azimuth = np.arange(96) * 2 * np.pi / 96
    hull, trip = [], []
    for i in range(len(x) - 1):
        target = trip if TRIP_X_L - TRIP_RADIUS_L <= 0.5 * (x[i] + x[i + 1]) <= TRIP_X_L + TRIP_RADIUS_L else hull
        # Generate only this axial strip to avoid re-generating all triangles.
        target.extend(_stl_triangles(x[i:i + 2], azimuth))
    _write_stl(folder / "hull.stl", "hull", hull)
    _write_stl(folder / "trip.stl", "trip", trip)
    combined = folder / "suboff_trip.stl"
    combined.write_text((folder / "hull.stl").read_text() + (folder / "trip.stl").read_text())
    sample_x = np.linspace(0.0, 1.0, 20001)
    sample_r = radius(sample_x)
    volume = math.pi * float(np.sum(0.5 * (sample_r[:-1]**2 + sample_r[1:]**2) * np.diff(sample_x)))
    frontal_area = math.pi * D_OVER_L**2 / 4
    geometry_check = dict(L_over_B=1.0 / D_OVER_L, B_over_L=D_OVER_L,
                          Cb=volume / frontal_area, displaced_volume_L3=volume,
                          frontal_area_L2=frontal_area,
                          method="analytic mother-profile integration; not an independent offset-table certification")
    return dict(hull_triangles=len(hull), trip_triangles=len(trip),
                geometry_check=geometry_check,
                trip_x_over_D=0.425, trip_diameter_over_D=0.00125,
                trip_x_L=TRIP_X_L, trip_radius_L=TRIP_RADIUS_L,
                trip_surface_refinement_level=6, trip_layers_requested=6,
                trip_final_layer_thickness_L=0.00018,
                hull_stl_sha256=sha256(folder / "hull.stl"),
                trip_stl_sha256=sha256(folder / "trip.stl"),
                combined_stl_sha256=sha256(combined))


def prepare_case(case: Path, wrapper: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    run([sys.executable, str(ROOT / "scripts/prepare_openfoam_suboff_snappy.py"),
         "--output", str(case), "--surface-level", "6", "--tail-level", "7",
         "--tip-level", "8", "--base-scale", "1", "--first-layer-thickness", "0.00018",
         "--iterations", "600", "--reynolds", str(RE_L)], env=env)
    split = split_trip_stl(case)
    snappy = case / "system/snappyHexMeshDict"
    text = snappy.read_text()
    text = text.replace(' wall { type triSurfaceMesh; file "suboff.stl"; }',
                        ' hull { type triSurfaceMesh; file "hull.stl"; }')
    text = text.replace('refinementSurfaces { wall { level (6 6); patchInfo { type wall; } } }',
                        'refinementSurfaces { hull { level (6 6); patchInfo { type wall; } } }')
    text = text.replace('layers { wall { nSurfaceLayers 6; } }',
                        'layers { hull { nSurfaceLayers 6; } }')
    snappy.write_text(text)
    for field in ("U", "p", "k", "omega", "nut"):
        path = case / "0" / field
        lines = []
        for line in path.read_text().splitlines():
            if line.strip().startswith("wall {"):
                lines.append(line.replace("wall {", "hull {", 1))
                lines.append(line.replace("wall {", "trip {", 1))
            else:
                lines.append(line)
        path.write_text("\n".join(lines) + "\n")
    control = case / "system/controlDict"
    text = control.read_text().replace("patches (wall);", "patches (hull trip);")
    text = re.sub(r"(type yPlus;.*?writeInterval\s+)\d+", r"\g<1>1", text, flags=re.S)
    control.write_text(text)
    return split


def _foam_list(path: Path):
    text = Path(path).read_text()
    match = re.search(r"\n(\d+)\s*\n\((.*?)\n\)", text, re.S)
    if not match or "format      binary" in text:
        raise ValueError(f"invalid ASCII Foam list: {path}")
    return int(match[1]), match[2]


def read_polyMesh(case: Path):
    folder = Path(case) / "constant/polyMesh"
    n, raw = _foam_list(folder / "points")
    points = np.array([np.fromstring(item, sep=" ") for item in re.findall(r"\(([^()]+)\)", raw)])
    nf, raw = _foam_list(folder / "faces")
    faces = [np.fromstring(item, dtype=np.int64, sep=" ") for item in re.findall(r"\d+\(([^()]+)\)", raw)]
    no, raw = _foam_list(folder / "owner")
    owner = np.fromstring(raw, dtype=np.int64, sep=" ")
    ni, raw = _foam_list(folder / "neighbour")
    neighbour = np.fromstring(raw, dtype=np.int64, sep=" ")
    if len(points) != n or len(faces) != nf or len(owner) != no or no != nf:
        raise ValueError("inconsistent polyMesh sizes")
    return points, faces, owner, neighbour


def read_boundary(case: Path):
    text = (Path(case) / "constant/polyMesh/boundary").read_text()
    patches = []
    for name, body in re.findall(r"\b(\w+)\s*\{([^{}]*)\}", text):
        if name == "FoamFile":
            continue
        patches.append(dict(name=name, type=re.search(r"type\s+(\w+)", body)[1],
                            nFaces=int(re.search(r"nFaces\s+(\d+)", body)[1]),
                            startFace=int(re.search(r"startFace\s+(\d+)", body)[1])))
    return patches


def patch_geometry(case: Path, patch: str):
    points, faces, owner, neighbour = read_polyMesh(case)
    desc = next(item for item in read_boundary(case) if item["name"] == patch)
    ids = np.arange(desc["startFace"], desc["startFace"] + desc["nFaces"])
    polygons = [faces[i] for i in ids]
    centers, areas, vectors = [], [], []
    for polygon in polygons:
        xyz = points[polygon]
        vector = 0.5 * np.cross(xyz, np.roll(xyz, -1, axis=0)).sum(0)
        vectors.append(vector)
        areas.append(np.linalg.norm(vector))
        centers.append(xyz.mean(0))
    return dict(ids=ids, owner=owner[ids], polygons=polygons, points=points,
                centers=np.array(centers), area_vectors=np.array(vectors), areas=np.array(areas))


def boundary_scalar(path: Path, patch: str, *, count: int, owners=None):
    text = Path(path).read_text()
    match = re.search(r"\b" + re.escape(patch) + r"\s*\{(.*?)\}", text, re.S)
    if not match:
        raise ValueError(f"missing patch {patch} in {path}")
    body = match[1]
    nonuniform = re.search(r"value\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)", body, re.S)
    if nonuniform:
        values = np.fromstring(nonuniform[2], sep=" ")
        if len(values) != int(nonuniform[1]) or len(values) != count:
            raise ValueError(f"wrong {patch} scalar count in {path}")
        return values
    uniform = re.search(r"value\s+uniform\s+([\d.eE+-]+)\s*;", body)
    if uniform:
        return np.full(count, float(uniform[1]))
    if owners is not None and re.search(r"type\s+zeroGradient\s*;", body):
        internal = re.search(r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)", text, re.S)
        if internal:
            values = np.fromstring(internal[2], sep=" ")
            return values[owners]
    raise ValueError(f"no explicit {patch} scalar values in {path}")


def split_trip_patch(case: Path, wrapper: Path) -> dict:
    """Split whole hull faces intersecting the exact STL trip-band limits.

    snappy represents the open, sub-cell band as an empty region.  createPatch
    preserves the watertight corrected-404k mesh and its six hull layers while
    giving the band an independent wall patch.
    """
    case = Path(case)
    geom = patch_geometry(case, "hull")
    layer_path = case / "0/nSurfaceLayers"
    layers_before = boundary_scalar(layer_path, "hull", count=len(geom["ids"]))
    xmin = np.array([geom["points"][polygon, 0].min() for polygon in geom["polygons"]])
    xmax = np.array([geom["points"][polygon, 0].max() for polygon in geom["polygons"]])
    lo, hi = TRIP_X_L - TRIP_RADIUS_L, TRIP_X_L + TRIP_RADIUS_L
    selected = np.flatnonzero((xmin <= hi) & (xmax >= lo))
    if len(selected) == 0:
        centers_x = 0.5 * (xmin + xmax)
        selected = np.array([int(np.argmin(abs(centers_x - TRIP_X_L)))])
    face_ids = geom["ids"][selected]
    set_path = case / "constant/polyMesh/sets/tripFaces"
    set_path.parent.mkdir(parents=True, exist_ok=True)
    set_path.write_text(header("tripFaces", "faceSet", "constant/polyMesh") +
                        f"{len(face_ids)}\n(\n" + "\n".join(str(int(i)) for i in sorted(face_ids)) + "\n)\n")
    dictionary = header("createPatchDict", "dictionary", "system") + "patches\n(\n {\n  name trip;\n  patchInfo { type wall; }\n  constructFrom set;\n  set tripFaces;\n }\n);\n"
    (case / "system/createPatchDict").write_text(dictionary)
    run([str(wrapper), "createPatch", "-case", str(case), "-overwrite"], log=case / "log.createPatch")
    run([str(wrapper), "checkMesh", "-case", str(case)], log=case / "log.checkMesh.afterTrip")
    run([str(wrapper), "checkMesh", "-case", str(case), "-allTopology", "-allGeometry"],
        log=case / "log.checkMesh.afterTrip.extended")
    patches = {item["name"]: item["nFaces"] for item in read_boundary(case)}
    if not {"hull", "trip"} <= set(patches) or patches["trip"] == 0:
        raise RuntimeError(f"trip patch split failed: {patches}")
    tree = cKDTree(geom["centers"])
    layer_values = {}
    for patch in ("hull", "trip"):
        current = patch_geometry(case, patch)
        _, nearest = tree.query(current["centers"])
        layer_values[patch] = layers_before[nearest]
    entries = []
    for patch in read_boundary(case):
        name = patch["name"]
        if name in layer_values:
            values = layer_values[name]
            body = " type fixedValue;\n value nonuniform List<scalar> " + str(len(values)) + "\n(\n"
            body += "\n".join(f"  {int(value)}" for value in values) + "\n);\n"
        else:
            body = " type empty;\n"
        entries.append(f"{name}\n{{\n{body}}}")
    layer_path.write_text(header("nSurfaceLayers", "volScalarField", "0") +
                          "dimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n" +
                          "\n".join(entries) + "\n}\n")
    trip_geom = patch_geometry(case, "trip")
    trip_x = trip_geom["centers"][:, 0]
    return dict(method="createPatch faceSet of whole hull faces intersecting the exact STL band limits",
                band_x_L=[lo, hi], selected_faces=len(face_ids),
                trip_patch_x_extent_L=[float(trip_x.min()), float(trip_x.max())],
                trip_patch_faces=patches["trip"], hull_patch_faces=patches["hull"],
                snappy_open_band_note="snappy emitted an empty trip region for the open sub-cell band; createPatch preserves mesh and layers")


def mesh_case(case: Path, wrapper: Path, split: dict) -> dict:
    case = Path(case)
    for command, log, extra in (
        ("blockMesh", "log.blockMesh", []),
        ("snappyHexMesh", "log.backgroundRefinement", ["-dict", str(case / "system/backgroundRefinementDict"), "-overwrite"]),
        ("snappyHexMesh", "log.snappyHexMesh", ["-overwrite"]),
        ("checkMesh", "log.checkMesh", []),
        ("checkMesh", "log.checkMesh.extended", ["-allTopology", "-allGeometry"]),
    ):
        run([str(wrapper), command, "-case", str(case), *extra], log=case / log)
    trip_split = split_trip_patch(case, wrapper)
    standard = (case / "log.checkMesh.afterTrip").read_text()
    cells = int(re.search(r"^\s*cells:\s*(\d+)", standard, re.M)[1])
    patches = {item["name"]: item["nFaces"] for item in read_boundary(case)}
    if not {"hull", "trip"} <= set(patches):
        raise RuntimeError(f"trip patch split did not create hull/trip patches: {patches}")
    layer_path = case / "0/nSurfaceLayers"
    if not layer_path.is_file():
        raise RuntimeError("snappy did not write 0/nSurfaceLayers")
    layer_info = {}
    for patch in ("hull", "trip"):
        geom = patch_geometry(case, patch)
        layers = boundary_scalar(layer_path, patch, count=len(geom["ids"]))
        layer_info[patch] = dict(
            faces=len(layers), area_L2=float(geom["areas"].sum()),
            area_fraction_with_layers=float(geom["areas"][layers > 0].sum() / geom["areas"].sum()),
            area_fraction_six_layers=float(geom["areas"][layers == 6].sum() / geom["areas"].sum()),
            area_weighted_mean_layers=float(np.average(layers, weights=geom["areas"])),
            layer_histogram={str(int(v)): int(n) for v, n in zip(*np.unique(layers, return_counts=True))},
        )
    result = dict(cells=cells, patches=patches, layers=layer_info,
                  standard_mesh_ok="Mesh OK." in standard and "Failed " not in standard,
                  extended_mesh_ok="Mesh OK." in (case / "log.checkMesh.afterTrip.extended").read_text(),
                  max_nonorthogonality_deg=float(re.search(r"non-orthogonality Max:\s*(\S+)", standard)[1]),
                  max_skewness=float(re.search(r"Max skewness =\s*(\S+)", standard)[1]),
                  mother_profile_sha256=SOURCE_SHA256, trip_patch_split=trip_split, **split)
    if not result["standard_mesh_ok"] or layer_info["hull"]["area_weighted_mean_layers"] < 5:
        raise RuntimeError(f"mesh/layer gate failed: {result}")
    write_json(case / "mesh-status.json", result)
    return result


def equivalent_trip_values() -> dict:
    re_x = RE_L * TRIP_X_L
    cf = 0.0592 / re_x**0.2
    u_tau = math.sqrt(cf / 2)
    return dict(x_L=TRIP_X_L, diameter_L=TRIP_DIAMETER_L, Re_x=re_x,
                flat_plate_Cf=cf, u_tau=u_tau, nut=u_tau * TRIP_DIAMETER_L,
                k=1.5 * u_tau**2, omega=u_tau**2 / NU,
                nut_basis="mixing-length estimate u_tau*d_trip; dimensions m^2/s, nondimensional L*U=1",
                k_basis="isotropic near-wall estimate 1.5*u_tau^2; dimensions m^2/s^2, nondimensional U^2=1",
                omega_basis="viscous near-wall scale u_tau^2/nu; dimensions 1/s, nondimensional U/L=1; required because omegaWallFunction cannot accept fixedValue nut",
                tuned_to_experiment=False)


def modify_variant(case: Path, variant: str, prefix: Path) -> dict:
    meta = dict(variant=variant, transition_treatment="fully turbulent; no explicit trip physics")
    if variant == "T0":
        return meta
    values = equivalent_trip_values()
    if variant == "T1":
        for field, value in (("nut", values["nut"]), ("k", values["k"]), ("omega", values["omega"])):
            path = case / "0" / field
            text = path.read_text()
            replacement = f"trip {{ type fixedValue; value uniform {value:.17g}; }}"
            text, n = re.subn(r"trip\s*\{[^}]*\}", replacement, text)
            if n != 1:
                raise RuntimeError(f"could not set T1 {field} trip boundary")
            path.write_text(text)
        meta.update(transition_treatment="explicit trip patch: fixedValue nut, k, and omega; hull unchanged",
                    equivalent_values=values)
        return meta
    if variant == "T2":
        sources = list(prefix.rglob("kOmegaSSTLM*"))
        if not sources:
            meta.update(status="not_supported", transition_treatment="kOmegaSSTLM not present in Foundation 12 installation")
            return meta
        transport = case / "constant/momentumTransport"
        transport.write_text(transport.read_text().replace("model kOmegaSST;", "model kOmegaSSTLM;"))
        gamma = header("gammaInt", "volScalarField", "0") + "dimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n"
        gamma += "inlet { type fixedValue; value uniform 1; }\noutlet { type inletOutlet; inletValue uniform 1; value uniform 1; }\n"
        gamma += "farfield { type fixedValue; value uniform 1; }\nhull { type zeroGradient; }\ntrip { type fixedValue; value uniform 1; }\n}\n"
        (case / "0/gammaInt").write_text(gamma)
        re_theta = header("ReThetat", "volScalarField", "0") + "dimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n"
        re_theta += "inlet { type fixedValue; value uniform 0; }\noutlet { type zeroGradient; }\n"
        re_theta += "farfield { type fixedValue; value uniform 0; }\nhull { type zeroGradient; }\ntrip { type zeroGradient; }\n}\n"
        (case / "0/ReThetat").write_text(re_theta)
        schemes = case / "system/fvSchemes"
        schemes.write_text(schemes.read_text().replace("div(phi,omega) bounded Gauss upwind;",
                                                        "div(phi,omega) bounded Gauss upwind;\n    div(phi,gammaInt) bounded Gauss upwind;\n    div(phi,ReThetat) bounded Gauss upwind;"))
        solution = case / "system/fvSolution"
        solution.write_text(solution.read_text().replace('"(U|k|omega)"', '"(U|k|omega|gammaInt|ReThetat)"')
                            .replace("equations { U 0.5; k 0.5; omega 0.5; }",
                                     "equations { U 0.5; k 0.5; omega 0.5; gammaInt 0.5; ReThetat 0.5; }"))
        meta.update(status="attempted", transition_treatment="kOmegaSSTLM with trip gammaInt fixedValue 1 and the required ReThetat field")
        return meta
    raise ValueError(variant)


def solve_case(case: Path, wrapper: Path, *, max_iteration: int = 2000, block: int = 200) -> dict:
    """Run bounded serial blocks and apply the unchanged project audit gates."""
    case = Path(case)
    control = case / "system/controlDict"
    stages = []
    audit = dict(numerically_converged=False, sufficient_history=False,
                 reason="no solver block completed")
    while True:
        checkpoints = sorted(int(path.name) for path in case.iterdir()
                             if path.is_dir() and path.name.isdigit() and (path / "U").is_file())
        start = checkpoints[-1] if checkpoints else 0
        try:
            audit = __import__("tensorfvm.openfoam_history", fromlist=["convergence_audit"]).convergence_audit(case)
        except Exception as exc:
            audit = dict(numerically_converged=False, sufficient_history=False, reason=str(exc))
        if audit.get("numerically_converged") or start >= max_iteration:
            break
        end = min(start + block, max_iteration)
        text = control.read_text()
        text = re.sub(r"startFrom\s+\w+;", "startFrom latestTime;", text, count=1)
        text = re.sub(r"endTime\s+\d+;", f"endTime {end};", text, count=1)
        text = re.sub(r"writeInterval\s+\d+;", f"writeInterval {end-start};", text, count=1)
        control.write_text(text)
        logfile = case / "log.foamRun"
        if logfile.exists():
            archived = case / f"log.foamRun.before-{start}"
            if archived.exists():
                raise RuntimeError(f"log archive collision: {archived}")
            logfile.rename(archived)
        stages.append(dict(start=start, end=end, physical_settings_changed=False))
        write_json(case / "continuation-stages.json", stages)
        proc = run([str(wrapper), "foamRun", "-case", str(case)], log=logfile, check=False)
        required = ["U", "p", "k", "omega", "nut", "phi"]
        if (case / "0/gammaInt").exists():
            required.extend(["gammaInt", "ReThetat"])
        if proc.returncode or not all((case / str(end) / field).is_file() for field in required):
            audit = dict(numerically_converged=False, sufficient_history=False,
                         solver_completed=False, returncode=proc.returncode, last_iteration=start,
                         reason="solver failed or final checkpoint is incomplete")
            break
        try:
            audit = __import__("tensorfvm.openfoam_history", fromlist=["convergence_audit"]).convergence_audit(case)
        except Exception as exc:
            audit = dict(numerically_converged=False, sufficient_history=False, reason=str(exc))
        audit["solver_completed"] = bool(re.search(r"^End\s*$", logfile.read_text(), re.M))
        write_json(case / f"convergence-audit-{end}.json", audit)
    audit.setdefault("physical_benchmark_passed", False)
    audit.setdefault("numerically_converged", False)
    write_json(case / "convergence-audit.json", audit)
    return audit


def _gzip_bytes(path: Path, chunks) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=9) as stream:
        for chunk in chunks:
            stream.write(chunk)


def _sanitize_log(data: bytes) -> bytes:
    text = data.decode("utf-8", "replace")
    text = re.sub(r"(?m)^(Case\s*:\s*).*$", r"\1<cluster-case>", text)
    text = re.sub(r"(?m)^(Host\s*:\s*).*$", r"\1x86-64 CPU cluster node", text)
    text = text.replace(str(ROOT), "<repo>").replace(str(Path.home()), "<home>")
    text = re.sub(r"/(?:[^\s/]+/)+jobs/[^\s/]+", "<cluster-job>", text)
    return text.encode()


def _solver_logs(case: Path):
    def key(path):
        if path.name == "log.foamRun":
            return (1, 0)
        match = re.search(r"before-(\d+)", path.name)
        return (0, int(match[1]) if match else -1)
    for path in sorted(case.glob("log.foamRun*"), key=key):
        yield _sanitize_log(path.read_bytes())


def _write_wall_evidence(path: Path, rows) -> dict:
    fields = ["face_id", "tri_id", "x0", "y0", "z0", "x1", "y1", "z1",
              "x2", "y2", "z2", "Cp", "yplus", "area_L2"]
    with gzip.open(path, "wt", newline="", compresslevel=9) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if path.stat().st_size > 3 * 1024 * 1024:
        raise RuntimeError(f"evidence exceeds 3 MB: {path}")


def extract_openfoam(case: Path, output: Path, variant: str, mesh: dict) -> dict:
    case, output = Path(case), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    audit = json.loads((case / "convergence-audit.json").read_text())
    write_json(output / "convergence-audit.json", audit)
    _gzip_bytes(output / "Log.gz", _solver_logs(case))
    if (output / "Log.gz").stat().st_size > 3 * 1024 * 1024:
        raise RuntimeError(f"Log.gz exceeds 3 MB: {output / 'Log.gz'}")
    iteration = int(audit.get("last_iteration", 0))
    final = case / str(iteration)
    if not (final / "p").is_file() or not (final / "yPlus").is_file():
        raise RuntimeError(f"no final p/yPlus fields for {variant} at iteration {iteration}")
    geom = patch_geometry(case, "hull")
    cp = 2 * boundary_scalar(final / "p", "hull", count=len(geom["ids"]), owners=geom["owner"])
    yplus = boundary_scalar(final / "yPlus", "hull", count=len(geom["ids"]), owners=geom["owner"])
    layers = boundary_scalar(case / "0/nSurfaceLayers", "hull", count=len(geom["ids"]), owners=geom["owner"])
    rows = []
    for local, (polygon, value, yp) in enumerate(zip(geom["polygons"], cp, yplus)):
        xyz = geom["points"][polygon]
        for tri_id in range(1, len(xyz) - 1):
            tri = xyz[[0, tri_id, tri_id + 1]]
            area = 0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
            row = dict(face_id=local, tri_id=tri_id - 1, Cp=float(value), yplus=float(yp), area_L2=float(area))
            for j, point in enumerate(tri):
                row.update({f"x{j}": float(point[0]), f"y{j}": float(point[1]), f"z{j}": float(point[2])})
            rows.append(row)
    _write_wall_evidence(output / "hull_wall.csv.gz", rows)
    summary = dict(
        variant=variant, iteration=iteration, hull_faces=len(geom["ids"]), hull_triangles=len(rows),
        yplus_min=float(yplus.min()), yplus_max=float(yplus.max()),
        yplus_area_weighted_mean=float(np.average(yplus, weights=geom["areas"])),
        area_fraction_yplus_gt_100=float(geom["areas"][yplus > 100].sum() / geom["areas"].sum()),
        area_fraction_six_layers=float(geom["areas"][layers == 6].sum() / geom["areas"].sum()),
        area_weighted_mean_layers=float(np.average(layers, weights=geom["areas"])),
        mesh=mesh, physical_validation_passed=False,
    )
    write_json(output / "yplus.json", summary)
    total = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
    if total > 3 * 1024 * 1024:
        raise RuntimeError(f"variant evidence exceeds 3 MB: {output} ({total} bytes)")
    summary["evidence_total_bytes"] = total
    write_json(output / "yplus.json", summary)
    if sum(path.stat().st_size for path in output.iterdir() if path.is_file()) > 3 * 1024 * 1024:
        raise RuntimeError(f"variant evidence exceeds 3 MB after metadata update: {output}")
    summary["evidence_total_bytes"] = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
    write_json(output / "yplus.json", summary)
    return summary


def merge_hull_trip_topology(source: Path, destination: Path) -> dict:
    """Merge hull+trip boundary labels only for the standalone single-wall importer."""
    source, destination = Path(source), Path(destination)
    target = destination / "constant/polyMesh"
    target.mkdir(parents=True, exist_ok=False)
    for name in ("points", "faces", "owner", "neighbour"):
        shutil.copyfile(source / "constant/polyMesh" / name, target / name)
    patches = read_boundary(source)
    selected = [item for item in patches if item["name"] in ("hull", "trip")]
    if len(selected) != 2:
        raise ValueError("expected hull and trip patches")
    start = min(item["startFace"] for item in selected)
    end = max(item["startFace"] + item["nFaces"] for item in selected)
    if end - start != sum(item["nFaces"] for item in selected):
        raise ValueError("hull and trip patches are not contiguous")
    entries = []
    inserted = False
    for item in patches:
        if item["name"] in ("hull", "trip"):
            if not inserted:
                entries.append(f"wall\n{{\n type wall;\n nFaces {end-start};\n startFace {start};\n}}")
                inserted = True
        else:
            entries.append(f"{item['name']}\n{{\n type {item['type']};\n nFaces {item['nFaces']};\n startFace {item['startFace']};\n}}")
    (target / "boundary").write_text(header("boundary", "polyBoundaryMesh", "constant/polyMesh") +
                                     f"{len(entries)}\n(\n" + "\n".join(entries) + "\n)\n")
    return dict(hull_start=next(item["startFace"] for item in selected if item["name"] == "hull"),
                hull_faces=next(item["nFaces"] for item in selected if item["name"] == "hull"),
                merged_wall_faces=end-start)


def _find_cxx() -> str:
    candidates = ["c++", "clang++", "g++-14", "g++-13", "g++-12", "g++-11", "g++-10", "g++"]
    for candidate in candidates:
        try:
            proc = subprocess.run([candidate, "--version"], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, timeout=10)
            if proc.returncode == 0:
                return candidate
        except Exception:
            pass
    raise RuntimeError("no working C++ compiler found for the standalone solver")


def run_standalone_case(topology_case: Path, work: Path, *, threads: int = 16,
                        max_iteration: int = 2000) -> tuple[Path, dict]:
    """Run the unmodified standalone executable at Re=12e6 via a scoped bootstrap."""
    from tensorfvm.standalone_audit import audit as standalone_audit
    work.mkdir(parents=True, exist_ok=True)
    parent = None
    final = None
    audit = dict(numerically_converged=False, reason="standalone not started")
    for steps in (1400, 1600, 1800, 2000):
        if steps > max_iteration:
            continue
        output = work / f"standalone-{steps}"
        bootstrap = work / f"bootstrap-{steps}.py"
        bootstrap.write_text(
            "import runpy,sys\n"
            f"sys.path.insert(0,{str(ROOT / 'src')!r})\n"
            "import tensorfvm.standalone_audit as sa\n"
            f"sa.RE={RE_L!r}\n"
            "_audit=sa.audit\n"
            "def audit12(*args,**kwargs):\n"
            f"    kwargs['reynolds']={RE_L!r}\n"
            "    return _audit(*args,**kwargs)\n"
            "sa.audit=audit12\n"
            f"sys.argv=[{str(ROOT / 'scripts/run_standalone_suboff.py')!r},'--output',{str(output)!r},\n"
            + ("'--resume'," + repr(str(parent)) if parent else "'--topology'," + repr(str(topology_case)))
            + f",'--steps',{str(steps)!r},'--threads',{str(threads)!r}]\n"
            + f"runpy.run_path({str(ROOT / 'scripts/run_standalone_suboff.py')!r},run_name='__main__')\n")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS=str(threads),
                   OPENBLAS_NUM_THREADS="1", CXX=_find_cxx(),
                   PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:" + os.environ.get("PATH", ""))
        logfile = work / f"standalone-{steps}.log"
        proc = run([sys.executable, str(bootstrap)], log=logfile, env=env, check=False)
        if proc.returncode not in (0, 2):
            raise RuntimeError(f"standalone failed; inspect {logfile}")
        final = output
        audit = standalone_audit(output / "mesh.grid", output / "solution", reynolds=RE_L, export_wall=True)
        audit.update(passed=bool(audit["numerically_converged"]), status="complete",
                     physical_validation_passed=False, Re_L=RE_L,
                     state_sha256=sha256(output / "solution/state.bin"),
                     history_sha256=sha256(output / "solution/history.csv"))
        write_json(output / "audit.json", audit)
        if audit["numerically_converged"]:
            break
        parent = output
    if final is None:
        raise RuntimeError("no standalone segment ran")
    return final, audit


def extract_standalone(run_dir: Path, topology_case: Path, output: Path, hull_map: dict) -> dict:
    from tensorfvm.standalone_mesh import PATCH, topology
    output.mkdir(parents=True, exist_ok=True)
    audit = json.loads((run_dir / "audit.json").read_text())
    write_json(output / "convergence-audit.json", audit)
    logs = sorted(run_dir.parent.glob("standalone-*.log"), key=lambda p: int(re.search(r"(\d+)\.log$", p.name)[1]))
    _gzip_bytes(output / "Log.gz", (_sanitize_log(path.read_bytes()) for path in logs))
    points, ids, offsets, owner, neighbour = topology(topology_case)
    wall = np.genfromtxt(run_dir / "solution/wall.csv.gz", delimiter=",", names=True)
    hull_ids = np.arange(hull_map["hull_start"], hull_map["hull_start"] + hull_map["hull_faces"])
    take = np.isin(wall["face"].astype(int), hull_ids)
    wall = wall[take]
    if len(wall) != len(hull_ids):
        raise RuntimeError("standalone wall export does not cover the OpenFOAM hull patch")
    rows = []
    for local, row in enumerate(wall):
        face = int(row["face"])
        polygon = points[ids[offsets[face]:offsets[face + 1]]]
        for tri_id in range(1, len(polygon) - 1):
            tri = polygon[[0, tri_id, tri_id + 1]]
            area = 0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
            item = dict(face_id=local, tri_id=tri_id - 1, Cp=float(row["Cp"]),
                        yplus=float(row["yPlus"]), area_L2=float(area))
            for j, point in enumerate(tri):
                item.update({f"x{j}": float(point[0]), f"y{j}": float(point[1]), f"z{j}": float(point[2])})
            rows.append(item)
    _write_wall_evidence(output / "hull_wall.csv.gz", rows)
    yp = wall["yPlus"]
    summary = dict(variant="standalone", iteration=int(audit["step"]), hull_faces=len(wall),
                   hull_triangles=len(rows), yplus_min=float(yp.min()), yplus_max=float(yp.max()),
                   yplus_area_weighted_mean=float(yp.mean()), Re_L=RE_L,
                   topology_note="hull and trip labels merged to the standalone solver's single wall patch; geometry and face order unchanged",
                   physical_validation_passed=False)
    write_json(output / "yplus.json", summary)
    total = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
    if total > 3 * 1024 * 1024:
        raise RuntimeError(f"variant evidence exceeds 3 MB: {output} ({total} bytes)")
    summary["evidence_total_bytes"] = total
    write_json(output / "yplus.json", summary)
    if sum(path.stat().st_size for path in output.iterdir() if path.is_file()) > 3 * 1024 * 1024:
        raise RuntimeError(f"variant evidence exceeds 3 MB after metadata update: {output}")
    summary["evidence_total_bytes"] = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
    write_json(output / "yplus.json", summary)
    return summary


def ensure_reference(work: Path) -> dict:
    """Retrieve the exact candidate CSV outside the repo and verify both hashes."""
    work.mkdir(parents=True, exist_ok=True)
    path = work / REFERENCE_NAME
    if not path.is_file() or sha256(path) != REFERENCE_SHA256:
        with urllib.request.urlopen(REFERENCE_URL, timeout=60) as response, path.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    checksum_file = ROOT / "docs/verification-suboff-reference/zenodo-CHECKSUMS.sha256"
    checksum_lines = checksum_file.read_text().splitlines()
    checksum_key = REFERENCE_NAME.split("__")[-1]
    expected = next(line.split()[0] for line in checksum_lines if checksum_key in line)
    if expected != REFERENCE_SHA256 or sha256(path) != expected:
        raise RuntimeError("candidate Cp CSV failed Zenodo CHECKSUMS verification")
    return dict(name=REFERENCE_NAME, sha256=expected, checksum_verified=True,
                source_url=REFERENCE_URL, source_doi="10.5281/zenodo.22692726",
                checkout_copy_present=(ROOT / "docs/verification-suboff-reference" / REFERENCE_NAME).is_file(),
                redistribution="derived taps.csv only; downloaded table left unchanged outside the repository")


def evidence_manifest(folder: Path) -> list[dict]:
    result = []
    for name in ("Log.gz", "convergence-audit.json", "hull_wall.csv.gz", "yplus.json"):
        path = folder / name
        if path.is_file():
            try:
                rel = path.relative_to(ROOT)
            except ValueError:
                rel = Path("docs/suboff_multisolver/evidence/cp_taps") / folder.name / name
            result.append(dict(path=str(rel), sha256=sha256(path), bytes=path.stat().st_size))
    return result


def _fmt(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def build_report(output: Path, taps_path: Path, mesh: dict, variants: dict,
                 standalone: dict, parity: dict | None, reference: dict) -> dict:
    taps = read_taps(taps_path)
    refs = np.array([tap["Cp_ref"] for tap in taps])
    norm_ref = float(np.linalg.norm(refs))
    uncertainty_bound = 0.015 * math.sqrt(len(taps)) / norm_ref
    discrepancies = [dict(tap_id=tap["tap_id"], x_L=tap["x_L"],
                          measured_minus_correction_minus_corrected=float(
                              tap["Cp_measured"] - tap["dCp_empty_tunnel"] - tap["Cp_ref"]))
                     for tap in taps
                     if abs(tap["Cp_measured"] - tap["dCp_empty_tunnel"] - tap["Cp_ref"]) > 1e-12]
    results = {}
    for name, info in variants.items():
        folder = output / "evidence/cp_taps" / name
        wall_path = folder / "hull_wall.csv.gz"
        if wall_path.is_file() and not info.get("extraction_error"):
            result = project_taps(read_hull_wall(wall_path), taps)
            result["evidence"] = evidence_manifest(folder)
            results[name] = result
        else:
            results[name] = dict(points=[], metrics=None, evidence=evidence_manifest(folder),
                                 status=info.get("status", "extraction_failed" if info.get("extraction_error") else "no_wall_evidence"),
                                 error=info.get("extraction_error"))
    standalone_result = None
    standalone_folder = output / "evidence/cp_taps/standalone"
    if (standalone_folder / "hull_wall.csv.gz").is_file():
        standalone_result = project_taps(read_hull_wall(standalone_folder / "hull_wall.csv.gz"), taps)
        standalone_result["evidence"] = evidence_manifest(standalone_folder)
    sensitivity = {}
    for name in ("T1", "T2"):
        if "T0" in results and name in results and results["T0"]["metrics"] and results[name]["metrics"]:
            sensitivity[f"{name}_minus_T0"] = compare_walls(
                read_hull_wall(output / "evidence/cp_taps/T0/hull_wall.csv.gz"),
                read_hull_wall(output / "evidence/cp_taps" / name / "hull_wall.csv.gz"), taps)
    converged = {name: bool(info.get("audit", {}).get("numerically_converged")) for name, info in variants.items()}
    trip_variant_ok = any(converged.get(name, False) and bool(results.get(name, {}).get("metrics"))
                          for name in ("T1", "T2"))
    complete = (converged.get("T0", False) and trip_variant_ok
                and bool(results.get("T0", {}).get("metrics"))
                and bool(standalone.get("audit", {}).get("numerically_converged"))
                and parity is not None and standalone_result is not None)
    status_word = "DONE" if complete else "HONEST-FAIL"
    title = ("SUBOFF AFF-1 Cp at the 19 experimental taps (Re=1.2e7, trip): "
             "OpenFOAM 12 vs TensorFVM standalone, reference qualification disclosed")
    sources = json.loads((ROOT / "docs/verification-openfoam-suboff/sources.json").read_text())
    openfoam_source = next(item for item in sources["sources"] if "openfoam12" in item.get("url", ""))
    environment = json.loads((ROOT / "docs/verification-openfoam-suboff/grid-study/environment.json").read_text())
    reproducibility = dict(
        hardware="x86-64 CPU cluster node", openfoam=environment["openfoam"], mpi=environment["mpi"],
        mpi_package_count=len(environment["packages"]),
        mpi_manifest_sha256=hashlib.sha256(json.dumps(
            [[item["filename"], item["sha256"]] for item in environment["packages"]],
            separators=(",", ":")).encode()).hexdigest(),
        runtime_manifest_sha256=hashlib.sha256(json.dumps(
            [[item["filename"], item["sha256"]] for item in RUNTIME_PACKAGES],
            separators=(",", ":")).encode()).hexdigest(),
        openfoam_package_url=openfoam_source["url"], openfoam_package_sha256=openfoam_source["sha256"],
        driver="python3 tools/suboff_multisolver/cp_taps_run.py --work <job-work> --output docs/suboff_multisolver --threads 16 --max-iteration 2000",
        openfoam_ranks=1, standalone_threads=16, max_iteration=2000,
        job_timeout_s=7200, evidence_file_limit_bytes=3*1024*1024,
        deterministic=True, random_seed=None,
        repetition_rationale="one deterministic steady RANS solution per variant; no random repetition, and model/form uncertainty is not statistically sampled",
        raw_data="compact hashable evidence listed below; large meshes/fields remain in the cluster job and are not redistributed")
    try:
        taps_rel = str(taps_path.relative_to(ROOT))
    except ValueError:
        taps_rel = str(taps_path)
    report = dict(
        schema_version=1, headline=f"{status_word} — {title}", reproducibility=reproducibility,
        status="numerical_diagnostics_complete_physical_validation_not_passed" if complete else "incomplete_numerical_diagnostics",
        physical_validation_passed=False, three_percent_gate_determinable=False,
        reference=dict(**reference, derived_taps_path=taps_rel,
                       derived_taps_sha256=sha256(taps_path), derived_taps_bytes=taps_path.stat().st_size,
                       qualification="secondary_candidate_with_known_correction_discrepancies",
                       primary_full_table_verified=False, n_taps=len(taps), Cp_ref_norm=norm_ref,
                       absolute_Cp_uncertainty_95=0.015, covariance_unknown=True,
                       conservative_norm_uncertainty_bound=uncertainty_bound,
                       correction_discrepancies=discrepancies,
                       claim_limit="All solver deviations are nominal only; the 3% gate cannot be decided under the disclosed reference uncertainty."),
        operating_conditions=dict(Re_L=RE_L, L=1.0, U=1.0, rho=1.0, nu=NU,
                                  trip_diameter_over_D=0.00125, trip_x_over_D=0.425,
                                  trip_source_doi="10.1017/jfm.2023.777",
                                  trip_x_L=TRIP_X_L, trip_diameter_L=TRIP_DIAMETER_L,
                                  pressure_normalization="Cp=(p-p_inf)/(0.5*rho*U_inf^2)=2p for the dimensionless kinematic pressure",
                                  pressure_offset_fitted=False),
        mesh=mesh, variants=variants, convergence=converged,
        tap_results=results, standalone=dict(**standalone, experimental_comparison=standalone_result),
        openfoam_sensitivity=sensitivity, parity_against_openfoam_T0=parity,
        conclusions=dict(
            nominal_deviations_only=True,
            physical_validation_passed=False,
            three_percent_gate_determinable=False,
            reason="Primary-table audit is incomplete and the conservative experimental norm uncertainty bound is 11.9643%; therefore no physical validation pass is claimed."),
    )
    write_json(output / "CP_TAPS.json", report)
    lines = [f"# {report['headline']}", "", "## Decision and reference qualification", "",
             "The decision supported by this study is whether the 19-tap Cp comparison is numerically reproducible across OpenFOAM 12 and the TensorFVM standalone solver. It is **not** a physical-validation pass.", "",
             f"The candidate CSV was verified against `zenodo-CHECKSUMS.sha256` with SHA256 `{reference['sha256']}`. The CSV is absent from this sparse checkout, so it was retrieved from Zenodo into the cluster work directory; the downloaded table was not modified or redistributed. The derived `cp_taps/taps.csv` preserves the listed `Cp_corrected` values and source line numbers (SHA256 `{sha256(taps_path)}`).", "",
             "The reference remains a secondary candidate: the complete primary table has not been audited. Three rows do not satisfy the declared correction equation:", "",
             "| tap | x/L | measured − correction − corrected |", "|---:|---:|---:|"]
    for item in discrepancies:
        lines.append(f"| {item['tap_id']} | {item['x_L']:.3f} | {item['measured_minus_correction_minus_corrected']:+.6g} |")
    lines += ["", f"For the 19 listed values, `||Cp_ref||₂ = {norm_ref:.6f}`. An absolute 0.015 uncertainty per tap gives the conservative bound `0.015*sqrt(19)/{norm_ref:.6f} = {100*uncertainty_bound:.4f}%`. Covariance is unknown. Consequently the 3% criterion is **not determinable** for physical accuracy; every deviation below is nominal.", "",
              "## Case, mesh, and methods", "",
              f"AFF-1 bare hull at zero incidence; `L=U=rho=1`, `nu={NU:.17g}`, `Re_L={RE_L:.0f}`. The trip band is split from the mother STL at `x/D=0.425`, diameter `0.00125D` (`x/L={TRIP_X_L:.9f}`, diameter/L={TRIP_DIAMETER_L:.9f}`).", "",
              f"The corrected-404k snappy parameters were retained: surface level 6, tail level 7, tip level 8, base scale 1, first layer 0.00018L, six hull layers, growth 1.15. The mother STL was split into hull/trip regions at the exact band limits. Because the open band is sub-cell, snappy emitted an empty trip region; a deterministic `createPatch` faceSet of whole hull faces intersecting those limits was therefore used, preserving the watertight mesh and its six layers. The generated mesh has {mesh['cells']:,} cells; hull/trip faces are {mesh['patches']['hull']}/{mesh['patches']['trip']}; the trip patch spans x/L={mesh['trip_patch_split']['trip_patch_x_extent_L'][0]:.9f}–{mesh['trip_patch_split']['trip_patch_x_extent_L'][1]:.9f}.", "",
              f"Mother-profile geometry check: `L/B={mesh['geometry_check']['L_over_B']:.6f}`, `B/L={mesh['geometry_check']['B_over_L']:.6f}`, `Cb={mesh['geometry_check']['Cb']:.6f}`. This verifies the implemented mother profile, not an independent certification against the original offset table.", "",
              "| patch | faces | area-weighted layers | area fraction with six layers |", "|---|---:|---:|---:|"]
    for patch in ("hull", "trip"):
        item = mesh["layers"][patch]
        lines.append(f"| {patch} | {item['faces']} | {item['area_weighted_mean_layers']:.4f} | {100*item['area_fraction_six_layers']:.4f}% |")
    lines += ["", "OpenFOAM uses Foundation 12 `foamRun/incompressibleFluid`. T0 is fully turbulent with ordinary wall functions on both hull and trip labels. T1 keeps the hull unchanged and fixes `nut`, `k`, and `omega` on the trip patch. The equivalent values are predeclared mixing-length/isotropic estimates, not fitted to the experimental taps:", "",
              "| quantity | value | basis |", "|---|---:|---|"]
    eq = variants.get("T1", {}).get("equivalent_values", equivalent_trip_values())
    lines += [f"| `u_tau` | {eq['u_tau']:.9g} | `sqrt(Cf/2)`, `Cf=0.0592/Re_x^0.2`, `Re_x={eq['Re_x']:.0f}` |",
              f"| trip `nut` | {eq['nut']:.9g} | `u_tau*d_trip`; m²/s, nondimensional L·U=1 |",
              f"| trip `k` | {eq['k']:.9g} | `1.5*u_tau²`; m²/s², nondimensional U²=1 |",
              f"| trip `omega` | {eq['omega']:.9g} | `u_tau²/nu`; 1/s, nondimensional U/L=1; avoids the fixed-nut/omega-wall-function cast conflict |", ""]
    t2 = variants.get("T2", {})
    t2_status = "converged" if converged.get("T2", False) else t2.get("status", "not_run")
    lines += [f"T2 status: **{t2_status}** — {t2.get('transition_treatment', '')}. T3 was optional and was not run.", "",
              "Each OpenFOAM run uses the unchanged project convergence audit: 200-step force range/drift limits, 20-step initial-residual limits, and local/global continuity limits. A run that does not meet them is marked unconverged.", "",
              "## Nominal Cp results", "",
              "| variant | converged | relative L2 | absolute RMSE | max abs ΔCp | max projection distance/L |", "|---|---:|---:|---:|---:|---:|"]
    for name in VARIANT_NAMES:
        if name not in results:
            continue
        item = results[name]
        metric = item["metrics"]
        if metric:
            lines.append(f"| {name} | {converged.get(name, False)} | {metric['relative_L2']:.6f} | {metric['absolute_RMSE']:.6f} | {metric['max_absolute_difference']:.6f} | {metric['max_projection_distance_L']:.3g} |")
        else:
            lines.append(f"| {name} | {converged.get(name, False)} | — | — | — | — |")
    if standalone_result and standalone_result["metrics"]:
        metric = standalone_result["metrics"]
        lines.append(f"| TensorFVM standalone | {standalone['audit']['numerically_converged']} | {metric['relative_L2']:.6f} | {metric['absolute_RMSE']:.6f} | {metric['max_absolute_difference']:.6f} | {metric['max_projection_distance_L']:.3g} |")
    lines += ["", "Per-point relative error is suppressed where `|Cp_ref| < 0.01`; absolute differences and all norm/RMSE terms are retained.", "",
              "| tap | x/L | Cp_ref | T0 Cp | T1 Cp | T2 Cp | standalone Cp | T0 Δ | T1 Δ | T2 Δ |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for index, tap in enumerate(taps):
        def value(name):
            points = results.get(name, {}).get("points", [])
            return points[index]["Cp_calc"] if len(points) == len(taps) else None
        stand = standalone_result["points"][index]["Cp_calc"] if standalone_result else None
        t0, t1, t2 = value("T0"), value("T1"), value("T2")
        lines.append(f"| {tap['tap_id']} | {tap['x_L']:.3f} | {tap['Cp_ref']:.6f} | {_fmt(t0)} | {_fmt(t1)} | {_fmt(t2)} | {_fmt(stand)} | {_fmt(None if t0 is None else t0-tap['Cp_ref'])} | {_fmt(None if t1 is None else t1-tap['Cp_ref'])} | {_fmt(None if t2 is None else t2-tap['Cp_ref'])} |")
    lines += ["", "## OpenFOAM trip sensitivity and standalone parity", ""]
    for name, item in sensitivity.items():
        lines += [f"OpenFOAM {name.replace('_minus_', '−')} at the 19 taps: relative L2 `{item['relative_L2']:.6f}`, absolute RMSE `{item['absolute_RMSE']:.6f}`, maximum absolute difference `{item['max_absolute_difference']:.6f}`.", ""]
    if parity:
        lines += [f"TensorFVM standalone minus OpenFOAM T0 at the same taps: relative L2 `{parity['relative_L2']:.6f}`, absolute RMSE `{parity['absolute_RMSE']:.6f}`, maximum absolute difference `{parity['max_absolute_difference']:.6f}`.", ""]
    lines += ["The standalone solver has no transition model. Its single wall patch is obtained by merging the OpenFOAM hull and trip labels without changing geometry or face order. Because the existing standalone entry point pins the drag-case Reynolds number, the driver uses a scoped bootstrap that sets `RE=12e6` and forces the audit to the same value; solver source and convergence criteria are unchanged. The existing `--reference` gate pins the drag-case Reynolds number and original mesh, so it is not used for this Re=12e6 trip-patch mesh; parity is computed independently from the exported wall data.", "",
              "## Evidence and limitations", "",
              f"Environment: {reproducibility['hardware']}; {reproducibility['openfoam']}; {reproducibility['mpi']}; OpenFOAM package SHA256 `{reproducibility['openfoam_package_sha256']}`. OpenFOAM runs are serial; the standalone solver uses 16 threads. The driver command and iteration cap are recorded in `CP_TAPS.json`.", "",
              "| variant | file | bytes | SHA256 |", "|---|---|---:|---|"]
    for name in (*VARIANT_NAMES, "standalone"):
        for item in results.get(name, {}).get("evidence", []) if name != "standalone" else (standalone_result or {}).get("evidence", []):
            lines.append(f"| {name} | `{item['path']}` | {item['bytes']} | `{item['sha256']}` |")
    lines += ["", "No experimental value was used to tune turbulence constants, boundary values, mesh, or tap positions. The pressure reference is the freestream/outlet zero and no Cp offset is fitted. The 19 upper-meridian taps exclude the nose and are not an entire-surface norm. Mesh, domain, inlet-turbulence, transition-model, and reference-qualification uncertainties remain.", "",
              "## Error decision", "",
              f"- Nominal relative L2 values are reported above; the strict numerical comparison threshold is 0.03.",
              f"- The conservative experimental norm uncertainty bound is {100*uncertainty_bound:.4f}%.",
              "- **Is physical error <3%? Not determinable from this reference.** `physical_validation_passed=false`; no validation pass is claimed.", ""]
    (output / "CP_TAPS.md").write_text("\n".join(lines))
    return report


def load_existing_variants(output: Path) -> dict:
    variants = {}
    for name in VARIANT_NAMES:
        folder = output / "evidence/cp_taps" / name
        audit_path = folder / "convergence-audit.json"
        if not audit_path.is_file():
            continue
        info = dict(audit=json.loads(audit_path.read_text()))
        if name == "T1":
            info.update(transition_treatment="explicit trip patch: fixedValue nut, k, and omega; hull unchanged",
                        equivalent_values=equivalent_trip_values())
        elif name == "T2":
            info.update(status="attempted", transition_treatment="kOmegaSSTLM with trip gammaInt fixedValue 1 and the required ReThetat field")
        else:
            info.update(transition_treatment="fully turbulent; no explicit trip physics")
        variants[name] = info
    return variants


def load_existing_mesh(output: Path) -> dict:
    path = output / "evidence/cp_taps/T0/yplus.json"
    if not path.is_file():
        raise RuntimeError("no T0 yplus.json mesh metadata")
    return json.loads(path.read_text())["mesh"]


def report_from_existing(output: Path, work: Path) -> dict:
    reference = ensure_reference(work)
    mesh = load_existing_mesh(output)
    variants = load_existing_variants(output)
    standalone_folder = output / "evidence/cp_taps/standalone"
    standalone = dict(audit=dict(numerically_converged=False, reason="not run"))
    parity = None
    if (standalone_folder / "convergence-audit.json").is_file():
        standalone["audit"] = json.loads((standalone_folder / "convergence-audit.json").read_text())
        if (standalone_folder / "yplus.json").is_file():
            standalone["wall_summary"] = json.loads((standalone_folder / "yplus.json").read_text())
        taps = read_taps(output / "cp_taps/taps.csv")
        if (output / "evidence/cp_taps/T0/hull_wall.csv.gz").is_file() and (standalone_folder / "hull_wall.csv.gz").is_file():
            parity = compare_walls(read_hull_wall(output / "evidence/cp_taps/T0/hull_wall.csv.gz"),
                                   read_hull_wall(standalone_folder / "hull_wall.csv.gz"), taps)
    return build_report(output, output / "cp_taps/taps.csv", mesh, variants, standalone, parity, reference)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path.cwd().parent / "cp_taps_work")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/suboff_multisolver")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--max-iteration", type=int, default=2000)
    parser.add_argument("--mode", choices=("all", "variant-only", "standalone-only", "report-only"), default="all")
    parser.add_argument("--variant", choices=VARIANT_NAMES)
    parser.add_argument("--skip-standalone", action="store_true", help="diagnostic only; final acceptance requires standalone")
    args = parser.parse_args()
    work, output = args.work.resolve(), args.output.resolve()
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "report-only":
        report = report_from_existing(output, work)
        print(json.dumps(dict(headline=report["headline"], convergence=report["convergence"]), indent=2))
        return 0 if report["status"].startswith("numerical_diagnostics_complete") else 2
    if args.mode == "variant-only" and not args.variant:
        parser.error("--variant is required with --mode variant-only")
    reference = ensure_reference(work)
    prefix = install_openfoam()
    wrapper = make_wrapper(work, prefix)
    base = work / "T0"
    if base.exists():
        raise RuntimeError(f"refusing to reuse work directory: {base}")
    split = prepare_case(base, wrapper)
    mesh = mesh_case(base, wrapper, split)
    if args.mode == "standalone-only":
        topology_case = work / "standalone-topology"
        hull_map = merge_hull_trip_topology(base, topology_case)
        run_dir, audit = run_standalone_case(topology_case, work / "standalone", threads=args.threads,
                                             max_iteration=args.max_iteration)
        standalone = dict(audit=audit, run_directory="cluster job work directory (not redistributed)", hull_mapping=hull_map)
        try:
            standalone["wall_summary"] = extract_standalone(
                run_dir, topology_case, output / "evidence/cp_taps/standalone", hull_map)
        except Exception as exc:
            standalone["extraction_error"] = str(exc)
            shutil.rmtree(output / "evidence/cp_taps/standalone", ignore_errors=True)
        report = report_from_existing(output, work)
        print(json.dumps(dict(headline=report["headline"], standalone_converged=audit.get("numerically_converged")), indent=2))
        return 0 if audit.get("numerically_converged") else 2
    variants = {}
    cases = {"T0": base}
    selected = [args.variant] if args.mode == "variant-only" else ["T0", "T1", "T2"]
    for name in selected:
        if name == "T0":
            continue
        case = work / name
        shutil.copytree(base, case)
        cases[name] = case
    for name, case in cases.items():
        variants[name] = modify_variant(case, name, prefix)
    runnable = [name for name in selected if name != "T2" or variants[name].get("status") == "attempted"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(runnable)) as pool:
        futures = {name: pool.submit(solve_case, cases[name], wrapper,
                                     max_iteration=args.max_iteration) for name in runnable}
        for name in runnable:
            variants[name]["audit"] = futures[name].result()
    if "T2" in selected and "T2" not in runnable:
        variants["T2"]["audit"] = dict(numerically_converged=False, reason=variants["T2"]["transition_treatment"])
    for name in runnable:
        try:
            variants[name]["wall_summary"] = extract_openfoam(
                cases[name], output / "evidence/cp_taps" / name, name, mesh)
        except Exception as exc:
            variants[name]["extraction_error"] = str(exc)
            shutil.rmtree(output / "evidence/cp_taps" / name, ignore_errors=True)
    if args.mode == "variant-only":
        print(json.dumps(dict(variant=args.variant, audit=variants[args.variant]["audit"]), indent=2))
        return 0 if variants[args.variant]["audit"].get("numerically_converged") else 2
    standalone = dict(audit=dict(numerically_converged=False, reason="not run"))
    parity = None
    if not args.skip_standalone:
        topology_case = work / "standalone-topology"
        hull_map = merge_hull_trip_topology(base, topology_case)
        try:
            run_dir, audit = run_standalone_case(topology_case, work / "standalone", threads=args.threads,
                                                 max_iteration=args.max_iteration)
            standalone = dict(audit=audit, run_directory="cluster job work directory (not redistributed)", hull_mapping=hull_map)
            standalone["wall_summary"] = extract_standalone(
                run_dir, topology_case, output / "evidence/cp_taps/standalone", hull_map)
            taps = read_taps(output / "cp_taps/taps.csv")
            parity = compare_walls(read_hull_wall(output / "evidence/cp_taps/T0/hull_wall.csv.gz"),
                                   read_hull_wall(output / "evidence/cp_taps/standalone/hull_wall.csv.gz"), taps)
        except Exception as exc:
            standalone["extraction_error"] = str(exc)
            shutil.rmtree(output / "evidence/cp_taps/standalone", ignore_errors=True)
    report = build_report(output, output / "cp_taps/taps.csv", mesh, variants, standalone, parity, reference)
    print(json.dumps(dict(headline=report["headline"], convergence=report["convergence"],
                          standalone_converged=standalone["audit"].get("numerically_converged"),
                          parity=parity, output=str(output)), indent=2))
    return 0 if report["status"].startswith("numerical_diagnostics_complete") else 2


if __name__ == "__main__":
    raise SystemExit(main())
