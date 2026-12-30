#!/usr/bin/env python3
"""Drive the OpenFOAM 12 SUBOFF AFF-1 production mesh, solve and field export.

This is a cluster-oriented orchestrator.  It deliberately delegates the actual
OpenFOAM utilities to the Foundation 12 user installation and reuses the
repository's audited continuation runner.  No convergence threshold is changed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import subprocess
import sys

import numpy as np
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "suboff_multisolver"))
import ref_fields_export as exporter  # noqa: E402
from tensorfvm.openfoam_history import convergence_audit  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _run(command, log: Path | None = None, *, env=None):
    print("+", " ".join(map(str, command)), flush=True)
    if log is None:
        subprocess.run(list(map(str, command)), check=True, env=env)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        subprocess.run(list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT,
                       check=True, env=env)


def _python_env():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    return env


def _patch_second_order(case: Path):
    path = case / "system" / "fvSchemes"
    text = path.read_text()
    replacements = {
        "div(phi,k) bounded Gauss upwind;": "div(phi,k) bounded Gauss limitedLinear 1;",
        "div(phi,omega) bounded Gauss upwind;": "div(phi,omega) bounded Gauss limitedLinear 1;",
        "div(phi,k) bounded Gauss linearUpwind grad(k);": "div(phi,k) bounded Gauss limitedLinear 1;",
        "div(phi,omega) bounded Gauss linearUpwind grad(omega);": "div(phi,omega) bounded Gauss limitedLinear 1;",
    }
    changed = {}
    for old, new in replacements.items():
        if old in text:
            text = text.replace(old, new)
            changed[old] = new
    if "div(phi,k) bounded Gauss limitedLinear 1;" not in text or "div(phi,omega) bounded Gauss limitedLinear 1;" not in text:
        raise ValueError(f"{path}: expected k/omega schemes not found")
    path.write_text(text)
    control_path = case / "system" / "controlDict"
    control = control_path.read_text()
    if not re.search(r"\bwallShearStress\s*\{", control):
        block = """    wallShearStress
    {
        type wallShearStress; libs (\"libfieldFunctionObjects.so\");
        patches (wall);
        executeControl writeTime;
        writeControl writeTime;
        log false;
    }
"""
        if "functions\n{\n" not in control:
            raise ValueError(f"{control_path}: functions block not found")
        control = control.replace("functions\n{\n", "functions\n{\n" + block, 1)
        control_path.write_text(control)
    record = dict(
        velocity="bounded Gauss linearUpwindV grad(U)",
        k="bounded Gauss limitedLinear 1",
        omega="bounded Gauss limitedLinear 1",
        order=2,
        replacements=changed,
    )
    (case / "second-order-schemes.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def prepare(args):
    case = args.case.resolve()
    if case.exists() and any(case.iterdir()):
        raise ValueError(f"{case}: prepare output must be empty")
    command = [sys.executable, str(ROOT / "scripts" / "prepare_openfoam_suboff_snappy.py"),
               "--output", str(case), "--surface-level", str(args.surface_level),
               "--tail-level", str(args.tail_level), "--tip-level", str(args.tip_level),
               "--base-scale", str(args.base_scale),
               "--first-layer-thickness", str(args.first_layer_thickness),
               "--iterations", str(args.iterations)]
    _run(command, env=_python_env())
    schemes = _patch_second_order(case)
    mesh_controls = None
    if args.max_global_cells is not None:
        snappy = case / "system" / "snappyHexMeshDict"
        text = snappy.read_text()
        text = re.sub(r"maxLocalCells\s+\d+", f"maxLocalCells {args.max_global_cells}", text)
        text = re.sub(r"maxGlobalCells\s+\d+", f"maxGlobalCells {args.max_global_cells}", text)
        text = re.sub(r"nCellsBetweenLevels\s+\d+", f"nCellsBetweenLevels {args.cells_between_levels}", text)
        snappy.write_text(text)
        background = case / "system" / "backgroundRefinementDict"
        background_text = background.read_text()
        background_text = re.sub(r"maxLocalCells\s+\d+", f"maxLocalCells {args.max_global_cells}", background_text)
        background_text = re.sub(r"maxGlobalCells\s+\d+", f"maxGlobalCells {args.max_global_cells}", background_text)
        background_text = re.sub(r"nCellsBetweenLevels\s+\d+", f"nCellsBetweenLevels {args.cells_between_levels}", background_text)
        background.write_text(background_text)
        mesh_controls = dict(maxGlobalCells=args.max_global_cells,
                             maxLocalCells=args.max_global_cells,
                             nCellsBetweenLevels=args.cells_between_levels)
        if args.compact_refinement_boxes:
            tail_box = dict(min=(0.87, -0.032, -0.032), max=(1.0, 0.032, 0.032))
            tip_box = dict(min=(0.99, -0.008, -0.008), max=(1.005, 0.008, 0.008))
            for dict_path in (snappy, background):
                dict_text = dict_path.read_text()
                dict_text = re.sub(
                    r"tailBox\s*\{\s*type\s+searchableBox;\s*min\s*\([^)]*\);\s*max\s*\([^)]*\);\s*\}",
                    "tailBox { type searchableBox; min (0.87 -0.032 -0.032); max (1.0 0.032 0.032); }",
                    dict_text)
                dict_text = re.sub(
                    r"tipBox\s*\{\s*type\s+searchableBox;\s*min\s*\([^)]*\);\s*max\s*\([^)]*\);\s*\}",
                    "tipBox { type searchableBox; min (0.99 -0.008 -0.008); max (1.005 0.008 0.008); }",
                    dict_text)
                dict_path.write_text(dict_text)
            mesh_controls["compact_refinement_boxes"] = dict(tailBox=tail_box, tipBox=tip_box)
        (case / "mesh-controls.json").write_text(json.dumps(mesh_controls, indent=2) + "\n")
    print(json.dumps(dict(case=str(case), schemes=schemes, mesh_controls=mesh_controls,
                          background_cells=__import__("math").prod(
                              round(n * args.base_scale) for n in (28, 20, 12))), indent=2))


def _parse_check_mesh(case: Path):
    text = (case / "log.checkMesh").read_text()
    cells = re.search(r"^\s*cells:\s*(\d+)", text, re.M)
    nonorth = re.search(r"non-orthogonality Max:\s*(\S+)", text)
    skew = re.search(r"Max skewness\s*=\s*(\S+)", text)
    if not cells or not nonorth or not skew:
        raise ValueError("log.checkMesh: required mesh statistics not found")
    return dict(cells=int(cells.group(1)), max_nonorthogonality_deg=float(nonorth.group(1)),
                max_skewness=float(skew.group(1)), standard_mesh_ok="Mesh OK." in text and "Failed " not in text)


def _wall_layers(case: Path):
    folder = case / "constant" / "polyMesh"
    points = exporter._read_points(folder / "points")
    offsets, labels = exporter._read_faces(folder / "faces")
    patches = exporter._read_boundary(folder / "boundary")
    patch = patches["wall"]
    start, count = patch["startFace"], patch["nFaces"]
    wall_offsets = offsets[start:start + count + 1] - offsets[start]
    wall_labels = labels[offsets[start]:offsets[start + count]]
    centers, area_vectors = exporter._face_geometry(points, wall_offsets, wall_labels)
    areas = np.linalg.norm(area_vectors, axis=1)
    layer_path = case / "0" / "nSurfaceLayers"
    if not layer_path.is_file():
        raise ValueError(f"{layer_path}: snappy layer field not found")
    layers = exporter._read_patch_scalar(layer_path, "wall", count)
    return centers, areas, layers


def mesh(args):
    case = args.case.resolve()
    wrapper = args.foam_wrapper
    _run([wrapper, "blockMesh", "-case", str(case)], case / "log.blockMesh")
    _run([wrapper, "snappyHexMesh", "-case", str(case), "-dict",
          str(case / "system" / "backgroundRefinementDict"), "-overwrite"],
         case / "log.backgroundRefinement")
    _run([wrapper, "snappyHexMesh", "-case", str(case), "-overwrite"], case / "log.snappyHexMesh")
    _run([wrapper, "checkMesh", "-case", str(case)], case / "log.checkMesh")
    _run([wrapper, "checkMesh", "-case", str(case), "-allTopology", "-allGeometry"],
         case / "log.checkMesh.extended")
    quality = _parse_check_mesh(case)
    centers, areas, layers = _wall_layers(case)
    zero = layers == 0
    incomplete = layers < 6
    coverage = dict(
        **quality,
        wall_faces=int(layers.size),
        wall_surface_area_L2=float(areas.sum()),
        area_fraction_with_layers=float(areas[layers > 0].sum() / areas.sum()),
        area_fraction_six_layers=float(areas[layers == 6].sum() / areas.sum()),
        face_layer_histogram={str(int(v)): int(n) for v, n in zip(*np.unique(layers, return_counts=True))},
        zero_layer_faces=int(zero.sum()),
        zero_layer_area_fraction=float(areas[zero].sum() / areas.sum()),
        zero_layer_centres_min_L=centers[zero].min(0).tolist() if zero.any() else None,
        zero_layer_centres_max_L=centers[zero].max(0).tolist() if zero.any() else None,
        zero_layer_centres_mean_L=centers[zero].mean(0).tolist() if zero.any() else None,
        incomplete_layer_faces=int(incomplete.sum()),
        incomplete_layer_area_fraction=float(areas[incomplete].sum() / areas.sum()),
        mesh_sha256=exporter._mesh_sha256(case),
        physical_benchmark_passed=False,
    )
    (case / "layer-coverage.json").write_text(json.dumps(coverage, indent=2, allow_nan=False) + "\n")
    gates = dict(
        cells_3_to_5_million=3_000_000 <= quality["cells"] <= 5_000_000,
        standard_mesh_ok=quality["standard_mesh_ok"],
        six_layer_area_at_least_99_9_percent=coverage["area_fraction_six_layers"] >= 0.999,
        max_nonorthogonality_at_most_70_deg=quality["max_nonorthogonality_deg"] <= 70.0,
    )
    if args.allow_small:
        gates = {key: value for key, value in gates.items() if key == "standard_mesh_ok"}
    coverage["gates"] = gates
    (case / "layer-coverage.json").write_text(json.dumps(coverage, indent=2, allow_nan=False) + "\n")
    print(json.dumps(coverage, indent=2, allow_nan=False))
    if not all(gates.values()):
        raise SystemExit("production mesh gate failed; evidence preserved")


def _cpu_set(ranks: int) -> str:
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < ranks:
        raise ValueError(f"requested {ranks} ranks but only {len(allowed)} CPUs are available")
    selected = allowed[:ranks]
    if selected == list(range(selected[0], selected[-1] + 1)):
        return f"{selected[0]}-{selected[-1]}"
    return ",".join(map(str, selected))


def solve(args):
    case = args.case.resolve()
    wrapper = args.foam_wrapper
    _patch_second_order(case)
    if args.source_case:
        source = args.source_case.resolve()
        source_audit = json.loads((source / "convergence-audit.json").read_text())
        if not source_audit.get("numerically_converged"):
            raise ValueError(f"{source}: initial-field source is not numerically converged")
        _run([wrapper, "mapFields", "-sourceTime", str(args.source_time), "-consistent",
              "-mapMethod", "interpolate", str(source), "-case", str(case)], case / "log.mapFields")
        binding = {name: _sha256(source / str(args.source_time) / name)
                   for name in ("U", "p", "k", "omega", "nut", "phi")}
        source_label = str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else source.name
        case_label = str(case.relative_to(ROOT)) if case.is_relative_to(ROOT) else case.name
        (case / "initialization-map.json").write_text(json.dumps(dict(
            source=source_label, source_time=args.source_time,
            command=f"mapFields -sourceTime {args.source_time} -consistent -mapMethod interpolate {source_label} -case {case_label}",
            source_field_sha256=binding, changed_physical_parameters=False,
            physical_benchmark_passed=False), indent=2) + "\n")
    ranks = args.ranks
    (case / "system" / "decomposeParDict").write_text(
        "FoamFile { version 2; format ascii; class dictionary; object decomposeParDict; }\n"
        + f"numberOfSubdomains {ranks};\nmethod scotch;\n")
    if not (case / "processor0").exists():
        _run([wrapper, "decomposePar", "-case", str(case), "-time", "0"], case / "log.decomposePar")
    cpu_set = _cpu_set(ranks)
    while True:
        checkpoints = sorted(int(p.name) for p in (case / "processor0").iterdir()
                             if p.is_dir() and p.name.isdigit() and (p / "U").is_file())
        start = checkpoints[-1]
        try:
            audit = convergence_audit(case)
        except ValueError:
            audit = {"numerically_converged": False}
        if audit["numerically_converged"] or start >= args.max_iteration:
            break
        end = min(start + args.block, args.max_iteration)
        command = [sys.executable, str(ROOT / "scripts" / "run_openfoam_parallel.py"),
                   "--case", str(case), "--foam-wrapper", wrapper, "--ranks", str(ranks),
                   "--cpu-set", cpu_set, "--block", str(args.block),
                   "--max-iteration", str(end)]
        before = __import__("time").monotonic()
        result = subprocess.run(command, env=_python_env())
        wall_seconds = __import__("time").monotonic() - before
        stage_path = case / "continuation-stages.json"
        stages = json.loads(stage_path.read_text())
        matching = [stage for stage in stages if stage["start"] == start and stage["end"] == end]
        if not matching:
            raise RuntimeError(f"continuation stage {start}->{end} was not recorded")
        matching[-1]["wall_clock_seconds"] = wall_seconds
        matching[-1]["finished_utc"] = datetime.now(timezone.utc).isoformat()
        stage_path.write_text(json.dumps(stages, indent=2) + "\n")
        segment_audit = case / f"convergence-audit-{end}.json"
        checkpoint_ok = all((case / f"processor{rank}" / str(end) / field).is_file()
                            for rank in range(ranks) for field in ("U", "p", "k", "omega", "nut", "phi"))
        if not segment_audit.is_file() or not checkpoint_ok:
            raise SystemExit(result.returncode or 1)
        if result.returncode and not json.loads(segment_audit.read_text()).get("numerically_converged"):
            # The archived runner uses a non-zero exit for an honest iteration
            # limit.  A complete checkpoint plus audit is the continuation contract.
            continue
        if result.returncode:
            raise SystemExit(result.returncode)
    if not json.loads((case / "convergence-audit.json").read_text()).get("numerically_converged"):
        raise SystemExit("iteration limit reached without numerical convergence; audit saved")
    if not args.keep_processors:
        for processor in case.glob("processor[0-9]*"):
            if processor.is_dir():
                shutil.rmtree(processor)


def _grid_study_rows():
    text = (ROOT / "docs" / "verification-openfoam-suboff" / "grid-study" / "README.md").read_text()
    labels = {"原网格": "original-382k", "尾端修正粗网格": "corrected-404k",
              "中网格": "medium-836k", "细网格": "fine-1380k"}
    rows = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [v.strip() for v in line.strip().strip("|").split("|")]
        if len(cells) >= 7 and cells[0] in labels and cells[1].replace(",", "").isdigit():
            rows.append(dict(label=labels[cells[0]], cells=int(cells[1].replace(",", "")),
                             iteration=int(cells[2]), cd=float(cells[3]),
                             reference_deviation_percent=float(cells[4].rstrip("%")),
                             cd_pressure=float(cells[5]), cd_viscous=float(cells[6])))
    if len(rows) != 4:
        raise ValueError("could not parse the four archived grid-study rows")
    return rows


def _aref_from_case(case: Path) -> float:
    text = (case / "system" / "controlDict").read_text()
    match = re.search(r"\bAref\s+([\d.eE+-]+)\s*;", text)
    if not match:
        raise ValueError("system/controlDict: forceCoeffs Aref not found")
    value = float(match.group(1))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("system/controlDict: invalid Aref")
    return value


def _yplus_summary(case: Path, time: int, hull_path: Path):
    hull = np.loadtxt(hull_path, delimiter=",", skiprows=1)
    centers, areas, layers = _wall_layers(case)
    yp = hull[:, 4]
    zero = layers == 0
    six = layers == 6
    return dict(
        minimum=float(yp.min()), area_weighted_mean=float(np.average(yp, weights=areas)),
        maximum=float(yp.max()), area_fraction_gt_100=float(areas[yp > 100].sum() / areas.sum()),
        maximum_on_zero_layer_faces=float(yp[zero].max()) if zero.any() else None,
        maximum_on_six_layer_faces=float(yp[six].max()) if six.any() else None,
        zero_layer_faces=int(zero.sum()),
        source=hull_path.name,
    )


def _archive_evidence(case: Path, evidence: Path, time: int):
    evidence.mkdir(parents=True, exist_ok=True)
    for path in sorted(case.glob("log.*")):
        if path.is_file():
            with gzip.open(evidence / ("Log." + path.name + ".gz"), "wb") as stream:
                stream.write(path.read_bytes())
    shutil.copy2(case / "log.checkMesh", evidence / "checkMesh.txt")
    for path in sorted(case.glob("convergence-audit*.json")):
        shutil.copy2(path, evidence / path.name)
    for name in ("layer-coverage.json", "continuation-stages.json", "initialization-map.json",
                 "second-order-schemes.json", "provenance.json", "mesh-controls.json"):
        path = case / name
        if path.is_file():
            shutil.copy2(path, evidence / name)
    yp_files = sorted((case / "postProcessing" / "yPlus").glob("*/yPlus.dat"),
                      key=lambda p: float(p.parent.name))
    if yp_files:
        with gzip.open(evidence / "Log.yPlus.dat.gz", "wb") as stream:
            stream.write(yp_files[-1].read_bytes())


def export(args):
    case = args.case.resolve()
    docs = args.docs.resolve()
    ref = docs / "ref_fields"
    evidence = docs / "evidence" / "of12_prod"
    summary = exporter.export_fields(case, ref)
    metadata = dict(
        solver="OpenFOAM Foundation 12 foamRun/incompressibleFluid; SST k-omega; SIMPLE consistent yes",
        convection="U bounded Gauss linearUpwindV grad(U); k/omega bounded Gauss limitedLinear 1 (second order)",
        convergence_audit="evidence/of12_prod/convergence-audit.json",
        stages="evidence/of12_prod/continuation-stages.json",
    )
    exporter.write_readme(ref, summary, metadata)
    _archive_evidence(case, evidence, summary["time"])
    audit = json.loads((case / "convergence-audit.json").read_text())
    if not audit.get("numerically_converged"):
        raise SystemExit("refusing to publish a converged production summary: audit is not converged")
    layers = json.loads((case / "layer-coverage.json").read_text())
    if not all(layers.get("gates", {}).values()):
        raise SystemExit("refusing to publish a converged production summary: mesh gates failed")
    yplus = _yplus_summary(case, summary["time"], ref / "hull_cp_table.csv.gz")
    (evidence / "yplus.json").write_text(json.dumps(yplus, indent=2, allow_nan=False) + "\n")
    benchmark = json.loads((ROOT / "benchmarks" / "suboff_aff1_validation.json").read_text())
    reference_cd = float(benchmark["cases"][0]["reference"]["Cd_derived"])
    windows = audit["force_windows"]
    force_to_coefficient = 2.0 / _aref_from_case(case)
    production = dict(
        label="OF12-production", cells=summary["cells"], iteration=int(audit["last_iteration"]),
        cd=windows["cd"]["mean"], cd_pressure=windows["pressure_drag"]["mean"] * force_to_coefficient,
        cd_viscous=windows["viscous_drag"]["mean"] * force_to_coefficient,
        reference_deviation_percent=abs(windows["cd"]["mean"] / reference_cd - 1.0) * 100.0,
        numerically_converged=True, physical_benchmark_passed=False,
    )
    grids = _grid_study_rows() + [production]
    for previous, current in zip(grids, grids[1:]):
        current["total_cd_change_from_previous_percent"] = (current["cd"] / previous["cd"] - 1.0) * 100.0
        current["pressure_cd_change_from_previous_percent"] = (current["cd_pressure"] / previous["cd_pressure"] - 1.0) * 100.0
        current["viscous_cd_change_from_previous_percent"] = (current["cd_viscous"] / previous["cd_viscous"] - 1.0) * 100.0
    monotonic = {name: all(np.diff([row[name] for row in grids]) < 0) or all(np.diff([row[name] for row in grids]) > 0)
                 for name in ("cd", "cd_pressure", "cd_viscous")}
    result = dict(
        schema_version=1,
        title="OpenFOAM 12 SUBOFF AFF-1 production mesh converged reference with exported field dataset",
        generated_utc=datetime.now(timezone.utc).isoformat(),
        status="DONE" if audit["numerically_converged"] else "HONEST-FAIL",
        solver=dict(name="OpenFOAM Foundation 12", application="foamRun", solver="incompressibleFluid",
                    turbulence_model="kOmegaSST", pressure_velocity_coupling="SIMPLE consistent yes",
                    convection=metadata["convection"], ranks=json.loads((case / "continuation-stages.json").read_text())[-1]["ranks"]
                    if (case / "continuation-stages.json").is_file() else None),
        mesh=layers,
        mesh_configuration=json.loads((case / "provenance.json").read_text()),
        mesh_controls=json.loads((case / "mesh-controls.json").read_text()) if (case / "mesh-controls.json").is_file() else None,
        numerical_schemes=json.loads((case / "second-order-schemes.json").read_text()),
        convergence=audit,
        drag=production,
        reference=dict(cd=reference_cd, source="benchmarks/suboff_aff1_validation.json",
                       experimental_uncertainty=None, physical_validation_passed=False),
        yplus=yplus,
        grid_trend=dict(grids=grids, monotonic=monotonic,
                        richardson_gci="unavailable: engineering refinement family is non-uniform and the production scheme changed to second order; no formal observed order or GCI is claimed"),
        field_dataset=summary,
        evidence={path.name: dict(bytes=path.stat().st_size, sha256=_sha256(path))
                  for path in sorted(evidence.iterdir()) if path.is_file()},
        physical_benchmark_passed=False,
    )
    (docs / "OF12_PROD.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = [
        "# OpenFOAM 12 SUBOFF AFF-1 production reference",
        "",
        f"Status: **{result['status']}** — numerical convergence only; `physical_benchmark_passed=false`.",
        "",
        "## 1. Case and mesh",
        "",
        f"- Cells: {summary['cells']:,}; wall faces: {layers['wall_faces']:,}.",
        f"- Standard `checkMesh`: {layers['standard_mesh_ok']}; maximum non-orthogonality: {layers['max_nonorthogonality_deg']:.6g} deg; maximum skewness: {layers['max_skewness']:.6g}.",
        f"- Area with six layers: {100 * layers['area_fraction_six_layers']:.6f}%; zero-layer faces: {layers['zero_layer_faces']} ({100 * layers['zero_layer_area_fraction']:.8f}% area).",
        f"- Zero-layer centre range: {layers['zero_layer_centres_min_L']} to {layers['zero_layer_centres_max_L']}; mean {layers['zero_layer_centres_mean_L']}.",
        f"- Surface level 7, tail level 8, tip level 9, six requested layers; mesh controls: {result['mesh_controls']}.",
        "",
        "## 2. Method",
        "",
        "Foundation 12 `foamRun/incompressibleFluid`, SST k-omega, `SIMPLE { consistent yes; }`. "
        "U uses `bounded Gauss linearUpwindV grad(U)`; k and omega use "
        "second-order `bounded Gauss limitedLinear 1` for both k and omega. "
        "Initial fields were mapped with `mapFields -consistent -mapMethod interpolate` from the independently converged 404k case. "
        "The archived convergence gates were not weakened.",
        "",
        "## 3. Converged drag and grid trend",
        "",
        "| Grid | Cells | Iteration | Total Cd | Pressure Cd | Viscous Cd | Deviation from Cd_ref |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in grids:
        lines.append(f"| {row['label']} | {row['cells']:,} | {row['iteration']} | {row['cd']:.9f} | {row['cd_pressure']:.9f} | {row['cd_viscous']:.9f} | {row['reference_deviation_percent']:.4f}% |")
    lines += [
        "",
        f"Monotonicity: `{json.dumps(monotonic, sort_keys=True)}`. Richardson/GCI: {result['grid_trend']['richardson_gci']}.",
        "",
        "## 4. Wall resolution",
        "",
        f"y+ min/area-mean/max = {yplus['minimum']:.6g} / {yplus['area_weighted_mean']:.6g} / {yplus['maximum']:.6g}; area y+>100 = {100 * yplus['area_fraction_gt_100']:.8f}%; max on zero-layer faces = {yplus['maximum_on_zero_layer_faces']}; max on six-layer faces = {yplus['maximum_on_six_layer_faces']}.",
        "",
        "## 5. Reference field dataset",
        "",
        f"Four gzip CSV files plus `README.md` are in `ref_fields/`; total compressed CSV bytes {summary['total_bytes']:,} < 15 MiB. "
        "See `ref_fields/README.md` for coordinates, nondimensionalization, sampling error and SHA-256 values.",
        "",
        "## 6. Limitations and error decision",
        "",
        f"Total Cd differs from the provisional Cd_ref by {production['reference_deviation_percent']:.4f}%, which is {'<3%' if production['reference_deviation_percent'] < 3 else '>=3%'}. "
        "The experimental uncertainty is not established and the Cp reference is not工况-matched; therefore this is not a physical-validation pass. "
        "The mother-profile STL is shared with the archived grid study and is not independently certified against the original SUBOFF offset table. "
        f"Cf source is `{summary['hull']['cf_source']}`; centreplane and wake values retain the sampling error stated in the dataset README.",
        "",
    ]
    (docs / "OF12_PROD.md").write_text("\n".join(lines))
    print(json.dumps(dict(status=result["status"], cells=summary["cells"], cd=production["cd"],
                          deviation_percent=production["reference_deviation_percent"],
                          total_field_bytes=summary["total_bytes"]), indent=2))


def _patch_openfoam_bashrc(prefix: Path):
    bashrc = prefix / "opt" / "openfoam12" / "etc" / "bashrc"
    if not bashrc.is_file():
        return
    text = bashrc.read_text()
    installed = f"export FOAM_INST_DIR={shlex.quote(str(prefix / 'opt'))}"
    text = text.replace("export FOAM_INST_DIR=/opt", installed)
    bashrc.write_text(text)


def install_openfoam(args):
    import urllib.request
    prefix = args.prefix.expanduser().resolve()
    binary = prefix / "opt" / "openfoam12" / "bin" / "foamRun"
    marker = prefix / ".tensorfvm-of12-complete"
    if binary.is_file():
        _patch_openfoam_bashrc(prefix)
    marker_ok = False
    if marker.is_file():
        try:
            marker_ok = (json.loads(marker.read_text()).get("dependency_count", 0) >= 19
                         and (prefix / "usr" / "bin" / "mpicc").exists())
        except (ValueError, OSError):
            marker_ok = False
    if binary.is_file() and marker_ok:
        print(json.dumps(dict(installed=True, prefix=str(prefix), binary=str(binary))))
        return
    lock = prefix.parent / (prefix.name + ".lock")
    try:
        lock.mkdir()
    except FileExistsError:
        while not (binary.is_file() and marker.is_file()):
            import time
            time.sleep(10)
        print(json.dumps(dict(installed=True, prefix=str(prefix), binary=str(binary), reused=True)))
        return
    try:
        sources = json.loads((ROOT / "docs" / "verification-openfoam-suboff" / "sources.json").read_text())
        source = next(s for s in sources["sources"] if "openfoam12_" in s["url"])
        work = prefix.parent / (prefix.name + "-download")
        work.mkdir(parents=True, exist_ok=True)
        deb = work / Path(source["url"]).name
        staged_deb = ROOT / "artifacts" / "runs" / deb.name
        if staged_deb.is_file():
            shutil.copy2(staged_deb, deb)
        else:
            urllib.request.urlretrieve(source["url"], deb)
        digest = _sha256(deb)
        if digest != source["sha256"]:
            raise ValueError(f"OpenFOAM deb SHA-256 mismatch: {digest}")
        prefix.mkdir(parents=True, exist_ok=True)
        _run(["dpkg-deb", "-x", str(deb), str(prefix)])
        _patch_openfoam_bashrc(prefix)
        packages = json.loads((ROOT / "docs" / "verification-openfoam-suboff" / "grid-study" / "environment.json").read_text())["packages"]
        packages += [
            dict(filename="libevent-core-2.1-7t64_2.1.12-stable-9ubuntu2_amd64.deb",
                 sha256="3da51e864e4067779a2ba3a87daf5e4d8030c0aaa6291a1ce12483d4f73bf752"),
            dict(filename="libopenmpi-dev_4.1.6-7ubuntu2_amd64.deb",
                 sha256="0468721220ae0ec0969f12c41092a4dc370dbf2d14cbdb8b02aa43888f845acc"),
        ]
        for package in packages:
            local = ROOT / "artifacts" / "runs" / "of12_debs" / package["filename"]
            if not local.is_file():
                raise FileNotFoundError(f"staged OpenFOAM dependency missing: {local}")
            if _sha256(local) != package["sha256"]:
                raise ValueError(f"dependency SHA-256 mismatch: {local}")
            _run(["dpkg-deb", "-x", str(local), str(prefix)])
        for name in ("mpicc", "mpicxx", "mpic++", "mpirun", "mpiexec", "mpifort", "mpif90", "mpif77"):
            link = prefix / "usr" / "bin" / name
            target = prefix / "usr" / "bin" / (name + ".openmpi")
            if target.is_file() and not link.exists():
                link.symlink_to(target.name)
        marker.write_text(json.dumps(dict(openfoam_sha256=source["sha256"],
                                          dependency_count=len(packages))) + "\n")
    finally:
        lock.rmdir()


def make_wrapper(args):
    wrapper = args.output.resolve()
    prefix = args.prefix.expanduser().resolve()
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    wrapper.write_text(
        "#!/bin/bash\n"
        + f"root='{prefix}'\n"
        + "export OPAL_PREFIX=\"$root/usr\"\n"
        + "export PMIX_INSTALL_PREFIX=\"$root/usr\"\n"
        + "export PATH=\"$root/usr/bin:$PATH\"\n"
        + "export LD_LIBRARY_PATH=\"$root/usr/lib/x86_64-linux-gnu:$root/usr/lib/x86_64-linux-gnu/pmix2/lib:${LD_LIBRARY_PATH:-}\"\n"
        + "export OMPI_MCA_mca_base_component_path=\"$root/usr/lib/x86_64-linux-gnu/openmpi/lib/openmpi3\"\n"
        + "export PMIX_MCA_mca_base_component_path=\"$root/usr/lib/x86_64-linux-gnu/pmix2/lib/pmix\"\n"
        + "export OMPI_ALLOW_RUN_AS_ROOT=1\n"
        + "export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1\n"
        + f"source \"$root/opt/openfoam12/etc/bashrc\" WM_MPLIB={args.mplib}\n"
        + "if [ \"${1:-}\" = \"mpirun\" ]; then\n"
        + "  shift\n  args=()\n  while [ \"$#\" -gt 0 ]; do\n"
        + "    if [ \"$1\" = \"--bind-to\" ] && [ \"${2:-}\" = \"core\" ]; then\n"
        + f"      args+=(--bind-to {args.bind_to}); shift 2\n"
        + "    else args+=(\"$1\"); shift; fi\n  done\n"
        + "  exec mpirun \"${args[@]}\"\nfi\n"
        + "exec \"$@\"\n")
    wrapper.chmod(0o755)
    print(wrapper)


def cluster_submit(args):
    command = [sys.executable, str(Path("/root/tp-agent/cluster/cluster_queue.py")), "submit",
               "--repo", args.repo, "--ref", args.ref, "--cmd", args.remote_command,
               "--cores", str(args.cores), "--timeout", str(args.timeout), "--arch", "x86_64"]
    if args.stage_dir:
        command += ["--stage-dir", str(args.stage_dir.resolve())]
    _run(command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--surface-level", type=int, default=7)
    p.add_argument("--tail-level", type=int, default=8)
    p.add_argument("--tip-level", type=int, default=9)
    p.add_argument("--base-scale", type=float, default=1.65)
    p.add_argument("--first-layer-thickness", type=float, default=0.00018)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--max-global-cells", type=int)
    p.add_argument("--cells-between-levels", type=int, default=1)
    p.add_argument("--compact-refinement-boxes", action="store_true")
    p.set_defaults(func=prepare)

    p = sub.add_parser("mesh")
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--foam-wrapper", required=True)
    p.add_argument("--allow-small", action="store_true", help="initialization mesh: only standard checkMesh gate")
    p.set_defaults(func=mesh)

    p = sub.add_parser("solve")
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--foam-wrapper", required=True)
    p.add_argument("--ranks", type=int, required=True)
    p.add_argument("--block", type=int, default=200)
    p.add_argument("--max-iteration", type=int, default=2000)
    p.add_argument("--source-case", type=Path)
    p.add_argument("--source-time", type=int, default=600)
    p.add_argument("--keep-processors", action="store_true", help="retain decomposed fields after convergence")
    p.set_defaults(func=solve)

    p = sub.add_parser("export")
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--docs", type=Path, default=ROOT / "docs" / "suboff_multisolver")
    p.set_defaults(func=export)

    p = sub.add_parser("install-openfoam")
    p.add_argument("--prefix", type=Path, default=Path.home() / "openfoam12")
    p.set_defaults(func=install_openfoam)

    p = sub.add_parser("make-wrapper")
    p.add_argument("--prefix", type=Path, default=Path.home() / "openfoam12")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mplib", choices=("none", "SYSTEMOPENMPI"), default="SYSTEMOPENMPI")
    p.add_argument("--bind-to", choices=("core", "none", "socket"), default="core")
    p.set_defaults(func=make_wrapper)

    p = sub.add_parser("cluster-submit")
    p.add_argument("--repo", default="TensorFVM")
    p.add_argument("--ref", default="main")
    p.add_argument("--stage-dir", type=Path)
    p.add_argument("--remote-command", required=True)
    p.add_argument("--cores", type=int, default=32)
    p.add_argument("--timeout", type=int, default=7200)
    p.set_defaults(func=cluster_submit)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
