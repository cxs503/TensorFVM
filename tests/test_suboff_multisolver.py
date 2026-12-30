"""Tests for SUBOFF multi-solver benchmark hub.

Covers:
1. collect.py reproducibility (two runs produce identical output)
2. fail-closed when archive is missing
3. Cd-to-F_N conversion math
4. Schema field completeness
5. Deviation calculation consistency
6. README table matches JSON records
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

# Paths
ROOT = Path(__file__).resolve().parent.parent  # repo root
COLLECT_SCRIPT = ROOT / "tools" / "suboff_multisolver" / "collect.py"
OUTPUT_JSON = ROOT / "benchmarks" / "suboff_multisolver.json"
README_MD = ROOT / "docs" / "suboff_multisolver" / "README.md"

# Experimental reference
EXP_F_N = 87.4
EXP_CD = 0.09312081297064881
RHO = 998.2
U = 3.046
A_FRONTAL = 0.2026829916389991


def cd_to_f(cd: float) -> float:
    """Convert Cd (frontal) to F_N."""
    return cd * 0.5 * RHO * U ** 2 * A_FRONTAL


def f_to_cd(f_n: float) -> float:
    """Convert F_N to Cd (frontal)."""
    return f_n / (0.5 * RHO * U ** 2 * A_FRONTAL)


def dev_percent(calc: float, ref: float) -> float:
    """Relative deviation in percent."""
    return (calc - ref) / ref * 100


# ---------------------------------------------------------------------------
# Test 1: Reproducibility
# ---------------------------------------------------------------------------
class TestReproducibility:
    def test_two_runs_identical(self):
        """Running collect.py twice should produce byte-identical output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_json = Path(tmpdir) / "run1.json"
            tmp_json2 = Path(tmpdir) / "run2.json"

            # Run 1
            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT / "src")
            result1 = subprocess.run(
                [sys.executable, str(COLLECT_SCRIPT)],
                capture_output=True, text=True, env=env,
            )
            assert result1.returncode == 0, f"collect.py failed: {result1.stderr}"
            shutil.copy(OUTPUT_JSON, tmp_json)

            # Run 2
            result2 = subprocess.run(
                [sys.executable, str(COLLECT_SCRIPT)],
                capture_output=True, text=True, env=env,
            )
            assert result2.returncode == 0, f"collect.py failed: {result2.stderr}"
            shutil.copy(OUTPUT_JSON, tmp_json2)

            # Compare
            with open(tmp_json) as f1, open(tmp_json2) as f2:
                assert f1.read() == f2.read(), "Two runs produced different output"


# ---------------------------------------------------------------------------
# Test 2: Fail-closed on missing archive
# ---------------------------------------------------------------------------
class TestFailClosed:
    def test_missing_audit_json(self):
        """If a standalone audit.json is missing, collect.py should exit non-zero."""
        # Temporarily rename one audit.json
        audit_path = ROOT / "docs" / "verification-openfoam-suboff" / "standalone-evidence" / "coarse" / "audit.json"
        backup = Path(str(audit_path) + ".bak")
        try:
            shutil.move(audit_path, backup)
            result = subprocess.run(
                [sys.executable, str(COLLECT_SCRIPT)],
                capture_output=True, text=True,
            )
            assert result.returncode != 0, "Expected non-zero exit when audit.json is missing"
        finally:
            if backup.exists():
                shutil.move(backup, audit_path)


# ---------------------------------------------------------------------------
# Test 3: Cd-to-F_N conversion math
# ---------------------------------------------------------------------------
class TestCdToFConversion:
    def test_roundtrip(self):
        """cd_to_f(f_to_cd(x)) == x for all records."""
        with open(OUTPUT_JSON) as f:
            data = json.load(f)
        for rec in data["records"]:
            cd = rec["Cd_frontal"]
            f_n = rec["F_N"]
            f_calc = cd_to_f(cd)
            assert abs(f_calc - f_n) < 0.01, f"Roundtrip failed for Cd={cd}: calc={f_calc}, stored={f_n}"

    def test_known_value(self):
        """Verify against a known standalone result."""
        # coarse: Cd=0.09380454587763205, F_N=88.042
        cd = 0.09380454587763205
        f_expected = 88.042
        f_calc = cd_to_f(cd)
        assert abs(f_calc - f_expected) < 0.1, f"Known value mismatch: calc={f_calc}, expected={f_expected}"


# ---------------------------------------------------------------------------
# Test 4: Schema field completeness
# ---------------------------------------------------------------------------
class TestSchema:
    REQUIRED_FIELDS = {
        "solver", "solver_version", "case", "mesh", "config",
        "Cd_frontal", "Cd_pressure", "Cd_viscous", "F_N",
        "normalization", "dev_vs_exp", "converged", "evidence",
        "date", "notes",
    }
    MESH_FIELDS = {"type", "cells", "source"}
    CONFIG_FIELDS = {"turbulence_model", "wall_function", "convection_scheme", "inlet_turbulence", "transition"}
    NORM_FIELDS = {"area_type", "area_value_m2", "formula"}
    DEV_FIELDS = {"F_N_percent", "Cd_percent"}
    EVIDENCE_FIELDS = {"path", "sha256"}

    def test_all_records_have_required_fields(self):
        with open(OUTPUT_JSON) as f:
            data = json.load(f)
        for i, rec in enumerate(data["records"]):
            missing = self.REQUIRED_FIELDS - set(rec.keys())
            assert not missing, f"Record {i} missing fields: {missing}"

    def test_nested_fields(self):
        with open(OUTPUT_JSON) as f:
            data = json.load(f)
        for i, rec in enumerate(data["records"]):
            assert set(rec["mesh"].keys()) >= self.MESH_FIELDS, f"Record {i} mesh missing fields"
            assert set(rec["config"].keys()) >= self.CONFIG_FIELDS, f"Record {i} config missing fields"
            assert set(rec["normalization"].keys()) >= self.NORM_FIELDS, f"Record {i} normalization missing fields"
            assert set(rec["dev_vs_exp"].keys()) >= self.DEV_FIELDS, f"Record {i} dev_vs_exp missing fields"
            assert set(rec["evidence"].keys()) >= self.EVIDENCE_FIELDS, f"Record {i} evidence missing fields"


# ---------------------------------------------------------------------------
# Test 5: Deviation calculation consistency
# ---------------------------------------------------------------------------
class TestDeviationConsistency:
    def test_deviation_matches_json(self):
        """dev_vs_exp in JSON must match recalculation from Cd_frontal and F_N."""
        with open(OUTPUT_JSON) as f:
            data = json.load(f)
        for i, rec in enumerate(data["records"]):
            cd = rec["Cd_frontal"]
            f_n = rec["F_N"]
            dev_cd = dev_percent(cd, EXP_CD)
            dev_f = dev_percent(f_n, EXP_F_N)
            assert abs(dev_cd - rec["dev_vs_exp"]["Cd_percent"]) < 0.01, \
                f"Record {i} Cd dev mismatch: calc={dev_cd:.3f}, json={rec['dev_vs_exp']['Cd_percent']}"
            assert abs(dev_f - rec["dev_vs_exp"]["F_N_percent"]) < 0.01, \
                f"Record {i} F_N dev mismatch: calc={dev_f:.3f}, json={rec['dev_vs_exp']['F_N_percent']}"


# ---------------------------------------------------------------------------
# Test 6: README table matches JSON records
# ---------------------------------------------------------------------------
class TestReadmeConsistency:
    def test_readme_has_all_records(self):
        """README table should contain all 10 records from JSON."""
        with open(OUTPUT_JSON) as f:
            data = json.load(f)
        num_records = len(data["records"])
        assert num_records == 10, f"Expected 10 records, got {num_records}"

        with open(README_MD) as f:
            readme = f.read()

        # Check that all solver+cells combos appear in README
        for rec in data["records"]:
            solver = rec["solver"]
            cells = rec["mesh"]["cells"]
            # Check solver name appears
            assert solver in readme, f"Solver {solver} not in README"
            # Check cells appear (with comma formatting)
            cells_str = f"{cells:,}"
            assert cells_str in readme, f"Cells {cells_str} not in README for {solver}"

    def test_readme_has_error_budget_section(self):
        """README must have error budget section noting uncertainty not established."""
        with open(README_MD) as f:
            readme = f.read()
        assert "uncertainty" in readme.lower(), "README missing uncertainty discussion"
        assert "not established" in readme.lower() or "not established" in readme, \
            "README must state experimental uncertainty is not established"

    def test_readme_has_ongoing_section(self):
        """README must have ongoing/planned work section."""
        with open(README_MD) as f:
            readme = f.read()
        assert "ongoing" in readme.lower() or "planned" in readme.lower() or "正在进行" in readme, \
            "README missing ongoing/planned work section"
