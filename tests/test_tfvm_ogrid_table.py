"""Synthetic-data tests for the six-grid SUBOFF O-grid table and extrapolation."""
import json
import math
from pathlib import Path

import pytest

from tools.suboff_multisolver import tfvm_ogrid_run as ogrid


def _audit(path: Path, cells: int, cd: float, cp: float, cv: float,
           step: int = 700, converged: bool = True) -> Path:
    value = {
        'numerically_converged': converged,
        'passed': converged,
        'step': step,
        'cells': cells,
        'drag': {'Cd': cd, 'Cp_drag': cp, 'Cv_drag': cv},
        'yPlus_range': [2.0, 60.0],
        'physical_validation_passed': False,
    }
    path.write_text(json.dumps(value))
    return path


def _rows(tmp_path):
    specs = [
        ('g1', 64_512, .0938, .0104, .0834),
        ('g2', 94_208, .0925, .0091, .0834),
        ('g3', 153_600, .0922, .0086, .0836),
        ('g4', 192_000, .0919, .0083, .0836),
        ('g5', 458_752, .0917, .0080, .0837),
        ('g6', 737_280, .0915, .0078, .0837),
    ]
    return [ogrid.record_from_audit(_audit(tmp_path/f'{label}.json', cells, cd, cp, cv),
                                    label=label, source='synthetic')
            for label, cells, cd, cp, cv in specs]


def test_six_grid_table_is_recomputed_from_audit_json(tmp_path):
    rows = _rows(tmp_path)
    assert [r['cells'] for r in rows] == [64_512, 94_208, 153_600,
                                          192_000, 458_752, 737_280]
    assert rows[0]['F_N'] == pytest.approx(88.0374616422647, rel=1e-12)
    assert rows[0]['deviation_from_87_40_N_percent'] == pytest.approx(
        (rows[0]['F_N']-87.4)/87.4*100)
    assert rows[-1]['Cd'] == pytest.approx(rows[-1]['Cp_drag']+rows[-1]['Cv_drag'])
    assert all(not r['physical_validation_passed'] for r in rows)


def test_force_conversion_matches_reference_coefficient():
    assert ogrid.force_n(0.09312081297064881) == pytest.approx(87.4, abs=1e-12)
    assert ogrid.deviation_percent(0.09312081297064881) == pytest.approx(0, abs=1e-12)


def test_adjacent_changes_use_previous_grid_as_denominator(tmp_path):
    rows = _rows(tmp_path)
    changes = ogrid.adjacent_changes(rows)
    assert len(changes) == 5
    assert changes[0]['Cd_percent'] == pytest.approx(
        (rows[1]['Cd']-rows[0]['Cd'])/rows[0]['Cd']*100)
    assert changes[-1]['Cp_drag_percent'] == pytest.approx(
        (rows[-1]['Cp_drag']-rows[-2]['Cp_drag'])/rows[-2]['Cp_drag']*100)


def test_monotonicity_and_analysis_gate(tmp_path):
    rows = _rows(tmp_path)
    assert ogrid.monotonic_direction([3, 2, 1]) == 'decreasing'
    assert ogrid.monotonic_direction([1, 2, 2]) == 'increasing'
    assert ogrid.monotonic_direction([1, 3, 2]) == 'nonmonotonic'
    analysis_rows = [dict(r) for r in rows]
    for row in analysis_rows:
        row['Cd'] = .09+row['cells']**(-2/3)
    analysis = ogrid.analyze_components(analysis_rows)
    assert analysis['Cd']['all_six_monotonic'] == 'decreasing'
    assert analysis['Cd']['richardson_gci']['available']
    analysis_rows[-1]['Cp_drag'] = analysis_rows[-2]['Cp_drag']+1e-4
    assert ogrid.analyze_components(analysis_rows)['Cp_drag']['all_six_monotonic'] == 'nonmonotonic'
    with pytest.raises(ValueError, match='nonmonotonic'):
        ogrid.richardson_gci([100, 200, 400], [3, 1, 2])


def test_richardson_recovers_exact_second_order_solution():
    # f(h) = 10 + 3 h^2, with h proportional to N**(-1/3).
    cells = [1000, 8000, 64000]
    values = [10+3*(n**(-2/3)) for n in cells]
    result = ogrid.richardson_gci(cells, values)
    assert result['observed_order_p'] == pytest.approx(2.0, rel=1e-8)
    assert result['extrapolated_value'] == pytest.approx(10.0, abs=1e-10)
    assert result['gci_fine_percent'] > 0


def test_openfoam_band_parser_uses_only_repository_table():
    text = (ogrid.ROOT/ogrid.OPENFOAM_README).read_text()
    rows = ogrid.parse_openfoam_band(text)
    assert len(rows) == 4
    assert rows[0]['cells'] == 382_279
    assert rows[-1]['Cd'] == pytest.approx(0.091206551)
    assert rows[-1]['Cp_drag'] == pytest.approx(0.010317542)
    assert all(math.isfinite(r['Cv_drag']) for r in rows)


def test_unconverged_finest_grids_make_extrapolation_diagnostic_only(tmp_path):
    rows = _rows(tmp_path)
    for row in rows:
        row['Cd'] = .09+row['cells']**(-2/3)
    rows[-2]['numerically_converged'] = False
    rows[-1]['numerically_converged'] = False
    analysis = ogrid.analyze_components(rows)
    assert analysis['Cd']['richardson_gci']['available']
    assert analysis['Cd']['diagnostic_only'] is True
    assert analysis['Cd']['accepted_richardson_gci']['available']
    assert analysis['Cd']['accepted_richardson_gci']['cells'] == [94_208, 153_600, 192_000]
