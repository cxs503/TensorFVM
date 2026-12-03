from scripts.compare_hysing_grid_tradeoffs import dominated_by


def test_tradeoffs_preserve_ties_and_opposing_speed_shape_changes():
    rows = [dict(history=name, speed_mm_s=speed, skirt_cm2=area, min_coverage_pct=coverage, mean_coverage_pct=coverage)
            for name, speed, area, coverage in [
                ("balanced", 2., 3., 50.), ("equal", 2., 3., 50.+1e-12),
                ("fast", 1., 5., 0.), ("worse", 2., 4., 20.),
            ]]
    assert dominated_by(rows) == {"balanced": [], "equal": [], "fast": [], "worse": ["balanced", "equal"]}
