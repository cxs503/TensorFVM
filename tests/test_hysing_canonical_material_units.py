import pytest

pytest.importorskip("scipy.sparse")

from scripts.verify_hysing_canonical_material_units import run


@pytest.mark.parametrize(('case', 'length', 'speed', 'planar'), [(1, .5, .7, False), (2, 1., 1., True)])
@pytest.mark.parametrize('method', ['youngs', 'lvira'])
def test_specific_coefficients_keep_the_same_trajectory_after_density_conversion(case, length, speed, planar, method):
    result = run(case, 8, length, speed, 999., .025, planar, True, transport_reconstruction=method)
    peak = result['peak_step_index_difference']
    assert peak['time_s'] == peak['fraction'] == peak['velocity_m_s'] == 0.
    assert peak['pressure_pa'] < 1e-10
    assert len(set(result['clocks_sha256'])) == len(set(result['final_fraction_sha256'])) == 1
