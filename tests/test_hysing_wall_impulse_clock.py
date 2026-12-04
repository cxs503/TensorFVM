import pytest

from scripts.verify_hysing_wall_impulse_clock import budget


def test_interleaved_triangles_and_clipped_interval():
    a = ([0.,1.,2.],[10.,12.,10.])
    b = ([0.,.5,2.],[10.,11.,10.])
    result = budget(a,b,.5,1.5)
    assert result["knots"] == 3
    assert result["residual_N_s_per_m"] == pytest.approx(1.5-2/3)
    assert result["separate_native_residual_N_s_per_m"] == pytest.approx(1.5-2/3)
    with pytest.raises(ValueError):
        budget(a,b,-1.,1.)


def test_manufactured_force_quadratic_has_second_order_impulse_error():
    from scripts.verify_wall_impulse_reference import measure

    rows = measure()["rows"]
    for row in rows:
        n = row["panels"]
        assert row["uniform"]["impulse_N_s_per_m"] == pytest.approx(6+1/n**2)
        assert row["alternating"]["impulse_N_s_per_m"] == pytest.approx(6+1.75/n**2)
        assert row["signed_difference_N_s_per_m"] == pytest.approx(-.75/n**2)
