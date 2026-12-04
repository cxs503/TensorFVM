import pytest

pytest.importorskip("scipy.sparse")
from scripts.verify_rt0_independent_clocks import run


def test_independent_unit_clocks_restore_pressure_and_velocity():
    row = run(8, .02, 1000., model="rt0_specific_clock")
    assert row["si_steps"] == row["converted_steps"] >= 2
    assert row["first_different_accepted_clock"] is None
    assert row["final_fraction_difference"] == 0.
    assert row["final_velocity_difference_m_s"] == 0.
    assert row["final_pressure_difference_Pa"] < 1e-8


@pytest.mark.parametrize("duration", [0., -1., float("nan")])
def test_invalid_duration(duration):
    with pytest.raises(ValueError, match="duration"):
        run(8, duration, 1000.)


@pytest.mark.parametrize(("length", "speed"), [(.5, .5), (.5, 1.), (1., .5)])
def test_independent_length_velocity_scaling_restores_dimensional_fields(length, speed):
    # Powers of two preserve the ratios before advancing either copy.
    row = run(8, .02, 1., model="rt0_specific_clock", length_unit=length, velocity_unit=speed)
    assert row["converted_endpoint_time_s"] == .02
    assert row["si_steps"] == row["converted_steps"]
    assert row["final_fraction_difference"] < 1e-12
    assert row["final_velocity_difference_m_s"] < 1e-12
    assert row["final_pressure_difference_Pa"] < 1e-8


def test_curved_capillary_face_work_on_separate_unit_clocks():
    row = run(8, .02, 1024., model="rt0_capillary", face_curvature="height_circular_extended",
              length_unit=.5, velocity_unit=.25)
    assert row["face_curvature"] == "height_circular_extended"
    assert row["converted_endpoint_time_s"] == .02
    assert row["si_steps"] == row["converted_steps"] >= 2
    assert row["final_fraction_difference"] < 1e-12
    assert row["final_velocity_difference_m_s"] < 1e-12
    assert row["final_pressure_difference_Pa"] < 1e-8


def test_independent_clocks_record_case_one_materials():
    params = dict(model="rt0_capillary", face_curvature="height_circular_resolved_extension",
                  length_unit=.5, velocity_unit=.25, canonical_material_units=True)
    case1 = run(8, .05, 997., case=1, **params)
    case2 = run(8, .05, 997., **params)
    assert case1["case"] == 1 and "case" not in case2
    assert case1["si_steps"] < case2["si_steps"]
    assert case1["final_velocity_difference_m_s"] == 0.
    with pytest.raises(ValueError, match="case"):
        run(8, .05, 997., case=3, **params)


def test_independent_step_fraction_refines_both_unit_trajectories():
    import pytest

    opts = dict(model="rt0_capillary", canonical_material_units=True)
    base = run(8, .02, 1000., **opts)
    half = run(8, .02, 1000., stable_step_fraction=.5, **opts)
    assert half["stable_step_fraction"] == .5
    assert all(half[k] > base[k] for k in ("si_steps", "converted_steps"))
    for invalid in (0., 1.1, float("nan")):
        with pytest.raises(ValueError, match="stable step fraction"):
            run(8, .02, 1000., stable_step_fraction=invalid, **opts)
