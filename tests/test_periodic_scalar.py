"""Numerical verification of the periodic scalar FV stepping contract."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest

import numpy as np


def load_source(path):
    source = Path(__file__).resolve().parents[1] / "src" / "tensorfvm" / path
    spec = spec_from_file_location(source.stem, source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_1d_channel = load_source("verification/scalar_transient_diffusion.py").build_1d_channel
solve_periodic = load_source("periodic_scalar.py").solve_periodic


class Advection:
    family = "upwind"

    def __init__(self, speed=1.0):
        self.speed = speed

    def flux(self, state):
        return self.speed * (state if self.speed >= 0 else np.roll(state, -1))


class Diffusion:
    family = "central"

    def __init__(self, alpha, dx):
        self.scale = alpha / dx

    def flux(self, state):
        return self.scale * (state - np.roll(state, -1))


class PeriodicScalarTest(unittest.TestCase):
    def test_advection_both_directions_and_seam(self):
        mesh = build_1d_channel(8)
        dt = mesh["dx"] / 2
        for speed in (1, -1):
            with self.subTest(speed=speed):
                start = np.zeros(8)
                start[-1 if speed > 0 else 0] = 1.
                original = start.copy()
                history, report = solve_periodic(
                    mesh, start, [0., dt], flux=Advection(speed), max_dt=dt, bounds=(0., 1.))
                # SSPRK2 applies (I + (I + dt L)^2)/2. At CFL 1/2 the
                # second stage contributes to the second downstream cell.
                expected = (.625 * original + .25 * np.roll(original, speed)
                            + .125 * np.roll(original, 2 * speed))
                np.testing.assert_array_equal(start, original)
                np.testing.assert_allclose(history, [original, expected], rtol=0., atol=1.e-15)
                self.assertEqual(report["steps"], 1)
                self.assertEqual(report["limited_stages"], 0)
                self.assertEqual(report["bound_excess"], 0.)

    def test_heat_equation_cell_average_convergence(self):
        errors = []
        alpha, final = .04, .125
        for n in (16, 32, 64):
            mesh = build_1d_channel(n)
            dx = mesh["dx"]
            # Integrate the periodic sine exactly over each cell.
            wave = np.sinc(dx) * np.sin(2 * np.pi * mesh["x_centers"])
            times = np.array([0., .037, final])
            history, report = solve_periodic(
                mesh, 1 + wave, times, flux=Diffusion(alpha, dx),
                max_dt=.2 * dx**2 / alpha, bounds=(0., 2.))
            exact = 1 + np.exp(-alpha * (2 * np.pi)**2 * times[:, None]) * wave
            errors.append(np.sqrt(np.mean((history[-1] - exact[-1])**2)))
            np.testing.assert_allclose(history[1], exact[1], rtol=0., atol=1.e-3)
            self.assertLess(report["mass_drift"], 1.e-13)
        orders = np.log2(np.array(errors[:-1]) / errors[1:])
        self.assertTrue(np.all(orders > 1.95), (errors, orders))
        self.assertLess(errors[-1], 1.e-4)

    def test_nonuniform_channel_conserves_volume_integral(self):
        mesh = build_1d_channel(6)
        volume = np.array([1, 2, 4, 3, 5, 1], dtype=float) / 16
        edges = np.r_[0., volume.cumsum()]
        mesh.update(volumes=volume, x_faces=edges, x_centers=(edges[1:] + edges[:-1]) / 2)
        start = np.array([1., .2, .9, .4, .5, .8])
        checks = []

        def audit(faces, rate):
            expected = np.roll(faces, 1) - faces
            np.testing.assert_allclose(volume * rate, expected, rtol=0., atol=1.e-14)
            checks.append(float(volume @ rate))

        history, report = solve_periodic(
            mesh, start, [0., .07, .16], flux=Advection(), max_dt=.025, audit=audit)
        self.assertEqual(report["steps"], 7)
        self.assertEqual(len(checks), 2 * report["steps"])
        np.testing.assert_allclose(checks, 0., atol=1.e-14)
        np.testing.assert_allclose(history @ volume, start @ volume, rtol=0., atol=1.e-14)
        self.assertGreater(abs(history[-1].mean() - start.mean()), 1.e-3)
        self.assertLess(report["mass_drift"], 1.e-13)

    def test_limiter_and_audit_use_repaired_fluxes(self):
        mesh = build_1d_channel(8)
        start = np.zeros(8)
        start[-1] = 1.
        dt = mesh["dx"] / 2
        accepted = []

        def limit(state, start, trial, faces, dt, stage):
            for array in (state, start, trial, faces):
                self.assertFalse(array.flags.writeable)
            if trial.min() < 0. or trial.max() > 1.:
                return Advection().flux(state)
            return None

        def audit(faces, rate):
            self.assertFalse(faces.flags.writeable or rate.flags.writeable)
            accepted.append(faces.copy())

        history, report = solve_periodic(
            mesh, start, [0., dt], flux=Advection(8.), max_dt=dt, bounds=(0., 1.),
            limit=limit, audit=audit)
        # Speed 8 at CFL 4 overshoots in both trials. Replacing each
        # face vector with the unit-speed donor flux restores CFL 1/2.
        self.assertEqual(report["limited_stages"], 2)
        self.assertEqual(report["bound_excess"], 0.)
        np.testing.assert_allclose(accepted, [start, .5 * (start + np.roll(start, 1))])
        np.testing.assert_allclose(history[-1],
                                   .625 * start + .25 * np.roll(start, 1) + .125 * np.roll(start, 2))

    def test_rejects_invalid_inputs_and_budget_overrun(self):
        base = dict(mesh=build_1d_channel(8), initial=np.ones(8), times=[0., .125],
                    flux=Advection(), max_dt=.025)
        bad_mesh = dict(base["mesh"], volumes=np.r_[0., np.ones(7)])
        for change in (dict(mesh=bad_mesh), dict(initial=np.ones(7)), dict(initial=np.full(8, np.nan)),
                       dict(times=[0., .1, .09]), dict(times=[0., np.inf]), dict(max_dt=0.),
                       dict(max_dt=np.nan), dict(bounds=(1., 0.)), dict(flux=object())):
            with self.subTest(change=change), self.assertRaises((ValueError, TypeError)):
                solve_periodic(**{**base, **change})
        with self.assertRaises((ValueError, RuntimeError)):
            solve_periodic(**base, max_steps=1)

    def test_stage_rejection_and_read_only_state(self):
        mesh = build_1d_channel(8)
        start = np.zeros(8)
        start[-1] = 1.
        with self.assertRaises(FloatingPointError):
            solve_periodic(mesh, start, [0., .0625], flux=Advection(4.), max_dt=.0625, bounds=(0., 1.))
        with self.assertRaises(ValueError):
            solve_periodic(mesh, start, [0., .0625], flux=Advection(), max_dt=.0625,
                           limit=lambda state, *_: state[:-1])
        with self.assertRaises(ValueError):
            solve_periodic(mesh, start, [0., .0625], flux=Advection(), max_dt=.0625,
                           audit=lambda faces, rate: faces.__setitem__(0, 1.))

    def test_rejects_invalid_face_output(self):
        mesh = build_1d_channel(8)
        class DuplicateSeam:
            family = "duplicate-seam"

            def flux(self, state):
                return np.r_[state[-1], state]

        bad = Advection()
        bad.family = " "
        for flux in (bad, Advection(np.nan), DuplicateSeam()):
            with self.subTest(flux=flux), self.assertRaises((TypeError, ValueError, FloatingPointError)):
                solve_periodic(mesh, np.ones(8), [0., .01], flux=flux, max_dt=.01)


if __name__ == "__main__":
    unittest.main()
