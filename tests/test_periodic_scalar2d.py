"""Periodic advection and anisotropic heat on rectangular FV meshes."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "src" / "tensorfvm" / "periodic_scalar2d.py"
spec = spec_from_file_location(SOURCE.stem, SOURCE)
fv = module_from_spec(spec)
spec.loader.exec_module(fv)


class Advection:
    family = "donor-cell"

    def __init__(self, vx, vy):
        self.vx, self.vy = vx, vy

    def flux(self, state):
        return (self.vx * (state if self.vx >= 0. else np.roll(state, -1, axis=1)),
                self.vy * (state if self.vy >= 0. else np.roll(state, -1, axis=0)))


class Diffusion:
    family = "central"

    def __init__(self, ax, ay, dx, dy):
        self.cx, self.cy = ax/dx, ay/dy

    def flux(self, state):
        return (self.cx * (state - np.roll(state, -1, axis=1)),
                self.cy * (state - np.roll(state, -1, axis=0)))


def convergence(heat):
    """Cell-average RMS errors on [0,2) x [0,1), dx != dy and nx != ny."""
    errors, drifts = [], []
    ax, ay = .025, .04
    vx, vy = .7, -.3
    final = .125
    for ny, nx in ((16, 24), (32, 48), (64, 96)):
        dx, dy = 2./nx, 1./ny
        x = dx * (np.arange(nx) + .5)
        y = dy * (np.arange(ny)[:, None] + .5)

        def wave(shift_x, shift_y):
            # Exact cell average of the translated Fourier product.
            return (np.sinc(.5 * dx) * np.sin(np.pi * (x - shift_x))
                    * np.sinc(dy) * np.cos(2*np.pi * (y - shift_y)))

        initial = 1 + wave(0., 0.)
        if heat:
            op = Diffusion(ax, ay, dx, dy)
            dt = .2 / (ax/dx**2 + ay/dy**2)
            exact = 1 + np.exp(-np.pi**2 * (ax + 4*ay) * final) * wave(0., 0.)
        else:
            op = Advection(vx, vy)
            dt = .35 / (abs(vx)/dx + abs(vy)/dy)
            exact = 1 + wave(vx * final, vy * final)
        states, report = fv.solve_periodic_2d(initial, [.0, .037, final], dx=dx, dy=dy,
                                              flux=op, max_dt=dt, bounds=(0., 2.))
        errors.append(float(np.sqrt(np.mean((states[-1] - exact)**2))))
        drifts.append(report["mass_drift"])
    return errors, np.log2(np.array(errors[:-1]) / errors[1:]), max(drifts)


class PeriodicScalar2DTest(unittest.TestCase):
    def test_right_top_face_orientation_and_cell_area(self):
        fx = np.zeros((3, 5))
        fy = np.zeros_like(fx)
        fx[1, -1] = 2.
        fy[-1, 1] = -3.
        expected = np.zeros_like(fx)
        expected[1, -1], expected[1, 0] = -8., 8.
        expected[-1, 1], expected[0, 1] = 6., -6.
        actual = fv.periodic_rate_2d(fx, fy, dx=.25, dy=.5)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.sum(), 0.)

    def test_both_signs_and_corner_transport(self):
        # Each axis has CFL 1/4. One SSPRK2 step is (I + E^2)/2, where
        # E is the single unsplit forward Euler transport operator.
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            u = np.zeros((5, 7), dtype=np.float32)
            u[-1 if sy > 0 else 0, -1 if sx > 0 else 0] = 1.
            old = u.copy()
            states, report = fv.solve_periodic_2d(
                u, [.5, .5625], dx=.25, dy=.5, flux=Advection(sx, 2*sy),
                max_dt=.0625, bounds=(0., 1.))
            expected = (.625 * u + .125 * (np.roll(u, sx, 1) + np.roll(u, sy, 0))
                        + .03125 * (np.roll(u, 2*sx, 1) + np.roll(u, 2*sy, 0))
                        + .0625 * np.roll(u, (sy, sx), axis=(0, 1)))
            np.testing.assert_array_equal(u, old)
            np.testing.assert_array_equal(states, [old, expected])
            self.assertEqual(states.dtype, np.float64)
            self.assertEqual(report["bound_excess"], 0.)
            self.assertEqual(report["steps"], 1)
            self.assertEqual(report["mass_drift"], 0.)

    def test_oblique_advection_convergence(self):
        errors, orders, drift = convergence(False)
        self.assertTrue(np.all(orders > .9), (errors, orders))
        self.assertLess(errors[-1], .012)
        self.assertLess(drift, 1.e-13)

    def test_anisotropic_diffusion_convergence(self):
        errors, orders, drift = convergence(True)
        self.assertTrue(np.all(orders > 1.95), (errors, orders))
        self.assertLess(errors[-1], 1.e-4)
        self.assertLess(drift, 1.e-13)

    def test_read_only_audit_and_constant_state(self):
        counts = []
        initial = np.full((4, 7), 3.)

        class Translation(Advection):
            def flux(self, state):
                if state.flags.writeable:
                    raise AssertionError("input state must be read only")
                return super().flux(state)

        def audit(fx, fy, rate):
            self.assertFalse(fx.flags.writeable or fy.flags.writeable or rate.flags.writeable)
            np.testing.assert_array_equal(fx, 3.)
            np.testing.assert_array_equal(fy, -6.)
            np.testing.assert_array_equal(rate, 0.)
            counts.append(1)

        states, report = fv.solve_periodic_2d(
            initial, [0., 1.], dx=1., dy=2., flux=Translation(1., -2.),
            max_dt=.1, max_steps=10, audit=audit)
        self.assertEqual(len(counts), 20)
        self.assertEqual(report["steps"], 10)
        self.assertIsNone(report["bound_excess"])
        np.testing.assert_array_equal(states, [initial, initial])

    def test_guards_and_budget(self):
        start = np.zeros((5, 7))
        start[0, 0] = 1.
        args = dict(initial=start, times=[0., .125], dx=.125, dy=.25,
                    flux=Advection(1., -1.), max_dt=.03125)
        for change in (dict(dx=0.), dict(dy=np.inf), dict(dx=-1.), dict(max_dt=np.nan),
                       dict(max_dt=[1.]), dict(flux=None), dict(audit=False), dict(times=[]),
                       dict(times=[1., 1.]), dict(times=[0., np.inf]), dict(max_steps=True),
                       dict(initial=np.ones((1, 4))), dict(initial=start.astype(complex)),
                       dict(initial=np.full_like(start, np.nan)), dict(bounds=(0., .5))):
            with self.subTest(change=change), self.assertRaises((ValueError, TypeError)):
                fv.solve_periodic_2d(**{**args, **change})
        with self.assertRaises(RuntimeError):
            fv.solve_periodic_2d(**args, max_steps=3)
        with self.assertRaises(FloatingPointError):
            fv.solve_periodic_2d(**{**args, "max_dt": .125}, bounds=(0., 1.))
        with self.assertRaises(FloatingPointError):
            fv.solve_periodic_2d(**{**args, "times": [1.e16, 1.e16+2.]})

    def test_rejects_invalid_or_duplicated_faces(self):
        class Faces:
            family = "specified"

            def __init__(self, data):
                self.data = data

            def flux(self, state):
                return self.data

        u = np.zeros((4, 6))
        for pair in ((u, u.T), (u, u, u), (u[:, :-1], u), (u, np.vstack([u, u[0]])),
                     (u, np.full_like(u, np.inf)), (u.astype(complex), u), np.stack([u, u])):
            with self.subTest(shapes=np.shape(pair[0])), self.assertRaises(ValueError):
                fv.solve_periodic_2d(u, [0., 1.], dx=1., dy=1., flux=Faces(pair), max_dt=.1)


if __name__ == "__main__":
    unittest.main()
