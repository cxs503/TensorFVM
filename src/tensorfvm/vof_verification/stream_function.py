"""Smooth velocity reconstruction from solenoidal face means on a rectangular MAC mesh."""
import math

import numpy as np
from scipy.interpolate import RectBivariateSpline


class MACStreamFunction:
    """Bicubic interpolating stream function for a steady field in a simply connected box.

    Inputs are face-averaged normal velocities on a uniform mesh with origin
    (0, 0). Reconstruct the vertex potential from integrated face fluxes, fixing
    the lower left vertex to zero. Differences between the interpolated vertex
    values reproduce the original face integrals. The velocity is (-ψ_y, ψ_x).
    """

    def __init__(self, u, v, dx, dy):
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        if u.ndim != 2 or v.shape != (u.shape[0]+1, u.shape[1]-1):
            raise ValueError("expected staggered u(ny,nx+1) and v(ny+1,nx)")
        ny, nx = u.shape[0], v.shape[1]
        if min(nx, ny) < 3 or not all(math.isfinite(d) and d > 0 for d in (dx, dy)):
            raise ValueError("bicubic interpolation needs three cells per axis and positive spacing")
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("face velocities must be finite")
        flux_x, flux_y = u * dy, v * dx
        psi = np.zeros((ny+1, nx+1))
        psi[1:, 0] = -np.cumsum(flux_x[:, 0])
        psi[:, 1:] = psi[:, :1] + np.cumsum(flux_y, axis=1)
        scale = max(np.max(np.abs(flux_x)), np.max(np.abs(flux_y)))
        if np.max(np.abs(np.diff(psi, axis=0) + flux_x)) > 64*np.finfo(float).eps*(nx+ny)*scale:
            raise ValueError("face fluxes are incompatible with a single-valued stream function")
        self._x = np.arange(nx+1)*dx
        self._y = np.arange(ny+1)*dy
        self.extent = (self._x[-1], self._y[-1])
        self._spline = RectBivariateSpline(self._x, self._y, psi.T)

    def velocity(self, x, y):
        """Return horizontal and vertical components at broadcastable interior or boundary positions."""
        x, y = np.broadcast_arrays(x, y)
        if not np.all((0 <= x) & (x <= self.extent[0]) & (0 <= y) & (y <= self.extent[1])):
            raise ValueError("query outside the MAC mesh")
        return -self._spline.ev(x, y, dy=1), self._spline.ev(x, y, dx=1)

    def half_face_means(self):
        """Return the exact normal speed means on each lower/upper or left/right half-face."""
        psi = self._spline(self._x, self._y).T
        middle_y = self._spline(self._x, .5*(self._y[1:] + self._y[:-1])).T
        middle_x = self._spline(.5*(self._x[1:] + self._x[:-1]), self._y).T
        u = -2/self._y[1] * np.stack((middle_y-psi[:-1], psi[1:]-middle_y), axis=-1)
        v = 2/self._x[1] * np.stack((middle_x-psi[:, :-1], psi[:, 1:]-middle_x), axis=-1)
        return u, v
