"""Laplace-domain reference for a small two-fluid wave released from rest."""
import math

import numpy as np


def interfacial_impedance(s, k, top, bottom):
    """Normal traction jump per unit vertical interface speed for two no-slip lids.

    Each layer tuple contains density, dynamic viscosity and depth in SI units.
    Use local upward coordinates and exponentials decaying from each endpoint.
    """
    def boundary(layer, at_upper):
        rho, mu, depth = layer
        q = np.sqrt(k*k+rho*s/mu)
        derivatives = np.array([-k, k, -q, q])
        decay = np.exp(-np.array([k, q])*depth)
        w = np.array([decay[0], 1., decay[1], 1.] if at_upper else [1., decay[0], 1., decay[1]])
        wp = derivatives*w
        shear = mu*(derivatives**2+k*k)*w
        # The rotational exponentials carry zero pressure.
        traction = 2.*mu*wp
        traction[:2] += rho*s/k**2*wp[:2]
        return w, wp, shear, traction

    bed = boundary(bottom, False)
    below = boundary(bottom, True)
    above = boundary(top, False)
    lid = boundary(top, True)
    matrix = np.zeros((8, 8), dtype=complex)
    matrix[:3, :4] = [bed[0], bed[1], below[0]]
    matrix[3:6, 4:] = [lid[0], lid[1], above[0]]
    matrix[6:, :4] = below[1:3]
    matrix[6:, 4:] = -np.array(above[1:3])
    coefficients = np.linalg.solve(matrix, [0., 0., 1., 0., 0., 1., 0., 0.])
    return above[3]@coefficients[4:]-below[3]@coefficients[:4]


def invert_at(transform, time, terms=24):
    """Euler-accelerated Fourier inversion on a positive Bromwich contour."""
    if not math.isfinite(time) or time <= 0. or terms < 4:
        raise ValueError("use positive finite time and at least four Euler terms")
    shift = 22.
    line = shift/(2.*time)
    total = .5*transform(line+0j).real
    average = 0.
    for j in range(1, 2*terms+1):
        total += (-1)**j*transform(line+1j*math.pi*j/time).real
        if j >= terms:
            average += math.comb(terms, j-terms)/2**terms*total
    return math.exp(.5*shift)*average/time


def viscous_amplitude(time, k, top, bottom, gravity, sigma, terms=24):
    """Linear response η(t)/η(0) with zero initial velocity in both fluids."""
    if not all(math.isfinite(v) and v > 0. for v in (k, *top, *bottom)):
        raise ValueError("the wavenumber, densities, viscosities and depths must be positive and finite")
    if not math.isfinite(gravity) or not math.isfinite(sigma) or sigma < 0.:
        raise ValueError("use finite gravity and nonnegative finite surface tension")
    stiffness = (bottom[0]-top[0])*gravity+sigma*k*k
    # The inviscid growth rate bounds viscous instability from above.
    # Shifting the transform keeps all poles left of the inversion line.
    inertia = top[0]/math.tanh(k*top[2])+bottom[0]/math.tanh(k*bottom[2])
    growth = math.sqrt(max(0., -stiffness*k/inertia))

    def transformed(s):
        s += growth
        impedance = interfacial_impedance(s, k, top, bottom)
        return 1./(s-stiffness/impedance)

    return math.exp(growth*time)*invert_at(transformed, time, terms)
