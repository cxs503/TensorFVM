"""One-dimensional transport distance between row-averaged gas distributions."""
import numpy as np


def vertical_transport_distance(gas_by_row, reference_by_row, dy):
    """Return exact CDF integrals for piecewise-constant gas density in each row.

    Both nonempty profiles are normalized by their own mass. Positive CDF
    excess means gas must move upward to match the reference distribution.
    """
    a, b = (np.asarray(values, dtype=float) for values in (gas_by_row, reference_by_row))
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(dy) or dy <= 0.:
        raise ValueError("expected matching row vectors and positive finite spacing")
    for mass in (a, b):
        if not np.isfinite(mass).all() or (mass < 0.).any() or mass.sum() <= 0.:
            raise ValueError("expected a nonempty gas distribution with finite nonnegative mass")
    delta = np.r_[0., np.cumsum(a/a.sum()-b/b.sum())]
    delta[-1] = 0.
    left, right = delta[:-1], delta[1:]
    # The CDF difference is linear within a row. At an interior zero its
    # unsigned integral is the sum of two triangles, not one trapezoid.
    absolute = .5*(abs(left)+abs(right))
    crossing = (left*right < 0.)
    absolute[crossing] = .5*(left[crossing]**2+right[crossing]**2)/(abs(left[crossing])+abs(right[crossing]))
    signed = .5*(left+right)
    upward = float((absolute+signed).sum()*.5*dy)
    downward = float((absolute-signed).sum()*.5*dy)
    peak = int(np.argmax(abs(delta)))
    return dict(wasserstein_m=upward+downward, upward_m=upward, downward_m=downward,
                reference_minus_numerical_centroid_m=upward-downward,
                max_cumulative_difference=float(delta[peak]), max_difference_height_m=peak*dy)


def vertical_transport_bounds(gas_fraction, reference_mass, dy, subdivisions):
    """Bound vertical W1 to a reference histogram with unknown sub-bin placement.

    The lower bound applies to every arrangement of each rectangular cell's gas.
    The upper bound applies to the minimum W1, using uniform density within
    each cell as one admissible vertical marginal (e.g. a vertical gas strip).
    Reference masses are integrated on uniform subdivisions of each row.
    """
    f = np.asarray(gas_fraction, dtype=float)
    b = np.asarray(reference_mass, dtype=float)
    if (f.ndim != 2 or not np.isfinite(f).all() or np.any((f < 0.) | (f > 1.))
            or not np.isfinite(dy) or dy <= 0 or not isinstance(subdivisions, int)
            or subdivisions < 1 or b.shape != (f.shape[0]*subdivisions,)
            or not np.isfinite(b).all() or (b < 0.).any() or b.sum() <= 0. or f.sum() <= 0.):
        raise ValueError("expected bounded cell fractions and compatible nonempty reference bins")
    ref = np.r_[0., np.cumsum(b)] / b.sum()
    t = np.arange(subdivisions+1, dtype=float) / subdivisions
    prefix = np.r_[0., np.cumsum(f.sum(axis=1))]
    lower = upper = 0.
    for j, gas in enumerate(f):
        # Fill each cell from the top or bottom to bound its CDF at each cut.
        low = (prefix[j] + np.maximum(0., gas[:, None]+t-1.).sum(axis=0)) / prefix[-1]
        high = (prefix[j] + np.minimum(gas[:, None], t).sum(axis=0)) / prefix[-1]
        uniform = (prefix[j] + t*gas.sum()) / prefix[-1]
        reference = ref[j*subdivisions:(j+1)*subdivisions+1]
        # All CDFs are monotone, including between consecutive reported cuts.
        lower += np.maximum.reduce([low[:-1]-reference[1:], reference[:-1]-high[1:],
                                    np.zeros(subdivisions)]).sum()
        upper += np.maximum(uniform[1:]-reference[:-1], reference[1:]-uniform[:-1]).sum()
    return dict(minimum_lower_m=float(lower*dy/subdivisions),
                uniform_upper_m=float(upper*dy/subdivisions))
