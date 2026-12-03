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
