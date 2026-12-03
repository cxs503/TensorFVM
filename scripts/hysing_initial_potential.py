"""Two-fluid impulsive potential flow around a circle in a sealed rectangle."""
import numpy as np


def exterior(x, y, nx, ny, width, modes, layers):
    """Exterior multipoles and their normal derivatives, including even wall images."""
    # Coordinates are in radii. The centre is at (width/2,width/2).
    indices = np.arange(-layers, layers+1)
    mx, my, sx, sy = [a.reshape(-1, 1) for a in
                      np.meshgrid(indices, indices, [-1., 1.], [-1., 1.], indexing="ij")]
    cx = 2.*mx*width + sx*.5*width
    cy = 4.*my*width + sy*.5*width
    inverse = 1. / (sx*(x-cx) + 1j*sy*(y-cy))
    direction = sx*nx + 1j*sy*ny
    power = inverse
    values, derivatives = [], []
    for k in range(1, modes+1):
        # Midplane symmetry retains only sin(kθ) for odd k and cos(kθ) for even k.
        component = np.imag if k % 2 else np.real
        values.append(component(power.sum(axis=0)))
        power = power*inverse
        derivatives.append(-k*component((power*direction).sum(axis=0)))
    return np.stack(values, axis=1), np.stack(derivatives, axis=1)


def interior_solution(width_diameters, density_ratio, modes=12, layers=8):
    """Solve for the exterior and regular interior harmonic potential coefficients.

    density_ratio is gas density divided by liquid density. The interface
    potentials are scaled by gravity times radius. Pressure continuity gives
    phi_out - ratio*phi_in = -(1-ratio)*sin(theta), up to a constant.
    """
    width = 2.*width_diameters
    centre = .5*width
    k = np.arange(1, modes+1)
    theta = np.arange(4*modes)*2.*np.pi/(4*modes)
    c, s = np.cos(theta), np.sin(theta)
    basis = np.where(k % 2, np.sin(theta[:, None]*k), np.cos(theta[:, None]*k))
    values, derivatives = exterior(centre+c, centre+s, c, s, width, modes, layers)
    project = 2.*basis.T / len(theta)
    d_modes = project @ derivatives
    # Normal acceleration is continuous. The regular interior mode r^k has
    # normal derivative k times its value on the unit circle.
    matrix = project @ values - density_ratio*d_modes/k[:, None]
    rhs = np.zeros(modes)
    rhs[0] = -(1.-density_ratio)
    coeff = np.linalg.solve(matrix, rhs)
    interior = (d_modes @ coeff)/k
    return coeff, interior


def interior_acceleration(x, y, interior, gravity):
    """Acceleration at radius-scaled coordinates about the circular gas centre."""
    z = np.asarray(x) + 1j*np.asarray(y)
    k = np.arange(1, len(interior)+1)
    derivative = (k*interior) * z[..., None]**(k-1)
    ax = np.where(k % 2, derivative.imag, derivative.real).sum(axis=-1)
    ay = np.where(k % 2, derivative.real, -derivative.imag).sum(axis=-1)
    return gravity*np.stack((ax, ay), axis=-1)


def acceleration(width_diameters, density_ratio, gravity, modes=12, layers=8):
    """Disk-mean acceleration and off-grid transmission and wall residuals."""
    coeff, interior = interior_solution(width_diameters, density_ratio, modes, layers)
    width = 2.*width_diameters
    centre = .5*width
    k = np.arange(1, modes+1)
    theta = np.arange(4*modes)*2.*np.pi/(4*modes)
    # Check the transmission conditions off the collocation grid as well.
    theta += np.pi/len(theta)
    c, s = np.cos(theta), np.sin(theta)
    inside = np.where(k % 2, np.sin(theta[:, None]*k), np.cos(theta[:, None]*k))
    values, derivatives = exterior(centre+c, centre+s, c, s, width, modes, layers)
    pressure = values@coeff - density_ratio*(inside@interior) + (1.-density_ratio)*s
    normal_jump = derivatives@coeff - inside@(k*interior)
    t = (np.arange(24)+.5)/24
    z = np.zeros_like(t)
    o = np.ones_like(t)
    _, wall_derivative = exterior(np.concatenate([z, width*o, width*t, width*t]),
                                  np.concatenate([2.*width*t, 2.*width*t, z, 2.*width*o]),
                                  np.concatenate([-o, o, z, z]), np.concatenate([z, z, -o, o]),
                                  width, modes, layers)
    # A harmonic function's derivative has the disk mean equal to its centre value.
    return dict(acceleration_m_s2=float(gravity*interior[0]), modes=modes, image_layers=layers,
                max_interface_pressure_residual=float(np.abs(pressure-pressure.mean()).max()),
                max_interface_normal_residual=float(np.abs(normal_jump).max()),
                max_wall_normal_residual=float(np.abs(wall_derivative@coeff).max()))
