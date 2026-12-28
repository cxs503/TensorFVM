#!/usr/bin/env python3
"""Independent re-computation of the WC double-blast benchmark metrics (m33393).

Deliberately does NOT import tensorfvm.compressible.wc_reference for the
metric layer: the reference is read straight from the calibrated CSV, the
solver is called through the low-level ``_run`` entry (the system under
test), and every metric is re-implemented here from the case-spec
definitions.  Run:  PYTHONPATH=src python
benchmarks/FVM-WOODWARD-COLELLA-DOUBLE-BLAST/audit_independent_metrics.py
"""
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from tensorfvm.compressible.double_blast import _run  # noqa: E402

REF_CSV = (_REPO / "docs" / "woodward-colella-double-blast" / "reference"
          / "reference_density_calibrated.csv")
NX = 800
T_END = 0.038
WIN = (0.4, 1.0)
LP = (0.42, 0.98)


def main():
    raw = np.loadtxt(REF_CSV, delimiter=",", skiprows=1)
    xr = raw[:, 0]
    rr = 0.5 * (raw[:, 1] + raw[:, 2])

    run = _run(NX, T_END)
    xm = np.asarray(run["x"]).ravel()
    rm = np.asarray(run["rho"]).ravel()
    o = np.argsort(xm)
    xm, rm = xm[o], rm[o]

    w = (xr >= WIN[0]) & (xr <= WIN[1])
    wm = (xm >= WIN[0]) & (xm <= WIN[1])
    xr, rr, xm, rm = xr[w], rr[w], xm[wm], rm[wm]

    # peak density
    peak_ref = float(rr.max())
    peak_got = float(rm.max())
    peak_rel = abs(peak_got - peak_ref) / peak_ref * 100.0

    # L1 relative integral norm (independent trapezoid)
    rr_on_xm = np.interp(xm, xr, rr)
    num = np.sum(0.5 * (np.abs(rm - rr_on_xm)[1:] + np.abs(rm - rr_on_xm)[:-1])
                 * np.diff(xm))
    den = np.sum(0.5 * (rr[1:] + rr[:-1]) * np.diff(xr))
    l1 = num / den * 100.0

    # window mass
    mass_ref = np.sum(0.5 * (rr[1:] + rr[:-1]) * np.diff(xr))
    mass_got = np.sum(0.5 * (rm[1:] + rm[:-1]) * np.diff(xm))
    mass_rel = abs(mass_got - mass_ref) / mass_ref * 100.0

    # low plateau
    lpr = (xr >= LP[0]) & (xr <= LP[1])
    lpm = (xm >= LP[0]) & (xm <= LP[1])
    low_ref = float(rr[lpr].min())
    low_got = float(rm[lpm].min())
    low_rel = abs(low_got - low_ref) / low_ref * 100.0

    out = {
        "nx": NX, "t_end": T_END,
        "peak_density": {"ref": peak_ref, "got": peak_got,
                         "rel_error_percent": peak_rel},
        "peak_position": {"ref": float(xr[int(rr.argmax())]),
                          "got": float(xm[int(rm.argmax())])},
        "l1_relative_percent": l1,
        "window_mass": {"ref": mass_ref, "got": mass_got,
                        "rel_error_percent": mass_rel},
        "low_plateau": {"ref": low_ref, "got": low_got,
                        "rel_error_percent": low_rel},
        "solver_meta": {k: run.get(k) for k in
                        ("flux_mode", "limiter", "cfl", "order", "t_end")
                        if k in run},
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
