#!/usr/bin/env python3
"""Audit figure for m33393: calibrated reference vs rerun nx=800 profile.

Data sources (no solver call):
* reference: docs/woodward-colella-double-blast/reference/
  reference_density_calibrated.csv (digitised Dumbser et al. 2019 Fig. 21,
  y-axis calibrated)
* simulation: docs/woodward-colella-double-blast/artifacts/
  wc_blast_profile_nx800.npz (genuine solver output; peak 6.189783163404389
  matches the cj13541 rerun bit-for-bit)
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
raw = np.loadtxt(REPO / "docs/woodward-colella-double-blast/reference/"
                 "reference_density_calibrated.csv", delimiter=",", skiprows=1)
xr = raw[:, 0]
rr = 0.5 * (raw[:, 1] + raw[:, 2])

d = np.load(REPO / "docs/woodward-colella-double-blast/artifacts/"
            "wc_blast_profile_nx800.npz")
xm, rm = d["x_got"], d["rho_got"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(xr, rr, "b-", lw=2,
         label="Reference (Dumbser et al. 2019, Fig. 21, calibrated)")
ax1.plot(xm, rm, "r--", lw=1.5, label="TensorFVM rerun (nx=800, HLLC/MC)")
ipk = int(rm.argmax())
ax1.plot(xm[ipk], rm[ipk], "ro", ms=8)
ax1.annotate(f"peak {rm[ipk]:.4f} @ x={xm[ipk]:.4f}\n"
             f"(ref 6.3181, err 2.03%)",
             xy=(xm[ipk], rm[ipk]), xytext=(0.55, 5.6),
             arrowprops=dict(arrowstyle="->"), fontsize=9)
ax1.set_xlabel("x")
ax1.set_ylabel("density $\\rho$")
ax1.set_title("Full window x $\\in$ [0.4, 1]")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)
ax1.set_xlim(0.4, 1.0)

ax2.plot(xr, rr, "b-", lw=2, label="Reference (calibrated)")
ax2.plot(xm, rm, "r--", lw=1.5, label="TensorFVM rerun (nx=800)")
ax2.set_xlabel("x")
ax2.set_ylabel("density $\\rho$")
ax2.set_title("Peak region zoom")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)
ax2.set_xlim(0.70, 0.86)
ax2.set_ylim(4.5, 6.8)

fig.suptitle("Woodward-Colella double blast, t=0.038 - independent rerun "
             "(m33393, job cj13541)", fontsize=11)
fig.tight_layout()
out = Path(__file__).parent / "audit_density_profile.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
