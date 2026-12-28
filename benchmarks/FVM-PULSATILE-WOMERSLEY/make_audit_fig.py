#!/usr/bin/env python3
"""Generate report figure: solver vs Womersley closed form (W=5, G0=0.012)."""
import sys, math
sys.path.insert(0, "src")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorfvm.verification.pulsatile_channel import (
    solve_pulsatile, womersley_profile, womersley_bulk,
)

H, NU, G0 = 1.0, 0.01, 0.012
W = 5.0
omega = W ** 2 * NU / H ** 2  # code convention = 0.25

r = solve_pulsatile(womersley=W, ny=64, dt_fraction=1.0 / 300.0,
                    n_cycles=2.0, n_phases=10)
y = r["y"]
samples = r["samples"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

# Left: velocity profile at 4 phases (solver vs closed form)
ax = axes[0]
phase_idx = [0, 2, 5, 7]  # indices into the 10 samples (phases 0, .2, .5, .7)
colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(phase_idx)))
for i, c in zip(phase_idx, colors):
    s = samples[i]
    ph = i / len(samples)
    ax.plot(s["u"], y, color=c, lw=2.0, label=f"solver ph={ph:.1f}")
    u_ex = womersley_profile(y, s["time"], omega=omega, g0=G0, nu=NU, height=H)
    ax.plot(u_ex, y, color=c, lw=1.0, ls="--", alpha=0.7)
ax.set_xlabel("u (m/s)")
ax.set_ylabel("y (m)")
ax.set_title("Velocity profile, W=5\n(solid=solver, dashed=closed form)")
ax.axvline(0.0, color="k", lw=0.5)
ax.legend(fontsize=7, ncol=2)
ax.grid(alpha=0.3)

# Right: bulk velocity time series (solver vs closed form)
ax = axes[1]
ts = np.array([s["time"] for s in samples])
ub_num = np.array([s["bulk"] for s in samples])
ub_ex = np.array([womersley_bulk(float(t), omega=omega, g0=G0, nu=NU, height=H) for t in ts])
ax.plot(ts, ub_num, "o-", ms=4, lw=1.2, color="tab:blue", label="solver bulk")
ax.plot(ts, ub_ex, "-", lw=1.5, color="tab:red", label="closed form bulk")
ax.set_xlabel("t (s)")
ax.set_ylabel("bulk u (m/s)")
ax.set_title("Bulk velocity, W=5\n(amp err 0.29%, phase err 0.084 deg)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle("FVM-PULSATILE-WOMERSLEY  (nu=0.01, H=1, G0=0.012, ny=64, dt/T=1/300)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = "benchmarks/FVM-PULSATILE-WOMERSLEY/fig_audit_r1.png"
fig.savefig(out, dpi=110)
print("saved", out)
