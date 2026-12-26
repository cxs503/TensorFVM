#!/usr/bin/env python3
"""Generate the report figures from the diagnostics JSON files (zero hand copy).

Figure 1: Cl/Cd iteration history on the stable under-resolved grid vs the
          verified TMR reference band.
Figure 2: wall-resolved attempt - momentum-residual growth per iteration
          (the divergence evidence) plus the spec-grid y+ profile.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

a = json.loads((RES / "diagA_64x32_stretch2.5.json").read_text())
b = json.loads((RES / "diagB_128x64_stretch12.json").read_text())
d = json.loads((RES / "diagD_mesh_yplus.json").read_text())
ref = json.loads((RES / "ref_check.json").read_text())

vCl = ref["verified_ref"]["Cl"]
vCd = ref["verified_ref"]["Cd"]

# ---- Figure 1: force histories vs verified reference -----------------------
fh = a["force_history"]
its = [f["iteration"] for f in fh]
cls = [f["cl"] for f in fh]
cds = [f["cd"] for f in fh]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(its, cls, "-", color="#1f77b4", label="TensorFVM 64x32, stretch 2.5")
ax1.axhline(vCl, color="crimson", ls="--",
            label=f"TMR SA reference Cl={vCl:.4f}")
ax1.axhline(ref["designed_ref"]["Cl"], color="darkorange", ls=":",
            label=f"designed ref Cl={ref['designed_ref']['Cl']}")
ax1.set_xlabel("SIMPLE iteration")
ax1.set_ylabel("Cl")
ax1.set_title("Lift coefficient (stable but under-resolved grid)")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)

ax2.semilogy(its, cds, "-", color="#1f77b4", label="TensorFVM 64x32, stretch 2.5")
ax2.axhline(vCd, color="crimson", ls="--",
            label=f"TMR SA reference Cd={vCd:.5f}")
ax2.axhline(ref["designed_ref"]["Cd"], color="darkorange", ls=":",
            label=f"designed ref Cd={ref['designed_ref']['Cd']}")
ax2.set_xlabel("SIMPLE iteration")
ax2.set_ylabel("Cd")
ax2.set_title("Drag coefficient (stable but under-resolved grid)")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "fig1_force_history.png", dpi=130)
plt.close(fig)

# ---- Figure 2: divergence evidence + y+ profile ----------------------------
mom = [h["momentum"] for h in b["history"]]
itb = [h["iteration"] for h in b["history"]]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.semilogy(itb, mom, "o-", color="crimson")
ax1.set_xlabel("SIMPLE iteration")
ax1.set_ylabel("momentum residual (normalised)")
ax1.set_title("Wall-resolved attempt (128x64, stretch 12, y+~1):\n"
              "momentum residual grows ~10x per iteration")
ax1.grid(alpha=0.3)

# y+ along the surface: reconstruct from the mesh diagnostic (per-face first
# cell distance is not saved per face; show min/mean/max as bars instead).
yp = d["yplus_estimate_u_tau_0.0387"]
bars = [yp["min"], yp["mean"], yp["max"]]
ax2.bar(["min", "mean", "max"], bars, color=["#2ca02c", "#ff7f0e", "#d62728"])
ax2.axhline(1.0, color="crimson", ls="--", label="spec requirement y+ = 1")
ax2.set_yscale("log")
ax2.set_ylabel("first-cell y+ (flat-plate u_tau estimate)")
ax2.set_title("Spec-sized grid 256x64, stretch 12:\ny+ fails the <=1 requirement "
              "on most of the surface")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(FIG / "fig2_divergence_yplus.png", dpi=130)
plt.close(fig)

print("figures written:", [p.name for p in FIG.iterdir()])
