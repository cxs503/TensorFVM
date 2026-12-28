#!/usr/bin/env python3
"""Render the FVM-HEAT-CONDUCTION-MMS figures from run.py artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent


def main(base: Path = BASE) -> None:
    base = Path(base)
    figures = base / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    results = json.loads((base / "results.json").read_text(encoding="utf-8"))
    finest = max(results["rows"], key=lambda row: row["nx"])
    n = int(finest["nx"])
    data = np.load(base / f"fields_n{n}.npz")
    x = data["x"]
    y = data["y"]
    computed = data["u_computed"]
    exact = data["u_exact"]
    error = data["error"]

    # --- field cloud maps -------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    panels = [
        (computed, f"computed $u_h$ (n={n})"),
        (exact, "analytic $u=\\sin(\\pi x)\\sin(\\pi y)$"),
        (error, "error $u_h-u$"),
    ]
    for ax, (field, title) in zip(axes, panels):
        image = ax.imshow(
            field, origin="lower", extent=(0, 1, 0, 1), aspect="equal",
            cmap="viridis" if "error" not in title else "coolwarm",
        )
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(image, ax=ax, shrink=0.85)
    fig.suptitle(f"2D steady heat conduction MMS on [0,1]^2 ({n}x{n} cells)")
    fig.savefig(figures / f"field_n{n}.png", dpi=150)
    plt.close(fig)

    # --- convergence and centerline comparison ----------------------------
    rows = results["rows"]
    h = np.array([row["h"] for row in rows], dtype=float)
    l2 = np.array([row["l2_error_centroid"] for row in rows], dtype=float)
    l2_avg = np.array([row["l2_error_cell_average"] for row in rows], dtype=float)
    order = results["got"]["convergence_order"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    ax = axes[0]
    ax.loglog(h, l2, "o-", label="centroid L2 error")
    ax.loglog(h, l2_avg, "s--", label="cell-average L2 error")
    reference = l2[0] * (h / h[0]) ** 2
    ax.loglog(h, reference, "k:", label="reference slope $h^2$ (p=2)")
    ax.set_xlabel("h = 1/n")
    ax.set_ylabel("L2 error")
    ax.set_title(f"Grid convergence: fitted log-log slope p = {order:.6f}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.invert_xaxis()

    # Centerline profile at the row nearest y=0.5 on the finest grid.
    ax = axes[1]
    j = int(np.argmin(np.abs(y - 0.5)))
    ax.plot(x, computed[j], "o", ms=3, label="computed $u_h$")
    ax.plot(x, exact[j], "-", lw=1.2, label="analytic $u$")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.set_title(f"Centerline profile at y={y[j]:.6f}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.suptitle("FVM-HEAT-CONDUCTION-MMS benchmark results")
    fig.savefig(figures / "convergence.png", dpi=150)
    plt.close(fig)
    print("wrote", figures / f"field_n{n}.png", figures / "convergence.png")


if __name__ == "__main__":
    main()
