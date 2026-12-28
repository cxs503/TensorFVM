# FVM-WOODWARD-COLELLA-DOUBLE-BLAST

**Woodward & Colella (1984) 1D double blast wave interaction** — TensorFVM
benchmark case (code `FVM-WOODWARD-COLELLA-DOUBLE-BLAST`, anchor
`BENCH-FVM-WOODWARD-COLELLA-DOUBLE-BLAST`).

## 1. Problem

The one-dimensional "two interacting blast waves" problem of Woodward & Colella
(1984): a closed tube of unit length with three pressure plateaus
(`p = 1000 | 0.01 | 100`, `rho = 1`, `u = 0`), reflective walls at both ends,
run to `t = 0.038`. The two blast waves, their reflections off the walls and the
collision of the resulting shocks interact, producing a shock/rarefaction/contact
structure with no closed-form solution — it is a **numerical reference**
benchmark. The density profile on the published window `x in [0.4, 1]` is
compared against a high-resolution digitised reference.

## 2. Parameter table

| Parameter | Value |
|---|---|
| `nx` | 800 |
| `dx` | 1.25e-3 |
| `rho` | 1 |
| `gamma` | 1.4 |
| `t_end` | 0.038 |
| `domain` | [0,1] closed tube, reflective walls |
| `p_left` / `p_middle` / `p_right` | 1000 / 0.01 / 100 |
| `flux` | HLLC + MUSCL-Hancock (MC limiter) |
| `window` | x in [0.4, 1] |
| `low_plateau` window | x in [0.42, 0.98] |

## 3. Reference values (with source)

| Quantity | Reference value | Source |
|---|---|---|
| `peak_density` | 6.3181 | Dumbser, M. et al. (2019), J. Comput. Phys. (arXiv:1902.07773), Fig. 21 'Reference' curve = **pure RPJ solution on 3200 cells at T=0.038**; digitised from PDF vector paths (two independent passes agree to 3e-5); y-axis calibrated (+0.02202 bias corrected). Locator: `docs/woodward-colella-double-blast/reference/reference_density_calibrated.csv` |
| `l1_relative` (tolerance) | 0.1 | Ledger tolerance for CASE-WOODWARD-COLELLA (<10%); resolution-honest integral norm over the digitised window. Locator: `src/tensorfvm/compressible/wc_reference.py` (`TOLERANCE_PERCENT=10.0`) |

The reference chain was independently verified (audit m33393) against two
in-repo open-access restatements of the W&C 1984 datum: Dumbser et al. 2019
(arXiv:1902.07773) Sec. 5.1.4 + Fig. 21, and Fu et al. (arXiv:2109.14340)
Eq. (37) — both confirm the initial datum `(1,0,1000 | 1,0,0.01 | 1,0,100)`,
reflective walls and `t = 0.038`.

## 4. Tolerance

`rel_tol = 0.1` (10%) on `peak_density`; the same 10% ledger tolerance applies
to `l1_relative`, `window_mass` and `low_plateau`. Positional metrics
(`peak_position`, `faces`) use an absolute tolerance of 0.02 (a few cells at
`dx = 1.25e-3`).

## 5. Ref vs got comparison (numbers from `result.json` / `results.json`)

| Metric | Ref | Got | Error | Pass |
|---|---|---|---|---|
| `peak_density` | 6.3180935 | 6.1897832 | 2.031% | ✅ (<10%) |
| `peak_position` | 0.777951 | 0.780625 | 0.002674 (abs) | ✅ (<0.02) |
| `l1_relative` | — | 0.020086 | 2.009% | ✅ (<10%) |
| `window_mass` | 0.9353426 | 0.9351565 | 0.020% | ✅ (<10%) |
| `low_plateau` | 0.179129 | 0.1794491 | 0.179% | ✅ (<10%) |
| `faces` (4 steepest) | [0.646917, 0.761947, 0.798957, 0.865974] | [0.646875, 0.763125, 0.799375, 0.865625] | max 0.001178 (abs) | ✅ (<0.02) |

**Verdict: PASS** — all six metrics within the declared 10% tolerance
(`result.json` → `acceptance.status = "passed"`, 6/6 criteria;
`verdict.json` → `PASS`).

## 6. Reproduction

```bash
# one-click runner (writes result.json + results.json + density_profile.png)
cd <repo-root>
PYTHONPATH=src python benchmarks/FVM-WOODWARD-COLELLA-DOUBLE-BLAST/run.py

# equivalent CLI (suggested command from spec.json)
PYTHONPATH=src python -m tensorfvm.compressible.wc_reference --nx 800 --calibrated
```

**Runtime:** ~91 s wall (1m36s) on a single node; the solver is a 1D 800-cell
Euler run (HLLC + MUSCL-Hancock, MC limiter) — well under the 10-minute local
threshold, no cluster submission required.

**Figures:** `density_profile.png` (reference vs simulation, window [0.4,1]),
`audit_density_profile.png` (independent-audit figure).

## 7. Limitations

* The reference is a **published numerical solution** (pure RPJ @ 3200 cells),
  not an exact solution; the double-blast peak is scheme-dependent (documented
  peak anomaly, `tests/test_wc_peak_anomaly.py`), so the 2.03% peak error mixes
  solver error with reference-scheme dissipation. Within the declared 10%
  tolerance either way.
* The PDF itself is not in-repo (sha256 only); digitisation fidelity rests on
  the two-pass agreement (3.1e-5) plus the geometric axis calibration, both
  verified in-repo.
* `low_plateau` is well-posed **only** with the y-axis-calibrated reference
  (systematic +0.02202 density-unit bias removed); with the uncorrected
  reference it is excluded from the primary verdict (see
  `docs/CASE-WOODWARD-COLELLA-calibration-bias.md`).
* Knowledge-base engine (127.0.0.1:8021) was offline during the audit —
  recorded as ecosystem friction; the two in-repo open-access sources were used
  instead.

## 8. Files

| File | Purpose |
|---|---|
| `spec.json` | TensorBench contract (benchmark/workload/metrics/acceptance) |
| `case.json` | Case parameters |
| `run.py` | One-click runner |
| `result.json` | Schema-aligned run record (benchmark-result.schema.json v1.0.0) |
| `results.json` | Raw `wc_reference` metric snapshot |
| `verdict.json` | Verdict (PASS) |
| `audit.json` | Independent audit trail (m33393: rerun cj13541 + independent metrics cj13547) |
| `density_profile.png` | Reference vs simulation comparison |
