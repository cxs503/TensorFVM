# Pressure-projection ordering on the frozen Hysing Case 2 bubble

Start from the exact circular gas fraction in the standard 1 × 2 m box, at rest. Apply one gravity and viscosity projection at Δt = 0.001 s with 2 × 2 RT0 child cells per transport cell. Densities (gas/liquid) are 1/1000 kg/m³, viscosities 0.1/10 Pa·s and vertical acceleration −0.98 m/s². Surface tension and interface advection are excluded from this isolated load. Use the optional Hysing RT0 CLI flag `--symmetric-ordering` to select SuperLU minimum degree on the pattern of A+Aᵀ. Count stored entries of L and U after factoring the identical matrix with each ordering, including both diagonals. Compare physical fields from the ordinary and optional projection paths.

| Cells/diameter | Matrix entries | COLAMD L+U | MMD L+U | Reduction | Max pressure difference (Pa) | Max face speed difference (m/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 24453 | 189252 | 155868 | 17.64% | 8.527e-13 | 2.906e-17 |
| 16 | 102117 | 1351515 | 891640 | 34.03% | 2.842e-12 | 1.184e-16 |
| 24 | 233029 | 4111604 | 2346626 | 42.93% | 5.014e-11 | 1.934e-16 |
| 32 | 417189 | 8551320 | 4689002 | 45.17% | 3.581e-11 | 2.186e-16 |

Across twelve independent layered controls, the maximum differences against the dense mixed velocity–pressure solution are 7.784e-12 m/s and 3.882e-08 Pa. The largest pressure error against the analytic hydrostatic cell mean is 6.537e-13 Pa. The [archived results](artifacts/leg_hysing/rt0_symmetric_ordering.json) include relative residuals, discrete divergence, each layered control and the SciPy version. Counts depend on the factorization implementation. These measurements cover a frozen initial state and do not establish wall-clock speed or three-second trajectory accuracy.


```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_rt0_pressure.py tests/test_hysing_rt0_formulations.py tests/test_rt0_velocity_state.py tests/test_rt0_subface_transport.py
python scripts/verify_hysing_rt0_ordering.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_symmetric_ordering.json
```
