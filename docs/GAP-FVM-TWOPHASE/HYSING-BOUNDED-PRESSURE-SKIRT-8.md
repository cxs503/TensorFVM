# Full-tank Case 2 with an energy-bounded pressure projection at eight cells per diameter

Keep the original 1 × 2 m sealed tank and the published material properties. Evolve a 16 × 32 full grid to 3 s with arithmetic incremental pressure and with the bounded total-pressure projection from the moving liquid fractions. Each SI trajectory selects its own stable steps. Repeat both from rest. Record the gas-weighted velocity at every accepted instant and integrate each velocity error on the union of the numerical and reference time knots from 0.01 to 3 s. At 3 s intersect gas reconstructed within each cell with each independent polygon, below the existing skirt cut. The area difference includes both excess and missing gas.

| Pressure | Reference | Speed RMS (mm/s) | Terminal signed speed (mm/s) | Skirt symmetric difference (cm²) | Skirt intersection / union |
|---|---|---:|---:|---:|---:|
| arithmetic | TP2D | 23.4373 | -16.7853 | 257.4936 | 0.00007 |
| arithmetic | FreeLIFE | 19.8368 | -5.3260 | 250.6079 | 0.06836 |
| arithmetic | MooNMD | 21.2388 | -13.1428 | 221.8062 | 0.07449 |
| plic_bounded | TP2D | 6.9912 | -6.4130 | 25.6843 | 0.00000 |
| plic_bounded | FreeLIFE | 6.0830 | +5.0464 | 55.3586 | 0.00162 |
| plic_bounded | MooNMD | 4.9943 | -2.7704 | 25.6301 | 0.00063 |

Separately repeat the bounded trajectory with base densities of 1 and 1000 kg/m³, sharing the smaller stable step after a step-size mismatch. The unit gate is False; peak conversion differences are 0.00093574 in fraction, 0.014322 m/s in face velocity and 130.43 Pa. The freely stepped SI shape and the paired unit run have separate time-step histories. The single-grid comparison leaves resolution dependence open.

[bounded_case2_shape_8_arithmetic](artifacts/leg_hysing/bounded_case2_shape_8_arithmetic.json) · [bounded_case2_shape_8_plic_bounded](artifacts/leg_hysing/bounded_case2_shape_8_plic_bounded.json) · [bounded_case2_density_8](artifacts/leg_hysing/bounded_case2_density_8.json) · [bounded_case2_shape_8_summary](artifacts/leg_hysing/bounded_case2_shape_8_summary.json)

Follow the [pinned FEATFLOW setup](HYSING-FEATFLOW-GRID.md) and run from the TensorFVM root.

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ref=reference-ff/src/assets/files/bubble2
for model in arithmetic plic_bounded; do python scripts/verify_hysing_bounded_shape.py "$ref" --cells 8 --model "$model" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/bounded_case2_shape_8_$model.json >/dev/null || exit 1; done
python scripts/verify_hysing_moving_pressure.py "$ref" --cells 8 --model plic_bounded --duration 3 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/bounded_case2_density_8.json >/dev/null
```
