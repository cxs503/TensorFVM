# Case 2 trajectory sensitivity to pressure ordering

Use the 1 × 2 m Hysing tank, gas/liquid densities 1/1000 kg/m³, viscosities 0.1/10 Pa·s, gravity 0.98 m/s² and surface tension 1.96 N/m. Start with a circular bubble of diameter 0.5 m. Integrate the specific-clock RT0 model with SI coefficients and two pressure cells per axis in each transport cell to 3 s. Sample ELVIRA observations on each reference clock. Compute the unweighted RMS of the signed errors at those sample times and the largest paired change when switching pressure ordering. Four trajectories were independently rerun. All archived reports identify the independent reference source and digest.

| Cells/diameter | Reference | Observable | Samples | Default RMS | Symmetric RMS | Max paired difference |
|---:|---|---|---:|---:|---:|---:|
| 8 | FreeLIFE | centroid_y_m | 60 | 1.59527 | 1.59527 | 0.000227505 |
| 8 | FreeLIFE | rise_velocity_m_s | 60 | 10.3315 | 10.3314 | 0.000368942 |
| 8 | MooNMD | centroid_y_m | 60 | 5.25377 | 5.25366 | 0.000227505 |
| 8 | MooNMD | rise_velocity_m_s | 60 | 10.9007 | 10.9007 | 0.000368942 |
| 8 | TP2D | centroid_y_m | 60 | 5.63942 | 5.6393 | 0.000227505 |
| 8 | TP2D | rise_velocity_m_s | 60 | 13.1441 | 13.144 | 0.000368942 |
| 16 | FreeLIFE | centroid_y_m | 60 | 3.90015 | 3.90015 | 6.24877e-08 |
| 16 | FreeLIFE | rise_velocity_m_s | 60 | 9.69053 | 9.69053 | 5.33601e-07 |
| 16 | MooNMD | centroid_y_m | 60 | 8.52481 | 8.52481 | 6.24877e-08 |
| 16 | MooNMD | rise_velocity_m_s | 60 | 8.36822 | 8.36822 | 5.33601e-07 |
| 16 | TP2D | centroid_y_m | 60 | 8.99572 | 8.99572 | 6.24877e-08 |
| 16 | TP2D | rise_velocity_m_s | 60 | 10.574 | 10.574 | 5.33601e-07 |

Lengths in the table are mm and speeds are mm/s. Compare the [frozen-field pressure control](HYSING-RT0-PRESSURE-ORDERING.md) with this coupled transport history.


```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 8 16; do for method in default symmetric; do opt=(); if [[ $method = symmetric ]]; then opt+=(--symmetric-ordering); fi; tensorfvm-hysing-rt0 "$d/featflow_trajectory_reference.json" --case 2 --cpd "$n" --end 3 --canonical-material-units --pressure-refinement 2 "${opt[@]}" > "/tmp/check-$n-$method.json"; python -c 'import json,sys; from scripts.check_hysing_centroid_feedback import compare; compare(*(json.load(open(p)) for p in sys.argv[1:]))' "/tmp/check-$n-$method.json" "$d/case2_ordering_${n}_$method.json"; done; done
```
