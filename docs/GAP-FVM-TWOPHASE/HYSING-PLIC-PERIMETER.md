# Measuring the perimeter of the reconstructed gas region

Use `gas_interface_perimeter(alpha, normal, cut, dx, dy)` to measure in-cell straight cuts and internal grid-face mismatches separately. Each cut length is the magnitude of the vector sum of outward normals to the four occupied face traces, weighted by physical length. On a shared face the symmetric difference of the two occupied intervals is exposed boundary. Adding these two lengths counts the boundary of the PLIC union inside the domain. Outer walls are excluded.

Integrate an analytic circle of radius 0.25 m and rasterize each independently published Case 1 outline at 3 s. Use the analytic circumference or the sum of all original polygon edge lengths as the reference. Split polygon edges at grid crossings to identify cut cells. Elsewhere enforce mathematically pure occupancy, keeping the originally integrated fraction in every crossed cell. The JSON also retains the raw-raster union error and maximum bulk-fraction change. Tiny amounts of spurious phase spread over an entire cell face can dominate a perimeter while preserving area to roundoff. These are observer controls on prescribed shapes.

| Cells/diameter | Outline | Reference (m) | Facets minus reference (mm) | Internal seams (mm) | Union minus reference (mm) |
|---:|---|---:|---:|---:|---:|
| 8 | circle | 1.5707963 | -3.16314 | 50.61854 | +47.45540 |
| 8 | TP2D | 1.7061707 | -6.31246 | 57.59095 | +51.27849 |
| 8 | FreeLIFE | 1.7070270 | -5.45883 | 58.72823 | +53.26940 |
| 8 | MooNMD | 1.7054572 | -6.53422 | 55.95888 | +49.42466 |
| 16 | circle | 1.5707963 | -0.32954 | 20.15783 | +19.82829 |
| 16 | TP2D | 1.7061707 | -0.11737 | 42.05594 | +41.93857 |
| 16 | FreeLIFE | 1.7070270 | -16.34684 | 52.48614 | +36.13929 |
| 16 | MooNMD | 1.7054572 | +3.33869 | 40.93619 | +44.27488 |
| 24 | circle | 1.5707963 | -0.81631 | 13.95717 | +13.14086 |
| 24 | TP2D | 1.7061707 | -1.99593 | 12.65645 | +10.66052 |
| 24 | FreeLIFE | 1.7070270 | -0.03200 | 12.36540 | +12.33339 |
| 24 | MooNMD | 1.7054572 | +0.21600 | 13.13692 | +13.35292 |
| 32 | circle | 1.5707963 | +0.48243 | 10.91531 | +11.39774 |
| 32 | TP2D | 1.7061707 | -0.07633 | 13.59047 | +13.51414 |
| 32 | FreeLIFE | 1.7070270 | -9.94020 | 17.99889 | +8.05869 |
| 32 | MooNMD | 1.7054572 | -1.24354 | 13.73435 | +12.49081 |
| 48 | circle | 1.5707963 | +0.07241 | 6.65379 | +6.72621 |
| 48 | TP2D | 1.7061707 | -0.32537 | 6.87755 | +6.55218 |
| 48 | FreeLIFE | 1.7070270 | -4.57522 | 10.42148 | +5.84626 |
| 48 | MooNMD | 1.7054572 | -0.08129 | 6.78074 | +6.69945 |

For the 48-cell TP2D raster, the largest correction to a bulk fraction is 1.787e-14; the raw union error was 12.83989 m.

[Reference digests and measured lengths](artifacts/leg_hysing/case1_plic_perimeter_control.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python -m pytest -q tests/test_gas_interface_perimeter.py
python scripts/verify_hysing_plic_perimeter.py ff-angular/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_plic_perimeter_control.json
```
