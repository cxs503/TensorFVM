# Vertex pressure jump from four supported height-function curvatures

A complete monotone height column provides a curvature estimate even if the cell at its centre lies entirely in one phase. With `--graph-vertices`, use the arithmetic mean of the four incident cell-centre estimates if each has height-function support. Elsewhere use the existing mixed-cell-weighted reconstruction. This option applies to the RT0 interface-traction formulation.

Test z=0.5+0.07 cos(2πx+φ) m at wavelength 1 m and surface tension 1.96 N/m. Compare the bilinear jump against −σz″/(1+z′²)^(3/2) by arclength on [0.125,0.875] m. Split at grid crossings and repeat the integral with 12 and 24 Gauss points. The figures below use five-column heights without curvature smoothing.

| Cells/wavelength | Phase (rad) | Previous RMS (Pa) | Four-supported RMS (Pa) |
|---:|---:|---:|---:|
| 32 | 0.00 | 0.102048 | 0.027012 |
| 32 | 0.31 | 0.097601 | 0.027828 |
| 64 | 0.00 | 0.049680 | 0.006794 |
| 64 | 0.31 | 0.048419 | 0.007032 |
| 128 | 0.00 | 0.022408 | 0.001762 |
| 128 | 0.31 | 0.023147 | 0.001841 |

For the 0.25 m radius Hysing disc the liquid-minus-gas reference is −7.84 Pa. At an offset of (¼,⅜) cells and 16 cells per diameter, RMS falls from 0.048489 to 0.047588 Pa. Two runs reproduce each analytic benchmark. The public solver at 8 cells per diameter gives the same physical samples through 0.03 s with density units of 1 and 999 kg/m³. Longer coupled trajectories require separate verification.

[rt0_graph_vertices_wave](artifacts/leg_hysing/rt0_graph_vertices_wave.json) · [rt0_graph_vertices_circle](artifacts/leg_hysing/rt0_graph_vertices_circle.json) · [rt0_graph_vertices_cli_1](artifacts/leg_hysing/rt0_graph_vertices_cli_1.json) · [rt0_graph_vertices_cli_999](artifacts/leg_hysing/rt0_graph_vertices_cli_999.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_rt0_interface_jump.py tests/test_hysing_rt0_formulations.py
python scripts/verify_rt0_wave_traction.py --graph-vertices --check-against "$d/rt0_graph_vertices_wave.json"
python scripts/verify_hysing_circle_traction.py --graph-vertices --check-against "$d/rt0_graph_vertices_circle.json"
python -m tensorfvm.twophase_gap.hysing_rt0 "$d/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --pressure-refinement 2 --formulation rt0_matched_specific_jump --canonical-material-units --fourth-order-jump --graph-vertices --density-unit 1 >/tmp/graph-cli-1.json
cmp /tmp/graph-cli-1.json "$d/rt0_graph_vertices_cli_1.json"
python -m tensorfvm.twophase_gap.hysing_rt0 "$d/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --pressure-refinement 2 --formulation rt0_matched_specific_jump --canonical-material-units --fourth-order-jump --graph-vertices --density-unit 999 >/tmp/graph-cli-999.json
cmp /tmp/graph-cli-999.json "$d/rt0_graph_vertices_cli_999.json"
```
