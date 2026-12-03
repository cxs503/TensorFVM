# Gas crossing the sides and ends of a Hysing skirt control volume

The [terminal radius study](HYSING-SKIRT-LATERAL-DISTANCE.md) measured a centreward bias relative to TP2D and FreeLIFE at 24 cells/diameter. Use the same 1 × 2 m tank, 0.5 m initial bubble, densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s² and tension 1.96 N/m. Repeat each original RT0 trajectory twice from rest. Check every stable accepted time against its archived clock and compare the entire final fraction field with its archived field.

In the band 9/16 ≤ y ≤ 10/16 m, group the reflected column pairs into eight equal shells of width 1/16 m using radius |x−0.5 m|. The shell graph has nine radial faces. Subtract the left half's signed x flux from the right half's flux to obtain signed outward area transport. Vertical inflow equals the lower-face flux minus upper-face flux. For each shell and each of twelve quarter-second windows, check that these face contributions plus compression and limiter changes recover the independently summed gas area. The table sums the four shells at radius ≥ 1/4 m over the full trajectory; all table areas are in cm². Positive entries increase gas in this outer region.

| Cells/diameter | Model | Initial | Net radial inflow | Net vertical inflow | Compression + bounds | Final |
|---:|---|---:|---:|---:|---:|---:|
| 16 | rt0_capillary | 0.0000 | 99.0807 | -83.0245 | 0.000000 | 16.0562 |
| 16 | rt0_subcells2 | 0.0000 | 49.4842 | -49.4842 | 0.000000 | 0.0000 |
| 24 | rt0_capillary | 0.0000 | 88.6944 | -78.8541 | 0.000000 | 9.8403 |
| 24 | rt0_subcells2 | 0.0000 | 44.8136 | -35.9935 | 0.000000 | 8.8201 |

At 3 s the outer-region reference areas are TP2D 17.5682, FreeLIFE 21.7910 and MooNMD 0.0000 cm², integrated from their independent outlines. Maximum absolute conservation residual in any shell/window is 1.58e-17 m². Published outlines constrain the terminal inventory. The flux decomposition describes the computed solver trajectories.

[rt0_capillary_skirt_radial_flux_16](artifacts/leg_hysing/rt0_capillary_skirt_radial_flux_16.json) · [rt0_subcells2_skirt_radial_flux_16](artifacts/leg_hysing/rt0_subcells2_skirt_radial_flux_16.json) · [rt0_capillary_skirt_radial_flux_24](artifacts/leg_hysing/rt0_capillary_skirt_radial_flux_24.json) · [rt0_subcells2_skirt_radial_flux_24](artifacts/leg_hysing/rt0_subcells2_skirt_radial_flux_24.json)

```sh
python -m pip install -e '.[dev]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_skirt_radial_flux.py tests/test_hysing_skirt_radius.py
python scripts/verify_hysing_skirt_radial_flux.py "$ref" "$archive" --model rt0_capillary --cells 16 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_skirt_radial_flux_16.json
python scripts/verify_hysing_skirt_radial_flux.py "$ref" "$archive" --model rt0_subcells2 --cells 16 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_skirt_radial_flux_16.json
python scripts/verify_hysing_skirt_radial_flux.py "$ref" "$archive" --model rt0_capillary --cells 24 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_skirt_radial_flux_24.json
python scripts/verify_hysing_skirt_radial_flux.py "$ref" "$archive" --model rt0_subcells2 --cells 24 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_skirt_radial_flux_24.json
```
