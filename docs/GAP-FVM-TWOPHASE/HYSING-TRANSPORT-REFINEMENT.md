# Hysing Case 2 spatial and temporal transport controls

Both 64-cell initializations have already lost their majority-gas cells below y = 0.8125 m at 2.5 s. The following controls examine the influence of spatial transport during the retreat through that cut, and the sensitivity of terminal breakup to the subsequent time integration.

## Transport on coarse faces of the same fine velocity field

Start at the first accepted fine step at or beyond 2.4 s. Area-average the phase in each 2 × 2 block onto the 32-cell mesh. During each fine step average the two coplanar fine normal velocities onto their shared coarse face. The coarse cell divergence is then exactly the block average of the fine divergence. Advance a passive coarse Youngs PLIC field with these velocities and the fine solver's time steps and sweep order. At 2.5 s compare it to the coupled fine phase averaged onto the same coarse mesh. For the geometric comparison both endpoint fields are reconstructed on that mesh.

| Initialization | Fine steps | Initial skirt (m²) | Terminal fine skirt (m²) | Terminal passive coarse skirt (m²) | Whole geometric Jaccard | Skirt geometric Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| Sampled disk | 1597 | 0.00084132 | 0.00008703 | 0.00029617 | 0.99620 | < 3e-11 |
| Integrated disk | 1596 | 0.00085358 | 0.00008868 | 0.00029861 | 0.99619 | < 3e-11 |

The coarse transport retains 3.40 and 3.37 times as much gas below the cut as the coupled fine transport. No field has a majority-gas cell below the cut when observed on the coarse grid at 2.5 s. In both runs the two endpoint fields conserve global area to within 8e-16 m² over the window. These runs isolate the consequences of coarse fraction reconstruction and face-velocity averaging with prescribed flow. A separately coupled coarse solver would also change the velocity through momentum feedback. The digitized reference contours supply no intermediate-time skirt target. The analytical moving-slab regression checks that transport with the restricted velocity reproduces both exact fine and coarse cell averages for a translating planar interface. [Cross-mesh measurements](artifacts/leg_hysing/restricted_skirt_transport_64_to_32.json)

A second coarse copy starts each step from the restricted fine phase. Its signed skirt transfer minus the fine transfer measures the immediate coarse transport error. Subtracting this reset transfer from the evolving coarse transfer measures the effect of carrying the coarse phase error into subsequent steps. The sum includes upward export, downward return, compression and bounds repair. From 2.4 to 2.5 s the sampled disk retains an excess of 0.00020914 m². Single-step differences explain 0.00012199 m² (58.3%), while accumulated state differences explain 0.00008716 m². The integrated disk gives 0.00012277 and 0.00008716 m² (58.5% and 41.5%). Reduced upward export dominates both balances. Both decompositions close within 2.2e-16 m². A prescribed counterflow with one pure gas subface moving up and its liquid neighbour moving down verifies the single-step sign and units analytically. Add `--split-error` to the restricted transport commands to reproduce these terms.

## Halving the final adaptive time step

Branch the sampled-disk solver at exactly 2.5 s. In each branch keep the grid, initial state, materials, Jacobi pressure preconditioner and Youngs reconstruction fixed. The half-step branch uses half the locally stable step until 3 s. All three skirt columns are geometric Jaccard against the corresponding independent terminal polygon.

| Cells per diameter | Time step | Height (m) | Rise speed (m/s) | Detached contours | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | Standard | 1.1473955 | 0.2215660 | 4 | < 1e-12 | 0.00262 | 0.05799 |
| 16 | Half | 1.1474075 | 0.2214836 | 4 | < 1e-12 | 0.00259 | 0.05793 |
| 32 | Standard | 1.1454250 | 0.2202867 | 2 | < 1e-12 | 0.01961 | 0.13734 |
| 32 | Half | 1.1454288 | 0.2202915 | 2 | < 1e-12 | 0.01780 | 0.14348 |

The half-step branches take 1002 and 3987 steps. Terminal detached-contour counts agree on each mesh. The change in 32-cell skirt Jaccard is −0.00181 against FreeLIFE and +0.00614 against MooNMD. Halving the late step does not recover TP2D skirt overlap. The test covers the last half second and cannot establish time-step independence earlier in breakup. [Half-step physical flux budgets, contours and errors](artifacts/leg_hysing/late_drainage_half_step.json) · [Standard-step geometric comparisons](artifacts/leg_hysing/geometric_reference_overlap.json)

An iterative least-squares PLIC variant has also been tested against independent disk geometry, translated digitized fragments and coupled endpoints. [LVIRA reconstruction and transport](HYSING-LVIRA.md)

## Reproduce

Set LETHE to a checkout containing revision `156cc051038a296fb16897f1a942c54d6b3b44ba`.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_restricted_transport.py --cpd 64
python scripts/verify_hysing_restricted_transport.py --cpd 64 --exact-disc
python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 --late-dt-factor .5 --geometric-overlap
python -m pytest -q tests/test_hysing_restricted_transport.py
```

## Changing the coupled reconstruction before the skirt retreats

Two branches of the sampled disk switch the PLIC normal from Youngs to ELVIRA at 2.0 or 2.5 s. Both use AMG, divergence curvature, the same full stress and face momentum transport. These two times are already integration endpoints in the baseline, so the earlier branch introduces no additional clipped time step. The phase and velocity continue to evolve together.

| Cells per diameter | Switch time (s) | Height at 3 s (m) | Rise speed at 3 s (m/s) | Detached contours | TP2D skirt geometric Jaccard | FreeLIFE | MooNMD |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.5 | 1.146435 | 0.220789 | 4 | < 1e-12 | 0.01937 | 0.09141 |
| 16 | 2.0 | 1.145431 | 0.216352 | 4 | < 1e-12 | 0.03565 | 0.21019 |
| 32 | 2.5 | 1.145276 | 0.219908 | 2 | 0.00018 | 0.02999 | 0.14801 |
| 32 | 2.0 | 1.145398 | 0.220033 | 2 | 0.07585 | 0.01822 | 0.03152 |
| 64 | 2.5 | 1.142112 | 0.219279 | 0 | < 1e-12 | < 1e-12 | 0.000467 |
| 64 | 2.0 | 1.142200 | 0.219306 | 0 | < 1e-12 | < 1e-12 | < 1e-12 |

At 16 cells the earlier change increases geometric agreement against FreeLIFE and MooNMD while TP2D continues to have negligible common skirt area. At 32 cells the trend changes. The earlier switch produces two satellites of 0.0000902 and 0.0000786 m² at heights 0.6267 and 0.6282 m. Their TP2D overlap improves while agreement with the other two outlines decreases. At 64 cells both switches yield zero detached contours at 3 s. The TP2D improvement at 32 cells disappears on refinement. The physical reference comparison remains open. [Coupled early switch](artifacts/leg_hysing/coupled_elvira_early_amg.json) · [Coupled late switch](artifacts/leg_hysing/coupled_elvira_late_amg.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 64 --pressure-preconditioner amg --late-reconstruction elvira --reconstruction-start 2 --geometric-overlap
python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 64 --pressure-preconditioner amg --late-reconstruction elvira --reconstruction-start 2.5 --geometric-overlap
```

The [half-face PLIC transport comparison](HYSING-HALF-FACE-TRANSPORT.md) measures how much of the local skirt error changes when each coarse face retains two normal speeds.
