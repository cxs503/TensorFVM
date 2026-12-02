# Signed phase and moment transfers on Hysing MAC faces

For each interior MAC face the two normal Courant numbers define a velocity varying affinely between its endpoints. On either side, intersect each donor phase representation with the region crossing the face during the frozen sweep. Record positive and negative phase transfers separately, along with both components of their first moment in the donor frame. A single face can receive material from both sides. [Phase representation](HYSING-CONSERVATIVE-MOMENT-REMAP.md)

The analytic matrix independently clips two oblique donor polygons at each of 192 faces per axis. In each axis 98 profiles change sign. Across both axes and signs there are 768 area measurements and 1,536 donor-moment measurements. For a fully occupied face with endpoint displacements −0.5 and +0.5 cells, the exact two swept triangles each occupy 1/8 of a cell, with donor-frame moment components of magnitude 1/24. [Signed errors and polygon source digests](artifacts/leg_hysing/native_moment_face_transfers.json)

## Original shapes swept by the computed terminal velocities

Run Case 2 with component curvature from 1.5 s, flux-corrected momentum and implicit stress to 3 s. Take the resulting MAC velocities and reconstruct their endpoint speeds. Use a single trial step bounded by both the solver's stable step and endpoint Courant number 0.45. Place each original reference shape on that same velocity field. Its exact swept phase is integrated directly over the native polygon intervals in horizontal or vertical slabs. Split slabs at all crossings between the fixed face, its displaced edge and the polygon sides. A two-point Gauss rule integrates the resulting areas and first moments.

The single-plane arm uses Youngs phase geometry. The moment arm receives the native subcell first moments and conservatively fits the phase. Sum the absolute face area errors in mixed donors over both axes and signs, then divide by their native total swept area. Moment errors are the sum of absolute errors in both physical donor-centred components. The trial measures one transport operation, with no feedback to pressure or momentum.

| Cells per diameter | Group | Youngs area error (%) | Moment area error (%) | Youngs moment error (m³) | Moment method error (m³) |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 2.723 | 1.299 | 5.089e-06 | 2.45e-06 |
| 16 | FreeLIFE | 13.692 | 4.371 | 2.108e-05 | 7.85e-06 |
| 16 | MooNMD | 10.079 | 3.827 | 1.783e-05 | 7.629e-06 |
| 32 | TP2D | 1.967 | 0.689 | 7.907e-07 | 3.137e-07 |
| 32 | FreeLIFE | 11.698 | 3.006 | 4.564e-06 | 1.205e-06 |
| 32 | MooNMD | 7.796 | 1.295 | 3.282e-06 | 5.751e-07 |
| 64 | TP2D | 1.251 | 0.460 | 7.982e-08 | 2.923e-08 |
| 64 | FreeLIFE | 6.989 | 2.096 | 5.192e-07 | 1.735e-07 |
| 64 | MooNMD | 8.491 | 1.256 | 5.687e-07 | 1.025e-07 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_moment_face_flux.py
python scripts/verify_hysing_native_moment_flux.py "$FEATFLOW" --cpd 16 32 64
```
