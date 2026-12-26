# PLIC flux through adjacent exit faces

A disk of area 0.00104445 m² (the area of one digitized TP2D satellite) travels diagonally at a constant 1 m/s along each axis. It starts inside a square of side 0.125 m and leaves completely through the upper and inward faces. The line through the exit corner parallel to the velocity divides the initial disk into the two exact exit areas. A centred trajectory gives 50% to each face. Shifting the centre horizontally by one radius divided by √2 leaves an upper circular segment of 19.5501%. The time-dependent inventory has a separate exact reference from the disk–rectangle intersection at each step. [Source of the satellite area](artifacts/leg_hysing/hysing_shape_reference.json)

The uniform periodic PLIC translation now optionally reports signed face fluxes. Inside the corner of each donor cell, a diagonal divides material that crosses the horizontal face first from material that crosses the vertical face first. Clipping each triangle by the reconstructed interface assigns the second crossing to the adjacent face. The time-integrated fluxes account for the remapped phase change in every cell for either sign of velocity. Face measurements support up to one cell of travel per direction. This control uses Youngs normals and Courant number 0.25 for both transport schemes.

| Parent diameter in cells | Disk diameter in cells | Upper exit error, centred (split / unsplit) | Upper exit error, offset (split / unsplit) | Maximum inventory error, offset (split / unsplit) |
|---:|---:|---:|---:|---:|
| 16 | 1.17 | −2.55 / <0.001 | +2.99 / −2.19 | 29.71 / 23.12 |
| 32 | 2.33 | +3.26 / <0.001 | +0.46 / +0.007 | 3.55 / 3.42 |
| 64 | 4.67 | −0.30 / <0.001 | +0.64 / +0.083 | 0.95 / 0.75 |

Errors are percentages of initial disk area. At 16 cells per parent diameter the centred unsplit run has a 33.38% peak inventory error despite the exact equal partition over the full passage. Symmetry alone therefore gives little information about the time at which the disk leaves. These controls use a prescribed uniform velocity. The coupled rising bubble uses a spatially varying MAC velocity and split transport. [All transits and exact areas](artifacts/leg_hysing/corner_transport.json)

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python scripts/verify_hysing_corner_transport.py
PYTHONPATH=src OMP_NUM_THREADS=1 python -m pytest -q tests/test_vof_plic_interface.py
```
