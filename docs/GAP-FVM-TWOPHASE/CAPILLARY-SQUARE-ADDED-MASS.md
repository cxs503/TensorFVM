# Inertia of a prescribed mode-two drop motion in a sealed square

The dynamic drop benchmark uses an unbounded linear period in a square of finite width. Estimate the wall contribution independently by solving for the inviscid velocity potential of the exterior fluid. Prescribe radial velocity cos(2θ) or sin(2θ) on a circle of unit radius. These are the grid-aligned and 45° mode shapes. Impose zero normal velocity at the walls. The centre-to-wall distance in radii equals the box width in drop diameters, W. Equal interior and exterior densities match the dynamic benchmark.

## Independent calculations

For the triangular finite-element calculation use logarithmically spaced rings from the interface to the walls. Pin one potential degree of freedom. The Neumann load on the inner boundary has outward normal pointing into the drop. Integrate the resulting kinetic energy using the boundary work, normalised by the unbounded exterior energy integral π/2 for unit radial speed. A circular wall at radius W provides an analytic control for both modes. Separation of variables gives the exterior inertia ratio (W⁴+1)/(W⁴−1).

For a second square calculation the particular exterior solution is −r⁻²cos(2θ)/2 or −r⁻²sin(2θ)/2. Add (rᵐ+r⁻ᵐ) times the corresponding angular function, for m = 2, 6, 10, … . Every added term has zero radial derivative at the interface. Fit the normal velocity to zero on the outer wall by least squares, then check at a separate set of wall points including the corner. Reflection and quarter-turn symmetry extend this condition to all walls. Projecting the interface potential onto the imposed velocity extracts the modal inertia. The interior fluid contributes its exact unbounded inertia. Consequently the period ratio for the prescribed mode is sqrt((1+exterior ratio)/2).

| Width in diameters | Aligned period shift | 45° period shift | Largest wall residual / unit interface speed (12 pairs) |
|---:|---:|---:|---:|
| 4 | +0.11560% | +0.17355% | 5.49 × 10⁻¹¹ |
| 6 | +0.02280% | +0.03421% | 1.63 × 10⁻¹¹ |

At width four the 32/64-layer Richardson extrapolation gives shifts of about +0.1156% and +0.1735%. The dynamic 16-cell drop at the same width has period shifts of +4.35% and +9.09%. The square changes the projected continuum inertia by much less than those measured discrepancies. The calculation prescribes the interfacial velocity shape. A freely oscillating finite-amplitude interface may excite additional harmonics. No physical rising-bubble acceptance threshold follows from this comparison.

[Independent solutions, circular controls and refinement series](artifacts/leg_hysing/capillary_square_added_mass.json) · [Dynamic two-component VOF histories](CAPILLARY-DROP-OSCILLATION.md)

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_capillary_box_inertia.py --layers 8 16 32 64 --box-diameters 4 6
python -m pytest -q tests/test_capillary_box_inertia.py
```
