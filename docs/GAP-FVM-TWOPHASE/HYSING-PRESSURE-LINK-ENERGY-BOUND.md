# Bounding kinetic energy in a sealed pressure correction

Set pressure_link_energy_bound to an energy ratio G ≥ 1 for a sealed geometric pressure link. Let B be the diagonal face mass from neighbouring cells and H the proposed link mass. Limit each Hᵢ to [Bᵢ/γ, γ Bᵢ] with γ = √G + √(G−1). Use the limited masses for the pressure gradient, the projection and its transpose. G = 1 gives the arithmetic dual-volume face masses. Links inside the interval retain their geometric value. Limiting changes ideal stratified interface conductance wherever a bound is active.

For the exact pressure solve P, define z = Pu and w = u−z. They are orthogonal in H. In coordinates weighted by H¹ᐟ², the B energy uses a matrix whose condition number κ is at most γ². The absolute B-weighted cosine between z and w is at most (κ−1)/(κ+1) (Wielandt inequality). Completing the square in the norm of z+w then gives the squared operator norm bound (κ+1)²/(4κ) ≤ (γ+1/γ)²/4 = G. The guarantee applies to a single projection with fixed positive masses. Transport, viscosity, surface tension, gravity and finite pressure-solve tolerance also affect an evolving bubble.

## Frozen initial disk

Use the full Hysing Case 2 tank with a one-cell parallel pressure strip. Compute the largest possible kinetic-energy ratio in B using an independent sparse incidence matrix, then pass the maximizing velocity through the native PCG. Each of the twelve limited operators satisfied its requested bound.

| Cells/diameter | Unrestricted | G = 1 | G = 1.25 | G = 2 | G = 4 |
|---:|---:|---:|---:|---:|---:|
| 8 | 21.06807 | 1.00000 | 1.05208 | 1.12352 | 1.22490 |
| 16 | 24.38701 | 1.00000 | 1.04822 | 1.18246 | 1.37591 |
| 32 | 23.51130 | 1.00000 | 1.05378 | 1.19211 | 1.47943 |

## Physical trajectories and density conversion

Choose G = 1.25 as an explicit 25% per-projection ceiling for this comparison. Use the three original reference groups on the reflected half tank to 3 s, including terminal skirt polygons and the rise velocity RMS on their shared time interval. Separately integrate the full tank in SI and a density unit of 1000 kg/m³. Each full-tank run can accumulate errors through the complete algorithm. A small single-projection energy budget does not establish global physical accuracy.

| Cells/diameter | Limit | Rise RMS (mm/s) | Skirt difference (cm²) | Peak full-tank fraction error | Peak velocity error (m/s) | Unit gate |
|---:|---|---:|---:|---:|---:|---|
| 8 | unrestricted | 19.9563 | 66.3359 | 0.026492 | 0.079751 | False |
| 8 | G = 1.25 | 21.1593 | 174.9669 | 3.0401e-06 | 2.8314e-06 | False |
| 16 | unrestricted | 11.4761 | 35.0518 | 1 | 2.0485 | False |
| 16 | G = 1.25 | 5.4553 | 64.3429 | 0.0072275 | 0.0056395 | False |

[Independent projection construction](HYSING-PROJECTION-KINETIC-ENERGY.md) · [External reference setup](HYSING-REFERENCE-L1-SPREAD.md) · [Coupled results](artifacts/leg_hysing/bounded_pressure_bubble.json)

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
test -d reference-ff/.git || git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff switch --detach 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=reference-ff/src/assets/files/bubble2
python scripts/verify_hysing_impulse_field.py --parallel-paths --cpd 8 16 32 64 --check-against "$d/budget_disk_impulse_unlimited.json"
python scripts/verify_hysing_impulse_field.py --parallel-paths --cpd 8 16 32 64 --energy-bound 1.25 --check-against "$d/budget_disk_impulse_limited.json"
python scripts/verify_pressure_budget_layers.py --check-against "$d/pressure_budget_parallel_layers.json"
python scripts/verify_hysing_link_energy_budget.py spectra --check-against "$d/bounded_pressure_spectrum.json"
for n in 8 16; do
  python scripts/verify_hysing_pressure_link_history.py "$ref" --cpd "$n" --case 2 --end 3 --parallel-paths --pressure-link-width 1 --mirrored-half --terminal-shape --pressure-link-energy-bound 1.25 --check-against "$d/energy_bound_shape_$n.json" >/dev/null || exit 1
  for t in 0.5 3; do
    f="$d/energy_bound_units_${n}_${t}.json"; status=0
    python scripts/verify_hysing_units.py --cases 2 --cells-per-diameter "$n" --duration "$t" --vof-scheme plic --exact-disc --material-momentum --conservative-stress --harmonic-vertex --curvature height_parabola --pressure-link-width 1 --unit-scales 1 1 1000 --audit-fields --continue-on-step-mismatch --parallel-paths --pressure-link-energy-bound 1.25 --check-against "$f" >/tmp/energy-budget.json || status=$?
    cmp /tmp/energy-budget.json "$f" || exit 1
    python -c 'import json,sys; assert int(sys.argv[2])==int(not json.load(open(sys.argv[1]))["passed"])' "$f" "$status" || exit 1
  done
done
python scripts/verify_hysing_link_energy_budget.py trajectory "$d" "$ref" --check-against "$d/bounded_pressure_bubble.json"
```

## Cost of the limit in planar stratified flow

At a fixed tangent pressure gradient the analytic mobility of parallel layers is f/ρₗ + (1−f)/ρg. We measured the native inverse face mass for both coordinate directions, five liquid fractions, both Hysing density ratios and five choices of the bound. In equal layers the cap G = 1.25 reduces the pressure-induced flux increment over a common time step by 46.511% at 10:1 and 99.354% at 1000:1. This quantifies the physical cost of imposing that cap. [All 100 comparisons](artifacts/leg_hysing/pressure_budget_parallel_layers.json)

## Initial acceleration in a finite sealed tank

Use the independent finite-box potential solution and area quadrature in the disk core (r/R < 0.75) and rim (0.75 < r/R < 1). At rest, apply a gravity-only impulse for 10 μs on the native solver. The archive also records the separate capillary control, vertical bias and reference refinement. All acceleration RMS errors below are in m/s².

| Case | Cells/diameter | Core unlimited | Core G = 1.25 | Rim unlimited | Rim G = 1.25 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.058318 | 0.081418 | 0.305651 | 0.345043 |
| 1 | 16 | 0.030270 | 0.046550 | 0.230836 | 0.277908 |
| 1 | 32 | 0.015906 | 0.021586 | 0.171486 | 0.200183 |
| 1 | 64 | 0.008019 | 0.011441 | 0.122138 | 0.147609 |
| 2 | 8 | 0.246212 | 0.426365 | 0.646615 | 0.861535 |
| 2 | 16 | 0.105533 | 0.191293 | 0.467799 | 0.666866 |
| 2 | 32 | 0.069877 | 0.101153 | 0.447208 | 0.524677 |
| 2 | 64 | 0.031099 | 0.044121 | 0.284486 | 0.354951 |
