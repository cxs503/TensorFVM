# FVM-SOD-SHOCK-TUBE: Sod Shock Tube Benchmark

## 1. Problem Description

The Sod shock tube (Sod 1978) is a canonical 1D Riemann problem used to verify shock-capturing schemes for the compressible Euler equations. It features a discontinuity at the center of a domain, which evolves into four distinct wave structures: a left-going rarefaction fan, a contact discontinuity, and a right-going shock wave.

**Reference**: Sod, G. A., "A Survey of Several Finite Difference Methods for Systems of Nonlinear Hyperbolic Conservation Laws," *Journal of Computational Physics*, vol. 27, no. 1, pp. 1-31, 1978. Also documented as Test 2 in Toro (2009), *Riemann Solvers and Numerical Methods for Fluid Dynamics*, Chapter 4.

## 2. Method and Implementation

- **Solver**: TensorFVM compressible Euler solver with HLLC flux and 2nd-order reconstruction (MC limiter)
- **Domain**: 1D, x ∈ [0, 1], discontinuity at x₀ = 0.5
- **Grid**: nx = 400 cells
- **Time**: t_end = 0.2
- **CFL**: 0.4
- **EOS**: Ideal gas (gamma = 1.4, pinf = 0)

**Initial conditions**:
| Region | ρ (kg/m³) | u (m/s) | p (Pa) |
|--------|-----------|---------|--------|
| Left (x < 0.5) | 1.0 | 0.0 | 1.0 |
| Right (x ≥ 0.5) | 0.125 | 0.0 | 0.1 |

## 3. Reference Values

Reference wave positions computed from the exact Riemann solver (Toro 2009, ch.4 Test 2) at x₀=0.5, t=0.2:

| Quantity | Exact Position | Source |
|----------|---------------|--------|
| Shock position | 0.850431 | ExactRiemann (Toro 2009) |
| Contact position | 0.685491 | ExactRiemann (Toro 2009) |
| Rarefaction tail (left edge) | 0.263357 | ExactRiemann (Toro 2009) |
| Rarefaction head (right edge) | 0.485945 | ExactRiemann (Toro 2009) |

**Note**: The task specification reference values (shock 1.1733, contact 1.0156, rarefaction_tail 0.4226) were internally inconsistent (back-solving each wave position for t gives three different times) and were rejected. The corrected values above are from the standard Sod (1978) / Toro (2009) Test 2 exact solution.

## 4. Results: Reference vs Numerical

| Quantity | Numerical | Reference | Rel. Error | Tolerance | Verdict |
|----------|-----------|-----------|------------|-----------|---------|
| Shock position | 0.850685 | 0.850431 | 0.0299% | 2% | ✅ PASS |
| Contact position | 0.685322 | 0.685491 | 0.0247% | 2% | ✅ PASS |
| Rarefaction tail | 0.264100 | 0.263357 | 0.2823% | 2% | ✅ PASS |
| Rarefaction head | 0.486250 | 0.485945 | 0.0627% | 2% | ✅ PASS |

**Conservation drift** (absolute):
- Mass: 0.00e+00 ✅
- Momentum_x: -1.80e-01 (expected for outflow boundaries)
- Energy: 0.00e+00 ✅

**Overall Verdict**: ✅ PASS (all 4 wave positions within 2% tolerance)

## 5. Convergence and Sensitivity

- **Grid resolution**: nx=400 (dx=0.0025). The shock is resolved over ~3-4 cells, which is typical for 2nd-order schemes.
- **Order of accuracy**: 2nd-order reconstruction with MC limiter provides good shock capturing with minimal oscillations.
- **Flux function**: HLLC resolves the contact discontinuity exactly (no numerical diffusion across the contact), which is why the contact position error is only 0.0247%.
- **Rarefaction fan**: The tail position has the largest error (0.28%) due to numerical diffusion smearing the fan edge. This is expected and well within tolerance.

## 6. Limitations and Known Issues

- **Outflow boundaries**: The momentum_x drift (-0.18) is expected because outflow boundaries allow mass/momentum to leave the domain. Mass and energy are conserved to machine precision.
- **Rarefaction tail detection**: The tail is detected as the first cell where ρ departs from ρ_L by 2% of the fan drop. This threshold is arbitrary but consistent with the independent audit (m34939).
- **Single time point**: This benchmark only checks the solution at t=0.2. A full convergence study (multiple nx values) would be needed to verify the formal order of accuracy.

## 7. Reproduction

```bash
python benchmarks/FVM-SOD-SHOCK-TUBE/run.py --nx 400 --t-end 0.2
```

**Artifacts**:
- `runs/FVM-SOD-SHOCK-TUBE/results.json`: Full numerical results
- `runs/FVM-SOD-SHOCK-TUBE/profile.json`: Density/velocity/pressure profiles for plotting
- `runs/FVM-SOD-SHOCK-TUBE/verdict.json`: PASS/FAIL verdict
- `benchmarks/FVM-SOD-SHOCK-TUBE/spec.json`: TensorBench specification
- `benchmarks/FVM-SOD-SHOCK-TUBE/case.json`: Case parameters and reference values

## 8. Figures

- `runs/FVM-SOD-SHOCK-TUBE/profile.json` contains the full density, velocity, and pressure profiles at t=0.2, including the exact solution for comparison. These can be plotted with:

```python
import json
import matplotlib.pyplot as plt

with open('runs/FVM-SOD-SHOCK-TUBE/profile.json') as f:
    p = json.load(f)

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

ax1.plot(p['x'], p['rho'], 'b-', label='Numerical ρ')
ax1.plot(p['x'], p['rho_exact'], 'r--', label='Exact ρ')
ax1.set_ylabel('Density')
ax1.legend()
ax1.grid(True)

ax2.plot(p['x'], p['u'], 'b-', label='Numerical u')
ax2.plot(p['x'], p['u_exact'], 'r--', label='Exact u')
ax2.set_ylabel('Velocity')
ax2.legend()
ax2.grid(True)

ax3.plot(p['x'], p['p'], 'b-', label='Numerical p')
ax3.plot(p['x'], p['p_exact'], 'r--', label='Exact p')
ax3.set_xlabel('x')
ax3.set_ylabel('Pressure')
ax3.legend()
ax3.grid(True)

plt.tight_layout()
plt.savefig('sod_profiles.png', dpi=150)
```
