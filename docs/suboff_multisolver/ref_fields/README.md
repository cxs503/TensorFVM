# OpenFOAM 12 SUBOFF AFF-1 production reference fields

Exported (UTC): 2026-12-30T16:03:24.061416+00:00
Source time/iteration: 1200
Mesh cells: 4,092,594

## Source and convergence

- Case: `of12_prod_case`
- Mesh SHA-256: `{"boundary": "f3df361619062c53134a38e1cc3ebb2c599bed7233cb9529261a9bfd696745d9", "faces": "5c2f96214909b6c011e716a05ea1c6a3b9f8e8648a2203553b8e004bbf143e26", "neighbour": "fcf9246b69092f2e7656e600356a5617b63dfc86e86d7a7555c73ec90ebd6db9", "owner": "159407215698ee07e5ac92ddc57f0c54267dbe76a6b0f9e526d31207e150c65e", "points": "7fcd49c6277bb5e9c93c9ab0b7a98e59a5dc445eb14ec73d64070bd67030d293"}`
- Solver/settings: OpenFOAM Foundation 12 foamRun/incompressibleFluid; SST k-omega; SIMPLE consistent yes
- Convection: U bounded Gauss linearUpwindV grad(U); k/omega bounded Gauss limitedLinear 1 (second order)
- Convergence audit: evidence/of12_prod/convergence-audit.json
- Continuation stages: evidence/of12_prod/continuation-stages.json

## Coordinates and nondimensionalization

Lengths are divided by L=1, velocities by U_inf=1 and density is rho=1. `p` is OpenFOAM kinematic pressure and `Cp=2p`. Hull `theta` is `atan2(z,y)` in radians (zero on +y, pi/2 on +z).

## Files

- `centerplane_z0.csv.gz` — 246,669 bytes, SHA-256 `93b71a98c5be14a91b43762bd04d42378e6e2c5f1131fbd9024e354264541027`; columns: x_L, y_L, p, Ux, Uy, Uz, k, omega, nut
- `wake_stations.csv.gz` — 740,424 bytes, SHA-256 `d453eb1da8bf18138bb06403f15215dd6e56adcca7c5cef08e2156bb4f6f60ad`; columns: station_x_L, y_L, z_L, U_over_Uinf, p, k
- `hull_cp_table.manifest.json` — schema: hull-cp-table/1, total rows: 229,793
  - `hull_cp_table.part00.csv.gz` — 45,959 rows, 1,650,745 bytes, SHA-256 `0e84bc9e278619ecf93019cad03ac0a480373f6699dad8e12934e32245261467`
  - `hull_cp_table.part01.csv.gz` — 45,959 rows, 1,531,085 bytes, SHA-256 `be8151cdbb5d41ee2172d6d3afbbe3505dd43a9a1a8e5759f528c9c0b4f79603`
  - `hull_cp_table.part02.csv.gz` — 45,959 rows, 1,646,852 bytes, SHA-256 `c412d6e7bc8c15d034aacd1814fc775c8ee33045007531be5867562b834113b5`
  - `hull_cp_table.part03.csv.gz` — 45,958 rows, 1,541,482 bytes, SHA-256 `0ebf7b00171b16ad0a6d803bebb7525402e4b17b7cdaebb09b51c929d2f1a0a7`
  - `hull_cp_table.part04.csv.gz` — 45,958 rows, 1,520,672 bytes, SHA-256 `f8f03fa2677da5f568b87802c43e59d4ff3410a9ddf879466b94bfc187247300`
  - Concatenation rule: concatenate parts in index order, drop the header line of every part except the first
- `forces_history.csv.gz` — 92,655 bytes, SHA-256 `eaf7ac78d351badb78f0cbf4aa7afe146ac622e3a647132f9ddd2060e7858b0e`; columns: time, Cm, Cd, Cl, Cl_front, Cl_rear, pressure_fx, pressure_fy, pressure_fz, viscous_fx, viscous_fy, viscous_fz

## Sampling and error statement

Centreplane rows retain cell-centred p/U/k/omega/nut and cell-centre x,y for the nearest cells to a 301x201 x-y query grid on z=0. Wake stations use an 8-neighbour inverse-distance interpolation from cells within 0.75 equivalent cell diameters of each x/L station plus the 512 axially nearest cells on an 81x81 y-z grid spanning [-0.4,0.4]. Hull Cp uses the owner-cell pressure on each wall face; Cf uses the solver wall-shear field when available, otherwise the first-cell normal-gradient estimate `2*nu*|U_t|/(U_inf^2*d_n)`. Hull y+ source: `solver_yPlus_field`; Cf source: `solver_wallShearStress_field`. These are compact reference samples, not a replacement for the full OpenFOAM field files. Discretization and sampling errors remain; no experimental validation pass is claimed.

Total compressed bytes: 8,941,855 (limit 15,728,000).
