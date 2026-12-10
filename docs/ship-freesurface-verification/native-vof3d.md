# Native 3-D fixed-hull free surfaces

Install with `pip install -e '.[vof3d]'`. Run from a case directory with a
closed three-dimensional polyMesh, SI units, and positive z upwards.

    tensorfvm-ship-vof CASE settings.json NEW_OUTPUT
    python -m tensorfvm.ship_freesurface.native_case3d CASE settings.json NEW_OUTPUT

Both commands start from a flat interface at the specified waterline and the
given velocity in a stationary hull frame. The input is a mesh and explicit
JSON settings. OpenFOAM executables, solution fields and case dictionaries are
not used by the solver. The following settings illustrate a tank with a split
water/air inlet and outlet and one impermeable hull.

```json
{
  "end_time": 1.0, "write_interval": 0.1, "max_dt": 0.01, "cfl": 0.5,
  "waterline": 0.0, "initial_velocity": [-2, 0, 0],
  "momentum_scheme": "limitedLinearUpwind",
  "fluids": {"rho_water": 1025, "rho_air": 1.225, "nu_water": 1.05e-6,
             "nu_air": 1.48e-5, "gravity": 9.81, "surface_tension": 0.072},
  "sst": {"k": 0.005, "omega": 2.2},
  "boundaries": {
    "inletWater": {"kind": "inlet", "velocity": [-2,0,0], "alpha": 1},
    "inletAir": {"kind": "inlet", "velocity": [-2,0,0], "alpha": 0},
    "outletWater": {"kind": "flowOutlet", "velocity": [-2,0,0], "alpha": 1},
    "outletAir": {"kind": "flowOutlet", "velocity": [-2,0,0], "alpha": 0},
    "hull": {"kind": "wall"}, "sides": {"kind": "slip"},
    "atmosphere": {"kind": "atmosphere"}
  }
}
```

Specify every patch by name. Inlets prescribe velocity, and flow outlets
prescribe the integrated flux of the supplied velocity. Boundary alpha applies
on inflow. Atmosphere sets the reduced pressure gauge. Omit `sst` for molecular
viscosity or set `surface_tension` to zero to disable capillarity. The Python
`PolyhedralVOF` API also accepts an initial volume fraction for each cell.
Binary mesh support covers uncompressed vectorField points, labelList
owner/neighbour, faceCompactList faces and text boundary dictionaries with an
explicit OpenFOAM arch header. ASCII meshes use the existing reader.

## Numerical method and output

Volume fraction is transported with bounded flux-corrected transport and
interface compression. The same liquid flux defines the mixture mass flux for
implicit upwind momentum and turbulence transport. Optional limited linear-upwind
momentum adds a conservative, deferred gradient correction bounded between the
two adjacent velocities. A variable-density pressure
projection closes the cell volume-flux balance. Density jumps in gravity and
optional continuum surface force use the same face coefficient as pressure.
The collocated pressure operator uses two-point over-relaxed transmissibilities.
The solver uses NumPy/SciPy on CPU with optional algebraic multigrid.

Mixture SST uses the existing native SST-2003 closure, implicit destruction,
a lagged turbulent viscosity, a k-based wall viscosity and the existing
Foundation-12 blended omega/production formula. Wall distance uses the nearest
wall-face centre with a normal-distance correction at adjacent cells. The
deviatoric stress includes an explicit transpose-gradient term internally.
These choices differ from an interFoam case using corrected nonorthogonal
operators, a different gradient limiter, meshWave wall distance and the
v1912 wall function implementation.

Snapshot `alpha-NNN.npy` uses original cell order at each write interval,
including the end time. `final.npz` contains alpha, cell velocity (m/s),
reduced pressure (Pa) and owner-outward face flux (m³/s). With SST it also
contains k, omega, the lagged eddy viscosity and the modified reduced pressure
including 2ρk/3. `history.jsonl` gives the integrated water budget in m³,
bounds, peak speed, maximum cell flux divergence in 1/s and the absolute
pressure-equation residual at each step.

## Verification

    python -m pytest -q tests/test_native_vof3d.py tests/test_openfoam_polymesh.py tests/test_two_phase_plic_vof.py tests/test_two_phase_projection.py

Tests cover a static flat interface, a high-density-ratio translating front,
gravity release, Laplace pressure sign/magnitude for a smoothed drop,
positive SST transport at a wall, CLI write times, binary mesh layouts,
concave cell moments and rejection of flipped faces. The solver resolves the
VOF interface at grid scale. Entrained bubbles, optical foam concentration,
moving hulls and rotating propellers require additional models. Cross-code
comparisons require matched geometry, initial conditions, probes and timing.
