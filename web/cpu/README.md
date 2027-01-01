# TensorFVM long-wave CPU v1

Standalone SI browser/Node finite-volume kernel for a wet basin. long-wave.mjs derives from the MIT TensorShip f27fe6e ice-water file, retains its MIT notice and adds face aperture fluxes and the adjoint pressure transfer. No Python source was copied. This module has a separate file-level MIT notice. The rest of the repository retains its existing licensing.

Use `basinGrid({nx,ny,dx,dt,depth,x0,y0,obstruction:true})` with cell counts, metres, seconds and lower-left world corner. Initialize cell elevations η (m), east and north face velocities u,v (m/s). Use deposit(x,y,volume) for each initial submerged volume (m³) then initialize(). Repeat the entire deposit list then advance() each step. Use pressure(x,y,volume,area,rho) for the generalized reaction in N on a moving body. area is minus the derivative of submerged volume with respect to upward translation, in m². Density is kg/m³. The reported p is the surface pressure increment in Pa.

The discrete continuity equation uses the change in deposited depth D and the divergence of shared normal velocity fluxes through the preceding wet aperture H−D. Face apertures are averaged, face velocities use the linear gravity gradient and optional damping. Pressure reaction is minus the transpose derivative of the same cubic scatter against ρgη. It cancels infinitesimal source work for a fixed pressure field. Finite coupling intervals, changing apertures and sponge damping do not conserve total energy exactly. Velocity walls are closed. Use a wet grid, positive apertures and gravity CFL below one. No advection, dry states, breaking waves or two-phase interface. The constant-depth option preserves the earlier diagnostic calculation.

Run `node --test --test-isolation=none web/cpu/*.test.mjs`. Node 24.22.3 passed three suites for volume, pressure work, guards and standing waves. At a quarter period the normalized amplitude error went from 0.0141001 to 0.00382914 on 40 and 160 cells. A first moving-source test incorrectly required negative force at 1.5 s in a closed tank. The reaction changed sign during the transient. The test now checks the initial direction, transverse symmetry and an independent centered difference of source work. The TensorShip integration compares the small-pulse centreline with the Python ShallowWater2D discretization in this repository. Neither is full-scale validation.

## Optional work audit in long-wave-cpu/2

Set a positive auditDensity in kg/m³ to expose grid.ledger in J. Omit
this setting to retain the unaudited path. Call initialize() after
setting the initial state and immersion to start a fresh ledger. Use
zero normal velocity on closed outer faces. After each advance(),

    energy_J − initial_J = source_J + aperture_J − damping_J + integration_J

All right-hand terms accumulate from the update operators. source_J
integrates old pressure against the displaced-volume increment.
aperture_J is the kinetic change from updating the face depth at the
new velocity. For old aperture H, pressure kick b, undamped velocity
v* and damped velocity v', damping per unit density and area is
H (v*² − v'²)/2. The signed integration term sums H b (v*−v'−b/2)
on faces and g Δη²/2 on cells. The end energy uses the **new** face
apertures. The existing energyPerDensity diagnostic uses frozen flux
depths and stays unchanged. This audit includes no mechanical body
work. Source work must be compared independently with actual reactions.

Run `node --test --test-isolation=none web/cpu/*.test.mjs` on Node
24.22.3. Five tests passed. Four moving-source runs over 200 steps
have identical audited and unaudited fields and max residual below
1e−7 J. Adding 2 m³ at an initial 0.2 m elevation with g=10 and
density 1000 gives 4000 J of source work and 5000 J of integration
change. This manufactured check does not validate ship wave resistance.
