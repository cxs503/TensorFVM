McWhorter--Sunada counter-current imbibition
==========================================

This is TensorFVM's first porous-medium two-phase **equation and discretization
verification** case. It adds a real PyTorch finite-volume saturation solver and
an independently implemented semi-analytical integral reference. It does not
validate compressible soil air or experimental infiltration.

The numerical kernel, fluxes and solver-local acceptance belong to TensorFVM.
The public entry points are ``BrooksCoreyParameters``, ``ImbibitionConfig`` and
``solve_countercurrent`` in ``tensorfvm.porous_imbibition``. The reference and
campaign are in ``tensorfvm.verification.mcwhorter``. Existing single-phase
``porous_drag`` supplies a Darcy--Forchheimer momentum sink, not this transport
equation; no cross-repository API is changed.

Problem and parameters
----------------------

For homogeneous, horizontal, incompressible and isothermal flow with zero total
Darcy flux, the two phase pressures can be eliminated analytically::

    phi dS/dt = d/dx [D(S) dS/dx]
    D(S) = -k lambda_w lambda_n / (lambda_w + lambda_n) dpc/dS
    qw = -D(S) dS/dx,  qn = -qw
    se = (S - Swr) / (1 - Swr - Snr)
    pc = pe se^(-1/lambda)
    krw = se^(3 + 2/lambda)
    krn = (1-se)^2 [1 - se^(1 + 2/lambda)]

The initially uniform column has ``S = Swr``. At the left face,
``S = 1 - Snr``; wetting fluid enters and nonwetting fluid leaves through this
same face. Each phase has zero flux at the right face. The semi-infinite
reference is admissible only while its front remains inside the finite column.

The physical defaults follow the `DuMux McWhorter--Sunada benchmark
<https://dumux.org/docs/doxygen/master/benchmark-mcwhorter-sunada.html>`_:

.. list-table:: Declared default fixture
   :header-rows: 1

   * - Quantity
     - Value
   * - Domain length; final time
     - 2 m; 3,000,000 s
   * - Intrinsic permeability; porosity
     - 1e-13 m²; 0.2
   * - Entry pressure; Brooks--Corey index
     - 8,000 Pa; 3
   * - Residual wetting and nonwetting saturations
     - 0.2; 0.2
   * - Wetting and nonwetting viscosities
     - 0.001 Pa s; 0.001 Pa s
   * - Wetting and nonwetting densities
     - 1,000 kg/m³; 1,000 kg/m³
   * - Cell counts; maximum time step
     - 100, 200, 400; 1,000 s

Equal phase properties are an artificial verification fixture. They are not
water--air properties. Here the standard Brooks--Corey diffusivity is evaluated
with its analytical zero endpoint limits; no permeability or saturation floor
is introduced. DuMux has its own material-law regularization. This work does
not claim agreement with an executed DuMux run.

Two independent algorithms
--------------------------

The production solver advances cell averages using shared face fluxes,
backward Euler and damped Newton iteration. It tabulates the Kirchhoff potential
``P(S) = integral D(s) ds`` at 16,385 saturation points and uses
``q = -delta P / delta x``, including the half-cell distance at the inlet.
This avoids the zero-endpoint averaging error that would leave an initially
residual-saturation column stationary. Tridiagonal Newton systems use PyTorch
cyclic reduction. Failed nonlinear steps retry at half the time step. There
is no post-step saturation clipping or mass repair.

The reference follows the zero-total-flux integral solution of
`McWhorter and Sunada (1990), Water Resources Research 26, 399--413
<https://doi.org/10.1029/WR026i003p00399>`_. It iterates the integral equation for
the similarity flux function using NumPy/SciPy quadrature. It has no spatial
FV mesh and no time integration. Its direct mobility/capillary-pressure
expression is coded separately; it does not call the production diffusivity,
potential, fluxes, or numerical solution. Only the physical parameter object
is shared. Reference profiles are integrated to cell averages before comparison.

The `OpenGeoSys McWhorter example
<https://www.opengeosys.org/stable/docs/benchmarks/th2m/mcwhorter_interactive/>`_
is another public implementation of this benchmark family; its illustrative
parameter choices are not mixed into this fixture.

Reproduce and inspect
---------------------

From the repository root, with the benchmark dependencies installed::

    python -m pip install -e ".[benchmark,dev]"
    python -m tensorfvm.verification.mcwhorter \
        --output results/mcwhorter-new-run --cells 100 200 400 \
        --max-dt-s 1000 --final-time-s 3000000 --length-m 2
    python -m pytest -q tests/test_porous_imbibition.py tests/test_mcwhorter_receipt.py

The output directory must be empty. The CLI sets one CPU thread and returns 2
when acceptance fails. It writes per-step phase ledgers, cell-average profiles,
``convergence.csv``, ``summary.json``, a two-panel plot and artifact hashes.
The summary includes parameters, solver configurations, source hashes and
runtime versions. The compact checked-in `receipt <../../benchmarks/mcwhorter/README.md>`_
contains the four final profiles, convergence table, summary and hashes.
It is a historical run tied to its recorded sources, not a pass declaration for
arbitrary later repository versions. The receipt test checks internal integrity;
current solver behavior is exercised by the numerical tests and fresh CLI runs.

Acceptance and measured result
------------------------------

The physical gates were declared before the campaign: finest-grid profile L1,
newly imbibed volume and centroid errors below 3%; each phase's inventory minus
signed boundary flow below 1e-8 relative to reference newly imbibed volume;
monotonically decreasing profile errors on all three fixed-time-step grids;
time-step-halving profile change below 0.5%; reference-quadrature refinement
change below 0.05%. Initial residual water is subtracted from the mass and L1
normalizations. Saturation, nonlinear residual and the untouched far boundary
are separately checked. Nonfinite or inconsistent fields, histories, time
ledgers and grid coordinates cannot produce a passing assessment.

.. list-table:: CPU float64 campaign; errors are percentages
   :header-rows: 1

   * - Cells
     - Maximum dt [s]
     - Profile L1 [%]
     - Imbibed volume [%]
     - Centroid [%]
   * - 100
     - 1,000
     - 0.051424
     - 0.038265
     - 0.038280
   * - 200
     - 1,000
     - 0.021681
     - 0.016619
     - 0.016623
   * - 400
     - 1,000
     - 0.012618
     - 0.007819
     - 0.007820
   * - 400
     - 500
     - 0.009290
     - 0.007018
     - 0.007019

The time-step-halving profile difference is 0.0033282%. Refining the independent
reference from 8,193 to 16,385 saturation quadrature points changes the profile
by about 2.10e-8 relative. The reference front is about 1.37750 m in the 2 m
column; newly imbibed volume per unit area is about 0.0753424 m. Both phase
balance residuals are below 4.1e-15 relative. Profile errors decrease across the
three grids; the fixed time step means this is not a certification of an
asymptotic spatial order. The total Darcy flux is zero by the exact reduced
formulation, not by an independently solved gas-pressure equation.

Scope and next physical gate
----------------------------

This campaign verifies a special incompressible two-phase limit. It does not
establish a general two-pressure Darcy solver, compressible air, trapped-air
pressure, dissolution, hysteresis, evaporation, deforming soil, a heterogeneous
medium, GPU performance, or experimental soil validation. The next macro-scale
physical gate is an independently sourced infiltration column with free and
restricted air escape, after adding gas storage and separate pressure equations.
No synthetic experimental values are supplied by this increment.
