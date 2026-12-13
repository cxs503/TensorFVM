# ADNUM C09 — periodic incompressible MAC midpoint Newton–GMRES

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base TensorFVM main c460813c634ce8fa6733da0475f7453389cac8fb.

## Scope and numerical formulation

Opt-in NewtonMACSolver extends the existing PeriodicMACSolver. Existing fixed-point step unchanged. Uses the existing three-dimensional periodic staggered-grid convective fluxes, complete viscous stress, divergence, gradient and FFT pressure projection. CPU FP64, single rank. Pressure eliminated, not a new saddle-point discretization. Prescribed viscosity (not a differentiated turbulence closure). No wall/inflow/outflow, body-fitted mesh, GPU or industrial-flow qualification.

Write P for the discrete Helmholtz projection, a(u) for acceleration from the original flux and stress divergence, and R(y)=y-P(old+dt*a((old+y)/2)). Its tangent action is d-dt/2*P(a'(mid)d). Analytic backend applies the product rule to the original centered convective fluxes and the linear viscous stress; FD uses scaled centered differences of acceleration; AD uses torch.func.jvp of acceleration. The same linear pressure projection is used for all. GMRES uses rtol 1e-9, atol 1e-14 and checks the supplied-action residual. Newton backtracks on residual norm. A final independent call to the original project method checks the original nonlinear residual, pressure residual and divergence before committing state. Optional Fourier Helmholtz preconditioner (I+dt/2*nu_mean*(-Laplacian))^-1 is identical for all three derivative backends. It does not change equations or tolerances. FD does not build a dense global matrix. No differentiation through previous steps.

## Local reproduction

AMD EPYC 9V74, Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, one thread, FP64. Isolated source replay: exact original periodic_mac.py blob a430bf6a82220854d93d3b83158bf4cd26689b2b, small single-rank runtime harness in place of full runtime. Four new source/test/script blobs match executed files exactly (source commit c7112770ddf4bb6a6a7b228d210edf9a06d06710). Final targeted pytest 9 passed in 4.80 s, including variable prescribed viscosity JVP, original projection equality, matched root, stiff negative control, non-AD operation and failed-step transactionality. Initial test used an invalid iteration-cap configuration; corrected test uses valid cap 4 and deliberately stringent tolerance 1e-30. No physical acceptance gate lowered. Full checkout CI and independent replay remain pending.

```sh
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_periodic_mac_newton.py
python -m scripts.adnum_c09 --output regular.json
python -m scripts.adnum_c09 --stiff --output stiff.json
python -m scripts.adnum_c09 --sizes 12 --resume --skip-tg --methods analytic-preconditioned fd-preconditioned --output regular.json
python -m scripts.adnum_c09 --sizes 12 --resume --stiff --methods analytic-preconditioned fd-preconditioned --output stiff.json
python -m scripts.adnum_c09_memory
```

Measured runs were split by configuration and resumed to fit local execution limits. Warmup excluded. Full raw JSONs in local reproduction archive, SHA256:
- regular.json 38b75aceee496933f2a11d946a7ac99a5dd46447b28011f273181bc2c20ba8ca
- stiff.json 9f5c79ea114aeaa1e4b7c46958951d4a2bcc98f1e5723d2499a557fb5af04696
- c09_memory.json 4592fda46fc2bbd83f2a784827a2303380234a6fce4a5aa84a76194917f4f285
- summary.json 0445a722421ee97ad3e65f734d1208966a0489ce1c2d895aa00830ee166038f3

## Experiment and results

Three cubic periodic grids (4,8,12 cells per axis), domain 2pi per axis, seed 42 projected random velocity plus mean flow. Regular dt=.05, viscosity=.05, three steps. Stiff dt=.3, viscosity=1, two steps. Five formal samples per path configuration. 85 regular paths passed; 75/85 stiff passed. All 10 failures are original fixed-point iterations at stiff n=8 or 12, which return nonfinite residual and do not commit a failed step. All Newton paths pass. 126 local residual JVP timings (2 regimes x 3 sizes x 3 backends x 7); max AD vs analytic relative JVP difference recorded zero, FD 4.3763e-12. Across successful paths maximum relative velocity difference 2.2035e-12, pressure difference 1.1777e-12, original nonlinear residual 5.5947e-13, divergence 7.4941e-16, absolute discrete energy defect 2.8804e-12 J, momentum component change 1.4211e-14. Physical comparison gates are 1e-9 velocity, 1e-8 pressure relative difference, original nonlinear tolerance, pressure residual, divergence <1e-9 and momentum/energy checks. 

Median whole-path ms (regular 3 steps):
| n | Fixed | Analytic | FD | AD | AD+P |
|---:|---:|---:|---:|---:|---:|
|4|21.723|60.992|88.167|690.838|644.329|
|8|29.033|70.390|96.242|841.195|776.224|
|12|37.589|88.242|120.796|926.571|843.260|

At regular n=12, analytic+P 90.915 ms, FD+P 131.248 ms. Regular fixed-point is faster than all Newton variants, so no unconditional Newton advantage.

Stiff (2 steps):
| n | Fixed | Analytic | FD | AD | AD+P |
|---:|---:|---:|---:|---:|---:|
|4|167.393|87.251|114.487|1162.292|779.159|
|8|FAIL|158.216|211.269|2035.172|828.441|
|12|FAIL|250.747|347.340|3115.726|881.170|

At stiff n=12, analytic+P 91.090 ms, FD+P 114.324 ms. Each Newton method uses six Newton corrections and 145 Krylov iterations without P, 32 with P. AD+P is 3.54x faster than unpreconditioned AD but 9.67x slower than matched analytic+P. This separates preconditioning benefit from AD overhead. No intrinsic AD speedup. The regular and stiff regimes change both dt and viscosity; this is not a one-variable stability sweep, nor a claim of unconditional stability.

## Independent exact velocity reference

2-D Taylor–Green velocity sampled on MAC faces, embedded in periodic 3-D with nz=4. Equal x/y spacing, viscosity .1, velocity amplitude exp(-2*nu*t). At t=.5, dt=.025, n=8/16/32, relative velocity errors .00504840168/.00127913387/.000320708676; observed orders 1.98066/1.99583. Fixed n=8, t=.4, 4/8/16 steps, against discrete Fourier diffusion eigenvalue (8*sin(h/2)^2/h^2), errors 2.28386477e-6/5.70943511e-7/1.42734460e-7; time orders 2.00006/2.00001. Exact velocity reference and matched pressure fields, not independent continuous-pressure convergence evidence. These six anchor runs use analytic Newton and are outside the 170 timed path trials.

Nine independent process RSS high-water probes, one JVP/configuration. At 32^3, analytic/FD/AD peak KiB 279600/277040/342364, increments 8988/6432/10588, result vector 786432 bytes. Not full-path or GPU peak memory; zero increment elsewhere means prior high-water reuse, not zero allocation.

## Remaining gates

Full repository CI with real runtime, independent repeated measurement, additional nonlinear flow benchmarks, continuous pressure convergence, larger grids, solver/closure integration, reusable linearization and GPU acceleration. Do not infer validated industrial incompressible Navier–Stokes from this periodic reference. No model training.
