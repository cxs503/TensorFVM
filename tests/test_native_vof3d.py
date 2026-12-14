"""Hydrostatic balance, bounded transport, gravity response and public case I/O."""

import json

import numpy as np
import pytest

from tensorfvm.native_vof3d import Boundary, FluidPair, PolyhedralVOF
from tensorfvm.openfoam_polymesh import read_polymesh, structured_box_primitives, write_polymesh
from tensorfvm.ship_freesurface.native_case3d import run


def box(path, dimensions=(6, 3, 4)):
    raw = structured_box_primitives(*dimensions, origin=(0.0, 0.0, -0.5), sides={"zmax": "air"})
    write_polymesh(path, *raw)
    return read_polymesh(path)


def still_boundaries():
    return {
        name: Boundary("atmosphere" if name == "air" else "slip")
        for name in ("inlet", "outlet", "wall", "air")
    }


def test_hydrostatic_balance(tmp_path):
    mesh = box(tmp_path)
    solver = PolyhedralVOF(mesh, still_boundaries())
    initial = solver.alpha.copy()
    for _ in range(5):
        diagnostic = solver.step(0.01)
    np.testing.assert_allclose(solver.U, 0, atol=2e-11)
    np.testing.assert_allclose(solver.alpha, initial, atol=2e-13)
    assert abs(diagnostic["water_budget"]) < 2e-14


@pytest.mark.parametrize("scheme", ["upwind", "limitedLinearUpwind"])
def test_advected_density_front_preserves_uniform_velocity(tmp_path, scheme):
    mesh = box(tmp_path)
    u = (0.8, 0, 0)
    x, y, z = mesh.cell_centers.T
    initial = ((x < 0.45) & (y < 0.6) & (z < 0.2)).astype(float)
    bc = still_boundaries()
    bc.update(inlet=Boundary("inlet", u, 0.0), outlet=Boundary("flowOutlet", u, 0.0))
    fluids = FluidPair(gravity=0.0, nu_water=0.0, nu_air=0.0)
    solver = PolyhedralVOF(
        mesh, bc, initial_velocity=u, alpha=initial, fluids=fluids, momentum_scheme=scheme
    )
    for _ in range(16):
        diagnostics = solver.step(solver.stable_dt(0.45))
        assert diagnostics["alpha_min"] > -1e-9 and diagnostics["alpha_max"] < 1 + 1e-9
        assert abs(diagnostics["water_budget"]) < 1e-10
        assert diagnostics["max_divergence"] < 2e-8
    np.testing.assert_allclose(solver.U, np.broadcast_to(u, solver.U.shape), atol=2e-8)
    assert np.linalg.norm(initial - solver.alpha) > 1
    assert solver.alpha_boundary_volume > 0.01


def test_gravity_release_moves_water_conservatively(tmp_path):
    mesh = box(tmp_path, (9, 3, 6))
    x, _, z = mesh.cell_centers.T
    a = ((x < 0.45) & (z < 0.2)).astype(float)
    solver = PolyhedralVOF(mesh, still_boundaries(), alpha=a)
    with pytest.raises(ValueError, match="stability"):
        solver.step(2 * solver.stable_dt(1.0))
    for _ in range(25):
        d = solver.step(min(0.008, solver.stable_dt(0.4)))
    assert np.sum(mesh.cell_volumes * (solver.alpha - a) * x) > 0.001
    assert np.sum(mesh.cell_volumes * (solver.alpha - a) * z) < -0.001
    assert abs(d["water_budget"]) < 1e-11
    assert np.max(abs(solver.div @ solver.flux)) < 1e-9


def test_cli_output_at_requested_times(tmp_path):
    case = tmp_path / "mesh"
    mesh = box(case)
    config = tmp_path / "case.json"
    config.write_text(
        json.dumps(
            dict(
                end_time=0.025,
                write_interval=0.01,
                max_dt=0.006,
                initial_velocity=[0, 0, 0],
                boundaries={name: vars(bc) for name, bc in still_boundaries().items()},
            )
        )
    )
    output = run(case, config, tmp_path / "result")
    records = [json.loads(row) for row in (output / "history.jsonl").read_text().splitlines()]
    assert [row["time"] for row in records] == pytest.approx([0.006, 0.01, 0.016, 0.02, 0.025])
    with np.load(output / "final.npz") as fields:
        assert fields["time"] == 0.025
        assert fields["alpha"].shape == (mesh.n_cells,) and fields["U"].shape == (mesh.n_cells, 3)
        np.testing.assert_array_equal(fields["alpha"], np.load(output / "alpha-003.npy"))


def test_surface_tension_jump_has_laplace_sign(tmp_path):
    mesh = box(tmp_path, (16, 16, 16))
    r = np.linalg.norm(mesh.cell_centers - [0.5, 0.5, 0], axis=1)
    radius = 0.23
    a = (1 - np.tanh((r - radius) / 0.05)) * 0.5
    fluids = FluidPair(surface_tension=0.072, gravity=0.0)
    s = PolyhedralVOF(mesh, still_boundaries(), alpha=a, fluids=fluids)
    s.step(0.0002)
    dp = s.p[r < 0.1].mean() - s.p[r > 0.45].mean()
    assert dp == pytest.approx(2 * fluids.surface_tension / radius, rel=0.18)
    assert np.max(np.linalg.norm(s.U, axis=1)) < 0.01


def test_mixture_sst_wall_and_interface(tmp_path):
    from tensorfvm.vof_sst3d import SSTInlet

    mesh = box(tmp_path)
    u = (0.35, 0.0, 0.0)
    bc = still_boundaries()
    bc.update(
        wall=Boundary("wall"), inlet=Boundary("inlet", u, 1.0), outlet=Boundary("flowOutlet", u)
    )
    solver = PolyhedralVOF(
        mesh,
        bc,
        initial_velocity=u,
        fluids=FluidPair(surface_tension=0.072),
        sst=SSTInlet(k=0.005, omega=2.2),
        momentum_scheme="limitedLinearUpwind",
    )
    for _ in range(5):
        diagnostic = solver.step(0.006)
    assert abs(diagnostic["water_budget"]) < 1e-11
    assert solver.sst.k.min() > 0 and solver.sst.omega.min() > 0 and solver.sst.nu_t.min() > 0
    assert np.ptp(solver.sst.omega) > 0.1
    assert np.isfinite(solver.p).all()


def test_cuda_must_not_fall_back_to_cpu(monkeypatch):
    import sys
    from tensorfvm.vof_backend import vof_backend

    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(RuntimeError, match="CUDA"):
        vof_backend("cuda")


def test_cuda_cli_fields_match_cpu(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status not in (35, 100):  # insufficient driver or no device
            raise
        pytest.skip(f"CUDA device unavailable ({exc})")
    if devices == 0:
        pytest.skip("No visible CUDA device")

    case = tmp_path / "mesh"
    box(case)
    u = (0.35, 0.0, 0.0)
    patches = still_boundaries()
    patches.update(
        wall=Boundary("wall"), inlet=Boundary("inlet", u, 1.0), outlet=Boundary("flowOutlet", u)
    )
    settings = dict(
        end_time=0.06,
        write_interval=0.03,
        max_dt=0.006,
        initial_velocity=u,
        sst={"k": 0.005, "omega": 2.2},
        fluids={"surface_tension": 0.072},
        momentum_scheme="limitedLinearUpwind",
        boundaries={k: vars(v) for k, v in patches.items()},
    )
    cfg = tmp_path / "settings.json"
    cfg.write_text(json.dumps(settings))
    outputs = [run(case, cfg, tmp_path / b, backend=b) for b in ("cpu", "cuda")]
    with np.load(outputs[0] / "final.npz") as cpu, np.load(outputs[1] / "final.npz") as gpu:
        for name in ("alpha", "U", "flux", "k", "omega", "p_rgh"):
            np.testing.assert_allclose(gpu[name], cpu[name], atol=5e-6, rtol=2e-5)
    metadata = json.loads((outputs[1] / "timing.json").read_text())
    assert metadata["backend"] == "cuda" and metadata["device"] and metadata["run_wall_s"] > 0


def test_cli_wall_force_history_opt_in(tmp_path):
    case = tmp_path / "mesh"
    mesh = box(case)
    patches = still_boundaries()
    patches["wall"] = Boundary("wall")
    config = tmp_path / "case.json"
    settings = dict(
        end_time=0.025,
        write_interval=0.01,
        max_dt=0.006,
        initial_velocity=[0, 0, 0],
        boundaries={name: vars(bc) for name, bc in patches.items()},
        force_patches=["wall"],
    )
    config.write_text(json.dumps(settings))
    output = run(case, config, tmp_path / "with-forces")
    records = [json.loads(row) for row in (output / "history.jsonl").read_text().splitlines()]
    forces = [json.loads(row) for row in (output / "forces.jsonl").read_text().splitlines()]
    assert len(forces) == len(records) == 5
    metadata = json.loads((output / "force-diagnostics.json").read_text())
    assert metadata["force_on"] == "solid"
    assert metadata["resistance_axis"] == [-1, 0, 0]
    assert metadata["patches"] == {"wall": len(mesh.patch_faces("wall"))}
    for i, (record, force) in enumerate(zip(records, forces), 1):
        assert force["patch"] == "wall" and force["step"] == i
        assert force["time_s"] == record["time"] and force["dt_s"] == record["dt"]
        assert force["total_drag_N"] == pytest.approx(
            force["pressure_drag_N"] + force["viscous_drag_N"], abs=1e-10
        )
        for key, value in record["wall_forces"]["wall"].items():
            assert force[key] == value
    settings.pop("force_patches")
    config.write_text(json.dumps(settings))
    baseline = run(case, config, tmp_path / "without-forces")
    assert not (baseline / "forces.jsonl").exists()
    assert not (baseline / "force-diagnostics.json").exists()
    with np.load(output / "final.npz") as a, np.load(baseline / "final.npz") as b:
        for name in ("U", "alpha", "flux", "p_rgh"):
            np.testing.assert_array_equal(a[name], b[name])


def test_native_sst_force_uses_modified_pressure_once(tmp_path):
    from tensorfvm.vof_sst3d import SSTInlet

    mesh = box(tmp_path)
    u = (-0.35, 0.0, 0.0)
    bc = still_boundaries()
    # Default mesh xmin=inlet, xmax=outlet; choose inflow at xmax for -x motion.
    bc.update(
        wall=Boundary("wall"), inlet=Boundary("flowOutlet", u, 1.0),
        outlet=Boundary("inlet", u, 1.0),
    )
    solver = PolyhedralVOF(
        mesh, bc, initial_velocity=u, sst=SSTInlet(k=0.005, omega=2.2),
        force_patches=["wall"],
    )
    d = solver.step(min(0.006, solver.stable_dt(0.4)))
    row = d["wall_forces"]["wall"]
    ids = mesh.patch_faces("wall")
    owners = mesh.owner[ids]
    sf = mesh.face_area_vectors[ids]
    expected_pressure = ((solver.p[owners] + solver.rho[owners] * solver.gh[ids])[:, None] * sf).sum(axis=0)
    expected_isotropic = ((2/3 * solver.rho[owners] * solver.sst.k[owners])[:, None] * sf).sum(axis=0)
    np.testing.assert_allclose(row["pressure_force_N"], expected_pressure, atol=1e-9)
    np.testing.assert_allclose(row["turbulent_normal_force_N"], expected_isotropic, atol=1e-9)
    np.testing.assert_allclose(
        np.add(row["mechanical_pressure_force_N"], row["turbulent_normal_force_N"]),
        row["pressure_force_N"], atol=1e-9,
    )
    assert np.isfinite(row["viscous_force_N"]).all()
