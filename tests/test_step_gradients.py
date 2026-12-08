"""Gradients of the SIMPLE iteration: recorded Cartesian steps, implicit linear solves.

Two mechanisms, both checked against central finite differences:

* ``SimpleSolver.step`` on the Cartesian mesh records the arithmetic of the
  step, so a scalar computed from the fields afterwards is differentiable with
  respect to the fields before it and to the inlet velocity.
* ``BodyFittedSolver`` keeps the values of its forward pass bitwise and
  differentiates every linear solve by the implicit-function theorem
  (``_LinearSolve``): one adjoint solve per system in the reverse pass, no
  unrolled iterations.

Every tolerance is at least a decade above the error measured for its check.
Where the error has a floor, the test says where the floor comes from: an
iterative solve stopped at a relative residual is not the exact solve, and
the difference of a finite step sees the difference between the two.
"""
from __future__ import annotations

import contextlib

import pytest
import torch

from tensorfvm.body_fitted import BodyFittedSolver, _transposed_action
from tensorfvm.external_cached import CachedExternalFlowSolver
from tensorfvm.external_linear import ExternalFlowSolver
from tensorfvm.sparse_simple import SparseBodyFittedSolver
from tensorfvm.solver import SimpleSolver, SolverConfig
from tests.gradcheck_kit import check_gradient

KEYS = ("velocity", "p", "mass_flux", "nu_tilde", "turbulent_kinematic_viscosity",
        "boundary_velocity")
CARTESIAN = ("u", "v", "p")
# Enough decades to reach the floor of every check.
STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
FAST_STEPS = (1e-3, 1e-4, 1e-5)
CASES = {"laminar": {}, "SA": dict(turbulence_model="spalart-allmaras"),
         "transient": dict(time_step=0.05, inner_iterations=2)}
# Best agreement over the sweep at the default solve targets: 1.9e-8 (laminar),
# 1.2e-8 (SA), 7.9e-6 (transient).
ONE_STEP_TOLERANCE = {"laminar": 1e-5, "SA": 1e-5, "transient": 1e-4}
# Drag after one step from the stored state, base and branch to the digit.
DRAG = {"laminar": 0.99502773016893986, "SA": 1.0088596471056732,
        "transient": 1.1934965937719906}


@pytest.fixture(autouse=True, scope="module")
def float64_with_few_threads():
    """Small systems: many threads only add synchronisation."""
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(min(4, threads))
    yield
    torch.set_num_threads(threads)
    torch.set_default_dtype(dtype)


def generator(seed):
    return torch.Generator().manual_seed(seed)


# ------------------------------------------------------------------ Cartesian --
def cartesian_flow(nx=16, ny=8, perturb=True, **config):
    solver = SimpleSolver(SolverConfig(nx=nx, ny=ny, max_iterations=200, **config))
    for _ in range(3):
        solver.step()
    if perturb:
        # Off the symmetric state: its upwind fluxes have a kink on the
        # centre line (see the kink test).
        solver.v[1:-1] += 0.2 * torch.sin(
            torch.pi * solver.x[None, :] / solver.config.length) * (
            0.5 * (solver.y[:-1, None] + solver.y[1:, None]) / solver.config.height - 0.3)
    return solver


def cartesian_weights(solver):
    noise = generator(4)
    return [torch.randn(getattr(solver, key).shape, generator=noise) for key in CARTESIAN]


def cartesian_rollout(solver, state, weights, steps):
    for key, value in state.items():
        setattr(solver, key, value)
    for _ in range(steps):
        solver.step()
    return sum((weight * getattr(solver, key)).sum()
               for weight, key in zip(weights, CARTESIAN))


def cartesian_split(solver, flat):
    sizes = [getattr(solver, key).numel() for key in CARTESIAN]
    shapes = [getattr(solver, key).shape for key in CARTESIAN]
    return dict(zip(CARTESIAN, [part.reshape(shape)
                                for part, shape in zip(flat.split(sizes), shapes)]))


def test_cartesian_step_records_nothing_by_default():
    solver = cartesian_flow()
    for _ in range(3):
        solver.step()
    assert not any(getattr(solver, key).requires_grad for key in CARTESIAN)
    assert not solver.inlet_velocity.requires_grad


def test_cartesian_step_records_nothing_under_no_grad():
    solver = cartesian_flow()
    solver.inlet_velocity = solver.inlet_velocity.clone().requires_grad_(True)
    with torch.no_grad():
        solver.step()
    assert not any(getattr(solver, key).requires_grad for key in CARTESIAN)


@pytest.mark.parametrize("steps", [1, 5])
def test_recorded_cartesian_steps_reproduce_the_untracked_steps_bitwise(steps):
    solver = cartesian_flow()
    state = {key: getattr(solver, key).clone() for key in CARTESIAN}
    weights = cartesian_weights(solver)
    with torch.no_grad():
        reference = float(cartesian_rollout(solver, state, weights, steps))
        expected = {key: getattr(solver, key).clone() for key in CARTESIAN}
    tracked = {key: value.clone().requires_grad_(True) for key, value in state.items()}
    value = cartesian_rollout(solver, tracked, weights, steps)
    assert float(value) == reference
    for key in CARTESIAN:
        assert torch.equal(getattr(solver, key), expected[key]), key


def test_cartesian_state_gradient_matches_componentwise_difference():
    solver = cartesian_flow(nx=8, ny=4, cylinder_radius=0.4)
    flat = torch.cat([getattr(solver, key).flatten() for key in CARTESIAN])
    weights = cartesian_weights(solver)
    assert flat.numel() == 108

    def objective(value):
        return cartesian_rollout(solver, cartesian_split(solver, value), weights, 3)

    check_gradient(objective, flat, tol=5e-8, steps=STEPS, name="Cartesian state, 3 steps")


def test_cartesian_state_gradient_survives_twenty_steps():
    solver = cartesian_flow()
    base = torch.cat([getattr(solver, key).flatten() for key in CARTESIAN])
    weights = cartesian_weights(solver)
    direction = torch.randn(base.shape, generator=generator(0))
    direction = direction / direction.norm()

    def objective(value):
        return cartesian_rollout(solver, cartesian_split(solver, value), weights, 20)

    leaf = base.clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad(objective(leaf), leaf)
    derivative = float(gradient @ direction)
    for step in FAST_STEPS:
        with torch.no_grad():
            plus = objective(base + step * direction)
            minus = objective(base - step * direction)
        difference = float((plus - minus) / (2 * step))
        assert abs(difference - derivative) <= 1e-5 * abs(derivative), (step, difference, derivative)


def test_cartesian_inlet_velocity_gradient_matches_finite_difference():
    solver = cartesian_flow()
    state = {key: getattr(solver, key).clone() for key in CARTESIAN}
    weights = cartesian_weights(solver)

    def objective(inlet):
        solver.inlet_velocity = inlet[0]
        return cartesian_rollout(solver, state, weights, 5)

    check_gradient(objective, torch.ones(1), tol=1e-8, steps=STEPS,
                   name="inlet velocity, 5 steps")


def test_symmetric_state_sits_on_the_upwind_kink():
    """The first-order upwind flux is clamped at zero.  On the symmetry axis of
    the symmetric state the upwind fluxes are exactly zero, so the clamp sits
    on its kink: autograd returns one branch, a central difference averages
    the two, and their gap does not shrink with the step.  A state off the
    axis has no such face and the difference converges.  The other Cartesian
    tests start from a perturbed state for this reason."""
    gaps = {}
    for perturbed in (False, True):
        solver = cartesian_flow(perturb=perturbed)
        base = torch.cat([getattr(solver, key).flatten() for key in CARTESIAN])
        weights = cartesian_weights(solver)
        direction = torch.randn(base.shape, generator=generator(1))
        direction = direction / direction.norm()

        def objective(value):
            return cartesian_rollout(solver, cartesian_split(solver, value), weights, 1)

        leaf = base.clone().requires_grad_(True)
        (gradient,) = torch.autograd.grad(objective(leaf), leaf)
        derivative = float(gradient @ direction)
        gaps[perturbed] = {}
        for step in STEPS:
            with torch.no_grad():
                plus = objective(base + step * direction)
                minus = objective(base - step * direction)
            difference = float((plus - minus) / (2 * step))
            gaps[perturbed][step] = abs(difference - derivative) / abs(derivative)
    symmetric, off_axis = gaps[False], gaps[True]
    assert min(symmetric.values()) > 1e-5, gaps
    assert max(symmetric.values()) < 10 * min(symmetric.values()), gaps
    assert off_axis[1e-4] < 1e-8, gaps


# --------------------------------------------------------------- body-fitted --
class Flow:
    """Cylinder flow on a 16x8 body-fitted mesh, restarted from a stored state."""

    def __init__(self, backend=BodyFittedSolver, **extra):
        options = dict(mesh_type="body-fitted", nx=16, ny=8, max_iterations=200,
                       angle_of_attack=5.0)
        self.solver = backend(SolverConfig(**options, **extra))
        with torch.no_grad():
            for _ in range(3):
                self.solver.step()
        self.state = {key: getattr(self.solver, key).clone() for key in KEYS}
        self.inlet = self.solver.mesh.masks["inlet"] | self.solver.mesh.masks["far-field"]
        self.body = self.solver.mesh.masks["cylinder"]
        self.inflow = self.state["boundary_velocity"][self.inlet].flatten()

    def restart(self, inflow, velocity=None):
        solver = self.solver
        for key, value in self.state.items():
            setattr(solver, key, value.clone())
        boundary = self.state["boundary_velocity"].clone()
        boundary[self.inlet] = inflow.reshape(-1, 2)
        solver.boundary_velocity = boundary
        if velocity is not None:
            solver.velocity = velocity

    def drag(self, inflow, steps, velocity=None):
        """Streamwise surface force after ``steps`` steps from the stored state."""
        self.restart(inflow, velocity)
        for _ in range(steps):
            self.solver.step()
        return self.solver._surface_force(self.body)[0]


@contextlib.contextmanager
def solve_tolerances(solver, floor, relative):
    """Run every linear solve of ``solver`` to tighter true-residual targets."""
    original = solver._linear

    def linear(diagonal, ao, an, rhs, initial, **keywords):
        keywords.update(threshold_floor=floor, relative_tolerance=relative)
        return original(diagonal, ao, an, rhs, initial, **keywords)

    solver._linear = linear
    try:
        yield
    finally:
        del solver._linear


def record(flow, method, steps=1):
    """Arguments of every call of ``method`` in an untracked run, in call order."""
    calls = []
    original = getattr(BodyFittedSolver, method)

    def recording(self, *args, **keywords):
        calls.append(([value.clone() for value in args], dict(keywords)))
        return original(self, *args, **keywords)

    setattr(BodyFittedSolver, method, recording)
    try:
        with torch.no_grad():
            flow.drag(flow.inflow, steps)
    finally:
        setattr(BodyFittedSolver, method, original)
    return calls


def test_body_fitted_step_records_nothing_by_default():
    flow = Flow()
    for _ in range(3):
        flow.solver.step()
    assert not any(getattr(flow.solver, key).requires_grad for key in KEYS)


@pytest.mark.parametrize("label", sorted(CASES))
@pytest.mark.parametrize("steps", [1, 3])
def test_recorded_steps_reproduce_the_untracked_steps_bitwise(label, steps):
    flow = Flow(**CASES[label])
    with torch.no_grad():
        reference = float(flow.drag(flow.inflow, steps))
        expected = {key: getattr(flow.solver, key).clone() for key in KEYS}
    drag = flow.drag(flow.inflow.clone().requires_grad_(True), steps)
    assert float(drag) == reference
    if steps == 1:
        assert reference == pytest.approx(DRAG[label], rel=1e-13, abs=0.0)
    for key in KEYS:
        assert torch.equal(getattr(flow.solver, key), expected[key]), key


def test_transposed_action_is_the_transpose():
    flow = Flow()
    solver = flow.solver
    solves = record(flow, "_linear")
    assert len(solves) == 3
    noise = generator(2)
    for index, ((diagonal, ao, an, rhs, initial), keywords) in enumerate(solves):
        if keywords.get("operator") is None:
            def matrix(vector, diagonal=diagonal, ao=ao, an=an):
                return solver._matvec(vector, diagonal, ao, an)
        else:
            matrix = keywords["operator"]
        vector = torch.randn(rhs.shape, generator=noise)
        image = torch.randn(rhs.shape, generator=noise)
        left = float(matrix(vector) @ image)
        right = float(vector @ _transposed_action(matrix, vector)(image))
        assert abs(left - right) <= 1e-13 * abs(left), (index, left, right)


def test_operator_takes_the_matrix_tensors_as_arguments():
    """The pressure operator of a recorded solve is also a function of the
    matrix tensors: called with them, in the order of ``parameters``, it
    applies the same matrix as the closure of the forward pass."""
    solves = record(Flow(), "_linear")
    ((_, _, _, rhs, _), keywords), = [call for call in solves
                                       if call[1].get("operator") is not None]
    operator, parameters = keywords["operator"], keywords["parameters"]
    vector = torch.linspace(-1.0, 1.0, rhs.numel())
    assert torch.equal(operator(vector), operator(vector, *parameters))


@pytest.mark.parametrize("label", sorted(CASES))
def test_inflow_drag_gradient_after_one_step_matches_finite_difference(label):
    flow = Flow(**CASES[label])
    check_gradient(lambda inflow: flow.drag(inflow, 1), flow.inflow,
                   tol=ONE_STEP_TOLERANCE[label], steps=STEPS, name=f"{label} drag, 1 step")


def test_inflow_drag_gradient_after_three_steps_matches_finite_difference():
    flow = Flow()
    # The default targets stop every solve at a relative residual of 1e-9;
    # over three steps the difference to the exact solves reaches 2.6e-5 of the
    # gradient.  Tighter targets remove it (measured: 6e-7).
    check_gradient(lambda inflow: flow.drag(inflow, 3), flow.inflow, tol=3e-4,
                   steps=FAST_STEPS, name="laminar drag, 3 steps")
    with solve_tolerances(flow.solver, 1e-12, 1e-11):
        check_gradient(lambda inflow: flow.drag(inflow, 3), flow.inflow, tol=1e-5,
                       steps=FAST_STEPS, name="laminar drag, 3 steps, tight solves")


def test_velocity_field_gradient_after_one_step_matches_finite_difference():
    """The matrix of every system of the step depends on the velocity field: the
    reverse pass must return the partial derivatives of the systems with
    respect to their matrix tensors."""
    flow = Flow()
    direction = torch.randn(flow.state["velocity"].shape, generator=generator(5))
    direction = direction / direction.norm()

    def objective(coefficients):
        return flow.drag(flow.inflow, 1,
                         velocity=flow.state["velocity"] + coefficients[0] * direction)

    check_gradient(objective, torch.zeros(1), tol=1e-5, steps=STEPS,
                   name="drag, 1 step, velocity field direction")


def test_reverse_pass_runs_one_adjoint_solve_per_system():
    flow = Flow()
    calls = {"forward": 0, "backward": 0}
    phase = {"name": "forward"}
    original = flow.solver._krylov

    def krylov(*args, **keywords):
        calls[phase["name"]] += 1
        return original(*args, **keywords)

    flow.solver._krylov = krylov
    drag = flow.drag(flow.inflow.clone().requires_grad_(True), 3)
    phase["name"] = "backward"
    (gradient,) = torch.autograd.grad(drag, flow.solver.boundary_velocity)
    assert calls == {"forward": 9, "backward": 9}
    assert float(gradient.abs().max()) > 0


@pytest.mark.parametrize("index,tight", [(0, None), (2, None), (2, (1e-12, 1e-11))],
                         ids=["momentum", "pressure", "pressure, tight solve"])
def test_solve_gradient_with_respect_to_the_right_hand_side(index, tight):
    flow = Flow()
    (diagonal, ao, an, rhs, initial), keywords = record(flow, "_linear")[index]
    solver = flow.solver
    weights = torch.randn(rhs.shape, generator=generator(6))

    def objective(value):
        return (weights * solver._linear(diagonal, ao, an, value, initial, **keywords)).sum()

    if index == 0:
        check_gradient(objective, rhs, tol=1e-5, steps=STEPS,
                       name="momentum solve, right-hand side")
        return
    # The right-hand side of the pressure system spans two decades: moved entry
    # by entry, its smallest entries go under the solve's own error.  This one
    # moves a direction.  Measured: 4.5e-8 at the default targets, 8e-10 tight.
    direction = torch.randn(rhs.shape, generator=generator(10))
    direction = direction / direction.norm()
    tightened = solve_tolerances(solver, *tight) if tight else contextlib.nullcontext()
    with tightened:
        check_gradient(lambda shift: objective(rhs + shift[0] * direction), torch.zeros(1),
                       tol=1e-5 if tight is None else 1e-7, steps=STEPS,
                       name="pressure solve, right-hand side direction")


@pytest.mark.parametrize("position,name", [(0, "diagonal"), (1, "ao"), (2, "an")])
def test_solve_gradient_with_respect_to_the_matrix(position, name):
    flow = Flow()
    diagonal, ao, an, rhs, initial = record(flow, "_linear")[0][0]
    matrix = (diagonal, ao, an)
    solver = flow.solver
    weights = torch.randn(rhs.shape, generator=generator(6))

    def objective(value):
        entries = list(matrix)
        entries[position] = value
        return (weights * solver._linear(*entries, rhs, initial)).sum()

    # Measured: 1.2e-6 to 1.3e-6 at every step, the solve's own error.
    check_gradient(objective, matrix[position], tol=2e-5, steps=STEPS,
                   name=f"momentum solve, {name}")


def test_pressure_correction_gradient_with_respect_to_the_coefficient():
    """``diagonal`` is assembled from ``coefficient``, and both are matrix
    tensors of the pressure system.  The finite difference moves both
    together, so the gradient is right only if the reverse pass returns the
    partial derivative for each tensor and leaves the chain through
    ``diagonal`` to the outer graph."""
    flow = Flow()
    solver = flow.solver
    (predicted_flux, coefficient, D, steady_D), _ = record(flow, "_correct")[0]
    weights = torch.randn(solver.p.shape, generator=generator(7)).flatten()
    direction = torch.randn(coefficient.shape, generator=generator(8))
    direction = direction / direction.norm()
    original = solver._linear

    def objective(coefficients):
        captured = []

        def capture(*args, **keywords):
            captured.append(original(*args, **keywords))
            return captured[-1]

        flow.restart(flow.inflow)
        solver._linear = capture
        try:
            solver._correct(predicted_flux, coefficient + coefficients[0] * direction, D, steady_D)
        finally:
            del solver._linear
        return (weights * captured[0]).sum()

    check_gradient(objective, torch.zeros(1), tol=1e-5, steps=STEPS,
                   name="pressure correction, coefficient direction")


def test_matrix_gradients_are_partial_derivatives():
    """A small system whose diagonal is assembled from its off-diagonal
    coefficients, as in the pressure correction."""
    flow = Flow()
    noise = generator(9)
    size = 12
    neighbour = torch.randperm(size, generator=noise)
    rhs = torch.randn(size, generator=noise)
    weights = torch.randn(size, generator=noise)

    def diagonal(coefficient):
        return coefficient + coefficient.sum()

    def matrix(vector, diagonal_, coefficient):
        return diagonal_ * vector - coefficient * vector[neighbour]

    def objective(coefficient):
        solution = flow.solver._linear(diagonal(coefficient), None, None, rhs,
                                       torch.zeros(size), operator=matrix,
                                       parameters=(diagonal(coefficient), coefficient))
        return (weights * solution).sum()

    check_gradient(objective, torch.rand(size, generator=noise) + 0.5, tol=1e-7, steps=STEPS,
                   name="dependent matrix tensors")


def test_initial_guess_has_no_gradient():
    """The solution of a converged system does not depend on the initial guess,
    and the reverse pass returns none for it, by construction."""
    flow = Flow()
    (diagonal, ao, an, rhs, initial), _ = record(flow, "_linear")[0]
    weights = torch.randn(rhs.shape, generator=generator(6))
    guess = initial.clone().requires_grad_(True)
    value = (weights * flow.solver._linear(diagonal, ao, an, rhs.requires_grad_(True),
                                           guess)).sum()
    gradient, guess_gradient = torch.autograd.grad(value, (rhs, guess), allow_unused=True)
    assert gradient.abs().max() > 0
    assert guess_gradient is None


@pytest.mark.parametrize("backend", [SparseBodyFittedSolver, ExternalFlowSolver,
                                     CachedExternalFlowSolver])
def test_host_assembled_backends_refuse_recorded_solves(backend):
    """These backends assemble their matrices on the host: a recorded solve
    would return values without the graph of the matrix.  They raise instead;
    untracked they run as before."""
    flow = Flow(backend)
    with torch.no_grad():
        reference = float(flow.drag(flow.inflow, 1))
    assert reference == pytest.approx(DRAG["laminar"], rel=1e-6, abs=0.0)
    with pytest.raises(RuntimeError, match="without autograd"):
        flow.drag(flow.inflow.clone().requires_grad_(True), 1)
