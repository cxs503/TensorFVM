import pytest
import torch

from tensorfvm.local_linalg import face_increment, least_squares_response


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_local_operators(dim, dtype, device):
    gen = torch.Generator(device=device).manual_seed(42)
    a = torch.randn(17, dim, dim, generator=gen, dtype=dtype, device=device)
    b = torch.randn(17, 5, dim, generator=gen, dtype=dtype, device=device)
    d = torch.randn(17, dim, generator=gen, dtype=dtype, device=device)
    torch.testing.assert_close(face_increment(b, d), (b * d[:, None, :]).sum(-1))
    torch.testing.assert_close(least_squares_response(a, b), torch.einsum("nij,ncj->nci", a, b))


@pytest.mark.parametrize("op", [face_increment, least_squares_response])
def test_local_gradcheck(op):
    a = torch.randn(3, 2, 2, dtype=torch.float64, requires_grad=True)
    shape = (3, 2) if op is face_increment else (3, 4, 2)
    b = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(op, (a, b))


def test_muscl_linear_field():
    from tensorfvm.high_order_reconstruction import make_rectangular_mesh, MUSCLReconstructor
    mesh = make_rectangular_mesh(4, 5)
    solver = MUSCLReconstructor(mesh, limiter="none")
    coefficients = torch.tensor([[2., -3.], [1., 4.]], dtype=torch.float64)
    q = mesh.cell_centers @ coefficients.T + 2.
    actual = solver.compute_gradients(q)
    for c, neighbors in enumerate(solver.cell_neighbours):
        a = mesh.cell_centers[neighbors] - mesh.cell_centers[c]
        expected = coefficients if len(neighbors) >= 2 and torch.linalg.matrix_rank(a) == 2 else torch.zeros_like(coefficients)
        torch.testing.assert_close(actual[c], expected)


def test_singular_stencil_and_gradient():
    from tensorfvm.local_linalg import solve_local_least_squares
    a = torch.tensor([[[1., 0.], [0., 1.]], [[1., 0.], [2., 0.]]], dtype=torch.float64)
    b = torch.ones(2, 2, 3, dtype=torch.float64, requires_grad=True)
    result = solve_local_least_squares(a, b)
    torch.testing.assert_close(result[0], b[0])
    torch.testing.assert_close(result[1], torch.zeros_like(result[1]))
    result.sum().backward()
    torch.testing.assert_close(b.grad[0], torch.ones_like(b[0]))
    torch.testing.assert_close(b.grad[1], torch.zeros_like(b[1]))


def test_weno_local_affine_reconstruction():
    from tensorfvm.high_order_reconstruction import make_rectangular_mesh, WENOReconstructor
    mesh = make_rectangular_mesh(3, 3)
    solver = WENOReconstructor(mesh, order=3)
    centers = mesh.cell_centers
    coeff = torch.tensor([[2., -3.], [1., 4.]], dtype=centers.dtype)
    q = (centers @ coeff.T + 2.).requires_grad_()
    stencil = [0, 1, 2]
    assert torch.linalg.matrix_rank(centers[stencil[1:]] - centers[0]) == 2
    target = centers[0] + centers.new_tensor([.02, .03])
    actual = solver._lsq_reconstruct_stencil(q, stencil, target)
    torch.testing.assert_close(actual, target @ coeff.T + 2.)
    assert torch.autograd.gradcheck(lambda values: solver._lsq_reconstruct_stencil(values, stencil, target), (q,))


def test_weno_face_nonlinear_weights_gradcheck():
    from tensorfvm.high_order_reconstruction import make_rectangular_mesh, WENOReconstructor
    mesh = make_rectangular_mesh(3, 3)
    solver = WENOReconstructor(mesh, order=3)
    face = 0
    owner = int(mesh.owner[face])
    # Select two full-rank stencils with distinct field variation.
    solver.stencils[owner] = [[owner, 1, 2], [owner, 2, 3]]
    for stencil in solver.stencils[owner]:
        assert torch.linalg.matrix_rank(mesh.cell_centers[stencil[1:]] - mesh.cell_centers[owner]) == 2
    q = torch.randn(mesh.ncell, 2, generator=torch.Generator().manual_seed(123), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda values: solver.reconstruct_face(values, face), (q,))


def test_muscl_stencil_cache():
    from tensorfvm.high_order_reconstruction import make_rectangular_mesh, MUSCLReconstructor
    solver = MUSCLReconstructor(make_rectangular_mesh(3, 4), limiter="none")
    q = solver.mesh.cell_centers.clone()
    first = solver.compute_gradients(q)
    batches = solver._gradient_batches(q)
    assert solver._gradient_batches(q + 1) is batches
    torch.testing.assert_close(solver.compute_gradients(2*q), 2*first)
    assert solver._gradient_batches(q.float()) is not batches
    assert all(design.dtype == torch.float32 for _, _, design in solver._gradient_batches(q.float()))
    solver._build_stencil()
    assert solver._gradient_batches(q) is not batches


def test_fixed_stencil_response():
    from tensorfvm.local_linalg import fixed_stencil_response, apply_local_matrix, solve_local_least_squares
    a = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]], [[1., 0.], [2., 0.], [3., 0.]]], dtype=torch.float64)
    b = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    operator = fixed_stencil_response(a)
    actual = apply_local_matrix(operator, b)
    torch.testing.assert_close(actual, solve_local_least_squares(a, b))
    torch.testing.assert_close(actual[1], torch.zeros_like(actual[1]))
    assert torch.autograd.gradcheck(lambda x: apply_local_matrix(operator, x), (b,))


@pytest.mark.parametrize("side", ["owner", "neighbor"])
def test_weno_batch_face_parity(side):
    from tensorfvm.high_order_reconstruction import make_rectangular_mesh, WENOReconstructor
    mesh = make_rectangular_mesh(4, 4)
    solver = WENOReconstructor(mesh)
    q = torch.randn(mesh.ncell, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(21), requires_grad=True)
    actual = solver.reconstruct_faces_vectorized(q, side)
    expected = torch.stack([solver.reconstruct_face(q, f, side) for f in range(mesh.nface)])
    torch.testing.assert_close(actual, expected)
    ga, = torch.autograd.grad(actual.square().sum(), q, retain_graph=True)
    ge, = torch.autograd.grad(expected.square().sum(), q)
    torch.testing.assert_close(ga, ge)


@pytest.mark.parametrize("order", [3, 5])
def test_weno_boundary_neighbor_does_not_wrap_to_last_cell(order):
    from tensorfvm.high_order_reconstruction import make_rectangular_mesh, WENOReconstructor
    mesh = make_rectangular_mesh(4, 4)
    solver = WENOReconstructor(mesh, order=order)
    face = int(torch.where(mesh.boundary & (mesh.owner == 0))[0][0])
    assert mesh.neighbor[face] == -1
    # The local field is constant. Only the distant cell at the opposite corner differs.
    q = torch.ones(mesh.ncell, 1, dtype=torch.float64)
    q[-1] = 17.0
    torch.testing.assert_close(solver.reconstruct_face(q, face, "neighbor"), q[0])
    torch.testing.assert_close(solver.reconstruct_faces_vectorized(q, "neighbor")[face], q[0])


@pytest.mark.parametrize("reconstruction", ["muscl", "weno"])
def test_euler_uniform_rhs(reconstruction):
    from tensorfvm.high_order_reconstruction import make_rectangular_mesh, EulerSolver, uniform_flow
    mesh = make_rectangular_mesh(4, 4)
    solver = EulerSolver(mesh, reconstruction=reconstruction, limiter="none")
    q = uniform_flow(ncell=mesh.ncell)
    torch.testing.assert_close(solver.compute_rhs(q), torch.zeros_like(q), atol=1e-11, rtol=0)


@pytest.mark.parametrize("scheme", ["roe", "ausm_plus", "hllc"])
def test_batch_flux_parity(scheme):
    from tensorfvm.high_order_reconstruction import make_rectangular_mesh, EulerSolver
    solver = EulerSolver(make_rectangular_mesh(2, 2), flux_scheme=scheme)
    dtype = torch.float64
    u = torch.linspace(-3., 3., 17, dtype=dtype)
    rho = torch.ones_like(u)
    p = torch.ones_like(u)
    v = .2 * torch.ones_like(u)
    left = torch.stack((rho, rho*u, rho*v, p/.4 + .5*rho*(u*u+v*v)), dim=1)
    right = left * 1.1
    theta = torch.linspace(0., 2., 17, dtype=dtype)
    n = torch.stack((theta.cos(), theta.sin()), dim=1)
    expected = torch.stack([solver._compute_flux(l, r, normal) for l, r, normal in zip(left, right, n)])
    torch.testing.assert_close(solver._compute_flux_vectorized(left, right, n), expected)


def test_hllc_supersonic_physical_flux():
    from tensorfvm.high_order_reconstruction import hllc_flux, _euler_flux
    n = torch.tensor([1., 0.], dtype=torch.float64)
    for sign in (-1., 1.):
        left = torch.tensor([1., sign*4., 0., 10.5], dtype=torch.float64, requires_grad=True)
        right = torch.tensor([2., sign*8., 0., 21.], dtype=torch.float64, requires_grad=True)
        flux = hllc_flux(left, right, n)
        torch.testing.assert_close(flux, _euler_flux(left if sign > 0 else right, n))
        gradients = torch.autograd.grad(flux.sum(), (left, right))
        assert all(torch.isfinite(g).all() for g in gradients)


@pytest.mark.parametrize("limiter", ["venkatakrishnan", "barth_jespersen"])
def test_limiter_scalar_reference(limiter):
    from tensorfvm.high_order_reconstruction import make_rectangular_mesh, MUSCLReconstructor
    mesh = make_rectangular_mesh(4, 3)
    solver = MUSCLReconstructor(mesh, limiter=limiter)
    gen = torch.Generator().manual_seed(37)
    q = torch.randn(mesh.ncell, 4, generator=gen, dtype=torch.float64)
    grad = torch.randn(mesh.ncell, 4, 2, generator=gen, dtype=torch.float64)
    expected = grad.clone()
    for c, neighbors in enumerate(solver.cell_neighbours):
        if not neighbors:
            continue
        for v in range(q.shape[1]):
            qc = float(q[c, v])
            lo = float(q[neighbors, v].min())
            hi = float(q[neighbors, v].max())
            if limiter == "venkatakrishnan":
                eps = 1e-6 * (hi-lo+1e-30)
                pos = (hi-qc)**2 + 2*eps*(hi-qc)
                neg = (lo-qc)**2 - 2*eps*(lo-qc)
                phi = min(pos/(pos+eps**2+1e-30), neg/(neg+eps**2+1e-30))
            else:
                values = [qc] + [qc + float(grad[c,v] @ (mesh.cell_centers[n]-mesh.cell_centers[c])) for n in neighbors]
                phi = 1.
                if max(values) > hi:
                    phi = min(phi, (hi-qc)/(max(values)-qc+1e-30))
                if min(values) < lo:
                    phi = min(phi, (lo-qc)/(min(values)-qc+1e-30))
            expected[c,v] *= max(0., min(1., phi))
    torch.testing.assert_close(solver._apply_limiter(q, grad), expected)
