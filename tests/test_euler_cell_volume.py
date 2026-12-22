"""Independent cell-average RHS references; no replacement flux or reconstructor."""
import pytest
import torch
from tensorfvm.high_order_reconstruction import EulerSolver, make_rectangular_mesh, UnstructuredMesh2D

def solver(mesh, method="rk3"):
    return EulerSolver(mesh, flux_scheme="ausm_plus", limiter="none", time_method=method)

def state(p):
    q = torch.zeros(len(p), 4, dtype=torch.float64)
    q[:, 0] = 1
    q[:, 3] = p / .4
    return q

@pytest.mark.parametrize("n", [4, 8, 16])
def test_affine_pressure_rhs(n):
    m = make_rectangular_mesh(n, n)
    x = m.cell_centers
    q = state(1 + .2*x[:, 0] + .3*x[:, 1])
    s = solver(m)
    good = torch.tensor([len(k) >= 2 and int(torch.linalg.matrix_rank(x[k]-x[c])) == 2
                         for c, k in enumerate(s.reconstructor.cell_neighbours)])
    keep = good.clone()
    for o, j in zip(m.owner.tolist(), m.neighbor.tolist()):
        if j < 0:
            keep[o] = False
        elif not (good[o] and good[j]):
            keep[o] = keep[j] = False
    assert int(keep.sum()) > 0
    expected = torch.tensor([0., -.2, -.3, 0.], dtype=q.dtype)
    torch.testing.assert_close(s.compute_rhs(q)[keep], expected.expand(int(keep.sum()), -1), atol=1e-10, rtol=0)

def test_unequal_volume_pressure_balance():
    T = lambda a: torch.tensor(a, dtype=torch.float64)
    fc = T([[1,0],[1,.5],[0,.5],[2,1],[1,1.5]])
    S = T([[0,-2],[1,2],[-1,0],[2,0],[-1,2]])
    length = torch.linalg.vector_norm(S, dim=1)
    owner = torch.tensor([0,0,0,1,1])
    neighbor = torch.tensor([-1,1,-1,-1,-1])
    interior = neighbor >= 0
    m = UnstructuredMesh2D(T([[2/3,1/3],[4/3,1]]), T([1,2]), fc, S, length,
                           S/length[:,None], owner, neighbor, interior, ~interior)
    rhs = solver(m).compute_rhs(state(T([1,2])))
    torch.testing.assert_close(rhs, T([[0,-.5,-1,0],[0,-.25,-.5,0]]), atol=1e-10, rtol=0)
    torch.testing.assert_close((rhs*m.cell_volumes[:,None]).sum(0), T([0,-1,-2,0]), atol=1e-10, rtol=0)
