import torch
from tensorfvm.compressible.reconstruct import mc

def test_mc_generalized_minmod():
    values = [-4., -2., -1., -.5, 0., .5, 1., 2., 4.]
    a, b = torch.cartesian_prod(torch.tensor(values, dtype=torch.float64),
                                torch.tensor(values, dtype=torch.float64)).T
    def reference(x, y):
        c = (x + y) / 2
        if x > 0 and y > 0:
            return min(2*x, 2*y, c)
        if x < 0 and y < 0:
            return max(2*x, 2*y, c)
        return 0.
    expected = torch.tensor([reference(x,y) for x,y in zip(a.tolist(),b.tolist())],
                            dtype=torch.float64)
    torch.testing.assert_close(mc(a,b), expected, rtol=0, atol=0)
