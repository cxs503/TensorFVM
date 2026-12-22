import math
import pytest
import torch

from tensorfvm.high_order_reconstruction import hllc_flux

@pytest.mark.parametrize("gamma", [1.4, 1.67])
@pytest.mark.parametrize("angle", [0., .61, 1.57, 2.4])
@pytest.mark.parametrize("speed", [0., .4, -.4, 5., -5.])
def test_hllc_contact(gamma, angle, speed):
    n = torch.tensor([math.cos(angle), math.sin(angle)], dtype=torch.float64)
    t = torch.stack([-n[1], n[0]])
    def state(r, vt):
        v = speed*n + vt*t
        return torch.cat((torch.tensor([r], dtype=n.dtype), r*v,
                          (1/(gamma-1)+.5*r*v.square().sum()).reshape(1)))
    L, R = state(1., .7), state(3., -.2)
    U = L if speed >= 0 else R
    ref = torch.cat(((U[0]*speed).reshape(1), U[1:3]*speed+n,
                     ((U[3]+1)*speed).reshape(1)))
    actual = hllc_flux(L, R, n, gamma)
    torch.testing.assert_close(actual, ref, rtol=0, atol=1e-10)
    torch.testing.assert_close(actual, -hllc_flux(R,L,-n,gamma), rtol=0, atol=1e-10)

def test_hllc_sod_rh_oracle():
    n = torch.tensor([1.,0.], dtype=torch.float64)
    L = torch.tensor([1.,0.,0.,2.5], dtype=n.dtype)
    R = torch.tensor([.125,0.,0.,.25], dtype=n.dtype)
    ref = torch.tensor([.43026034786179024,.49090909090909085,0.,1.1617029392268339],dtype=n.dtype)
    torch.testing.assert_close(hllc_flux(L,R,n),ref,rtol=0,atol=1e-10)
    torch.testing.assert_close(hllc_flux(R,L,-n),-ref,rtol=0,atol=1e-10)
