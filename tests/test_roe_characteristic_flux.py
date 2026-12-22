"""Classical Roe flux must preserve contact/shear and orientation."""
import math
import pytest
import torch
from tensorfvm.high_order_reconstruction import roe_flux

@pytest.mark.parametrize("gamma",[1.4,1.67])
@pytest.mark.parametrize("angle",[0.,.61,1.57,2.4])
@pytest.mark.parametrize("q",[0.,.4,-.4])
def test_roe_contact_shear(gamma,angle,q):
    n=torch.tensor([math.cos(angle),math.sin(angle)],dtype=torch.float64)
    t=torch.stack((-n[1],n[0]))
    def state(r,v):
        vel=q*n+v*t
        return torch.cat((n.new_tensor([r]),r*vel,(1/(gamma-1)+r*vel.square().sum()/2).reshape(1)))
    L,R=state(1.,.7),state(3.,-.2)
    U=L if q>=0 else R
    expected=torch.cat((q*U[:1],q*U[1:3]+n,q*(U[3:]+1)))
    actual=roe_flux(L,R,n,gamma)
    torch.testing.assert_close(actual,expected,rtol=0,atol=1e-10)
    torch.testing.assert_close(actual,-roe_flux(R,L,-n,gamma),rtol=0,atol=1e-10)
