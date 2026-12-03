import numpy as np
import pytest

from scripts.hysing_initial_potential import exterior, interior_solution
from scripts.verify_hysing_face_impulse_control import analytic_faces, transmission_field


@pytest.mark.parametrize("ratio",[.1, .001])
def test_local_exterior_gradient_against_reflected_box_multipoles(ratio):
    coeff, inside = interior_solution(2,ratio,16,32)
    theta = np.arange(20)*2*np.pi/20+.07
    radii = np.linspace(1.00001,1.45,len(theta))
    x,y = radii*np.cos(theta),radii*np.sin(theta)
    field = transmission_field(x,y,inside,ratio)
    for axis in (0,1):
        nx,ny = np.ones_like(x),np.zeros_like(x)
        if axis:
            nx,ny = ny,nx
        _,derivative = exterior(2+x,2+y,nx,ny,4,16,32)
        np.testing.assert_allclose(field[:,axis],.98*(derivative@coeff),rtol=0,atol=2e-6)


def test_uniform_gradient_preserved_by_face_averaging():
    # A synthetic interior Φ = y with q=1 and zero exterior singular part
    # gives a uniform vertical acceleration on both sides of the circle.
    for axis in (0,1):
        point, mean = analytic_faces(8,np.array([1.]),1.,axis,8)
        near = point != 0
        np.testing.assert_allclose(point,mean,atol=4e-15)
        if axis:
            np.testing.assert_allclose(mean[near],.98,atol=4e-15)


def test_face_integral_across_jump_matches_dipole_antiderivative():
    n, ratio, strength = 9, .1, .61
    h = 2/n
    _, average = analytic_faces(n,np.array([strength]),ratio,1,8)
    boundary = ratio*strength-(1-ratio)
    a,b = (boundary+strength)/2,(boundary-strength)/2
    # Horizontal face at y=0 from x=1-h/2 to x=1+h/2. Outside, the
    # vertical acceleration is g*(A+B/x²); inside it is constant.
    exact = .98*(strength/2 + a/2 + b*(1-1/(1+h/2))/h)
    assert average[n,13] == pytest.approx(exact,abs=3e-15)
