import numpy as np
import pytest

from scripts.verify_hysing_joint_observables import joint_durations


def test_crossings_and_a_reference_tie_have_exact_joint_durations():
    t=np.array([0.,1.])
    gaps=np.array([[t-.25,t+1,t+2],[t-.75,t+1,t+2],[0*t,t+1,t+2]])
    actual=joint_durations(t,gaps)
    assert actual==pytest.approx([.25,.5,0.,.25,0.,0.,0.,0.])


def test_outside_below_and_above_count_together():
    t=np.array([0.,2.])
    gaps=np.ones((3,3,2))
    gaps[0]*=-1
    assert joint_durations(t,gaps)==pytest.approx([0.]*7+[2.])
