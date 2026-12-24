import numpy as np
from sim.plant import rotation_matrix
from visualize.simulate import quat, to_view


def qrot(q, v):
    w, u = q[0], np.array(q[1:])
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def test_view_attitude_matches_plant():
    angles = (0.3, -0.2, 1.1)
    for body in np.eye(3):
        flu = np.array([body[0], -body[1], -body[2]])
        assert np.allclose(qrot(quat(*angles), flu), to_view(rotation_matrix(*angles) @ body))
