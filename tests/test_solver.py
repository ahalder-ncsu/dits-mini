import numpy as np
from solver import controller_optimize as opt
from solver.trim import trim


def test_inner_loop_meets_constraints(c):
    lin = opt.linear_plant(c)
    for axis in opt.AXES:
        r = opt.optimize_axis(c, axis, "nominal", lin)
        assert r["hard"] <= 1e-3, (axis, r["rows"])


def test_trim_hover_and_forward(c):
    hover, fast = trim(c, 0.0), trim(c, 10.0)
    assert hover["feasible"] and fast["feasible"]
    assert np.isclose(hover["thrust"].sum(), c.MASS * c.GRAVITY, rtol=1e-4)
    assert hover["lde"] == 0 and fast["x"][4] < 0          # nose down to fly forward
