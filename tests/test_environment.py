import numpy as np
from sim import environment as env


def test_density_lapse_and_cap():
    assert env.density(0, 1.225, 15) == 1.225
    assert np.isclose(env.density(1000, 1.225, 15), 1.112, atol=0.002)
    assert env.density(-50, 1.225, 15) == 1.225
    assert env.density(20000, 1.225, 15) == env.density(11000, 1.225, 15)


def test_dryden_height_cap():
    for low, capped in ((0.0, env.AGL_MIN_M), (5000.0, env.AGL_MAX_M)):
        assert np.allclose(env.dryden_params(low, "light")[0], env.dryden_params(capped, "light")[0])


def test_dryden_variance_and_seed():
    a, b = env.Wind([0, 0, 0], "moderate", 3), env.Wind([0, 0, 0], "moderate", 3)
    assert np.array_equal(a.step(30, [10, 0, 0], 0.01), b.step(30, [10, 0, 0], 0.01))
    g = np.array([a.step(30, [10, 0, 0], 0.05) for _ in range(200000)])
    assert np.allclose(g.std(0), env.dryden_params(30, "moderate")[1], rtol=0.1)


def test_off_is_steady():
    assert np.allclose(env.Wind([1, 2, 0]).step(10, [0, 0, 0], 0.01), [1, 2, 0])
