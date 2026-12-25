import numpy as np
from sim import environment as env


def test_density_lapse_and_cap():
    assert env.density(0, 1.225, 15) == 1.225
    assert np.isclose(env.density(1000, 1.225, 15), 1.112, atol=0.002)
    assert env.density(-50, 1.225, 15) == 1.225
    assert env.density(20000, 1.225, 15) == env.density(11000, 1.225, 15)


def test_dryden_height_cap_and_shear():
    assert np.allclose(env.dryden_params(0.0, 15.0, 10.0)[0], env.dryden_params(0.5, 15.0, 10.0)[0])
    assert np.allclose(env.dryden_params(5000.0, 15.0, 10.0)[0], env.dryden_params(env.AGL_MAX_M, 15.0, 10.0)[0])
    assert env.dryden_params(2.0, 15.0, 10.0)[0][2] > env.dryden_params(0.5, 15.0, 10.0)[0][2]
    assert np.allclose(env.steady_wind([10, 0, 0], 10.0), [10, 0, 0])
    assert np.linalg.norm(env.steady_wind([10, 0, 0], 0.0)) < np.linalg.norm(env.steady_wind([10, 0, 0], 10.0))


def test_dryden_variance_and_seed():
    a, b = env.Wind([10, 0, 0], 15.0, 3), env.Wind([10, 0, 0], 15.0, 3)
    assert np.array_equal(a.step(30, [10, 0, 0], 0.01), b.step(30, [10, 0, 0], 0.01))
    steady_30 = np.linalg.norm(env.steady_wind([10, 0, 0], 30.0))
    _, expected_sig = env.dryden_params(30, 15.0, steady_30)
    g = np.array([a.step(30, [10, 0, 0], 0.05) for _ in range(200000)])
    assert np.allclose(g.std(0), expected_sig, rtol=0.1)


def test_per_hub_spatial_coherence():
    w = env.Wind([10, 0, 0], 15.0, 1)
    offsets = np.array([[0.75, 0.4, 0.0], [-0.75, -0.4, 0.0]])
    out = w.step(10.0, [0.0, 0.0, 0.0], 0.01, hub_offsets_ned=offsets)
    assert out.shape == (2, 3)
    # Upwind and downwind hubs experience different samples of the same gust field
    assert not np.allclose(out[0], out[1])


def test_off_is_steady():
    assert np.allclose(env.Wind([1, 2, 0], 0.0).step(10, [0, 0, 0], 0.01), [1, 2, 0])
    assert np.allclose(env.Wind([0, 0, 0], 15.0).step(10, [0, 0, 0], 0.01), [0, 0, 0])
