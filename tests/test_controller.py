import copy
import numpy as np
import pytest
from sim import missions
from sim.config import ROOT
from sim.controller import Controller, KEYS, mixer, mixer_matrix

GOLD = np.load(ROOT / "tests" / "golden" / "repo_reference.npz")
RUNS = sorted(k[:-2] for k in GOLD.files if k.endswith("_x"))


@pytest.mark.parametrize("run", RUNS)
def test_controller_matches_repo(c, run):
    """Same gains, constants and states must give the repo's throttles."""
    cc = copy.copy(c)
    cc.YAW_ZERO_COMPENSATION = False                 # not in the repo
    cc.ROTOR_SPINUP_TORQUE = False
    cc.V_AUTOLAND = 0.0                              # not in the repo
    cc.HOVER_A, cc.HOVER_B, cc.OMEGA_MAX = GOLD["HOVER_A"], GOLD["HOVER_B"], float(GOLD["OMEGA_MAX"])
    g = {k: (GOLD["gain_" + k] if GOLD["gain_" + k].ndim else float(GOLD["gain_" + k])) for k in KEYS}
    ctrl = Controller(cc, g)
    for x, cmd, v, armed, ref in zip(*(GOLD[f"{run}_{k}"] for k in ("x", "cmd", "v", "armed", "thr"))):
        assert np.allclose(ctrl.step(x, v, cmd, bool(armed)), ref, atol=1e-8)


def test_mixer_delivers_wrench(c):
    want = np.array([c.MASS * c.GRAVITY, 2.0, -3.0, 0.5])
    thr = mixer(c, want, c.V_FULL)
    w = (-c.KE + np.sqrt(c.KE ** 2 + 4 * c.RM * c.HOVER_B / c.KT * thr * c.V_FULL)) / (2 * c.RM * c.HOVER_B / c.KT)
    assert np.allclose(mixer_matrix(c) @ (c.HOVER_A * w ** 2), want, rtol=1e-6)


@pytest.mark.parametrize("name", list(missions.MISSIONS))
def test_mission(c, gains, name):
    log = missions.run(c, gains, name, intensity_pct=0.0 if name != "M13" else None)
    assert all(missions.check(c, name, log).values()), (missions.check(c, name, log), missions.metrics(c, name, log))
