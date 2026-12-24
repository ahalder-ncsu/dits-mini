import copy
import numpy as np
from sim import plant
from sim.config import ROOT

GOLD = np.load(ROOT / "tests" / "golden" / "repo_reference.npz")


def test_motor_matches_repo(c):
    c = copy.copy(c)
    c.ESC_SOFT_START = False                             # not in the notebook
    for row, ref in zip(GOLD["motor_in"], GOLD["motor_out"]):
        w, i, d, _ = plant.motor_step(c, row[:8], row[8], row[9:17], row[17:25], True, c.DT)
        assert np.allclose(np.r_[w, i, d], np.r_[ref[:8], ref[8:16].sum(), ref[16:]], rtol=1e-9, atol=1e-9)


def test_esc_cutoff_and_scale(c):
    w, i, d, _ = plant.motor_step(c, np.full(8, 0.19), 48, np.zeros(8), np.zeros(8), True, c.DT)
    assert not d.any() and i == 0 and not w.any()


def test_battery(c):
    dod, v, cut = plant.battery_step(c, 100, 0.2, False, 36.0)
    assert np.isclose(dod, 0.2 + 100 * 36 / (c.BATT_CAP_AH * 3600)) and v < plant.pack_ocv(c, dod) and not cut
    assert plant.battery_step(c, 100, c.DOD_END, False, 10.0)[2]
    assert np.isclose(plant.pack_ocv(c, c.DOD_FULL), c.V_FULL, atol=0.01)


def test_drag_opposes_motion(c):
    v = np.array([3.0, -2.0, 1.0])
    assert np.all(plant.drag_body(c, v, 1.225) * v < 0)
    assert not plant.drag_body(c, np.zeros(3), 1.225).any()


def test_free_fall(c):
    d = plant.derivative(c, np.zeros(12), 0, np.zeros(3), np.zeros(3), 1.225)
    assert np.allclose(d[6:9], [0, 0, c.GRAVITY]) and not d[9:].any()


def test_spinup_torque_yaws_body(c):
    s = plant.initial_state(c, x=[0, 0, -10] + [0] * 9, omega=np.full(8, 500.0), dod=c.DOD_FULL)
    thr = np.where(c.ROTOR_DIR > 0, 0.6, 0.4)          # speed up CCW rotors
    new, _ = plant.step(c, s, thr)
    assert new.x[11] > 0


def test_ocv_and_battery_match_notebook(c):
    for dod, ref in zip(GOLD["ocv_dod"], GOLD["ocv_volts"]):
        assert np.isclose(plant.pack_ocv(c, dod), ref)
    for row, ref in zip(GOLD["batt_in"], GOLD["batt_out"]):
        assert np.allclose(plant.battery_step(c, row[1], row[0], False, c.DT), ref)


def test_rotor_matches_notebook(c):
    nb = copy.copy(c)
    nb.CL0, nb.CD0 = 0.0, 0.01                           # the notebook's geometry-only blade
    ct, cp = plant.rotor_coefficients(nb, GOLD["rotor_in"][0], GOLD["rotor_in"][1])
    assert np.allclose(np.r_[ct, cp], GOLD["rotor_out"])


def test_stopped_motors_start(c):
    w = np.zeros(8)
    for _ in range(100):
        w = plant.motor_step(c, np.full(8, 0.4), 48, w, np.zeros(8), True, c.DT)[0]
    assert w.min() > 300
