import numpy as np
from sim import rotor_fit


def test_fit_reproduces_stand_data(c):
    assert c.FIT["rms_pct"] < 5 and c.CD0 > 0 and not c.FIT["at_bound"]
    assert np.allclose(c.FIT["thrust_fit"], c.FIT["thrust"], rtol=0.1)


def test_fit_recovers_known_values(c):
    rpm = np.array([3000.0, 4000, 5000, 6000])
    ct, cp = rotor_fit.static_coeffs(0.3, 0.02, c.THETA75, c.SIGMA, c.CLA, 1.1)
    tip = rpm * np.pi / 30 * c.R
    T, Q = ct * 1.2 * c.DISK_AREA * tip ** 2, cp * 1.2 * c.DISK_AREA * c.R * tip ** 2
    r = rotor_fit.fit(rpm, T, Q, c.R, c.THETA75, c.SIGMA, c.CLA, 1.1, 1.2)
    assert abs(r["cl0"] - 0.3) < 1e-5 and abs(r["cd0"] - 0.02) < 1e-6


def test_derived_values(c):
    assert np.isclose(c.CHORD, c.R / c.ASPECT_RATIO)
    assert np.isclose(c.DRAG_AREA[0], np.ptp(c.HUB_Y) * c.FUSELAGE_HEIGHT)
