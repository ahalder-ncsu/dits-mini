"""Load an aircraft configuration file, validate inputs, and compute derived constants."""
import csv
import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from . import rotor_fit
from .environment import density

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AIRCRAFT = ROOT / "aircraft" / "goaero_25kg.py"


# ---------------------------------------------------------------------------
# Task 1: Validate raw inputs and normalize array shapes
# ---------------------------------------------------------------------------
def _validate_inputs(c):
    for name in ("HUB_X", "HUB_Y", "ROTOR_DIR", "ESC_SCALE", "OCV_POLY"):
        setattr(c, name, np.array(getattr(c, name), dtype=float))
    c.N = len(c.HUB_X)
    if not (len(c.HUB_Y) == len(c.ROTOR_DIR) == len(c.ESC_SCALE) == c.N):
        raise ValueError("HUB_X, HUB_Y, ROTOR_DIR and ESC_SCALE must have the same length")
    hub_z = getattr(c, "HUB_Z", 0.0)
    c.HUB_Z = np.full(c.N, float(hub_z)) if np.ndim(hub_z) == 0 else np.array(hub_z, dtype=float)
    if len(c.HUB_Z) != c.N:
        raise ValueError("HUB_Z must be scalar or have length N")
    if c.MASS <= 0 or min(c.IXX, c.IYY, c.IZZ) <= 0:
        raise ValueError("mass and inertia must be positive")
    if c.TURBULENCE_PCT < 0 or c.WIND_REF_HEIGHT_M <= 0 or c.WIND_SHEAR_EXP < 0 or c.AGL_FLOOR_M <= 0:
        raise ValueError("wind/turbulence parameters must be non-negative (heights > 0)")
    defaults = {
        "DYNAMIC_INFLOW": True,
        "WAKE_INTERACTION": True,
        "WAKE_CG_DRAG": True,
        "WAKE_DECAY_RADII": 5.0,
        "WAKE_V_THRESH_RATIO": 0.15,
        "WAKE_MAX_DIST_R": 8.0,
    }
    for k, v in defaults.items():
        if not hasattr(c, k):
            setattr(c, k, v)
    if c.WAKE_V_THRESH_RATIO <= 0 or c.WAKE_MAX_DIST_R <= 0:
        raise ValueError("WAKE_V_THRESH_RATIO and WAKE_MAX_DIST_R must be positive")


# ---------------------------------------------------------------------------
# Task 2: Derive rotor geometry and fit airfoil cl0, cd0 from stand CSV
# ---------------------------------------------------------------------------
def _derive_rotor_and_fit(c, csv_path):
    c.R = c.ROTOR_DIAMETER / 2
    c.DISK_AREA = np.pi * c.R ** 2
    c.CHORD = c.R / c.ASPECT_RATIO
    c.SIGMA = c.N_BLADES * c.CHORD / (np.pi * c.R)
    c.THETA75 = rotor_fit.theta75(c.PITCH_INCH, c.ROTOR_DIAMETER)
    c.I_ROTOR = c.N_BLADES / 3 * c.BLADE_MASS * c.R ** 2
    c.HUB_POS = np.column_stack([c.HUB_X, c.HUB_Y, c.HUB_Z])  # Body FRD hub coords [N, 3]

    _, rpm, thrust, torque = rotor_fit.read_stand(csv_path, c.STAND_THROTTLE_PCT)
    rho_test = c.STAND_PRESSURE_PA / (287.05 * (c.STAND_TEMP_C + 273.15))
    c.FIT = rotor_fit.fit(rpm, thrust, torque, c.R, c.THETA75, c.SIGMA, c.CLA, c.INDUCED_FACTOR, rho_test)
    c.CL0, c.CD0 = c.FIT["cl0"], c.FIT["cd0"]


# ---------------------------------------------------------------------------
# Task 3: Derive motor, ESC, and battery pack electrical constants
# ---------------------------------------------------------------------------
def _derive_drive_and_battery(c):
    c.KE = 60.0 / (2 * np.pi * c.KV_RPM_PER_V)
    c.KT = c.KE
    c.V_FULL = c.N_SERIES * c.CELL_V_MAX
    c.RM = c.V_FULL * (1 - c.ETA_MOTOR) / c.MOTOR_I_MAX
    c.V_NOM = c.N_SERIES * c.CELL_V_NOM
    c.V_AUTOLAND = c.N_SERIES * c.CELL_V_AUTOLAND
    c.V_MIN = c.N_SERIES * c.CELL_V_MIN
    if not (c.CELL_V_MIN < c.CELL_V_AUTOLAND < c.CELL_V_MAX) or c.AUTOLAND_VZ <= 0:
        raise ValueError("CELL_V_AUTOLAND must lie between CELL_V_MIN and CELL_V_MAX, and AUTOLAND_VZ > 0")
    c.BATT_CAP_AH = c.PACK_ENERGY_WH_PER_KG * c.PACK_MASS / c.V_NOM
    c.BATT_I_MAX = c.C_RATE * c.BATT_CAP_AH
    c.OMEGA_TIP_LIMIT = c.TIP_MACH_LIMIT * c.SPEED_OF_SOUND / c.R
    c.OMEGA_LOW = c.LOW_RPM * 2 * np.pi / 60

    # Map cell voltage limits onto depth of discharge (DOD = 1 - SOC) along rising OCV curve
    soc = np.linspace(0, 1, 10001)
    ocv = np.polyval(c.OCV_POLY, soc)
    if np.any(np.diff(ocv) <= 0) or not ocv[0] <= c.CELL_V_MIN < c.CELL_V_MAX <= ocv[-1]:
        raise ValueError("cell voltage window must lie on the rising part of OCV_POLY")
    dod = lambda volts: float(1 - np.interp(volts, ocv, soc))
    c.DOD_FULL, c.DOD_END = dod(c.CELL_V_MAX), dod(c.CELL_V_MIN)
    c.DOD_NOM = dod(np.clip(c.CELL_V_NOM, c.CELL_V_MIN, c.CELL_V_MAX))


# ---------------------------------------------------------------------------
# Task 4: Derive airframe drag, hover mixer coeffs (T = a*w^2, Q = b*w^2), and max RPM
# ---------------------------------------------------------------------------
def _derive_airframe_and_hover(c):
    c.DRAG_AREA = np.array([
        np.ptp(c.HUB_Y) * c.FUSELAGE_HEIGHT,   # Ax: hub width x fuselage height
        np.ptp(c.HUB_X) * c.FUSELAGE_HEIGHT,   # Ay: hub length x fuselage height
        np.ptp(c.HUB_X) * np.ptp(c.HUB_Y),     # Az: hub planform rectangle
    ])
    c.DRAG_CD = np.array([c.CD_X, c.CD_Y, c.CD_Z])
    c.TILT_MAX = np.radians(c.TILT_MAX_DEG)
    c.RHO = density(c.FIELD_ELEVATION_M, c.SEA_LEVEL_DENSITY, c.SEA_LEVEL_TEMP_C, c.GRAVITY)
    c.V_HOVER_IND = float(np.sqrt(c.MASS * c.GRAVITY / (2.0 * c.RHO * c.N * c.DISK_AREA)))
    c.WAKE_V_THRESH = float(c.WAKE_V_THRESH_RATIO * c.V_HOVER_IND)

    # Hover thrust/torque coefficients at field density (used by controller mixer & trim)
    ct, cp = rotor_fit.static_coeffs(c.CL0, c.CD0, c.THETA75, c.SIGMA, c.CLA, c.INDUCED_FACTOR)
    c.HOVER_A = np.full(c.N, ct * c.RHO * c.DISK_AREA * c.R ** 2)
    c.HOVER_B = np.full(c.N, cp * c.RHO * c.DISK_AREA * c.R ** 3)

    # Highest rotor speed sustainable at full battery voltage under motor/ESC/pack current limits
    lo, hi = np.zeros(c.N), np.full(c.N, c.OMEGA_TIP_LIMIT)
    limit = min(c.ESC_I_MAX, c.BATT_I_MAX / c.N)
    for _ in range(40):
        w = 0.5 * (lo + hi)
        i = c.MOTOR_I_IDLE * np.tanh(w / 5) + c.HOVER_B * w * w / c.KT
        vm = c.KE * w + c.RM * i
        ok = (vm <= c.V_FULL) & (i <= c.MOTOR_I_MAX) & (vm * i / (c.V_FULL * c.ETA_ESC) <= limit)
        lo, hi = np.where(ok, w, lo), np.where(ok, hi, w)
    c.OMEGA_MAX = float(lo.min())


# ---------------------------------------------------------------------------
# Task 5: Compute semantic input hash to detect mismatched model properties
# ---------------------------------------------------------------------------
_HASH_IGNORE = frozenset({
    "NAME", "STAND_CSV",
    "FUSELAGE_LENGTH", "FUSELAGE_WIDTH",
    "ALPHA", "PILOT_SPEED",
    "WIND_STEADY_NED", "WIND_REF_HEIGHT_M", "WIND_SHEAR_EXP", "AGL_FLOOR_M",
    "TURBULENCE_PCT", "WIND_SEED",
})


def _canonicalize(val):
    """Convert Python/NumPy values into a canonical JSON-serializable structure."""
    if isinstance(val, np.ndarray):
        return [_canonicalize(x) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [_canonicalize(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _canonicalize(v) for k, v in sorted(val.items())}
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return float(val)
    return str(val) if not isinstance(val, (str, type(None))) else val


def _canonical_csv(csv_path):
    """Parse stand CSV ignoring comments, blank lines, whitespace, and line endings."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(line for line in f if line.strip() and not line.lstrip().startswith("#")):
            parsed = []
            for cell in row:
                s = cell.strip()
                try:
                    parsed.append(float(s.rstrip("%")))
                except ValueError:
                    parsed.append(s.lower())
            rows.append(parsed)
    return rows


def _compute_hash(values, csv_path):
    payload = {
        "model": {k: _canonicalize(v) for k, v in sorted(values.items()) if k not in _HASH_IGNORE},
        "stand": _canonical_csv(csv_path),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def load(path=DEFAULT_AIRCRAFT, **overrides):
    """Load an aircraft Python config file, validate it, and attach derived constants."""
    path = Path(path).resolve()
    values = {k: v for k, v in runpy.run_path(str(path)).items() if k.isupper()}
    values.update(overrides)
    c = SimpleNamespace(**values)

    csv_path = path.parent / c.STAND_CSV
    _validate_inputs(c)
    _derive_rotor_and_fit(c, csv_path)
    _derive_drive_and_battery(c)
    _derive_airframe_and_hover(c)
    c.HASH = _compute_hash(values, csv_path)
    return c
