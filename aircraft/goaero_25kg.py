"""All user inputs for the 25 kg GoAERO subscale octocopter. Numbers only, SI units.
Axes: body x forward, y right, z down. Copy this file to describe another aircraft."""

NAME = "goaero_25kg"

# ---- mass and layout ------------------------------------------------------
MASS = 24.76                                  # kg
IXX, IYY, IZZ = 2.7132, 4.6429, 6.6381       # kg m^2
# rotor order M1..M8, the same as the notebook and dits-portable
HUB_X = [0.7549, 0.7549, 0.2516, 0.2516, -0.2516, -0.2516, -0.7549, -0.7549]  # m
HUB_Y = [0.4005, -0.4005, 0.4005, -0.4005, 0.4005, -0.4005, 0.4005, -0.4005]  # m
ROTOR_DIR = [-1, 1, 1, -1, -1, 1, 1, -1]      # sign of rotor drag torque on the body about z (down)

# ---- rotor ----------------------------------------------------------------
ROTOR_DIAMETER = 0.4572                       # m (18 in)
PITCH_INCH = 5.9                              # geometric pitch, gives theta_75
ASPECT_RATIO = 7.0                            # R / chord
N_BLADES = 2
BLADE_MASS = 0.016                            # kg per blade (spin-up inertia)
CLA = 6.28                                    # 1/rad, FIXED (static data cannot separate cl0 and cla)
INDUCED_FACTOR = 1.1                          # kappa

# ---- thrust stand (used to fit cl0 and cd0) -------------------------------
STAND_CSV = "goaero_thrust_stand.csv"         # in this folder
STAND_THROTTLE_PCT = [40, 50, 60, 70]         # rows used
STAND_TEMP_C = 20.0
STAND_PRESSURE_PA = 101325.0

# ---- fuselage and drag ----------------------------------------------------
FUSELAGE_LENGTH = 2 * ROTOR_DIAMETER          # m, drawing only
FUSELAGE_WIDTH = ROTOR_DIAMETER / 2           # m, drawing only
FUSELAGE_HEIGHT = ROTOR_DIAMETER / 2          # m, used for Ax and Ay
CD_X, CD_Y, CD_Z = 1.0, 1.0, 1.0              # flat-plate drag coefficients

# ---- motor and ESC --------------------------------------------------------
KV_RPM_PER_V = 260.0
ETA_MOTOR = 0.94
MOTOR_I_MAX = 52.0                            # A
MOTOR_I_IDLE = 1.5                            # A (friction torque)
ETA_ESC = 0.8
ESC_I_MAX = 100.0
ESC_PHASE_I_MAX = 100.0
ESC_THROTTLE_CUTOFF = 0.20
ESC_SOFT_START = True                         # 20% cutoff applies to the command, so stopped motors can start
ESC_SCALE = [1.0] * 8                         # per-ESC placeholder, not compensated

# ---- battery --------------------------------------------------------------
N_SERIES = 12
CELL_V_MAX = 4.08                             # "full"
CELL_V_NOM = 3.60
CELL_V_MIN = 2.72
PACK_ENERGY_WH_PER_KG = 180.0
PACK_MASS = 4.8                               # kg
C_RATE = 10.0
CELL_R_INTERNAL = 0.004                       # ohm
ETA_BATT = 1.0
# cell OCV = polynomial in state of charge (1 - depth of discharge), highest power first
OCV_POLY = [228.09195414, -814.03660523, 1131.07816550, -747.87706074,
            208.74429503, 9.48947224, -20.04740766, 6.19746183, 2.53137897]

# ---- environment ----------------------------------------------------------
FIELD_ELEVATION_M = 0.0                       # height of the ground above sea level
SEA_LEVEL_TEMP_C = 15.0
SEA_LEVEL_DENSITY = 1.225                     # kg/m^3
GRAVITY = 9.81
WIND_STEADY_NED = [0.0, 0.0, 0.0]             # m/s, direction the air moves TO
TURBULENCE = "off"                            # off | light | moderate | severe | sigma_w in m/s
WIND_SEED = 1

# ---- simulation -----------------------------------------------------------
DT = 0.01                                     # s
ROTOR_SPINUP_TORQUE = True                    # reaction torque of spinning rotors up/down
YAW_ZERO_COMPENSATION = True                  # controller filters yaw demand to cancel that torque's lead
BEMT_ITERS = 5
MU_MAX = 0.5
LAMBDA_CLIMB_MAX = 0.5
TIP_MACH_LIMIT = 0.6
SPEED_OF_SOUND = 343.0
LOW_RPM = 1000.0                               # below this, hover rotor coefficients are used
TAU_SLIDE = 0.1                               # s, ground friction time constant

# ---- controller limits ----------------------------------------------------
TILT_MAX_DEG = 25.0
THROTTLE_FLOOR = 0.22
PILOT_SPEED = 3.0                             # m/s

# ---- optimizer specs ------------------------------------------------------
ALPHA = 0.5                                   # 0 soft, 0.5 nominal, 1 crisp (all axes)
CTRL_DELAY_S = 0.015
VIB_FREQ_HZ = 25.0
VIB_AMP = 0.05                                # rad (angle axes) or m (altitude)
DISK_MARGIN_MIN = 0.60
DRP_MAX_DB = 4.5
ZETA_MIN, ZETA_EFF_MAX = 0.65, 0.90
LOG_Q_BOUNDS = (-4.0, 6.0)
# per axis: [soft, nominal, crisp] (dits-portable values)
AXIS_SPECS = {
    "roll":  {"drb_min": [2.4, 3.6, 4.8], "bw_min": [3.0, 4.5, 6.0], "tau_p_max": [0.12, 0.10, 0.09], "T_vib_max": [-15, -15, -15], "vib_thr_max": [0.025, 0.025, 0.025], "wc_ref": [4.5, 6.5, 9.0]},
    "pitch": {"drb_min": [2.4, 3.6, 4.8], "bw_min": [3.0, 4.5, 6.0], "tau_p_max": [0.12, 0.10, 0.09], "T_vib_max": [-15, -15, -15], "vib_thr_max": [0.025, 0.025, 0.025], "wc_ref": [4.5, 6.5, 9.0]},
    "yaw":   {"drb_min": [0.9, 1.4, 2.0], "bw_min": [1.2, 1.8, 2.5], "tau_p_max": [0.16, 0.14, 0.12], "T_vib_max": [-18, -18, -18], "vib_thr_max": [0.12, 0.12, 0.12], "wc_ref": [1.8, 2.6, 3.5]},
    "alt":   {"drb_min": [1.4, 2.2, 3.2], "bw_min": [1.8, 2.8, 4.0], "tau_p_max": [0.14, 0.12, 0.10], "T_vib_max": [-18, -18, -18], "vib_thr_max": [0.025, 0.025, 0.025], "wc_ref": [2.5, 4.0, 5.8]},
}
# outer loop
OPT_THR_MAX, OPT_THR_MIN = 0.85, 0.25
OPT_CURRENT_FRAC = 0.90
TILT_ENV_FRAC = 0.90
POS_STEP_M = 3.0
ZETA_POS_MIN = 0.80
