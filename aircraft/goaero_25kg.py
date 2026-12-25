"""Aircraft configuration for the 25 kg GoAERO subscale octocopter.

Conventions:
  - All quantities are in SI units unless noted in the variable name.
  - Body frame is FRD: +x forward, +y right, +z down.
  - Copy this file and update NAME + STAND_CSV to define a new aircraft.
"""

NAME = "goaero_25kg"  # Used to locate gains/<NAME>.json


# ===========================================================================
# 1. Mass, Inertia, and Rotor Layout (rigid-body 6-DOF & mixer geometry)
# ===========================================================================
MASS = 24.76                                  # Total takeoff mass [kg]
IXX, IYY, IZZ = 2.7132, 4.6429, 6.6381        # Principal moments of inertia [kg*m^2]

# Rotor order M1..M8 (hub coordinates relative to CG, and reaction torque sign about +z down)
HUB_X = [0.7549, 0.7549, 0.2516, 0.2516, -0.2516, -0.2516, -0.7549, -0.7549]  # [m]
HUB_Y = [0.4005, -0.4005, 0.4005, -0.4005, 0.4005, -0.4005, 0.4005, -0.4005]  # [m]
ROTOR_DIR = [-1, 1, 1, -1, -1, 1, 1, -1]      # Sign of rotor drag/spin-up torque on body (+z down)


# ===========================================================================
# 2. Rotor Geometry & Aerodynamics (BEMT plant + spin-up inertia)
# ===========================================================================
ROTOR_DIAMETER = 0.4572                       # Rotor diameter [m] (18 in)
PITCH_INCH = 5.9                              # Geometric pitch [in], sets collective pitch theta_75
ASPECT_RATIO = 7.0                            # Blade aspect ratio (R / chord) -> sets solidity sigma
N_BLADES = 2                                  # Blades per rotor
BLADE_MASS = 0.016                            # Mass per blade [kg] (used for rotor spin-up inertia)
CLA = 6.28                                    # Lift-curve slope [1/rad], fixed (static data cannot separate cl0 & cla)
INDUCED_FACTOR = 1.1                          # Induced power factor kappa


# ===========================================================================
# 3. Static Thrust-Stand Data (used by sim/rotor_fit.py to fit cl0 and cd0)
# ===========================================================================
STAND_CSV = "goaero_thrust_stand.csv"         # CSV filename inside aircraft/
STAND_THROTTLE_PCT = [40, 50, 60, 70]         # Throttle rows [%] included in least-squares fit
STAND_TEMP_C = 20.0                           # Test-stand ambient temperature [deg C]
STAND_PRESSURE_PA = 101325.0                  # Test-stand ambient pressure [Pa]


# ===========================================================================
# 4. Fuselage Dimensions & Flat-Plate Airframe Drag
# ===========================================================================
FUSELAGE_LENGTH = 2 * ROTOR_DIAMETER          # [m] 3D viewer box only
FUSELAGE_WIDTH = ROTOR_DIAMETER / 2           # [m] 3D viewer box only
FUSELAGE_HEIGHT = ROTOR_DIAMETER / 2          # [m] Used for 3D viewer box AND Ax/Ay drag areas
HUB_Z = -FUSELAGE_HEIGHT / 2                  # [m] Hub z offset relative to CG (FRD +z down; negative = above CG)
CD_X, CD_Y, CD_Z = 1.0, 1.0, 1.0              # Flat-plate drag coefficients along body x, y, z


# ===========================================================================
# 5. Motor & ESC Electrical Limits
# ===========================================================================
KV_RPM_PER_V = 260.0                          # Motor velocity constant [RPM/V]
ETA_MOTOR = 0.94                              # Motor efficiency at full voltage & max current (sets winding Rm)
MOTOR_I_MAX = 52.0                            # Continuous motor current limit [A]
MOTOR_I_IDLE = 1.5                            # No-load friction current [A]
ETA_ESC = 0.8                                 # ESC power-stage efficiency
ESC_I_MAX = 100.0                             # ESC DC-bus input current limit [A]
ESC_PHASE_I_MAX = 100.0                       # ESC phase current limit [A]
ESC_THROTTLE_CUTOFF = 0.20                    # Minimum duty/command below which ESC shuts off motor
ESC_SOFT_START = True                         # True: cutoff checks command (lets stopped motors start); False: checks limited duty
ESC_SCALE = [1.0] * 8                         # Per-ESC command multiplier (uncompensated; placeholder for motor imbalance tests)


# ===========================================================================
# 6. Battery Pack & OCV Curve
# ===========================================================================
N_SERIES = 12                                 # Cells in series (12S)
CELL_V_MAX = 4.08                             # Full-charge cell voltage [V]
CELL_V_NOM = 3.60                             # Nominal cell voltage [V]
CELL_V_AUTOLAND = 3.00                        # Low-voltage autoland engagement threshold per cell [V]
CELL_V_MIN = 2.72                             # Hard cutoff cell voltage [V]
PACK_ENERGY_WH_PER_KG = 180.0                 # Pack specific energy [Wh/kg]
PACK_MASS = 4.8                               # Battery pack mass [kg]
C_RATE = 10.0                                 # Maximum discharge C-rate (sets BATT_I_MAX)
CELL_R_INTERNAL = 0.004                       # Internal resistance per series cell [ohm]
ETA_BATT = 1.0                                # Coulombic efficiency (1.0 = lossless)

# Cell open-circuit voltage polynomial in SOC (1 - DOD), highest power first
OCV_POLY = [228.09195414, -814.03660523, 1131.07816550, -747.87706074,
            208.74429503, 9.48947224, -20.04740766, 6.19746183, 2.53137897]


# ===========================================================================
# 7. Environment & Wind Defaults
# ===========================================================================
FIELD_ELEVATION_M = 0.0                       # Ground elevation above MSL [m]
SEA_LEVEL_TEMP_C = 15.0                       # ISA sea-level temperature [deg C]
SEA_LEVEL_DENSITY = 1.225                     # ISA sea-level air density [kg/m^3]
GRAVITY = 9.81                                # Gravitational acceleration [m/s^2]
WIND_STEADY_NED = [0.0, 0.0, 0.0]             # Reference steady wind [N, E, D] in m/s at WIND_REF_HEIGHT_M
WIND_REF_HEIGHT_M = 10.0                      # Reference AGL height [m] where WIND_STEADY_NED is defined
WIND_SHEAR_EXP = 0.143                        # Power-law wind-shear exponent (1/7 open terrain; 0 = uniform)
AGL_FLOOR_M = 0.5                             # Minimum AGL height [m] to avoid z=0 singularity in shear/Dryden
TURBULENCE_PCT = 0.0                          # Dryden turbulence intensity [% of steady wind speed, e.g. 15.0]
WIND_SEED = 1                                 # RNG seed for reproducible turbulence


# ===========================================================================
# 8. Simulation & Physics Model Settings
# ===========================================================================
DT = 0.01                                     # Fixed physics & controller timestep [s] (100 Hz)
ROTOR_SPINUP_TORQUE = True                    # Include rotor acceleration reaction torque (I_rotor * dw/dt) in yaw
YAW_ZERO_COMPENSATION = True                  # Low-pass yaw command in controller to cancel spin-up torque lead
BEMT_ITERS = 5                                # Newton iterations per tick for BEMT induced inflow
MU_MAX = 0.5                                  # Advance-ratio clamp for BEMT validity
LAMBDA_CLIMB_MAX = 0.5                        # Climb-inflow clamp for BEMT validity
TIP_MACH_LIMIT = 0.6                          # Rotor tip Mach limit (caps max RPM)
SPEED_OF_SOUND = 343.0                        # Speed of sound [m/s]
LOW_RPM = 1000.0                              # Below this RPM, use static hover CT/CP coefficients
TAU_SLIDE = 0.1                               # Ground-contact horizontal friction decay time constant [s]
DYNAMIC_INFLOW = True                         # 3-state Pitt-Peters dynamic inflow per rotor
WAKE_INTERACTION = True                       # Off-disk 4-point (0.75R) rotor-rotor wake coupling
WAKE_CG_DRAG = True                           # Add summed rotor wake at CG into fuselage drag airspeed
WAKE_DECAY_RADII = 5.0                        # Far-field skewed-wake exponential decay length [R] (<=0 disables)
WAKE_V_THRESH_RATIO = 0.15                    # Wake funnel cutoff as fraction of nominal hover induced speed v_h
WAKE_MAX_DIST_R = 8.0                         # Max downstream wake funnel extent [R]


# ===========================================================================
# 9. Flight Controller Runtime Limits
# ===========================================================================
TILT_MAX_DEG = 25.0                           # Maximum commanded roll/pitch tilt angle [deg]
THROTTLE_FLOOR = 0.22                         # Minimum idle throttle allocated by mixer while armed
PILOT_SPEED = 3.0                             # Manual & outer-loop reference horizontal speed [m/s]
AUTOLAND_VZ = 0.5                             # Constant vertical descent speed during autoland [m/s]


# ===========================================================================
# 10. Controller Gain Selection & Optimizer Specs (solver/controller_optimize.py)
# ===========================================================================
ALPHA = 0.5                                   # Runtime gain blend: 0.0 = soft, 0.5 = nominal, 1.0 = crisp
CTRL_DELAY_S = 0.015                          # Assumed flight-computer loop delay for frequency analysis [s]
VIB_FREQ_HZ = 25.0                            # High-frequency threshold for vibration/noise rejection [Hz]
VIB_AMP = 0.05                                # Assumed vibration amplitude: rad (attitude) or m (altitude)
DISK_MARGIN_MIN = 0.60                        # Minimum disk margin (hard constraint)
DRP_MAX_DB = 4.5                              # Maximum sensitivity peak / disturbance amplification [dB] (hard)
ZETA_MIN, ZETA_EFF_MAX = 0.65, 0.90           # Min oscillatory damping ratio (hard) & max effective damping (hard)
LOG_Q_BOUNDS = (-4.0, 6.0)                    # Bounds on log10(LQR state weights) during Stage 1 optimization

# Stage 1 per-axis specs across [soft, nominal, crisp] tiers
AXIS_SPECS = {
    "roll":  {"drb_min": [2.4, 3.6, 4.8], "bw_min": [3.0, 4.5, 6.0], "tau_p_max": [0.12, 0.10, 0.09], "T_vib_max": [-15, -15, -15], "vib_thr_max": [0.025, 0.025, 0.025], "wc_ref": [4.5, 6.5, 9.0]},
    "pitch": {"drb_min": [2.4, 3.6, 4.8], "bw_min": [3.0, 4.5, 6.0], "tau_p_max": [0.12, 0.10, 0.09], "T_vib_max": [-15, -15, -15], "vib_thr_max": [0.025, 0.025, 0.025], "wc_ref": [4.5, 6.5, 9.0]},
    "yaw":   {"drb_min": [0.9, 1.4, 2.0], "bw_min": [1.2, 1.8, 2.5], "tau_p_max": [0.16, 0.14, 0.12], "T_vib_max": [-18, -18, -18], "vib_thr_max": [0.12, 0.12, 0.12], "wc_ref": [1.8, 2.6, 3.5]},
    "alt":   {"drb_min": [1.4, 2.2, 3.2], "bw_min": [1.8, 2.8, 4.0], "tau_p_max": [0.14, 0.12, 0.10], "T_vib_max": [-18, -18, -18], "vib_thr_max": [0.025, 0.025, 0.025], "wc_ref": [2.5, 4.0, 5.8]},
}

# Stage 2 outer-loop nonlinear bisection constraints
OPT_THR_MAX, OPT_THR_MIN = 0.85, 0.25         # Allowed throttle envelope during Stage 2 manoeuvres
OPT_CURRENT_FRAC = 0.90                       # Max allowed fraction of BATT_I_MAX
TILT_ENV_FRAC = 0.90                          # Max allowed fraction of TILT_MAX for outer-loop commands
POS_STEP_M = 3.0                              # Position step size used to bisect KP_POS [m]
ZETA_POS_MIN = 0.80                           # Minimum outer-loop position damping ratio
