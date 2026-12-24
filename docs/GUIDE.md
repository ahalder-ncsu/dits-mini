# Guide

## Where things are

| File | What it does |
|---|---|
| `aircraft/goaero_25kg.py` | every input: mass, layout, rotor, motor, battery, environment, controller specs |
| `aircraft/goaero_thrust_stand.csv` | rpm, thrust, torque against throttle |
| `sim/config.py` | loads an aircraft file, checks it, derives constants |
| `sim/rotor_fit.py` | least-squares fit of cl0 and cd0 |
| `sim/environment.py` | density against height, steady wind, Dryden turbulence |
| `sim/plant.py` | motor/ESC, battery, rotor, drag, 6-DOF, ground |
| `sim/controller.py` | flight computer and mixer |
| `sim/missions.py` | the 14 mission runs, closed-loop runner, pass checks |
| `solver/controller_optimize.py` | gain optimizer and its report |
| `solver/trim.py` | steady level-flight solver |
| `visualize/simulate.py` | live dashboard, replay, video |
| `visualize/input_devices.py` | keyboard and joystick |
| `visualize/make_plots.py` | all test plots |
| `tests/` | automatic checks; `golden/` holds outputs of the original code |

Data flow: aircraft file -> config -> plant and controller. The optimizer writes `gains/*.json`.
`simulate.py` and `missions.py` call controller then plant every 0.01 s. The controller never reads
plant internals: it gets state, battery voltage and command.

## Conventions

SI units. Body axes x forward, y right, z down. World north, east, down (height = -z).
State: `[n, e, d, roll, pitch, yaw, vn, ve, vd, p, q, r]`. Command: `[x, y, z, vx, vy, yaw]`.
Rotor order M1..M8 is in the aircraft file. `ROTOR_DIR` is the sign of the rotor's drag torque on the
body about the down axis. Viser is z-up, converted only by `quat` and `to_view` in `simulate.py`.

## Plant, one tick (`plant.step`)

1. Air velocity relative to each hub gives advance ratio and climb inflow.
2. Blade element + momentum theory gives CT and CP (`cl = cl0 + cla*alpha`).
3. Motor/ESC integrates rotor speed under a frozen aero load, with friction torque
   `Kt*I_idle*tanh(w/5)`, current limits and 20% cutoff.
4. Battery counts charge; voltage = OCV - I*R. It feeds the motor on the next tick.
5. Thrust, moments, spin-up reaction torque `I*dw/dt` in yaw, flat-plate drag
   `0.5*rho*Cd*A*v|v|` per body axis.
6. RK4 integration, ground contact.

Drag areas: Ax = hub width x fuselage height, Ay = hub length x fuselage height,
Az = hub length x hub width.

## Rotor fit

Static thrust data gives only two independent numbers, so `CLA` is fixed and cl0, cd0 are fitted.
theta_75 = atan(0.42*pitch/diameter).

## Controller (`sim/controller.py`)

    position_loop   PD on x, y                -> roll_cmd, pitch_cmd   (tilt limited)
    altitude_loop   u = K1*ez - K2*vz - Ka*a_hat
    attitude_loops  u = K1*e  - K2*rate - Ka*a_hat     per axis
    a_hat           first-order estimate of motor lag
    yaw filter      cancels the lead from spin-up torque (YAW_ZERO_COMPENSATION)
    mixer           thrust first, then roll/pitch, then yaw -> throttle

## Optimizer

Stage 1, per axis and per tier (soft, nominal, crisp): choose log10 of three LQR weights to minimise
`J = 0.50 wc/wc_ref + 0.35 noise/limit + 0.15 Ka/1.5` subject to stability, disk margin, disturbance
peak, damping and vibration limits (hard), and bandwidth and phase-delay targets (soft). Solver:
100-point grid, then up to three Nelder-Mead phases with penalties.

Stage 2: bisection on the nonlinear plant for Kd, Kp, climb speed and yaw rate. `status` in the report
says which constraint set each value, or `INFEASIBLE`.

The dashboard's alpha slider blends the three tiers: 0 soft, 0.5 nominal, 1 crisp.

## Differences from the notebook

- Blade cl0 and cd0 come from stand data; no thrust or power multipliers.
- Flat-plate drag replaces the lift-to-drag formula.
- Density varies with height; Dryden turbulence.
- Spin-up reaction torque, with the matching yaw filter.
- `ESC_SOFT_START`: in the notebook's motor model a stopped motor cannot restart, because the current
  limit holds duty under the 20% cutoff. The cutoff now applies to the throttle command.
- The controller and optimizer method are unchanged; gains differ because the plant differs.

## Limits of the model

No sensor noise or estimator, no rotor-rotor interference, no gyroscopic rotor moments. Turbulence
acts uniformly on the airframe. Forward flight is not validated against test data.
