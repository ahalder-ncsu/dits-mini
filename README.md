# dits-mini

Python-only multirotor digital twin: plant, LQ flight computer, gain optimizer, trim, plots and a
browser dashboard (Viser). How it works and where things are: [docs/GUIDE.md](docs/GUIDE.md).

## Install

Needs Git and Python 3.11 or newer. Run everything from the repo root.

**Windows (PowerShell)**

    py -3.11 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

If activation is blocked, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS**

    python3.11 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

For keyboard flight, allow your terminal under System Settings > Privacy & Security >
Input Monitoring (and Accessibility), then restart the terminal.

**Linux**

    sudo apt install python3-venv python3-dev build-essential   # pynput builds a small module
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Keyboard capture needs an X11 session; Wayland usually blocks it. A joystick still works.

## Run

    python -m pytest                        # checks
    python -m solver.controller_optimize    # writes gains/goaero_25kg.json and a report
    python -m solver.trim --speed 10        # one trim point
    python -m visualize.make_plots          # all test plots, into results/<date_time>/
    python -m visualize.simulate            # then open http://localhost:8080

Re-run the optimizer after changing the aircraft file or the thrust-stand CSV (you get a warning if
you forget).

## Dashboard

Mode `manual` starts on the ground, disarmed: press space, then the up arrow.

| Action | Keyboard | Xbox pad |
|---|---|---|
| forward / back, left / right | W S, A D | right stick |
| climb / descend, yaw | up down, left right | left stick |
| arm, reset | space, R | A, B |

Keys and sticks are read by Python on the PC that runs the simulator, **even when the browser is not
focused**, so stop the program when you are done. Stick axes are set in `visualize/input_devices.py`.

`Save run and plots` stores the flight. Pick it under `Saved run`, press `Load / play`, then
`Record loaded run to MP4` for a video (3D view only; keep the tab visible).

## Your thrust-stand data

`aircraft/goaero_thrust_stand.csv` currently holds **stand-in data, not measurements**. Replace it with
your file, keeping columns whose names contain `throttle`, `rpm`, `thrust` (N, kgf or g) and `torque`
(Nm). Delete the `STAND-IN` comment, check the test temperature and pressure in
`aircraft/goaero_25kg.py`, then re-run the optimizer.

This repository is public: anything you commit, bench data included, is visible to everyone.
