import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import config
from sim.controller import load_gains, gains_at


@pytest.fixture(scope="session")
def c():
    return config.load()


@pytest.fixture(scope="session")
def gains(c):
    return gains_at(load_gains(config.ROOT / "gains" / f"{c.NAME}.json", c), 0.5)
