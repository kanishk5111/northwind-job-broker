import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from broker.clock import SimClock  # noqa: E402
from broker.engine import Broker  # noqa: E402
from broker.models import BrokerConfig  # noqa: E402
from broker.provider import FakeProvider  # noqa: E402
from broker.store import Store  # noqa: E402


class Env:
    """A broker plus its fake provider. Optionally file-backed so it can be 'restarted'."""

    def __init__(self, tmp_path=None, seed=1, outages=False, **cfg):
        self.tmp_path, self.seed, self.outages, self.cfg = tmp_path, seed, outages, BrokerConfig(**cfg)
        self.start()

    def start(self):
        bdb = str(self.tmp_path / "broker.db") if self.tmp_path else ":memory:"
        pdb = str(self.tmp_path / "provider.db") if self.tmp_path else ":memory:"
        self.clock = SimClock(0)
        self.store = Store(bdb)
        self.provider = FakeProvider(self.clock, pdb, seed=self.seed, capacity_outages=self.outages)
        self.broker = Broker(self.cfg, self.store, self.provider, self.clock)
        return self.broker

    def restart(self):
        self.store.close()
        self.provider.close()
        return self.start()


@pytest.fixture
def env():
    return Env()


@pytest.fixture
def make_env(tmp_path):
    def _make(file_backed=False, **kw):
        return Env(tmp_path if file_backed else None, **kw)
    return _make
