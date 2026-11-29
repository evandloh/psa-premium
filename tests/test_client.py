"""Client behaviour with a fake HTTP session: cache, dry-run, budget, 429, retries, rate limit.

Nothing here touches the network: `FakeSession` returns canned responses.
"""

from datetime import date

import pytest
import requests

from conftest import load_fixture
from psa_premium.budget import BudgetExceeded, BudgetTracker
from psa_premium.cache import ResponseCache
from psa_premium.client import ApiError, CardNotFound, MonthlyLimitReached, PokeInvestClient

TODAY = date(2026, 11, 20)


class FakeResponse:
    def __init__(self, status: int, payload=None):
        self.status_code = status
        self._payload = payload or {}
        self.text = str(self._payload)

    def json(self):
        return self._payload


class FakeSession:
    """Returns the queued responses (or raises queued exceptions) in order."""
    def __init__(self, queue):
        self.queue = list(queue)
        self.calls = []
        self.headers = {}

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, params, headers))
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClock:
    """Monotonic clock that only advances when the client 'sleeps'."""
    def __init__(self):
        self.t = 100.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def make_client(tmp_path, settings, queue, budget=900, dry_run=False, key="pk_test"):
    clock = FakeClock()
    session = FakeSession(queue)
    tracker = BudgetTracker(tmp_path / "usage.json", budget, today=lambda: TODAY)
    client = PokeInvestClient(settings, ResponseCache(tmp_path / "raw"), tracker, key,
                              dry_run=dry_run, session=session, sleep=clock.sleep,
                              clock=clock.now, today=lambda: TODAY)
    return client, session, tracker, clock


def test_success_is_cached_and_counted(tmp_path, settings):
    payload = load_fixture("prices_pi_test.json")
    client, session, tracker, _ = make_client(tmp_path, settings, [FakeResponse(200, payload)])
    r1 = client.prices("pi_test")
    r2 = client.prices("pi_test")             # second call must come from cache
    assert r1.payload == payload and not r1.from_cache
    assert r2.from_cache and r2.fetched_on == TODAY
    assert len(session.calls) == 1 and tracker.used() == 1
    assert session.calls[0][2] == {"X-API-Key": "pk_test"}


def test_dry_run_spends_nothing(tmp_path, settings):
    client, session, tracker, _ = make_client(tmp_path, settings, [], dry_run=True)
    assert client.prices("pi_test") is None
    assert client.sales("pi_test", "PSA 10", 180) is None
    assert [p.endpoint for p in client.planned] == ["prices", "sales"]
    assert session.calls == [] and tracker.used() == 0


def test_429_stops_without_retry(tmp_path, settings):
    client, session, tracker, _ = make_client(tmp_path, settings, [FakeResponse(429)])
    with pytest.raises(MonthlyLimitReached):
        client.prices("pi_test")
    assert len(session.calls) == 1            # exactly one attempt: no retry loop


def test_network_errors_retry_at_most_twice(tmp_path, settings):
    errs = [requests.ConnectionError("down")] * 3
    client, session, tracker, clock = make_client(tmp_path, settings, errs)
    with pytest.raises(ApiError):
        client.prices("pi_test")
    assert len(session.calls) == 3            # 1 try + 2 retries
    assert tracker.used() == 3                # every attempt sent is counted (conservative)
    assert 2.0 in clock.sleeps and 4.0 in clock.sleeps   # exponential backoff


def test_server_error_then_success(tmp_path, settings):
    queue = [FakeResponse(503), FakeResponse(200, {"ok": True})]
    client, session, _, _ = make_client(tmp_path, settings, queue)
    assert client.population("pi_test").payload == {"ok": True}
    assert len(session.calls) == 2


def test_404_raises_card_not_found(tmp_path, settings):
    client, _, _, _ = make_client(tmp_path, settings, [FakeResponse(404)])
    with pytest.raises(CardNotFound):
        client.prices("pi_nope")


def test_budget_blocks_before_sending(tmp_path, settings):
    client, session, _, _ = make_client(tmp_path, settings, [FakeResponse(200, {})], budget=0)
    with pytest.raises(BudgetExceeded):
        client.prices("pi_test")
    assert session.calls == []                # refused before any request went out


def test_rate_limit_spaces_requests(tmp_path, settings):
    queue = [FakeResponse(200, {}), FakeResponse(200, {})]
    client, _, _, clock = make_client(tmp_path, settings, queue)
    client.prices("pi_a")
    client.prices("pi_b")                     # immediately after: must wait ~1s
    assert clock.sleeps and abs(clock.sleeps[-1] - 1.0) < 1e-9


def test_search_sends_no_key(tmp_path, settings):
    client, session, _, _ = make_client(tmp_path, settings, [FakeResponse(200, load_fixture("search_umbreon.json"))])
    client.search("Umbreon ex 161", limit=5)
    assert session.calls[0][2] == {}
