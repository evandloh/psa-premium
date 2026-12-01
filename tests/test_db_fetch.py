"""Database writers + fetch loop using fixture payloads (fake client, no network)."""

from datetime import date

from conftest import load_fixture
from psa_premium import db
from psa_premium.client import ApiResult, CardNotFound, MonthlyLimitReached
from psa_premium.fetch import fetch_all

D = date(2026, 11, 20)


def test_sales_deduplicate_on_reinsert():
    conn = db.connect(":memory:")
    payload = load_fixture("sales_pi_test_psa10.json")
    first = db.insert_sales(conn, "pi_test", payload)
    again = db.insert_sales(conn, "pi_test", payload)    # next week's overlapping window
    assert first == len(payload["sales"]) and again == 0


def test_prices_store_raw_and_graded_rows():
    conn = db.connect(":memory:")
    n = db.insert_prices(conn, "pi_test", load_fixture("prices_pi_test.json"), D)
    rows = db.read_table(conn, "SELECT grader, grade, median_usd FROM price_snapshots")
    assert n == 5 and ("RAW", "RAW", 40.0) in list(rows.itertuples(index=False, name=None))


def test_population_row():
    conn = db.connect(":memory:")
    db.insert_population(conn, "pi_test", load_fixture("population_pi_test.json"), D)
    row = db.latest_population(conn).iloc[0]
    assert row["psa_10"] == 250 and row["total"] == 1000 and row["gem_rate_pct"] == 25.0


class FakeClient:
    """Stands in for PokeInvestClient: serves fixtures, can 404 or 429 on demand."""
    def __init__(self, fail=None):
        self.fail = fail or {}

    def _res(self, card_id, name):
        if self.fail.get(card_id) == 404:
            raise CardNotFound(card_id)
        if self.fail.get(card_id) == 429:
            raise MonthlyLimitReached("429")
        return ApiResult(load_fixture(name), D, False)

    def prices(self, cid): return self._res(cid, "prices_pi_test.json")
    def population(self, cid): return self._res(cid, "population_pi_test.json")
    def sales(self, cid, grade, days):
        return self._res(cid, f"sales_pi_test_psa{grade.split()[-1]}.json")


def test_fetch_skips_404_and_stops_on_429(settings):
    conn = db.connect(":memory:")
    client = FakeClient(fail={"pi_bad": 404, "pi_limit": 429})
    report = fetch_all(client, conn, ["pi_ok", "pi_bad", "pi_ok2", "pi_limit", "pi_never"], settings, history=False)
    assert report.cards_done == 2
    assert [c for c, _ in report.cards_skipped] == ["pi_bad"]
    assert report.stopped_reason is not None           # stopped at pi_limit, never reached pi_never
    ids = set(db.read_table(conn, "SELECT DISTINCT pokeinvest_id FROM population_snapshots")["pokeinvest_id"])
    assert ids == {"pi_ok", "pi_ok2"}


def test_load_inputs_pins_cards_and_snapshot_date():
    """v1 pinning: other cards and later snapshots/sales never reach the analysis."""
    from psa_premium.features import load_inputs
    conn = db.connect(":memory:")
    db.upsert_cards(conn, [{"pokeinvest_id": c, "name": c, "set_name": "Test Set"} for c in ("pi_a", "pi_b")])
    old, new = date(2026, 11, 29), date(2026, 12, 8)
    for cid in ("pi_a", "pi_b"):
        db.insert_prices(conn, cid, load_fixture("prices_pi_test.json"), old)
        db.insert_population(conn, cid, load_fixture("population_pi_test.json"), old)
    later = load_fixture("prices_pi_test.json")
    later["graded"][0]["median_usd"] = 999.0                      # PSA 10 price changes next week
    db.insert_prices(conn, "pi_a", later, new)
    db.insert_sales(conn, "pi_a", {"sales": [{"date": "2026-12-05", "price_usd": 1.0,
                                              "grader": "PSA", "grade": "10", "title": "x"}]})

    pinned = load_inputs(conn, card_ids=["pi_a"], max_snapshot="2026-11-29")
    assert set(pinned["cards"]["pokeinvest_id"]) == {"pi_a"}
    assert set(pinned["prices"]["snapshot_date"]) == {"2026-11-29"}
    assert 999.0 not in set(pinned["prices"]["median_usd"])
    assert pinned["sales"].empty
    unpinned = load_inputs(conn)
    assert 999.0 in set(unpinned["prices"]["median_usd"]) and len(unpinned["cards"]) == 2
