"""Phase 1 collection: cost per card, set planning, and the fetch loop.

Uses the real PokeInvestClient (cache, budget, error handling) with a fake HTTP
session that serves made-up payloads. No network, no real API data.
"""

import copy
import json
from datetime import date

import pytest

from conftest import load_fixture
from psa_premium import db
from psa_premium.budget import BudgetTracker
from psa_premium.cache import ResponseCache, make_key
from psa_premium.catalog import CatalogCard, SetSpec
from psa_premium.client import PokeInvestClient
from psa_premium.collect import (calls_per_card, card_cost, collect, endpoints_for,
                                 known_ids_from_cache, plan_sets, request_id)

TODAY = date(2026, 12, 1)


def card(tcg, set_name="Set A", number="1"):
    return CatalogCard(tcgplayer_id=tcg, name=f"Card {tcg}", number=number,
                       rarity="Special Illustration Rare", set_name=set_name,
                       release_date="2025-01-01")


def spec(name, released="2025-01-01"):
    return SetSpec(name=name, release_date=released, code=name[:3], tcgplayer_groups=(1,))


def prices_payload(tcg, pi):
    """A made-up /api/prices response for TCGplayer id `tcg` / PokeInvest id `pi`."""
    p = copy.deepcopy(load_fixture("prices_pi_test.json"))
    p["tcgplayer_id"], p["pokeinvest_id"] = tcg, pi
    return p


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code, self._payload = status, payload or {}
        self.text = str(self._payload)

    def json(self):
        return self._payload


class RoutingSession:
    """Answers by URL path: {"/api/prices/123": FakeResponse(...)}; unknown paths 404."""
    def __init__(self, routes):
        self.routes, self.paths, self.headers = routes, [], {}

    def get(self, url, params=None, headers=None, timeout=None):
        path = url.split("pokeinvest.io", 1)[1]
        self.paths.append(path)
        return self.routes.get(path, FakeResponse(404))


def make_client(tmp_path, settings, routes, budget=7000):
    session = RoutingSession(routes)
    tracker = BudgetTracker(tmp_path / "usage.json", budget, today=lambda: TODAY)
    client = PokeInvestClient(settings, ResponseCache(tmp_path / "raw"), tracker, "pk_test",
                              session=session, sleep=lambda s: None, clock=lambda: 0.0,
                              today=lambda: TODAY)
    return client, session, tracker


# --- cost per card ---------------------------------------------------------
def test_calls_per_card_by_mode(settings):
    assert calls_per_card("prices", settings) == 1
    assert calls_per_card("prices+population", settings) == 2
    assert calls_per_card("full", settings) == 2 + len(settings["fetch"]["sales_grades"])
    with pytest.raises(ValueError):
        endpoints_for("everything", settings)


def test_card_cost_counts_only_uncached_calls(tmp_path, settings):
    client, _, _ = make_client(tmp_path, settings, {})
    c = card("111")
    assert card_cost(c, {}, client, "prices+population", settings) == 2
    # The card was fetched before under its pi_ id (pre-Phase-1 universe).
    client.cache.put("prices", make_key("pi_111"), prices_payload("111", "pi_111"), TODAY)
    known = {"111": "pi_111"}
    assert card_cost(c, known, client, "prices+population", settings) == 1
    assert request_id(c, known, client) == "pi_111"
    assert request_id(card("222"), known, client) == "222"


def test_known_ids_from_cache(tmp_path):
    d = tmp_path / "prices"
    d.mkdir()
    (d / "pi_1_2026-11-29.json").write_text(json.dumps({"tcgplayer_id": "111", "pokeinvest_id": "pi_1"}))
    (d / "broken_2026-11-29.json").write_text("{not json")
    assert known_ids_from_cache(d) == {"111": "pi_1"}
    assert known_ids_from_cache(tmp_path / "missing") == {}


# --- planning --------------------------------------------------------------
def test_plan_maximises_number_of_sets():
    sets = [
        (spec("Big"), [card(str(i), "Big") for i in range(10)]),
        (spec("Small1"), [card(f"s{i}", "Small1") for i in range(3)]),
        (spec("Small2"), [card(f"t{i}", "Small2") for i in range(4)]),
        (spec("Mid"), [card(f"m{i}", "Mid") for i in range(6)]),
    ]
    plans = plan_sets(sets, budget=12, cost_of=lambda c: 1)
    chosen = [p.spec.name for p in plans if p.chosen]
    # 3 + 4 = 7; Mid (6) would make 13 > 12. Big alone (10) would give only one set.
    assert chosen == ["Small1", "Small2"]
    assert sum(p.cost for p in plans if p.chosen) <= 12


def test_plan_ties_prefer_newer_set_and_cached_sets_are_free():
    sets = [
        (spec("Old", "2018-01-01"), [card("o", "Old")]),
        (spec("New", "2025-01-01"), [card("n", "New")]),
        (spec("Cached", "2017-01-01"), [card("c", "Cached")]),
    ]
    plans = plan_sets(sets, budget=1, cost_of=lambda c: 0 if c.tcgplayer_id == "c" else 1)
    assert [p.spec.name for p in plans if p.chosen] == ["Cached", "New"]


def test_plan_skips_known_404s():
    sets = [(spec("A"), [card("1"), card("2"), card("3")])]
    plans = plan_sets(sets, budget=100, cost_of=lambda c: 1, skip=lambda c: c.tcgplayer_id == "2")
    assert plans[0].cost == 2 and plans[0].skipped_known_404 == 1


# --- fetching --------------------------------------------------------------
def test_collect_stores_cards_prices_and_gem_rate(tmp_path, settings):
    routes = {"/api/prices/111": FakeResponse(200, prices_payload("111", "pi_111")),
              "/api/prices/222": FakeResponse(200, prices_payload("222", "pi_222"))}
    client, session, tracker = make_client(tmp_path, settings, routes)
    conn = db.connect(":memory:")
    plans = plan_sets([(spec("Set A"), [card("111"), card("222", number="2"), card("333", number="3")])],
                      budget=100, cost_of=lambda c: 1)

    report = collect(client, conn, plans, {}, "prices", settings, today=lambda: TODAY)

    assert report.cards_ok == 2 and len(report.not_found) == 1 and report.sets_completed == ["Set A"]
    assert tracker.used() == 3 == len(session.paths)        # one call per card, the 404 counts too
    cards = db.read_table(conn, "SELECT * FROM cards ORDER BY pokeinvest_id")
    assert list(cards["pokeinvest_id"]) == ["pi_111", "pi_222"]
    assert set(cards["rarity_type"]) == {"SIR"} and set(cards["set_name"]) == {"Set A"}
    pop = db.latest_population(conn).set_index("pokeinvest_id")
    assert pop.loc["pi_111", "gem_rate_pct"] == 25.0 and pd_isnull(pop.loc["pi_111", "psa_9"])
    psa = db.read_table(conn, "SELECT grade FROM price_snapshots WHERE pokeinvest_id='pi_111' AND grader='PSA'")
    assert {"9", "10"} <= set(psa["grade"])
    status = db.catalog_status(conn)
    assert status["111"] == ("ok", "pi_111") and status["333"] == ("not_found", None)


def test_collect_rerun_is_free_and_skips_known_404(tmp_path, settings):
    routes = {"/api/prices/111": FakeResponse(200, prices_payload("111", "pi_111"))}
    client, session, tracker = make_client(tmp_path, settings, routes)
    conn = db.connect(":memory:")
    cards = [card("111"), card("333", number="3")]
    plans = plan_sets([(spec("Set A"), cards)], budget=100, cost_of=lambda c: 1)
    collect(client, conn, plans, {}, "prices", settings, today=lambda: TODAY)

    status = db.catalog_status(conn)
    known = {t: pi for t, (_, pi) in status.items() if pi}
    skip = lambda c: status[c.tcgplayer_id][0] == "not_found"
    replan = plan_sets([(spec("Set A"), cards)], budget=100,
                       cost_of=lambda c: card_cost(c, known, client, "prices", settings), skip=skip)
    assert replan[0].cost == 0 and replan[0].skipped_known_404 == 1
    collect(client, conn, replan, known, "prices", settings, today=lambda: TODAY)
    assert tracker.used() == 2                               # nothing new was sent


def test_collect_prices_population_mode_uses_pi_id(tmp_path, settings):
    pop = load_fixture("population_pi_test.json")
    routes = {"/api/prices/111": FakeResponse(200, prices_payload("111", "pi_111")),
              "/api/population/pi_111": FakeResponse(200, pop)}
    client, session, _ = make_client(tmp_path, settings, routes)
    conn = db.connect(":memory:")
    plans = plan_sets([(spec("Set A"), [card("111")])], budget=100, cost_of=lambda c: 2)
    collect(client, conn, plans, {}, "prices+population", settings, today=lambda: TODAY)
    assert session.paths == ["/api/prices/111", "/api/population/pi_111"]
    row = db.latest_population(conn).iloc[0]
    assert row["psa_9"] is not None and not pd_isnull(row["psa_9"])   # full row, not the partial one


def test_full_population_row_is_not_overwritten_by_partial(settings):
    conn = db.connect(":memory:")
    db.insert_population(conn, "pi_test", load_fixture("population_pi_test.json"), TODAY)
    assert db.insert_population_from_prices(conn, "pi_test", load_fixture("prices_pi_test.json"), TODAY) == 0
    assert not pd_isnull(db.latest_population(conn).iloc[0]["psa_9"])


def test_partial_population_needs_a_total():
    conn = db.connect(":memory:")
    assert db.insert_population_from_prices(conn, "pi_x", {"population": {"psa_10": 3, "psa_total": 0}}, TODAY) == 0
    assert db.insert_population_from_prices(conn, "pi_x", {}, TODAY) == 0


def test_collect_stops_cleanly_on_budget(tmp_path, settings):
    routes = {f"/api/prices/{t}": FakeResponse(200, prices_payload(t, f"pi_{t}")) for t in ("1", "2", "3")}
    client, session, tracker = make_client(tmp_path, settings, routes, budget=2)
    conn = db.connect(":memory:")
    plans = plan_sets([(spec("A"), [card("1"), card("2", number="2"), card("3", number="3")])],
                      budget=100, cost_of=lambda c: 1)
    report = collect(client, conn, plans, {}, "prices", settings, today=lambda: TODAY)
    assert report.cards_ok == 2 and report.stopped_reason and tracker.used() == 2
    assert report.sets_completed == []                        # set A was not finished


def test_collect_stops_on_429(tmp_path, settings):
    routes = {"/api/prices/1": FakeResponse(429)}
    client, session, _ = make_client(tmp_path, settings, routes)
    conn = db.connect(":memory:")
    plans = plan_sets([(spec("A"), [card("1"), card("2", number="2")])], budget=100, cost_of=lambda c: 1)
    report = collect(client, conn, plans, {}, "prices", settings, today=lambda: TODAY)
    assert report.stopped_reason and session.paths == ["/api/prices/1"]


def test_collect_limit_probe(tmp_path, settings):
    routes = {f"/api/prices/{t}": FakeResponse(200, prices_payload(t, f"pi_{t}")) for t in ("1", "2")}
    client, session, _ = make_client(tmp_path, settings, routes)
    conn = db.connect(":memory:")
    plans = plan_sets([(spec("A"), [card("1"), card("2", number="2")])], budget=100, cost_of=lambda c: 1)
    report = collect(client, conn, plans, {}, "prices", settings, limit=1, today=lambda: TODAY)
    assert report.cards_ok == 1 and session.paths == ["/api/prices/1"]


def pd_isnull(x):
    import pandas as pd
    return pd.isna(x)


# --- rarity exclusion -------------------------------------------------------
def rcard(tcg, rarity, set_name="Set A"):
    return CatalogCard(tcgplayer_id=tcg, name=f"Card {tcg}", number=tcg, rarity=rarity,
                       set_name=set_name, release_date="2025-01-01")


def test_plan_excludes_rarities_and_counts_them_per_set():
    a = [rcard("1", "Common"), rcard("2", "Uncommon"), rcard("3", "Uncommon"), rcard("4", "Holo Rare")]
    b = [rcard("5", "Common", "Set B"), rcard("6", "Special Illustration Rare", "Set B")]
    plans = plan_sets([(spec("Set A"), a), (spec("Set B"), b)], budget=100, cost_of=lambda c: 1,
                      exclude_rarities=["Common", "Uncommon"])
    by = {p.spec.name: p for p in plans}
    assert [c.tcgplayer_id for c in by["Set A"].cards] == ["4"]
    assert by["Set A"].excluded_by_rarity == {"Common": 1, "Uncommon": 2} and by["Set A"].total_cards == 4
    assert by["Set B"].cost == 1 and all(p.chosen for p in plans)


def test_plan_chooses_every_set_when_all_fit():
    sets = [(spec(f"S{i}"), [rcard(f"{i}{j}", "Rare", f"S{i}") for j in range(i + 1)]) for i in range(4)]
    plans = plan_sets(sets, budget=10, cost_of=lambda c: 1)   # 1+2+3+4 = 10
    assert all(p.chosen for p in plans)


def test_plan_report_csv(tmp_path):
    from psa_premium.collect import write_plan_report
    plans = plan_sets([(spec("Set A"), [rcard("1", "Common"), rcard("2", "Rare")])], budget=100,
                      cost_of=lambda c: 1, exclude_rarities=["Common", "Uncommon"])
    out = tmp_path / "plan.csv"
    write_plan_report(plans, out, ["Common", "Uncommon"])
    lines = out.read_text().splitlines()
    assert lines[0] == ("set_name,code,release_date,cards_in_set,excluded_common,excluded_uncommon,"
                        "excluded_known_404,cards_to_fetch,planned_calls,chosen")
    assert lines[1] == "Set A,Set,2025-01-01,2,1,0,0,1,1,True"
