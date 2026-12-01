"""Phase 1 collection: every card of complete English sets, within a call budget.

Steps:
  1. The catalog (catalog.py, free) lists every card of every set in
     config/collection.yaml.
  2. `plan_sets` prices each set in API calls, counting only calls the cache
     can't serve, and picks sets to fit the budget. The goal is the largest
     NUMBER of complete sets, because the analysis needs set-level variation
     (leave-one-set-out). Taking the cheapest sets first is optimal for that:
     swapping any chosen set for a skipped one can't lower the total cost.
  3. `collect` fetches the chosen sets one at a time through the normal
     PokeInvestClient (cache, budget check before every call, rate limit,
     retries, clean stop on 429/401/budget).

Calls per card depend on the mode:
  prices             1  /api/prices: PSA 9 + PSA 10 medians and sale counts,
                        plus PSA 10 count and PSA total -> gem rate
  prices+population  2  + /api/population: full PSA 1-10 distribution (for EV)
  full               4  + /api/sales for PSA 9 and PSA 10 (individual sales, so
                        features.py can apply its own keyword/outlier filters)
"""

from __future__ import annotations

import csv
import json
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable

from . import db
from .budget import BudgetExceeded
from .catalog import CatalogCard, SetSpec
from .client import ApiError, CardNotFound, PokeInvestClient, StopRun

log = logging.getLogger(__name__)

MODES = ("prices", "prices+population", "full")


def endpoints_for(mode: str, settings: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The (endpoint, params) calls one card needs in this mode, in order."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    calls: list[tuple[str, dict[str, Any]]] = [("prices", {})]
    if mode in ("prices+population", "full"):
        calls.append(("population", {}))
    if mode == "full":
        f = settings["fetch"]
        calls += [("sales", {"grade": g, "days": f["sales_days"]}) for g in f["sales_grades"]]
    return calls


def calls_per_card(mode: str, settings: dict[str, Any]) -> int:
    """Worst-case calls for one card (nothing cached)."""
    return len(endpoints_for(mode, settings))


# --- which id to send ------------------------------------------------------
def known_ids_from_cache(prices_dir: Path) -> dict[str, str]:
    """tcgplayer_id -> pi_ id from /api/prices responses already on disk.

    Why: cards fetched before Phase 1 (the 47-card universe) are cached under
    their pi_ id. Knowing the mapping lets us reuse those files instead of
    paying again under the TCGplayer id.
    """
    out: dict[str, str] = {}
    if not prices_dir.exists():
        return out
    for path in sorted(prices_dir.glob("*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, ValueError):
            continue
        tcg, pi = payload.get("tcgplayer_id"), payload.get("pokeinvest_id")
        if tcg and pi:
            out[str(tcg)] = pi
    return out


def request_id(card: CatalogCard, known: dict[str, str], client: PokeInvestClient) -> str:
    """The id to send for /api/prices: the pi_ id if that response is cached, else the TCGplayer id."""
    pi = known.get(card.tcgplayer_id)
    if pi and client.has_fresh("prices", pi):
        return pi
    return card.tcgplayer_id


def card_cost(card: CatalogCard, known: dict[str, str], client: PokeInvestClient,
              mode: str, settings: dict[str, Any]) -> int:
    """Calls this card would cost now: the ones the cache can't serve."""
    pi = known.get(card.tcgplayer_id)
    cost = 0
    for endpoint, params in endpoints_for(mode, settings):
        ids = [i for i in (pi, card.tcgplayer_id) if i]
        if not any(client.has_fresh(endpoint, i, **params) for i in ids):
            cost += 1
    return cost


# --- planning --------------------------------------------------------------
@dataclass
class SetPlan:
    spec: SetSpec
    cards: list[CatalogCard]  # the cards that will be fetched
    cost: int                 # calls still needed (cache hits excluded)
    skipped_known_404: int    # cards left out because PokeInvest 404'd them before
    chosen: bool = False
    total_cards: int = 0      # every card of the set in the catalog
    excluded_by_rarity: dict[str, int] = field(default_factory=dict)  # rarity -> cards left out


def plan_sets(sets: list[tuple[SetSpec, list[CatalogCard]]], budget: int,
              cost_of: Callable[[CatalogCard], int],
              skip: Callable[[CatalogCard], bool] = lambda c: False,
              exclude_rarities: Iterable[str] = ()) -> list[SetPlan]:
    """Choose the most complete sets that fit in `budget` calls.

    Cards whose TCGplayer rarity is in `exclude_rarities` (e.g. Common,
    Uncommon) are left out of every set before costing; the count per set is
    kept so it can be reported. "Complete set" then means every card of the
    set above that rarity cut.

    If every set fits, every set is chosen. Otherwise cheapest first, which
    maximises the number of sets. Ties go to the newer set (more recent sales,
    closer to today's market). Returned in the order they should be fetched:
    chosen sets first, cheapest first.
    """
    excluded = set(exclude_rarities)
    plans = []
    for spec, cards in sets:
        by_rarity: dict[str, int] = {}
        kept = []
        for c in cards:
            if c.rarity in excluded:
                by_rarity[c.rarity] = by_rarity.get(c.rarity, 0) + 1
            else:
                kept.append(c)
        wanted = [c for c in kept if not skip(c)]
        plans.append(SetPlan(spec, wanted, sum(cost_of(c) for c in wanted),
                             skipped_known_404=len(kept) - len(wanted),
                             total_cards=len(cards), excluded_by_rarity=by_rarity))
    plans.sort(key=lambda p: (p.cost, _neg_date(p.spec.release_date)))
    used = 0
    for p in plans:
        if used + p.cost <= budget:
            p.chosen = True
            used += p.cost
    return sorted(plans, key=lambda p: (not p.chosen, p.cost, _neg_date(p.spec.release_date)))


def _neg_date(iso: str) -> int:
    """Sort key that puts later dates first."""
    return -int(iso.replace("-", ""))


def write_plan_report(plans: list[SetPlan], path: Path, exclude_rarities: Iterable[str]) -> None:
    """One row per set: cards in the catalog, excluded per rarity, fetched, calls, chosen.

    Built from the TCGCSV catalog and our own plan only (no PokeInvest data),
    so it is safe to commit and cite.
    """
    rarities = list(exclude_rarities)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set_name", "code", "release_date", "cards_in_set",
                    *[f"excluded_{r.lower().replace(' ', '_')}" for r in rarities],
                    "excluded_known_404", "cards_to_fetch", "planned_calls", "chosen"])
        for p in sorted(plans, key=lambda p: p.spec.release_date):
            w.writerow([p.spec.name, p.spec.code, p.spec.release_date, p.total_cards,
                        *[p.excluded_by_rarity.get(r, 0) for r in rarities],
                        p.skipped_known_404, len(p.cards), p.cost, p.chosen])


# --- fetching --------------------------------------------------------------
@dataclass
class CollectReport:
    sets_completed: list[str] = field(default_factory=list)
    cards_ok: int = 0
    not_found: list[tuple[str, str]] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)
    stopped_reason: str | None = None


def collect_card(client: PokeInvestClient, conn: sqlite3.Connection, card: CatalogCard,
                 known: dict[str, str], mode: str, settings: dict[str, Any]) -> str:
    """Fetch one card in this mode and store it. Returns its pi_ id."""
    res = client.prices(request_id(card, known, client))
    pi = res.payload.get("pokeinvest_id") or known.get(card.tcgplayer_id) or card.tcgplayer_id
    known[card.tcgplayer_id] = pi
    db.add_card_if_missing(conn, {
        "pokeinvest_id": pi, "name": card.name, "set_name": card.set_name,
        "card_number": card.number, "rarity_type": card.rarity_type,
        "release_date": card.release_date,
    })
    db.insert_prices(conn, pi, res.payload, res.fetched_on)
    db.insert_population_from_prices(conn, pi, res.payload, res.fetched_on)

    for endpoint, params in endpoints_for(mode, settings)[1:]:
        if endpoint == "population":
            r = client.population(pi)
            db.insert_population(conn, pi, r.payload, r.fetched_on)
        elif endpoint == "sales":
            r = client.sales(pi, grade=params["grade"], days=params["days"])
            db.insert_sales(conn, pi, r.payload)
    return pi


def collect(client: PokeInvestClient, conn: sqlite3.Connection, plans: list[SetPlan],
            known: dict[str, str], mode: str, settings: dict[str, Any],
            limit: int | None = None, today: Callable[[], date] = date.today) -> CollectReport:
    """Fetch every card of every chosen set, one set at a time.

    A 404 is recorded on the card (status not_found) so it is never paid for
    again. Other per-card errors are recorded and the run continues. 429, 401
    and the budget stop the run: everything fetched so far is already in the
    cache and the database, so a re-run picks up where this one stopped.
    `limit` caps the number of cards attempted (for a small probe run).
    """
    report = CollectReport()
    attempted = 0
    for plan in (p for p in plans if p.chosen):
        db.upsert_catalog(conn, plan.cards)
        failed_in_set = 0
        for card in plan.cards:
            if limit is not None and attempted >= limit:
                return report
            attempted += 1
            label = f"{card.set_name} #{card.number} {card.name} (tcg {card.tcgplayer_id})"
            try:
                pi = collect_card(client, conn, card, known, mode, settings)
                db.mark_catalog(conn, card.tcgplayer_id, "ok", today(), pi)
                report.cards_ok += 1
            except CardNotFound as exc:
                db.mark_catalog(conn, card.tcgplayer_id, "not_found", today())
                report.not_found.append((label, str(exc)))
                failed_in_set += 1
                log.warning("not on PokeInvest: %s", label)
            except (StopRun, BudgetExceeded) as exc:
                report.stopped_reason = str(exc)
                log.error("stopping run: %s", exc)
                return report
            except ApiError as exc:
                db.mark_catalog(conn, card.tcgplayer_id, "error", today())
                report.errors.append((label, str(exc)))
                failed_in_set += 1
                log.warning("failed: %s: %s", label, exc)
        log.info("set done: %s (%d cards, %d not fetched)", plan.spec.name,
                 len(plan.cards), failed_in_set)
        report.sets_completed.append(plan.spec.name)
    return report
