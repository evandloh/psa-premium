"""Fetch prices, population and sales for every card in the universe.

Per card (cache permitting):
    1 call  /api/prices
    1 call  /api/population          (cached 30 days, so roughly monthly)
    2 calls /api/sales  PSA 9 + PSA 10, last `sales_days` days
    +1 call /api/price-history per grade, only with --history

Budget math for the default 47-card universe:
    first run  = 47 * 4 = 188 calls
    each later weekly run = 47 * 3 = 141 calls (population still fresh)
    a 4-week month ~ 188 + 3 * 141 = 611 calls.
Rule of thumb: a 5-run month costs 16 calls per card, so weekly runs fit the
7,000-call budget up to about 430 cards (the 1,000-call free tier: about 55).
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from . import db
from .budget import BudgetExceeded
from .client import ApiError, CardNotFound, PokeInvestClient, StopRun

log = logging.getLogger(__name__)


@dataclass
class FetchReport:
    """What happened during a fetch run, for the end-of-run summary."""
    cards_done: int = 0
    cards_skipped: list[tuple[str, str]] = field(default_factory=list)
    new_sales: int = 0
    stopped_reason: str | None = None


def calls_per_card(settings: dict[str, Any], history: bool) -> int:
    """Upper bound on calls per card for one run (ignoring cache hits)."""
    n_grades = len(settings["fetch"]["sales_grades"])
    return 2 + n_grades + (n_grades if history else 0)


def fetch_card(client: PokeInvestClient, conn: sqlite3.Connection | None, card_id: str,
               settings: dict[str, Any], history: bool, report: FetchReport) -> None:
    """Fetch every endpoint for one card and write results to the database.

    In dry-run mode the client returns None for anything not cached, and
    `conn` is None, so nothing is written.
    """
    f = settings["fetch"]

    res = client.prices(card_id)
    if res and conn:
        db.insert_prices(conn, card_id, res.payload, res.fetched_on)

    res = client.population(card_id)
    if res and conn:
        db.insert_population(conn, card_id, res.payload, res.fetched_on)

    for grade in f["sales_grades"]:
        res = client.sales(card_id, grade=grade, days=f["sales_days"])
        if res and conn:
            report.new_sales += db.insert_sales(conn, card_id, res.payload)

    if history:
        for grade in f["sales_grades"]:
            res = client.price_history(card_id, grade=grade)
            if res and conn:
                db.insert_price_history(conn, card_id, res.payload)


def fetch_all(client: PokeInvestClient, conn: sqlite3.Connection | None,
              card_ids: list[str], settings: dict[str, Any], history: bool) -> FetchReport:
    """Loop over the universe; stop cleanly on 429 / auth / budget problems.

    A card that 404s (or fails after retries) is skipped, not fatal: one bad
    id shouldn't throw away the rest of the run. Errors that will affect
    every later call (429, 401, budget) stop the loop immediately; data
    already fetched is already saved in the cache and database.
    """
    report = FetchReport()
    for i, card_id in enumerate(card_ids, start=1):
        try:
            fetch_card(client, conn, card_id, settings, history, report)
            report.cards_done += 1
            status = "checked (dry run)" if getattr(client, "dry_run", False) else "done"
            log.info("[%d/%d] %s %s", i, len(card_ids), card_id, status)
        except CardNotFound as exc:
            report.cards_skipped.append((card_id, str(exc)))
            log.warning("[%d/%d] %s skipped: %s", i, len(card_ids), card_id, exc)
        except (StopRun, BudgetExceeded) as exc:
            report.stopped_reason = str(exc)
            log.error("stopping run: %s", exc)
            break
        except ApiError as exc:
            report.cards_skipped.append((card_id, str(exc)))
            log.warning("[%d/%d] %s failed: %s", i, len(card_ids), card_id, exc)
    return report
