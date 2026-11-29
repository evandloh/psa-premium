"""Fetch prices, population and PSA 9/10 sales for every card in data/universe.csv.

Usage:
    python scripts/fetch.py --dry-run      # how many calls would this make?
    python scripts/fetch.py                # fetch (respects cache + budget)
    python scripts/fetch.py --history      # also fetch price history (extra calls)
    python scripts/fetch.py --limit 5      # only the first 5 cards (for testing)

Run weekly to build up a time series of snapshots.
Prices by PokeInvest (https://www.pokeinvest.io).
"""

from __future__ import annotations

import argparse
import logging

from psa_premium import db
from psa_premium.client import build_client
from psa_premium.config import find_project_root, load_settings, setup_logging
from psa_premium.fetch import calls_per_card, fetch_all
from psa_premium.universe import read_universe

log = logging.getLogger("fetch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print how many API calls this would make")
    parser.add_argument("--history", action="store_true", help="also fetch price history (1 call per grade per card)")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N cards")
    args = parser.parse_args()

    setup_logging()
    root = find_project_root()
    settings = load_settings(root)
    universe = read_universe(root / "data" / "universe.csv")
    if args.limit:
        universe = universe[: args.limit]
    card_ids = [r["pokeinvest_id"] for r in universe]

    client = build_client(root, settings, dry_run=args.dry_run)
    if args.dry_run:
        fetch_all(client, None, card_ids, settings, args.history)
        worst = len(card_ids) * calls_per_card(settings, args.history)
        print(f"DRY RUN: {len(card_ids)} cards -> would make {len(client.planned)} API call(s) "
              f"({worst - len(client.planned)} of {worst} possible are cached and fresh).")
        by_endpoint: dict[str, int] = {}
        for p in client.planned:
            by_endpoint[p.endpoint] = by_endpoint.get(p.endpoint, 0) + 1
        for ep, n in sorted(by_endpoint.items()):
            print(f"   {ep:<14} {n}")
        if len(client.planned) > client.budget.remaining():
            print(f"WARNING: exceeds remaining budget ({client.budget.remaining()}); the run would stop partway.")
    else:
        conn = db.connect(root / "data" / "cards.db")
        db.upsert_cards(conn, universe)
        report = fetch_all(client, conn, card_ids, settings, args.history)
        log.info("cards done: %d, skipped: %d, new sales stored: %d, API calls sent: %d",
                 report.cards_done, len(report.cards_skipped), report.new_sales, client.calls_made)
        for cid, why in report.cards_skipped:
            log.info("  skipped %s: %s", cid, why)
        if report.stopped_reason:
            log.warning("run stopped early: %s", report.stopped_reason)
        conn.close()
    log.info(client.budget.summary())


if __name__ == "__main__":
    main()
