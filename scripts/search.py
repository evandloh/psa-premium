"""Search collected cards by name. Reads data/cards.db only: never calls the API.

Usage:
    python scripts/search.py "umbreon"
    python scripts/search.py "umbreon vmax"
    python scripts/search.py "charizrd"            # small typos are tolerated
    python scripts/search.py "pikachu" --limit 100

Sorted by PSA 10 price, highest first. Prices are medians of completed sales,
with the number of sales in brackets. "Model pred." and "Residual" appear for
cards that pass the Phase 2 filters (see RESULTS.md).
Prices by PokeInvest (https://www.pokeinvest.io).
"""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from psa_premium import ATTRIBUTION_TEXT, ATTRIBUTION_URL, db
from psa_premium.card_search import (RECENT_NOTE, SUBSET_COVERAGE_NOTE, format_table,
                                     model_predictions, search)
from psa_premium.config import find_project_root, load_settings
from psa_premium.scale import load_cards


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", help='card name or part of it, e.g. "umbreon" or "umbreon vmax"')
    parser.add_argument("--limit", type=int, default=50, help="show at most N cards (default 50; 0 = all)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)
    root = find_project_root()
    path = root / "data" / "cards.db"
    if not path.exists():
        print(f"No database at {path}. Collect data first (scripts/collect_sets.py).", file=sys.stderr)
        return 1
    conn = db.connect(path)
    cards = load_cards(conn)
    conn.close()
    if cards.empty:
        print("The database has no collected cards yet.", file=sys.stderr)
        return 1

    collection_date = pd.Timestamp(cards["snapshot_date"].max())
    min_count = load_settings(root)["analysis"]["min_category_count"]
    preds = model_predictions(cards, collection_date, min_category_count=min_count)
    res = search(cards, args.query, preds, collection_date, limit=args.limit or None)

    if res.total_matches == 0:
        print(f'No cards match "{args.query}".')
        return 0
    if res.used_fuzzy:
        print(f'No exact match for "{args.query}"; showing close matches.\n')
    shown = len(res.table)
    more = f" (showing top {shown} by PSA 10 price; use --limit 0 for all)" if shown < res.total_matches else ""
    print(f'{res.total_matches} card(s) matching "{args.query}"{more}, data as of {collection_date.date()}:\n')
    print(format_table(res.table))
    print()
    if res.any_subset:
        print(SUBSET_COVERAGE_NOTE)
    if res.any_recent:
        print(RECENT_NOTE)
    print("Prices: median of completed sales (number of sales). Premium = PSA 10 / PSA 9. "
          "Residual = actual premium / model prediction - 1 (cards passing the Phase 2 filters only).")
    print(f"{ATTRIBUTION_TEXT} ({ATTRIBUTION_URL})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
