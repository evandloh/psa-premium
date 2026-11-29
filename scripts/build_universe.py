"""Build data/universe.csv from config/sets.yaml by searching PokeInvest.

Usage:
    python scripts/build_universe.py            # interactive: confirm each match
    python scripts/build_universe.py --auto     # take top match, flag weak ones
    python scripts/build_universe.py --dry-run  # only count the calls needed

Prices by PokeInvest (https://www.pokeinvest.io).
"""

from __future__ import annotations

import argparse
import logging

from psa_premium.budget import BudgetExceeded
from psa_premium.client import ApiError, StopRun, build_client
from psa_premium.config import find_project_root, load_settings, setup_logging
from psa_premium.universe import (Match, load_card_specs, rank_matches, universe_row,
                                  write_universe)

log = logging.getLogger("build_universe")


def _show(matches: list[Match]) -> None:
    """Print the candidates so a human can choose."""
    for i, m in enumerate(matches, start=1):
        bulk = f"  [BULK: {m.bulk_reason}]" if m.bulk_reason else ""
        print(f"   {i}. {m.pokeinvest_id:<10} {m.api_name:<38} {m.api_set:<28} "
              f"PSA10=${m.psa_10_usd}  pop={m.psa_population}  score={m.score}{bulk}")


def _ask(matches: list[Match]) -> Match | None:
    """Interactive choice: Enter = #1, a number = that match, s = skip."""
    while True:
        answer = input("   choose [Enter=1, number, s=skip]: ").strip().lower()
        if answer == "":
            return matches[0]
        if answer == "s":
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(matches):
            return matches[int(answer) - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--auto", action="store_true", help="take the top match; flag low-confidence ones")
    parser.add_argument("--dry-run", action="store_true", help="print how many API calls this would make")
    args = parser.parse_args()

    setup_logging()
    root = find_project_root()
    settings = load_settings(root)
    client = build_client(root, settings, dry_run=args.dry_run)
    specs = load_card_specs(root / "config" / "sets.yaml")
    u = settings["universe"]

    rows, flagged, skipped = [], [], []
    try:
        for spec in specs:
            result = client.search(spec.query, limit=u["results_per_query"])
            if result is None:          # dry run, not cached
                continue
            matches = rank_matches(spec, result.payload, settings)
            print(f"\n[{spec.set_name}] {spec.name} #{spec.number}  (query: {spec.query!r})")
            if not matches:
                print("   no results")
                skipped.append((spec, "no search results"))
                continue
            _show(matches)

            if args.auto:
                # Prefer the best non-bulk match; bulk cards are skipped by design.
                usable = [m for m in matches if m.bulk_reason is None]
                if not usable:
                    skipped.append((spec, f"bulk: {matches[0].bulk_reason}"))
                    continue
                choice = usable[0]
                low = choice.score < u["min_confidence"]
                if low:
                    flagged.append((spec, choice))
                rows.append(universe_row(spec, choice, needs_review=low))
            else:
                choice = _ask(matches)
                if choice is None:
                    skipped.append((spec, "skipped by user"))
                    continue
                rows.append(universe_row(spec, choice, needs_review=False))
    except (StopRun, BudgetExceeded, ApiError) as exc:
        log.error("stopping early: %s", exc)

    if args.dry_run:
        print(f"\nDRY RUN: would make {len(client.planned)} API call(s); "
              f"{len(specs) - len(client.planned)} search(es) already cached.")
    else:
        out = root / "data" / "universe.csv"
        write_universe(rows, out)
        log.info("wrote %d cards to %s", len(rows), out)
        for spec, m in flagged:
            log.warning("REVIEW (score %.2f): wanted %s #%s [%s] -> got %s [%s] (%s)",
                        m.score, spec.name, spec.number, spec.set_name, m.api_name, m.api_set, m.pokeinvest_id)
        for spec, reason in skipped:
            log.info("skipped %s #%s [%s]: %s", spec.name, spec.number, spec.set_name, reason)
    log.info(client.budget.summary())


if __name__ == "__main__":
    main()
