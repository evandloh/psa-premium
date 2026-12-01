"""Phase 1: collect every card of complete English sets, within the API budget.

Usage:
    python scripts/collect_sets.py --dry-run                 # plan + cost; NO PokeInvest calls
    python scripts/collect_sets.py --dry-run --compare-modes # plan for 1, 2 and 4 calls/card
    python scripts/collect_sets.py --limit 5                 # probe: fetch only 5 cards
    python scripts/collect_sets.py --cards 1234,5678         # probe: only these TCGplayer ids
    python scripts/collect_sets.py --dry-run --exclude-rarities none   # every card, no rarity cut
    python scripts/collect_sets.py                           # fetch the planned sets
    python scripts/collect_sets.py --mode full --budget 3000

Set lists come from TCGCSV (free, cached in data/raw/tcgcsv/). Data goes to
data/cards.db; raw responses to data/raw/ (git-ignored).
Prices by PokeInvest (https://www.pokeinvest.io).
"""

from __future__ import annotations

import argparse
import logging

from psa_premium import db
from psa_premium.cache import ResponseCache
from psa_premium.catalog import TcgCsvCatalog, load_set_specs
from psa_premium.client import build_client
from psa_premium.collect import (MODES, SetPlan, calls_per_card, card_cost, collect,
                                 known_ids_from_cache, plan_sets, write_plan_report)
from psa_premium.config import find_project_root, load_settings, setup_logging

log = logging.getLogger("collect_sets")


def print_plan(plans: list[SetPlan], mode: str, per_card: int, budget: int,
               exclude_rarities: list[str]) -> None:
    chosen = [p for p in plans if p.chosen]
    cut = ", ".join(exclude_rarities) or "none"
    print(f"\nMode {mode!r}: {per_card} call(s) per card (fewer where the cache is fresh). "
          f"Budget {budget:,} calls. Rarities excluded: {cut}.")
    print(f"{'':2}{'released':<11}{'code':<7}{'set':<24}{'in set':>7}{'excl.':>7}{'fetch':>7}{'calls':>7}")
    for p in sorted(plans, key=lambda p: p.spec.release_date):
        mark = "x" if p.chosen else " "
        note = f"  ({p.skipped_known_404} known 404 skipped)" if p.skipped_known_404 else ""
        print(f"{mark:2}{p.spec.release_date:<11}{p.spec.code:<7}{p.spec.name[:23]:<24}"
              f"{p.total_cards:>7}{sum(p.excluded_by_rarity.values()):>7}"
              f"{len(p.cards):>7}{p.cost:>7,}{note}")
    total_cards = sum(len(p.cards) for p in chosen)
    total_calls = sum(p.cost for p in chosen)
    excluded = sum(sum(p.excluded_by_rarity.values()) for p in plans)
    how = ("all sets fit" if len(chosen) == len(plans)
           else "cheapest sets first to maximise the number of sets")
    print(f"\nChosen: {len(chosen)} of {len(plans)} sets, {total_cards:,} cards, "
          f"{total_calls:,} calls (x = chosen; {how}). Excluded by rarity: {excluded:,} cards.")
    skipped = [p for p in plans if not p.chosen]
    if skipped:
        rest = sum(p.cost for p in skipped)
        months = -(-rest // budget) if budget else 0
        print(f"Not chosen: {len(skipped)} sets, {rest:,} calls "
              f"(about {months} more month(s) at this budget).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="plan and price the run; make no PokeInvest calls")
    parser.add_argument("--mode", choices=MODES, default=None, help="calls per card (default: settings)")
    parser.add_argument("--budget", type=int, default=None, help="calls to plan for (default: settings)")
    parser.add_argument("--compare-modes", action="store_true", help="with --dry-run: show the plan for every mode")
    parser.add_argument("--limit", type=int, default=None, help="fetch at most N cards (probe run)")
    parser.add_argument("--exclude-rarities", default=None,
                        help="comma-separated TCGplayer rarities to skip, or 'none' (default: settings)")
    parser.add_argument("--cards", default=None,
                        help="comma-separated TCGplayer ids: fetch only these cards (probe)")
    parser.add_argument("--retry-missing", action="store_true", help="re-try cards that 404'd before")
    args = parser.parse_args()

    setup_logging()
    root = find_project_root()
    settings = load_settings(root)
    c = settings["collection"]
    mode = args.mode or c["mode"]
    client = build_client(root, settings, dry_run=args.dry_run)
    budget = min(args.budget or c["budget"], client.budget.remaining())
    if args.exclude_rarities is None:
        exclude = list(c.get("exclude_rarities") or [])
    elif args.exclude_rarities.strip().lower() == "none":
        exclude = []
    else:
        exclude = [r.strip() for r in args.exclude_rarities.split(",") if r.strip()]

    # 1. Complete card lists (free; cached).
    catalog = TcgCsvCatalog(settings, ResponseCache(root / "data" / "raw"))
    specs = load_set_specs(root / "config" / "collection.yaml")
    sets = [(spec, catalog.cards(spec)) for spec in specs]
    log.info("catalog: %d sets, %d cards (%d TCGCSV download(s), rest cached)",
             len(sets), sum(len(cs) for _, cs in sets), catalog.downloads)

    # 2. What we already know: pi_ ids and cards PokeInvest 404'd before.
    conn = db.connect(root / "data" / "cards.db")
    status = db.catalog_status(conn)
    known = known_ids_from_cache(root / "data" / "raw" / "prices")
    known.update({t: pi for t, (_, pi) in status.items() if pi})

    def skip(card):
        return not args.retry_missing and status.get(card.tcgplayer_id, ("",))[0] == "not_found"

    if args.cards:
        wanted = {t.strip() for t in args.cards.split(",") if t.strip()}
        sets = [(spec, [card for card in cs if card.tcgplayer_id in wanted]) for spec, cs in sets]
        sets = [(spec, cs) for spec, cs in sets if cs]
        found = {card.tcgplayer_id for _, cs in sets for card in cs}
        if wanted - found:
            parser.error(f"not in the catalog: {', '.join(sorted(wanted - found))}")
        exclude = []          # an explicit card list overrides the rarity cut

    modes = MODES if (args.dry_run and args.compare_modes) else (mode,)
    plans = []
    for m in modes:
        plans = plan_sets(sets, budget, lambda card, m=m: card_cost(card, known, client, m, settings),
                          skip, exclude_rarities=exclude)
        print_plan(plans, m, calls_per_card(m, settings), budget, exclude)

    if not args.cards:
        out = root / "reports" / "collection_plan.csv"
        write_plan_report(plans, out, exclude)
        log.info("per-set plan and rarity exclusions written to %s", out.relative_to(root))

    if args.dry_run:
        print(f"\n{client.budget.summary()}")
        print("DRY RUN: no PokeInvest calls were made.")
        conn.close()
        return

    # 3. Fetch.
    report = collect(client, conn, plans, known, mode, settings, limit=args.limit)
    log.info("cards stored: %d, not on PokeInvest: %d, errors: %d, API calls sent: %d",
             report.cards_ok, len(report.not_found), len(report.errors), client.calls_made)
    log.info("sets completed: %d (%s)", len(report.sets_completed), ", ".join(report.sets_completed))
    for label, why in report.errors:
        log.info("  error %s: %s", label, why)
    if report.stopped_reason:
        log.warning("run stopped early: %s", report.stopped_reason)
    conn.close()
    log.info(client.budget.summary())


if __name__ == "__main__":
    main()
