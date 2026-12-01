# What drives the PSA 10 premium? Pricing grade risk in modern Pokémon cards

**Data: [Prices by PokeInvest](https://www.pokeinvest.io)**

## The question

A modern chase card in a PSA 10 slab often sells for 2–10× the same card in a PSA 9.
The only difference is a grading opinion about centering, corners, edges and surface.
That makes the PSA 10 premium a price on **grade risk**: when you buy a raw card,
you are holding a lottery ticket whose payoff depends on the grade it gets.

* **Q1 (explanatory):** across chase cards from recent sets, what explains the size of
  the PSA 10 / PSA 9 price ratio? Hypothesis: cards with a **low gem rate**
  (PSA 10 count / total graded) carry **bigger premiums**, because a 10 is scarcer.
  Controls: PSA 9 price level, rarity type, set (and card age in an alternative model).
* **Q2 (applied):** for a given raw card, is grading it worth it? An expected-value
  calculator built from the grade distribution, prices by grade, and costs.

Why it matters: this is pricing a discrete payoff distribution, net of transaction costs,
with probabilities estimated from a biased sample. The same structure shows up across
trading problems. The project also covers the plumbing: a rate-limited data source, data
cleaning, robust inference, and being explicit about what the data can't tell you.

## Data source and its limits

All market data comes from the **PokeInvest API** (https://www.pokeinvest.io/data-api).
Docs were checked against the live site and `openapi.json` on 2026-11-27.

| Endpoint | Used for | Key? |
|---|---|---|
| `GET /api/search?q=&limit=` | finding card IDs (`pi_…`) | no |
| `GET /api/prices/{id}` | median raw + graded prices, sale counts (fallback prices, raw price) | yes |
| `GET /api/population/{id}` | PSA 1–10 counts, total, gem rate | yes |
| `GET /api/sales/{id}?grade=PSA 10&days=180` | up to 500 newest individual sales | yes |
| `GET /api/price-history/{id}?grade=PSA 10` | dated price series (optional, `--history`) | yes |

Limits to keep in mind:

* **Key limit: 10,000 calls / calendar month** (raised from the free tier's 1,000; free through
  March 2027). The pipeline stops at 7,000 and keeps 3,000 in reserve. See the budget design below.
* Prices are **medians of observed sales**. Unsold listings, private deals and hidden best-offer
  discounts are invisible, so sold-price data may run high.
* Search returns no rarity or official card number, so `rarity_type` comes from `config/sets.yaml`,
  entered by hand (Phase 1 cards get it from the TCGplayer catalog instead).
* There is no "list every card in a set" endpoint. Phase 1 gets complete set lists from
  [TCGCSV](https://tcgcsv.com), a free mirror of TCGplayer's catalog. PokeInvest accepts a TCGplayer
  product ID wherever it takes a `pi_` ID, so no search calls are needed.
* PokeInvest already holds back some sales (lots, proxies, other printings) by default. Our own
  keyword/outlier filters are a second layer on top.

## API budget design

The key allows 10,000 calls a month, so the pipeline is designed around that number:

* **Disk cache.** Every raw response is saved to `data/raw/{endpoint}/{key}_{YYYY-MM-DD}.json`.
  A response younger than its freshness window (prices/sales **7 days**, population **30 days**,
  configurable in `config/settings.yaml`) is reused, so the call is never paid for twice. The
  database can be rebuilt from these files at zero cost.
* **Persistent counter.** `data/api_usage.json` counts calls per calendar month and per endpoint.
  Each call is checked against a budget (default **7,000**, keeping 3,000 in reserve) *before* it is sent.
  Every request actually sent counts, including failed ones: over-counting is safe,
  under-counting isn't. Remaining budget is logged at the end of every run.
* **`--dry-run`** on `build_universe.py` and `fetch.py` prints how many calls a run *would* make
  (cache hits excluded) and warns if that exceeds the remaining budget.
* **429 stops the run cleanly** (no retry loop). 401 (missing/unknown/exhausted key) also stops it.
  404 skips that card. Network errors and 5xx are retried **at most twice** with 2 s → 4 s backoff.
* **Polite rate:** at most 1 request per second.
* Search is documented as keyless. The docs don't say whether it counts toward the quota, so it is
  counted anyway (`count_search_against_budget: true`).

**Phase 1: complete sets** (`scripts/collect_sets.py`). Cost per card depends on the mode:
`prices` = **1 call** (PSA 9 + PSA 10 medians, sale counts, PSA 10 count and PSA total → gem rate;
matches `/api/population`'s gem rate on all 47 cached cards), `prices+population` = 2 (adds the
PSA 1–9 breakdown the EV calculator uses), `full` = 4 (adds individual PSA 9/10 sales). Sets are
chosen cheapest first, which maximises the **number of complete sets** that fit (the analysis
needs set-level variation); when every set fits, every set is taken. A card PokeInvest 404s is
remembered in `catalog_cards` and not paid for again. Common and Uncommon cards are excluded by
default (`collection.exclude_rarities`); per-set counts of excluded cards are written to
`reports/collection_plan.csv`. Plan for 7,000 calls (2026-12-01), `prices` mode, Common/Uncommon
excluded: **all 57 sets, 5,446 cards, 5,399 calls** (5,279 cards excluded). Without the rarity cut:
42 of 57 sets.

Rows written from `/api/prices` hold only the PSA 10 count and total. The EV calculator detects
these partial rows and refuses to compute an EV from them, rather than treating PSA 1–9 as zero.

**Cost of a run** (47-card example universe): first fetch = 47 × 4 = **188** calls
(prices + population + PSA 9 sales + PSA 10 sales). Later weekly runs = 47 × 3 = **141**
(population is still fresh). A 4-week month ≈ 188 + 3 × 141 = **611** calls. In a month with five
weekly runs a card costs 4 + 4 × 3 = 16 calls, so weekly runs fit the 7,000-call budget up to roughly
430 cards; past that, fetch every two weeks. `--history` adds 2 calls per card.

## Setup (once)

```bash
cd psa-premium
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

* `pip install -e .` makes the `psa_premium` package importable from the scripts, tests and notebook.
* To run the notebook, also run `pip install -r requirements-notebook.txt`.
* Paste your API key into `.env` (free key: https://www.pokeinvest.io/data-api/free). `.env` is
  git-ignored. The key is read from `POKEINVEST_API_KEY` and is never written in code.

## Everyday use (data already collected)

Once `data/cards.db` exists, everything below runs offline and costs **no API calls**.

**Every time you open a new terminal**, go to the project and activate the virtual environment:

```bash
cd ~/psa-premium
source .venv/bin/activate
```

Your prompt should now start with `(.venv)`. Then:

```bash
python scripts/search.py "umbreon"
```

Search card names (typos are tolerated). Results are sorted by PSA 10 price, with PSA 9/10 prices,
premium, gem rate, population, and the model's predicted premium for cards in the analysis. Add
`--limit 0` to show every match instead of the top 50.

```bash
python scripts/run_phase2.py
```

All-sets analysis (1,392 cards, 56 sets): writes `reports/phase2/` and prints the tables behind
[RESULTS.md](RESULTS.md).

```bash
python scripts/run_analysis.py
```

v1 analysis (45 cards, 5 sets): rewrites `reports/`. It is pinned to the original cards and date, so
the results never change.

```bash
python -m psa_premium.ev --id pi_47314 --raw 33
```

Grading EV for one card. This needs the card's full PSA 1–10 population, which only the v1 cards
have; see step 4 below.

```bash
pytest
```

Run the tests (no network).

## Troubleshooting

**`ModuleNotFoundError: No module named 'psa_premium'`.** The virtual environment isn't active, so
`python` is a different Python (often conda's, if your prompt shows `(base)`). Run
`source .venv/bin/activate` and check that the prompt shows `(.venv)`. Or skip activating and call
the project's Python directly:

```bash
.venv/bin/python scripts/search.py "umbreon"
```

To see which Python you are using, run `which python`. It should print a path ending in
`psa-premium/.venv/bin/python`.

**`quote>` prompt, `zsh: is a directory`, or `file or directory not found: #`.** zsh doesn't treat
`#` as a comment when commands are typed or pasted, so text after `#` was read as part of the
command. Press **Ctrl+C** to get back to the prompt and paste the command without the comment. To let
pasted `#` comments work, run this once (or add it to `~/.zshrc`):

```bash
setopt interactivecomments
```

**`fc: event not found`.** A stray `r ` or `!` at the start of a line. In zsh, `r` re-runs an earlier
command. Retype the command without it.

**`No database at .../data/cards.db`.** The data hasn't been collected on this machine (`data/` is
not in git). See steps 1–2 below. They cost API calls, so run each with `--dry-run` first.

## How to run each step

Each command has its explanation on the line above it, so any line can be pasted on its own.

```bash
# 1. Card universe for v1 (edit config/sets.yaml first; every entry is marked "# VERIFY")
# How many searches would this make?
python scripts/build_universe.py --dry-run
# Interactive: confirm each match
python scripts/build_universe.py
# Or: take the top match and flag weak ones for review. Writes data/universe.csv
python scripts/build_universe.py --auto

# 2. Fetch v1 data (run weekly to build a time series of snapshots)
# How many calls? Within budget?
python scripts/fetch.py --dry-run
# Writes data/cards.db
python scripts/fetch.py
# Optional: also price history (2 extra calls per card)
python scripts/fetch.py --history

# 2b. Phase 1: every card of complete English sets (config/collection.yaml)
# Plan and cost, no PokeInvest calls
python scripts/collect_sets.py --dry-run --compare-modes
# Probe: 5 cards
python scripts/collect_sets.py --limit 5
# Fetch the planned sets (about 1.5 h at 1 call/s)
python scripts/collect_sets.py
# Full PSA 1-10 population for specific cards, for the EV calculator (1 extra call per card)
python scripts/collect_sets.py --mode prices+population --cards 246684,497675

# 3. Q1 analysis (zero API calls)
# v1 (45 cards, 5 sets): writes reports/*.csv and reports/figures/
python scripts/run_analysis.py
# All sets (1,392 cards, 56 sets): writes reports/phase2/
python scripts/run_phase2.py
# The narrated v1 version
jupyter notebook notebooks/analysis.ipynb

# 3b. Card search (zero API calls): every collected card whose name matches, sorted by PSA 10 price
python scripts/search.py "umbreon"
python scripts/search.py "umbreon vmax" --limit 0

# 4. Q2 grading EV (zero API calls; set config/costs.yaml first!)
python -m psa_premium.ev --id pi_54062 --raw 40
python -m psa_premium.ev --id pi_54062 --raw 40 --condition 1.3 --plot
python -m psa_premium.ev --raw 40 --pop "10=500,9=1200,8=300,7=50" --prices "10=300,9=120"

# Tests (no network)
pytest
```

## Method in one paragraph

For each card, PSA 9 and PSA 10 prices are the **median of individual sales in the last 90 days**,
after dropping lot/bundle/proxy/custom/reprint titles and any sale outside
[median / 3, median × 3]. If a grade has fewer than 5 such sales, PokeInvest's own median is used
instead (when *it* has ≥ 5 sales), and the source is recorded. Otherwise the card is dropped, with
the reason logged. Then `log_premium = ln(PSA10 / PSA9)` is regressed on `ln(gem rate)`,
`ln(PSA 9 price)`, rarity type and set, with **HC3 robust standard errors**. Card age can't sit
alongside set dummies: every card in a set shares a release date, so age is a linear combination
of the set dummies. It is estimated in a separate model without set effects instead.
Diagnostics: residual and Q-Q plots, the 10 largest residuals, and a leave-one-set-out refit.

## Results summary: v1 (45 cards, 5 sets)

> **v1 (45 cards, 5 sets)**, snapshot of 2026-11-29. Full tables in `reports/`. These are the
> original results, kept for comparison. `scripts/run_analysis.py` is pinned to the 47 cards in
> `data/universe.csv` and to data dated on or before 2026-11-29, so it reproduces them byte-for-byte
> even though `data/cards.db` now holds the Phase 1 collection.
>
> **The all-sets results (1,392 cards, 56 sets) are in [RESULTS.md](RESULTS.md).** They find a clear
> negative within-set link between gem rate and premium, which v1 was too small to detect.

**Bottom line:** gem rate and the PSA 10 premium move together in the expected direction
in simple models, but the link **does not survive set controls**. With 45 cards across 5 sets,
the data can't separate "low gem rate" from "which set the card is in".

* Cards in universe: 47; usable after cleaning: 45 (2 dropped for too few PSA 9 / PSA 10 sales,
  see `reports/dropped_cards.csv`)
* Median PSA 10 / PSA 9 ratio: **3.1×** (IQR 2.6× to 3.4×)
* **Gem-rate elasticity (main model, with rarity + set controls): −0.10 (95% CI −1.60 to 1.39).**
  A card with a 10% lower gem rate trades at roughly a 1% higher premium, but the interval is
  so wide that the effect is indistinguishable from zero (p = 0.89).
  * Without set controls the effect is clearer: −0.36 (CI −0.65 to −0.08, p = 0.01) in the
    simple model and −0.45 (CI −0.83 to −0.07, p = 0.02) in the age model, i.e. roughly a 4–5%
    higher premium per 10% lower gem rate.
* R²: simple 0.18 / main 0.37 / age 0.31 (adjusted: 0.16 / 0.21 / 0.20)
* Card age: no detectable effect (−0.015 per month, p = 0.38).
* Leave-one-set-out: coefficient ranges from **−1.23 to +0.22**, **not stable**. It's only
  significant when Stellar Crown is dropped, and the sign flips when Prismatic Evolutions or
  Surging Sparks is dropped. One set is enough to change the conclusion.
* Notable "mispriced-looking" cards (largest residuals): Terapagos ex (Stellar Crown) and
  Salamence ex (Journey Together) trade at higher premiums than the model predicts (4.4× vs 2.5×;
  4.6× vs 3.2×). Briar (Stellar Crown) and Dragapult ex (Prismatic Evolutions) trade lower
  (1.9× vs 2.7×; 2.3× vs 3.3×).
* EV example: grading Terapagos ex (pi_47314) bought raw at its $33.04 market median →
  expected profit **−$2.05**, P(loss) 67%, break-even raw price $30.99, break-even gem rate 34.5%
  (base scenario, with the 0.8 gem-rate haircut). The decision depends on the copy: it's +$6.77
  if the pop report's 40.8% gem rate holds, +$15.59 for an above-average copy. Fees are still
  placeholder values from `config/costs.yaml`.

![premium vs gem rate](reports/figures/log_premium_vs_log_gem_rate.png)

## ⚠️ Population-report bias (read before trusting the EV calculator)

The EV calculator estimates P(grade) from the card's PSA **population report**. That report
**overstates the gem rate a random raw copy will get**. People inspect cards before paying to
grade them and only submit copies they expect to score well; off-center or scratched copies
never get submitted. The population is a curated sample, not a random one.

So by default P(10) is **multiplied by a haircut** (`gem_rate_haircut: 0.8` in `config/costs.yaml`),
and the removed probability is spread over grades 1–9 in proportion to their population shares.
0.8 is a judgment call, not an estimate. The calculator therefore also reports the uncorrected
"pop report as-is" scenario and an "optimistic copy" scenario (`optimistic_gem_multiplier`), and
can plot EV as the gem rate moves ±50% (`--plot`). If the decision flips inside that range, the
honest answer is "it depends on your copy".

The same bias affects Q1: gem rate there means "gem rate among submitted copies".

## Other limitations

* **Small N** (~50 cards, 5 sets): wide intervals, and 5 sets can't pin down set-level effects.
* **Correlation, not causation.** Gem rate isn't randomly assigned; popular cards are graded more,
  which changes both who submits and who buys.
* **One snapshot of a young, hype-driven market.** Re-run weekly and check stability.
* **Fees are placeholders.** All costs in `config/costs.yaml` are marked `# SET ME`.

## Regenerating the per-card tables (not in git)

Two outputs are per-card tables of PokeInvest prices. Publishing them would come close to
republishing PokeInvest's data, so they are git-ignored. Rebuild them locally from `data/cards.db`
(no API calls):

| File | Contents | Regenerate with |
|---|---|---|
| `reports/features.csv` | v1 modelling table: PSA 9/10 prices, sale counts, gem rate (45 cards) | `python scripts/run_analysis.py` |
| `reports/top_residuals.csv` | v1 ten worst-fit cards, with their PSA 9/10 prices | `python scripts/run_analysis.py` |
| `reports/phase2/sample.csv` | Phase 2 modelling table: PokeInvest PSA 9/10 medians, sales, windows, gem rate (1,392 cards) | `python scripts/run_phase2.py` |

`data/cards.db` itself is git-ignored too. It is rebuilt from the cached raw responses in
`data/raw/`, or by re-running `scripts/fetch.py` and `scripts/collect_sets.py`, which costs API calls.

## Project layout

```
config/       settings.yaml (budget, freshness, thresholds), sets.yaml (universe), costs.yaml (fees)
src/psa_premium/
  config.py   paths + YAML loading          budget.py   monthly call counter
  cache.py    dated raw-response cache      client.py   API client (cache → budget → rate limit → request)
  universe.py search matching               db.py       SQLite schema + writers
  fetch.py    per-card fetch loop           features.py cleaning + features
  analysis.py regressions + diagnostics     ev.py       grading EV calculator + CLI
  plots.py    charts (with attribution)    catalog.py  TCGCSV set lists
  collect.py  Phase 1 planning + fetch     scale.py    Phase 2 filters + clustered models
  card_search.py  name search for scripts/search.py (typo-tolerant, model residuals)
scripts/      build_universe.py, fetch.py, collect_sets.py, run_analysis.py (v1), run_phase2.py, search.py
notebooks/    analysis.ipynb
tests/        pytest suite + fixtures/ (no network)
```

Code written with AI assistance (Claude). Research question, data choices, and analysis decisions are my own.

## Attribution

Prices by PokeInvest — https://www.pokeinvest.io. The free API tier requires this credit wherever
the data appears. It is on this README, at the top of the notebook, and in the footer of every
saved chart.

## License

The code and write-up in this repository are released under the [MIT License](LICENSE).
The license does not cover PokeInvest's data: prices and population data remain subject to
[PokeInvest's](https://www.pokeinvest.io) terms, and none of it is stored in this repository.
Set lists come from [TCGCSV](https://tcgcsv.com) (TCGplayer's catalog).
