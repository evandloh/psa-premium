# What drives the PSA 10 premium? Results at scale

**Data: Prices by [PokeInvest](https://www.pokeinvest.io). Set lists: [TCGCSV](https://tcgcsv.com) (TCGplayer catalog).**
Snapshot of 2026-12-01 · 1,392 cards · 56 English sets (2017–2026) · reproduce with `python scripts/run_phase2.py` (no API calls).

## Summary

* **Within a set, cards with a higher gem rate carry a smaller PSA 10 premium.** Each
  +10 percentage points of gem rate goes with a PSA 10 / PSA 9 price ratio about **17% lower**
  (95% CI −21% to −13%, standard errors clustered by set). This holds after controlling for set
  and for rarity, as separate additive fixed effects (not rarity × set cells; see [Methods](#4-methods)).
* The estimate is **stable**. It barely moves when any one of the 56 sets is left out (range
  −16% to −18%), when recent sets or subset cards are dropped, or when the sale-count and price-window
  thresholds are loosened. With a separate fixed effect for every rarity × set combination it is
  smaller, −13% (CI −18% to −7%), but still clearly negative. Adding a PSA 9 price control doesn't
  change it, but that check is mechanically tied to the outcome (see the note under the robustness
  table).
* This **reverses the original 45-card conclusion**, which found no effect once sets were controlled
  for. The two results don't contradict each other. The original confidence interval was very wide
  and includes the new estimate. Five sets were too few to separate gem rate from set.
* It is an **association, not a causal effect**. The most important caveat is that people's
  submission choices may shape the gem rate itself (see [Limitations](#limitations)).

## 1. Question

A PSA 10 slab often sells for several times the same card in a PSA 9. The question is what
explains the size of that premium across cards. The hypothesis is that a **lower gem rate**
(PSA 10 count / total PSA-graded) means a 10 is scarcer, so the premium is bigger.

## 2. Data

* **Prices and PSA population: [PokeInvest](https://www.pokeinvest.io)** (`/api/prices`, one call per
  card). For each grading company and grade, PokeInvest reports the median of completed sales, the
  number of sales, and the window those sales cover (90, 180, 365 or 1,095 days; PokeInvest widens the
  window when recent sales are thin). The same response includes the PSA 10 count and the PSA total,
  which give the gem rate. That gem rate matched `/api/population` exactly on all 47 cards checked.
* **Card lists: [TCGCSV](https://tcgcsv.com)**, a free daily mirror of TCGplayer's catalog. It gives
  every card in every set, with collector number and rarity. PokeInvest has no set-listing endpoint
  but accepts TCGplayer product IDs, so no search calls were needed.
* **Scope:** 57 English main expansions and special sets released 2017-02 to 2026-11, with subsets
  (Trainer Gallery, Galarian Gallery, Shiny Vault, Classic Collection) folded into their parent set.
  Common and Uncommon cards were left out before any API call, because almost none trade graded.
  That leaves 5,446 cards; PokeInvest had 5,440 of them. Collected 2026-12-01, using 5,396 API calls.

## 3. Filters and dropout counts

The rules were fixed before the results were looked at:

1. PSA 9 and PSA 10 both have a price.
2. Each has **≥ 5 sales**.
3. Both prices come from a window of **≤ 180 days**.
4. The card has a PSA population (needed for the gem rate).

Sets released less than 6 months before collection (after 2026-06-01) are flagged (†) and tested in
the robustness checks. Each card is counted at the **first** step it fails, so each row adds up.

Of 5,440 collected cards, **1,392 are usable (26%)**. The biggest losses are cards with no PSA 9 or
PSA 10 price at all (2,011) and cards with fewer than 5 sales at either grade (1,798). Delta Reign,
released 3½ weeks before collection, has no usable cards. The 9 cards with no PSA population are
Celebrations' Classic Collection reprints, for which PokeInvest returns no population.

| Set | Released | In set | Common/Unc. excluded | Not on PokeInvest | Collected | No PSA 9/10 price | < 5 sales | Window > 180 d | No PSA pop. | **Usable** |
|---|---|---|---|---|---|---|---|---|---|---|
| Sun & Moon | 2017-02-03 | 163 | 93 | 0 | 70 | 43 | 14 | 0 | 0 | **13** |
| Guardians Rising | 2017-05-05 | 169 | 78 | 0 | 91 | 46 | 33 | 3 | 0 | **9** |
| Burning Shadows | 2017-08-04 | 169 | 78 | 2 | 89 | 34 | 42 | 6 | 0 | **7** |
| Shining Legends | 2017-10-06 | 78 | 48 | 0 | 30 | 8 | 5 | 0 | 0 | **17** |
| Crimson Invasion | 2017-11-03 | 124 | 60 | 0 | 64 | 33 | 27 | 1 | 0 | **3** |
| Ultra Prism | 2018-02-02 | 173 | 89 | 1 | 83 | 37 | 27 | 1 | 0 | **18** |
| Forbidden Light | 2018-05-04 | 146 | 69 | 0 | 77 | 44 | 24 | 1 | 0 | **8** |
| Celestial Storm | 2018-08-03 | 183 | 102 | 0 | 81 | 37 | 32 | 4 | 0 | **8** |
| Dragon Majesty | 2018-09-07 | 78 | 46 | 0 | 32 | 9 | 12 | 1 | 0 | **10** |
| Lost Thunder | 2018-11-02 | 236 | 115 | 0 | 121 | 61 | 42 | 4 | 0 | **14** |
| Team Up | 2019-02-01 | 196 | 93 | 0 | 103 | 46 | 29 | 2 | 0 | **26** |
| Detective Pikachu | 2019-04-05 | 18 | 8 | 0 | 10 | 3 | 4 | 0 | 0 | **3** |
| Unbroken Bonds | 2019-05-03 | 234 | 115 | 0 | 119 | 64 | 26 | 4 | 0 | **25** |
| Unified Minds | 2019-08-02 | 258 | 137 | 1 | 120 | 58 | 32 | 3 | 0 | **27** |
| Hidden Fates | 2019-08-23 | 163 | 35 | 0 | 128 | 95 | 18 | 0 | 0 | **15** |
| Cosmic Eclipse | 2019-11-01 | 271 | 133 | 0 | 138 | 57 | 30 | 4 | 0 | **47** |
| Sword & Shield | 2020-02-07 | 216 | 116 | 0 | 100 | 65 | 19 | 10 | 0 | **6** |
| Rebel Clash | 2020-05-01 | 209 | 101 | 0 | 108 | 52 | 48 | 5 | 0 | **3** |
| Darkness Ablaze | 2020-08-14 | 201 | 103 | 0 | 98 | 44 | 36 | 6 | 0 | **12** |
| Champion's Path | 2020-09-25 | 80 | 44 | 0 | 36 | 13 | 9 | 3 | 0 | **11** |
| Vivid Voltage | 2020-11-13 | 203 | 90 | 0 | 113 | 28 | 54 | 4 | 0 | **27** |
| Shining Fates | 2021-02-19 | 195 | 31 | 1 | 163 | 132 | 23 | 2 | 0 | **6** |
| Battle Styles | 2021-03-19 | 183 | 87 | 0 | 96 | 38 | 42 | 3 | 0 | **13** |
| Chilling Reign | 2021-06-18 | 233 | 89 | 0 | 144 | 45 | 69 | 9 | 0 | **21** |
| Evolving Skies | 2021-08-27 | 237 | 93 | 0 | 144 | 32 | 56 | 8 | 0 | **48** |
| Celebrations | 2021-10-08 | 50 | 0 | 0 | 50 | 7 | 3 | 0 | 9 | **31** |
| Fusion Strike | 2021-11-12 | 284 | 172 | 0 | 112 | 39 | 41 | 12 | 0 | **20** |
| Brilliant Stars | 2022-02-25 | 216 | 88 | 0 | 128 | 55 | 42 | 4 | 0 | **27** |
| Astral Radiance | 2022-05-27 | 246 | 87 | 0 | 159 | 71 | 63 | 8 | 0 | **17** |
| Pokémon GO | 2022-07-01 | 88 | 42 | 0 | 46 | 5 | 21 | 5 | 0 | **15** |
| Lost Origin | 2022-09-09 | 247 | 99 | 1 | 147 | 75 | 44 | 12 | 0 | **16** |
| Silver Tempest | 2022-11-11 | 245 | 109 | 0 | 136 | 66 | 39 | 11 | 0 | **20** |
| Crown Zenith | 2023-01-20 | 230 | 71 | 0 | 159 | 84 | 32 | 9 | 0 | **34** |
| Scarlet & Violet | 2023-03-31 | 258 | 165 | 0 | 93 | 32 | 28 | 6 | 0 | **27** |
| Paldea Evolved | 2023-06-09 | 279 | 151 | 0 | 128 | 28 | 50 | 6 | 0 | **44** |
| Obsidian Flames | 2023-08-11 | 230 | 166 | 0 | 64 | 10 | 29 | 4 | 0 | **21** |
| Scarlet & Violet 151 | 2023-09-22 | 207 | 128 | 0 | 79 | 40 | 14 | 1 | 0 | **24** |
| Paradox Rift | 2023-11-03 | 266 | 135 | 0 | 131 | 23 | 62 | 7 | 0 | **39** |
| Paldean Fates | 2024-01-26 | 245 | 65 | 0 | 180 | 28 | 97 | 21 | 0 | **34** |
| Temporal Forces | 2024-03-22 | 218 | 126 | 0 | 92 | 9 | 50 | 5 | 0 | **28** |
| Twilight Masquerade | 2024-05-24 | 226 | 131 | 0 | 95 | 10 | 52 | 5 | 0 | **28** |
| Shrouded Fable | 2024-08-02 | 107 | 56 | 0 | 51 | 6 | 21 | 5 | 0 | **19** |
| Stellar Crown | 2024-09-13 | 175 | 110 | 0 | 65 | 5 | 29 | 6 | 0 | **25** |
| Surging Sparks | 2024-11-08 | 252 | 149 | 0 | 103 | 10 | 40 | 3 | 0 | **50** |
| Prismatic Evolutions | 2025-01-17 | 180 | 79 | 0 | 101 | 7 | 36 | 3 | 0 | **55** |
| Journey Together | 2025-03-28 | 190 | 127 | 0 | 63 | 14 | 17 | 0 | 0 | **32** |
| Destined Rivals | 2025-05-30 | 244 | 147 | 0 | 97 | 8 | 30 | 3 | 0 | **56** |
| Black Bolt | 2025-07-18 | 172 | 70 | 0 | 102 | 13 | 45 | 3 | 0 | **41** |
| White Flare | 2025-07-18 | 173 | 70 | 0 | 103 | 13 | 40 | 5 | 0 | **45** |
| Mega Evolution | 2025-09-26 | 188 | 110 | 0 | 78 | 7 | 13 | 1 | 0 | **57** |
| Phantasmal Flames | 2025-11-14 | 130 | 74 | 0 | 56 | 7 | 10 | 1 | 0 | **38** |
| Ascended Heroes | 2026-01-30 | 295 | 153 | 0 | 142 | 30 | 37 | 0 | 0 | **75** |
| Perfect Order | 2026-03-27 | 124 | 68 | 0 | 56 | 8 | 14 | 0 | 0 | **34** |
| Chaos Rising | 2026-05-22 | 122 | 64 | 0 | 58 | 14 | 17 | 0 | 0 | **27** |
| Pitch Black † | 2026-07-17 | 120 | 63 | 0 | 57 | 33 | 17 | 0 | 0 | **7** |
| 30th Celebration † | 2026-09-16 | 161 | 68 | 0 | 93 | 74 | 10 | 0 | 0 | **9** |
| Delta Reign † | 2026-11-06 | 141 | 83 | 0 | 58 | 56 | 2 | 0 | 0 | **0** |
| **TOTAL** |  | **10,725** | **5,279** | **6** | **5,440** | **2,011** | **1,798** | **230** | **9** | **1,392** |

† released < 6 months before collection (after 2026-06-01).

Machine-readable: [`reports/phase2/dropout_by_set.csv`](reports/phase2/dropout_by_set.csv). Collection-stage
counts: [`reports/collection_plan.csv`](reports/collection_plan.csv).

## 4. Methods

**Main model** (OLS, one row per card):

    ln(PSA 10 price / PSA 9 price) = β · gem rate (pp) + rarity fixed effects + set fixed effects + ε

* **Gem rate in percentage points** gives a direct reading: +10 pp multiplies the premium ratio by
  exp(10β).
* **Set fixed effects** absorb everything shared by a set: age, hype, print run, pull rates, the
  typical submission pool. β therefore compares cards **within** the same set.
* **Rarity fixed effects** use the TCGplayer rarity (Ultra Rare is the reference level). Levels with
  fewer than 3 cards are merged into "Other".
* **The fixed effects are additive, not interacted.** The model has one intercept shift per set and
  one per rarity (`C(rarity) + C(set)`), not a separate intercept for each rarity × set combination.
  So it assumes, for example, that Special Illustration Rares carry the same premium gap relative to
  Ultra Rares in every set. β is identified from gem-rate differences within sets, *after* removing
  an average rarity effect; it is not estimated only from cards that share both set and rarity.
  A robustness row fits the interacted version, with one fixed effect per rarity × set cell (below).
* **Standard errors clustered by set** (56 clusters) are the main ones. Cards in one set share
  shocks (a hyped release, a grading cohort), so their errors are correlated. HC3 standard errors are
  shown alongside. The clustered SE (0.0023) is about twice the HC3 SE (0.0012), so within-set
  correlation matters, but the conclusion is the same under either. Because set fixed effects and set
  clusters are used together, the cluster covariance has rank ≤ 55, which rules out a model-wide
  joint F-test. Single-coefficient tests, which are all that is reported here, are unaffected.
* **Prices** are PokeInvest's medians for every card. Phase 1 did not fetch individual sales, so these
  medians were not re-cleaned with this project's own title and outlier filters. That is one reason
  the 45-card comparison is not exact.

## 5. Results

### Main model

| | Estimate |
|---|---|
| β (gem rate, per pp) | **−0.0187** |
| SE clustered by set (56) | 0.0023 · 95% CI −0.0233 to −0.0141 · p = 6×10⁻¹¹ |
| SE HC3 | 0.0012 · p < 10⁻¹⁵ |
| Effect of +10 pp gem rate | **premium ratio −17.1%** (95% CI −20.8% to −13.1%) |
| N cards / sets / R² | 1,392 / 56 / 0.66 |

**In plain terms:** take two cards from the same set, after adjusting for the average premium of
their rarity, with gem rates of 40% and 50%. If the first trades at a 2.0× PSA 10 premium, the
second is predicted at about **1.66×**.
Within a set, gem rate typically varies by ±11 pp (one standard deviation), which corresponds to a
premium difference of about 19%. Across the whole sample the median premium is **3.6×**
(interquartile range 2.7× to 5.3×), and gem rates run from 2% to 91% (median 44%).

### Robustness (one row per specification)

| Specification | β per pp (cluster SE) | Effect of +10 pp (95% CI) | N | Sets |
|---|---|---|---|---|
| **Main** | **−0.0187 (0.0023)** | **−17.1% (−20.8% to −13.1%)** | 1,392 | 56 |
| Without sets released < 6 months before collection (Pitch Black, 30th Celebration) | −0.0189 (0.0023) | −17.2% (−20.9% to −13.2%) | 1,376 | 54 |
| Without subset cards (Shiny Vault, Trainer / Galarian Gallery) | −0.0171 (0.0023) | −15.7% (−19.6% to −11.7%) | 1,358 | 56 |
| Looser filters (≥ 3 sales, windows ≤ 365 days) | −0.0150 (0.0020) | −14.0% (−17.4% to −10.4%) | 2,624 | 57 |
| Main + ln(PSA 9 price) control ‡ | −0.0195 (0.0025) | −17.7% (−21.7% to −13.6%) | 1,392 | 56 |
| Rarity × set (interacted) FE, singleton cells dropped § | −0.0139 (0.0031) | −13.0% (−18.3% to −7.3%) | 1,351 | 56 |
| Rarity FE only (no set FE) | −0.0197 (0.0018) | −17.9% (−20.8% to −14.9%) | 1,392 | 56 |
| No fixed effects | −0.0207 (0.0019) | −18.7% (−21.7% to −15.6%) | 1,392 | 56 |
| Leave-one-set-out, 56 folds | −0.0196 to −0.0176 | range −17.8% to −16.1% | 1,317–1,389 | 55 |
| *Elasticity comparison (log-log + ln PSA 9 price, as in the original):* | | | | |
| Original spec on the Phase 2 sample ‡ | elasticity −0.72 (0.10) | 10% lower gem rate → premium +7.8% (+5.6% to +10.2%) | 1,392 | 56 |
| **Original result:** 45 cards / 5 sets, 2026-11-29 (HC3 only) ‡ | elasticity −0.10 (0.76) | 10% lower gem rate → +1.1% (−13.6% to +18.3%), p = 0.89 | 45 | 5 |

§ **Interacted rarity × set fixed effects.** Here β comes only from gem-rate differences between
cards that share both set and rarity (e.g. two Special Illustration Rares from the same set). The
main sample has 204 rarity × set cells:

| Cards in cell | Cells | Cards |
|---|---|---|
| 1 | 41 | 41 |
| 2 | 23 | 46 |
| 3–4 | 30 | 102 |
| 5+ | 110 | 1,203 |
| **Total** | **204** | **1,392** |

**64 cells have only 1–2 cards** (87 cards). The 41 single-card cells are dropped before fitting: a
lone card is fit exactly by its own dummy, so it carries no information about β (β is identical with
or without them; checked), and it would make HC3 undefined. Each 2-card cell adds just one
within-cell comparison. Most of the identifying variation comes from the 110 cells with 5+ cards.
The effect is smaller than in the main model (−13.0% vs −17.1%), but still clearly negative
(p = 5×10⁻⁵, clustered). So part of the additive estimate comes from comparing cards of *different*
rarities within a set, beyond the average rarity gap, but most of the link holds among cards that
share both set and rarity. Source: [`reports/phase2/rarity_set_cells.csv`](reports/phase2/rarity_set_cells.csv).

‡ **Read these rows cautiously: ln(PSA 9 price) appears on both sides.** The outcome is
ln(PSA 10) − ln(PSA 9), so any noise in the PSA 9 median moves the outcome down and the control up
by the same amount. That builds in a negative relationship between the control and the outcome, and
the control's coefficient (and R²) reflect that, not only a real price-level effect. It can also
shift β if gem rate is correlated with the PSA 9 price. The gem-rate estimate barely changes
(−17.7% vs −17.1%), which is reassuring, but this row is weak evidence and not an independent test.
The same applies to the two elasticity rows, which use the original specification with ln(PSA 9
price).

Full table: [`reports/phase2/robustness.csv`](reports/phase2/robustness.csv). Leave-one-set-out:
the same sign in 56/56 folds and p < 0.05 in 56/56. The largest moves come from dropping Black Bolt
(−0.0176) and Destined Rivals (−0.0196).

![Premium vs gem rate by era](reports/phase2/figures/phase2_log_premium_vs_gem_rate.png)

![Leave-one-set-out](reports/phase2/figures/phase2_leave_one_set_out.png)

![Distribution of premiums](reports/phase2/figures/phase2_premium_hist.png)

## 6. What holds up, and what doesn't

**Holds up**

* **The within-set relationship.** It is negative, sizeable and precisely estimated, and it survives
  every check above. No single set drives it: across all 56 leave-one-out folds it moves by only about
  ±1 pp of effect.
* **It holds within rarity × set cells.** With a separate intercept for every rarity in every set,
  the effect shrinks to −13.0% (CI −18.3% to −7.3%) but stays clearly negative.
* **It isn't just an era or set story.** Removing set and rarity controls changes the estimate only
  from −18.7% to −17.1%. So the link appears both between sets and within them.
* **It isn't the thresholds.** Loosening to ≥ 3 sales and ≤ 365-day windows nearly doubles N and
  shrinks the effect to −14%. A smaller effect is what you'd expect when staler, noisier prices are
  let in (attenuation), and it is the same direction and still clearly non-zero.

**Does not hold up, or isn't established**

* **The original "no effect after set controls" finding.** It came from 45 cards in 5 sets. Its
  interval (elasticity −1.60 to +1.39) was wide enough to include almost anything, including the
  −0.72 estimated here. It was too little data, not evidence of no effect.
* **A causal reading.** The data show that low-gem-rate cards carry high premiums. They do not show
  that scarcity of 10s *causes* the premium. Submission behaviour could produce the same pattern in
  reverse: when a card's PSA 10 is worth far more than its 9, people submit more marginal copies
  hoping for a 10. That pushes its gem rate down, and the arrow runs from premium to gem rate.
* **Comparisons across eras.** The scatter shows Mega Evolution cards bunched at high gem rates
  (median 64% vs 35% for Scarlet & Violet). This is partly early-submission selection (below). Set
  fixed effects keep that from biasing β, but era-level gem rates should not be read as differences
  in card quality. Whether the slope itself differs by era was not tested.

## 7. Limitations

* **Liquid cards only.** Only 26% of collected cards pass the filters, and the rest are excluded for
  thin trading. The result describes cards that trade often in both PSA 9 and PSA 10, mostly Ultra
  Rare, Illustration Rare and Special Illustration Rare. It says nothing about bulk rares or cards
  that rarely sell graded.
* **The subset price gap.** PokeInvest has no graded prices for most subset cards that clearly do
  trade graded. Among cards with ≥ 100 PSA-graded copies, the share with no PSA price is 94% for
  Shiny Vault, 80% for Trainer Gallery and 64% for Galarian Gallery, against 2.5% for main-set cards.
  This looks like a coverage problem at PokeInvest (for example, Hisuian Zoroark VSTAR GG56 has
  11,284 PSA-graded copies and no graded price), not a lack of trading. Only 34 subset cards made it
  into the sample. Hidden Fates, Shining Fates, Crown Zenith and the Trainer Gallery sets are
  represented mostly by their main-set cards. Dropping subset cards entirely changes the estimate
  only from −17.1% to −15.7%.
* **Selection bias in PSA population data.** The gem rate comes from copies people *chose* to submit,
  and people submit the copies they expect to grade well. Population gem rates therefore overstate
  the chance that a typical raw copy gets a 10, which matters for the EV calculator. This is worse
  early in a set's life, when submissions are hand-picked from fresh packs: Delta Reign showed a 77%
  gem rate on its first 221 grades. Set fixed effects absorb a set-wide bias, but not differences in
  how selectively individual cards within a set are submitted.
* **Prices are medians of completed sales.** Unsold listings, private deals and best-offer discounts
  aren't seen, and the PSA 9 and PSA 10 medians can come from different windows (90 vs 180 days).
* **One snapshot.** Prices and populations are from 2026-12-01. Repeated snapshots would show whether
  the relationship is stable over time.
* **The rarity labels are TCGplayer's**, which name rarities differently across eras (e.g. "Secret
  Rare" vs "Hyper Rare"). Rarity fixed effects handle this within the model, but the labels are not a
  single consistent scale.

## Reproducing

```bash
python scripts/collect_sets.py --dry-run
python scripts/run_phase2.py
pytest
```

The first command shows the Phase 1 collection plan without making calls (`data/cards.db` is not in
git, so it has to be collected on a new machine). The second rebuilds this report's tables and
figures with no API calls.

The original 45-card results in `reports/` (coefficients, model comparison, figures) are left
unchanged for comparison. Phase 2 writes only to `reports/phase2/`.

*Prices by PokeInvest — https://www.pokeinvest.io*
