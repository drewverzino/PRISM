# Feedback & Preferences
**Type:** user  **Updated:** 2026-04-07  
**Tags:** #user #feedback #preferences

## Summary
*(Populated from memory migration)*

## Findings

## Cross-references

## From: feedback_preferences.md

## Data source selection

**Use Coin Metrics `CapMVRVCur` for MVRV/NUPL, not BGeometrics.**
**Why:** BGeometrics is BTC-only with a 15 req/day limit; `CapMVRVCur` is free, covers BTC+ETH, no meaningful rate limit. When a conflict arose between docs (which mentioned BGeometrics) and the actual implementation (which used Coin Metrics), surfaced the conflict and user chose Coin Metrics. Docs were updated accordingly.
**How to apply:** If a new on-chain data source is proposed, check whether Coin Metrics Community tier already provides it for free before adding a dependency.

## CoinGlass is optional for now

**Do not block progress on CoinGlass API access.**
**Why:** User explicitly said to skip CoinGlass for now ("is it fine if i don't do coinglass api key for now"). Gate.io public API is the substitute for funding/OI/liq/L/S data.
**How to apply:** CoinGlass fetcher exists as a stub that skips gracefully. Don't prompt user to set up the key unless they ask.

## Don't z-score level-based threshold signals

**Level-based signals (fires when X < threshold) must NOT use z-score normalization.**
**Why:** CTL-2 funding_extreme originally used z_score_normalize, which collapsed to 0 for constant inputs. A funding rate persistently at -50% APR should fire the signal at full strength. Use absolute excess over threshold instead.
**How to apply:** Any new signal with the pattern "fire when metric crosses a fixed level" — use raw thresholding scaled by threshold magnitude, not z-scoring.

## Empty Series contract for component functions

**Signal component functions return truly empty `pd.Series(dtype=float)` when input is empty** — not a NaN-filled series aligned to some other index.
**Why:** Tests assert `signal.empty` for the empty-input guard. The book's blend handles empty components via `.reindex(ref.index).fillna(0)`.
**How to apply:** All `_tfl_*`, `_tfs_*`, `_ctl_*`, `_cts_*` functions: early return `pd.Series(dtype=float)` (no index), not `pd.Series(dtype=float, index=close.index)`.

## Pandas stack deprecation

**Use `.stack().dropna()` not `.stack(dropna=True)`.**
**Why:** pandas 2.x deprecated the `dropna` kwarg in `stack()`. Affects both production code (`validate_forecast`) and test files.
**How to apply:** Any time you write `.stack(dropna=True)`, replace with `.stack().dropna()`.

## Conviction must NOT include forecast magnitude

**The Carver sizing formula already scales weight linearly by forecast. Conviction should NOT also penalize small forecasts.**
**Why:** The original conviction formula `|f|^0.5 x alignment^0.3 x vol_stab^0.2` created weight proportional to forecast^1.5 (quadratic penalty). After regime-weighting, net forecasts are ~0.06 (small by design — weighted average of [-1,+1] signals). With forecast^1.5, positions were 0.05% of NAV — noise. This caused 0/15 CPCV paths positive (Sharpe -5.45).
**How to apply:** Conviction = alignment^0.3 x vol_stab^0.2 only. If meta-labeling is added later, P(success) replaces conviction entirely — it's an independent signal, not a function of the forecast being sized.

## Always check for double cost deduction in validation pipelines

**If returns already include costs, do not add cost_per_period in CPCV/PBO/DSR.**
**Why:** `_run_pipeline()` deducts `turnover x 12bps` per period. CLI handlers were also passing `cost_per_period=0.0012` to `run_cpcv()`, deducting costs twice. This made mean CPCV Sharpe -2.1 instead of +0.9.
**How to apply:** When writing validation wrappers, check whether the input return series already includes transaction costs. If yes, set cost_per_period=0.0.

## Use ASCII only in CLI print statements on Windows

**Windows cp1252 encoding cannot handle unicode characters like arrows, >=, +/-, x.**
**Why:** `UnicodeEncodeError: 'charmap' codec can't encode character` on Windows PowerShell when printing unicode. Affects all `print()` statements in `src/cli.py`.
**How to apply:** Use `->` not `→`, `>=` not `≥`, `+/-` not `±`, `x` not `×` in any CLI output.

## From: feedback_stale_docs.md

On 2026-04-04, discovered that CLAUDE.md listed three sizing fixes as "NOT YET IMPLEMENTED"
when all three (corr-adjusted divisor, target_scale 0.50, CUSUM decay) were already active
in the codebase (commit de13d0f). This led to wasted investigation time.

**Why:** The autoresearch overnight session updated signal code but not the sizing
documentation. The sizing fixes predated the overnight session.

**How to apply:** Before planning implementation of any "remaining fix" listed in
CLAUDE.md, always read the actual source code first. Use `git log -- <file>` to check
when the relevant function was last modified. Trust the code, not the docs.

## From: feedback_extended_period.md

Always run validation commands on the extended period (start=2019-11-01, ~321 weeks).

**Why:** During the deep research remediation session (2026-04-06), we evaluated 4 signal
changes on the 208-week period (start=2022-01-01) and got PBO=0.375 for everything —
including the UNCHANGED baseline. This wasted significant time on false rejections.
The 321-week extended period gives PBO=0.125 (stable, correct). The CLI default has been
fixed to 2019-11-01, but always verify when running validation.

**How to apply:**
- The CLI `_open_store_and_fs` now defaults to `start="2019-11-01"`
- The Tier 1/2/3 autoresearch evaluators use their own start date (2020-01-01, 80% IS)
- When running `validate full`, `validate benchmark`, etc., the default is now correct
- If overriding with `--start`, always use 2019-11-01 or earlier
- PBO needs >250 weekly observations for stable CSCV sub-matrix ranking
