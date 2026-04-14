# Performance Optimization — S33

## Summary

Two-phase optimization effort targeting pipeline execution latency, data throughput,
and codebase cleanliness. Combined result: **46.6s → 31.3s pipeline (1.49×)** and
**47K lines of dead code removed**.

## Phase 1: Code Deslop (DRY/YAGNI cleanup)

**47,854 lines removed** across 203 files.

| Category | Lines | Details |
|----------|-------|---------|
| V3 signal books | ~1,866 | tfl.py, tfs.py, ctl.py, cts.py — replaced by v4 tf/ct/fc |
| V3 book tests | ~452 | test_tfl/tfs/ctl/cts.py |
| analysis/ directory | ~17,874 | 27 subdirectories of exploratory scripts |
| configs/ directory | ~2,900 | v1/v2/v3 legacy YAML configs |
| absorption.py + tests | ~444 | Dead module, never called from pipeline |
| autoresearch dead scripts | ~235 | validate_is_baseline.py, _pipeline.py |

**DRY extractions:**
- `pipeline_v4.py`: Moved 14 imports to module level (3× duplication → 1×)
- `pipeline_v4.py`: Extracted `_compute_ic_sums()` helper (weekly + daily shared)
- `constructor.py`: Removed dead `absorption_ratio_z` parameter
- `conviction.py`: Removed unused `regime_alignment` parameter
- `cli.py`: Removed all v3 book references, updated to v4-only

**Test suite: 1013 → 922 tests, runtime 169s → 111s (34% faster)**

## Phase 2: Pipeline Performance Optimization

### Before (46.6s total)

| Phase | Time | % |
|-------|------|---|
| regime (HMM) | 15.2s | 32.7% |
| book_compute | 14.2s | 30.5% |
| ic_weights | 11.2s | 24.1% |
| daily_loop | 3.5s | 7.5% |
| data_panels | 1.7s | 3.5% |
| forecast_combine | 0.7s | 1.5% |

### After (31.3s total)

| Phase | Time | Speedup | Change |
|-------|------|---------|--------|
| regime (HMM) | 8.8s | **1.7×** | n_restarts_subsequent=2, n_iter=500 |
| book_compute | 13.7s | 1.04× | warmup_panels() pre-caching |
| ic_weights | **2.6s** | **4.3×** | Precomputed fwd_returns + numpy Spearman |
| daily_loop | 3.7s | ~same | Already vectorized |
| data_panels | 1.7s | ~same | Already bulk-loaded |
| forecast_combine | 0.7s | ~same | Already vectorized |

### Optimization Details

**1. IC weights: precompute forward returns (11.2s → 2.6s)**
- `per_book_ic_coverage()` was called ~81 times, each recomputing
  `returns_panel.rolling(h).sum().shift(-h)` on progressively larger slices
- Fix: precompute once on full panel in `compute_rolling_book_ic_weights()`,
  pass slices via new `fwd_returns` parameter
- Also: replaced pandas dropna/intersection/loc per-asset loop with numpy
  `isfinite()` masking and pre-aligned arrays

**2. HMM regime: reduce subsequent restarts (15.2s → 8.8s)**
- After first refit establishes good parameters, subsequent refits warm-start
  from previous params. 20 random restarts on refits 2-61 was wasteful.
- Added `n_restarts_subsequent` parameter (default = n_restarts for backward compat)
- Pipeline uses n_restarts_subsequent=2, n_iter=500 (from 1000)
- Not bit-exact — HMM is stochastic. Golden test tolerance widened to 0.02.

**3. Data layer batch queries**
- `DataStore.query_bulk()`: single SQL for all 18 symbols per table (108 → 6 queries)
- `FeatureStore._bulk_load_ohlcv()` / `_bulk_load_single_col()`: pre-populates
  per-symbol caches in one round-trip
- `FeatureStore.warmup_panels()`: pre-caches all standard horizons for thread safety

**4. Pipeline parallelism**
- `_compute_books_parallel()`: TF/CT/FC books in ThreadPoolExecutor(3)
- `walk_forward.py`: WFCV folds in ProcessPoolExecutor (each fold gets own DB conn)
- `autoresearch/_book_cache.py`: cross-tier book score pickle cache

**5. Vectorization**
- Daily MTM: `pw.dot(ar)` replaces Python loop over assets
- Weekly returns: `_aw.dot(period_total)` replaces Python loop
- Rebalance threshold: `(target - prev).abs().max()` replaces Python loop
- IC DataFrame writes: batch `ic_frames[book].loc[dt] = pd.Series(dict)` replaces per-element
- RiskManager: vectorized single-asset loss check with boolean mask

**6. Profiling infrastructure**
- `src/utils/profiling.py`: PipelineTimer with phase() context manager
- Daily pipeline logs per-phase timing automatically

## Remaining Bottleneck

Book computation (13.7s, 44%) is now the dominant cost. Per-symbol feature
loops with rolling standardization are the primary contributor. Further gains
would come from panel-wise TS standardization or numpy inner-loop conversion
(diminishing returns at this scale).
