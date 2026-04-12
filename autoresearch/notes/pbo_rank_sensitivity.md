# S30 Track 4 — PBO Rank-Sensitivity Diagnostic
**Purpose.** Understand why the v5 default (cusum=0.05, mi=14) has PBO 0.75 while
the S29 candidate (cusum=0.06, mi=14) has PBO 0.375, despite the candidate having
HIGHER CPCV std (0.417 vs 0.215).

**Method.** Replay the 8 CSCV partitions (from `src/validation/pbo.py` with seed 42)
and compare per-partition overfit decisions.

## CPCV Path Sharpes (15 paths per config)

| path | v5 default (0.05, 14) | s29 candidate (0.06, 14) |
|------|------------------------|---------------------------|
| 0 | 1.7566 | 2.0201 |
| 1 | 2.0011 | 2.5800 |
| 2 | 1.6076 | 1.4534 |
| 3 | 1.4637 | 2.0195 |
| 4 | 1.5194 | 1.4923 |
| 5 | 1.6140 | 2.0322 |
| 6 | 1.3972 | 1.2408 |
| 7 | 1.2865 | 1.7045 |
| 8 | 1.3022 | 1.2469 |
| 9 | 1.5158 | 1.5577 |
| 10 | 1.3943 | 2.0589 |
| 11 | 1.4234 | 1.5839 |
| 12 | 1.2395 | 1.3336 |
| 13 | 1.2459 | 0.9108 |
| 14 | 1.1437 | 1.3379 |
| **mean** | **1.4607** | **1.6382** |
| **std**  | **0.2148** | **0.4166** |
| **PBO**  | **0.7500** | **0.3750** |

## Per-Partition Decomposition

### v5_default_0.05_14 (PBO = 0.7500)

| sub | is_best_path | is_best_sharpe | oos_mapped | oos_sharpe | oos_rank | logit | overfit |
|-----|--------------|-----------------|------------|------------|----------|-------|---------|
| 0 | 0 | 1.7566 | 12 | 1.2395 | 0/6 | -4.5951 | True |
| 1 | 0 | 1.7566 | 5 | 1.6140 | 5/6 | 1.6094 | False |
| 2 | 1 | 2.0011 | 13 | 1.2459 | 2/6 | -0.6931 | True |
| 3 | 0 | 1.7566 | 4 | 1.5194 | 4/6 | 0.6931 | False |
| 4 | 0 | 1.7566 | 10 | 1.3943 | 1/6 | -1.6094 | True |
| 5 | 2 | 1.6076 | 7 | 1.2865 | 1/6 | -1.6094 | True |
| 6 | 1 | 2.0011 | 8 | 1.3022 | 2/6 | -0.6931 | True |
| 7 | 1 | 2.0011 | 10 | 1.3943 | 2/6 | -0.6931 | True |

### s29_candidate_0.06_14 (PBO = 0.3750)

| sub | is_best_path | is_best_sharpe | oos_mapped | oos_sharpe | oos_rank | logit | overfit |
|-----|--------------|-----------------|------------|------------|----------|-------|---------|
| 0 | 0 | 2.0201 | 12 | 1.3336 | 1/6 | -1.6094 | True |
| 1 | 0 | 2.0201 | 5 | 2.0322 | 4/6 | 0.6931 | False |
| 2 | 1 | 2.5800 | 13 | 0.9108 | 0/6 | -4.5951 | True |
| 3 | 10 | 2.0589 | 1 | 2.5800 | 6/6 | 4.5951 | False |
| 4 | 0 | 2.0201 | 10 | 2.0589 | 5/6 | 1.6094 | False |
| 5 | 10 | 2.0589 | 0 | 2.0201 | 5/6 | 1.6094 | False |
| 6 | 1 | 2.5800 | 8 | 1.2469 | 1/6 | -1.6094 | True |
| 7 | 1 | 2.5800 | 10 | 2.0589 | 6/6 | 4.5951 | False |

## Divergent Partitions

Partitions where the two configs disagree on the overfit decision:

| sub | default overfit? | candidate overfit? | divergent? |
|-----|------------------|---------------------|------------|
| 0 | True | True | no |
| 1 | False | False | no |
| 2 | True | True | no |
| 3 | False | False | no |
| 4 | True | False | **YES** |
| 5 | True | False | **YES** |
| 6 | True | True | no |
| 7 | True | False | **YES** |

**Divergent count**: 3/8 partitions.

## Interpretation

PBO depends on how often the top-ranked IS path maps to a poor OOS rank. The candidate has wider variance but that variance is **more monotonic** — top-ranked IS paths tend to stay top-ranked OOS. The v5 default has a tighter distribution but the TOP is actually brittle: the top-ranked path within a 7-path sub-sample is surprisingly often below the OOS median.

**Not a bug in the PBO implementation.** The math is standard CSCV. The sensitivity to rank structure is inherent. What Track 1 achieved — raising the stress CUSUM threshold — successfully de-correlates paths a bit without increasing variance to catastrophic levels, which is why E2 maintains PBO = 0.375 matched to the S29 candidate.
