# PRISM Configuration Versions

Each subdirectory contains a frozen snapshot of the signal book and regime
template files for a specific configuration. The active config is always in
`src/signals/books/` and `src/regime/templates.py`.

## Versions

| Version | Status | PBO | Sharpe (321w) | Q4 SR | Description |
|---------|--------|-----|---------------|-------|-------------|
| v1_original | Baseline | 0.250 | 1.568 | 0.56 | Original 4-5 components per book, fixed weights |
| v2_adaptive_ic | **Active** | **0.125** | 1.239 | 0.69 | Adaptive IC gating, 8 new signals, 2:1 prior weights |

## How to Switch Configs

To revert to v1:
```bash
cp configs/v1_original/books/*.py src/signals/books/
cp configs/v1_original/regime/templates.py src/regime/templates.py
```

To restore v2:
```bash
cp configs/v2_adaptive_ic/books/*.py src/signals/books/
cp configs/v2_adaptive_ic/regime/templates.py src/regime/templates.py
```

## Rules
- NEVER modify frozen config files. They are read-only snapshots.
- The active config is always `src/`. Configs/ is for archival only.
- New configs get a new directory (v3, v4, etc.) with a MANIFEST.md.
