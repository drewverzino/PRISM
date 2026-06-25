#!/bin/zsh
# PRISM weekly rebalance (Fridays, after the 16:00-18:00 ET rebalance window).
# Install:  crontab -e  →  30 18 * * 5 "<repo>/scripts/scheduled/mac_weekly.sh"
cd "/Users/amv10802/Documents/Documents - Drews MacBook/PRISM" || exit 1
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
uv run python -m src live compute-rebalance >> logs/scheduled_weekly.log 2>&1
