#!/bin/zsh
# PRISM daily: refresh last week of data, then log monitor status.
# Install:  crontab -e  →  10 18 * * * "<repo>/scripts/scheduled/mac_daily.sh"
cd "/Users/amv10802/Documents/Documents - Drews MacBook/PRISM" || exit 1
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
START=$(date -v-8d +%Y-%m-%d)
END=$(date +%Y-%m-%d)
for s in yfinance gate coinmetrics deribit alternative commodities; do
  uv run python -m src data backfill --source "$s" \
    --symbols BTC ETH SOL AVAX LINK XRP DOT DOGE LTC ADA BCH UNI NEAR RUNE ICP AAVE FIL INJ \
    --start "$START" --end "$END" >> logs/scheduled_daily.log 2>&1
done
uv run python -m src live status >> logs/scheduled_daily.log 2>&1
