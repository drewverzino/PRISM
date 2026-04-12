"""Discord webhook client for PRISM monitoring alerts.

Sends rich embed messages to a Discord channel via webhook URL.
Supports deduplication via alert keys stored in MonitorStore.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import httpx

log = logging.getLogger(__name__)

# Embed colors (decimal RGB)
COLOR_GREEN = 0x2ECC71
COLOR_YELLOW = 0xF1C40F
COLOR_RED = 0xE74C3C
COLOR_BLUE = 0x3498DB

_STATUS_COLORS = {
    "GREEN": COLOR_GREEN,
    "YELLOW": COLOR_YELLOW,
    "RED": COLOR_RED,
}


class DiscordClient:
    """Send rich-embed webhook messages to Discord.

    Parameters
    ----------
    webhook_url:
        Discord webhook URL. If None, all sends are no-ops (logged as debug).
    """

    def __init__(self, webhook_url: Optional[str] = None) -> None:
        self._url = webhook_url

    @property
    def enabled(self) -> bool:
        return self._url is not None

    def send_embed(
        self,
        title: str,
        description: str,
        color: int = COLOR_BLUE,
        fields: Optional[list[dict]] = None,
        mention_everyone: bool = False,
    ) -> bool:
        """Send a single embed message. Returns True if sent successfully."""
        if not self._url:
            log.debug("Discord webhook not configured — skipping send")
            return False

        embed = {
            "title": title,
            "description": description,
            "color": color,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if fields:
            embed["fields"] = fields

        payload: dict = {"embeds": [embed]}
        if mention_everyone:
            payload["content"] = "@everyone"

        try:
            resp = httpx.post(self._url, json=payload, timeout=10.0)
            if resp.status_code == 204:
                log.info("Discord alert sent: %s", title)
                return True
            log.warning(
                "Discord webhook returned %d: %s", resp.status_code, resp.text[:200]
            )
            return False
        except httpx.HTTPError as exc:
            log.error("Discord webhook failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Pre-built alert types
    # ------------------------------------------------------------------

    def send_regime_change(
        self,
        old_regime: str,
        new_regime: str,
        nav: Optional[float] = None,
        drawdown: Optional[float] = None,
        sharpe: Optional[float] = None,
        book_weights: Optional[dict] = None,
    ) -> bool:
        """Alert on regime state transition."""
        desc_lines = [f"**{old_regime}** → **{new_regime}**"]
        fields = []

        if book_weights:
            bw = " | ".join(f"{k} {v:.2f}" for k, v in book_weights.items())
            fields.append({"name": "Book Weights", "value": bw, "inline": False})

        if nav is not None:
            fields.append({"name": "NAV", "value": f"${nav:,.0f}", "inline": True})
        if drawdown is not None:
            fields.append({"name": "Drawdown", "value": f"{drawdown:.1%}", "inline": True})
        if sharpe is not None:
            fields.append({"name": "13w Sharpe", "value": f"{sharpe:.3f}", "inline": True})

        return self.send_embed(
            title="Regime Change",
            description="\n".join(desc_lines),
            color=COLOR_BLUE,
            fields=fields,
        )

    def send_drawdown_warning(
        self, drawdown: float, nav: float, threshold: float
    ) -> bool:
        """Alert on drawdown crossing warning threshold."""
        return self.send_embed(
            title="Drawdown Warning",
            description=(
                f"Drawdown **{drawdown:.1%}** crossed warning threshold "
                f"({threshold:.1%}).\nNAV: **${nav:,.0f}**"
            ),
            color=COLOR_YELLOW,
        )

    def send_kill_switch(self, drawdown: float, nav: float) -> bool:
        """Alert on kill switch activation. Mentions @everyone."""
        return self.send_embed(
            title="KILL SWITCH ACTIVE",
            description=(
                f"Drawdown **{drawdown:.1%}** has breached the kill switch threshold.\n"
                f"NAV: **${nav:,.0f}**\n\n"
                "**LIQUIDATE ALL POSITIONS IMMEDIATELY.**"
            ),
            color=COLOR_RED,
            mention_everyone=True,
        )

    def send_rebalance_summary(self, summary: dict) -> bool:
        """Post-rebalance summary with positions and trades."""
        regime = summary.get("regime_state", "Unknown")
        gross = summary.get("gross_exposure", 0)
        nav = summary.get("nav", 0)

        fields = []
        weights = summary.get("weights", {})
        trades = summary.get("trades", {})

        for sym in sorted(weights.keys()):
            w = weights[sym]
            t = trades.get(sym, 0)
            direction = "LONG" if w > 0 else "SHORT" if w < 0 else "FLAT"
            trade_str = f"{t:+.3f}" if t != 0 else "—"
            fields.append({
                "name": sym,
                "value": f"{direction} {abs(w):.1%} (trade: {trade_str})",
                "inline": True,
            })

        return self.send_embed(
            title=f"Weekly Rebalance — {summary.get('rebalance_date', '?')}",
            description=(
                f"Regime: **{regime}** | Gross: **{gross:.1%}** | "
                f"NAV: **${nav:,.0f}**"
            ),
            color=COLOR_GREEN,
            fields=fields,
        )

    def send_data_stale(self, stale_sources: list[dict]) -> bool:
        """Alert on stale data sources."""
        lines = [f"- {s['source']}: last data {s['last_date']} ({s['days']}d ago)"
                 for s in stale_sources]
        return self.send_embed(
            title="Data Freshness Warning",
            description="\n".join(lines),
            color=COLOR_YELLOW,
        )

    def send_sharpe_warning(self, sharpe: float) -> bool:
        """Alert on negative rolling Sharpe."""
        return self.send_embed(
            title="Rolling Sharpe Warning",
            description=f"13-week rolling Sharpe has turned negative: **{sharpe:.3f}**",
            color=COLOR_YELLOW,
        )

    def send_recovery(self, old_status: str, new_status: str, nav: float) -> bool:
        """Alert on status improvement."""
        return self.send_embed(
            title="Status Recovery",
            description=(
                f"Overall status improved: **{old_status}** → **{new_status}**\n"
                f"NAV: **${nav:,.0f}**"
            ),
            color=COLOR_GREEN,
        )
