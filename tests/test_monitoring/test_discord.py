"""Tests for Discord webhook client."""
import json
from unittest.mock import patch, MagicMock

import pytest

from src.monitoring.discord import DiscordClient, COLOR_GREEN, COLOR_RED, COLOR_YELLOW, COLOR_BLUE


class TestDiscordClient:
    def test_disabled_when_no_url(self):
        client = DiscordClient(webhook_url=None)
        assert not client.enabled
        assert not client.send_embed("test", "test")

    def test_enabled_with_url(self):
        client = DiscordClient(webhook_url="https://discord.com/api/webhooks/test/test")
        assert client.enabled

    @patch("src.monitoring.discord.httpx.post")
    def test_send_embed_success(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        client = DiscordClient("https://discord.com/api/webhooks/test/test")

        result = client.send_embed("Title", "Description", color=COLOR_GREEN)
        assert result is True

        call_args = mock_post.call_args
        payload = call_args.kwargs["json"] if "json" in call_args.kwargs else call_args[1]["json"]
        assert len(payload["embeds"]) == 1
        assert payload["embeds"][0]["title"] == "Title"

    @patch("src.monitoring.discord.httpx.post")
    def test_send_embed_with_mention(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        client = DiscordClient("https://discord.com/api/webhooks/test/test")

        client.send_embed("Kill", "Switch", mention_everyone=True)

        call_args = mock_post.call_args
        payload = call_args.kwargs["json"] if "json" in call_args.kwargs else call_args[1]["json"]
        assert payload.get("content") == "@everyone"

    @patch("src.monitoring.discord.httpx.post")
    def test_send_regime_change(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        client = DiscordClient("https://discord.com/api/webhooks/test/test")

        result = client.send_regime_change(
            old_regime="Trending", new_regime="Stress",
            nav=21000, drawdown=-0.12, sharpe=0.5,
        )
        assert result is True

    @patch("src.monitoring.discord.httpx.post")
    def test_send_kill_switch_mentions_everyone(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        client = DiscordClient("https://discord.com/api/webhooks/test/test")

        client.send_kill_switch(drawdown=-0.26, nav=15000)

        call_args = mock_post.call_args
        payload = call_args.kwargs["json"] if "json" in call_args.kwargs else call_args[1]["json"]
        assert payload.get("content") == "@everyone"

    @patch("src.monitoring.discord.httpx.post")
    def test_send_rebalance_summary(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        client = DiscordClient("https://discord.com/api/webhooks/test/test")

        summary = {
            "rebalance_date": "2026-04-11",
            "regime_state": "Trending",
            "gross_exposure": 0.85,
            "nav": 21500,
            "weights": {"BTC": 0.25, "ETH": 0.18},
            "trades": {"BTC": 0.03, "ETH": -0.02},
        }
        result = client.send_rebalance_summary(summary)
        assert result is True

    @patch("src.monitoring.discord.httpx.post")
    def test_http_error_returns_false(self, mock_post):
        import httpx
        mock_post.side_effect = httpx.ConnectError("connection refused")
        client = DiscordClient("https://discord.com/api/webhooks/test/test")

        result = client.send_embed("Test", "Test")
        assert result is False
