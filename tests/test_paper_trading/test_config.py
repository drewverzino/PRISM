"""Tests for PaperTradingConfig loader."""
from __future__ import annotations

import pytest
from src.paper_trading.config import load_config, PaperTradingConfig


def test_load_config_defaults_when_no_file(tmp_path):
    cfg = load_config(tmp_path / "nope.yaml")
    assert cfg.starting_nav == 20000.0
    assert cfg.symbols == ["BTC", "ETH", "SOL", "AVAX", "LINK"]
    assert cfg.rebalance_day == 4
    assert cfg.risk.kill_switch_max_dd == -0.25
    assert cfg.risk.alert_weekly_loss_threshold == pytest.approx(-0.1174, abs=1e-4)


def test_load_config_from_yaml(tmp_path):
    yaml_content = """\
paper_trading:
  starting_nav: 15000
  symbols: [BTC, ETH]
  rebalance_day_num: 4
risk:
  kill_switch_max_dd: -0.20
  alert_rolling_sharpe_below: 0.0
  alert_weekly_loss_threshold: -0.1174
  alert_drawdown_warn: -0.15
"""
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml_content)
    cfg = load_config(p)
    assert cfg.starting_nav == 15000.0
    assert cfg.symbols == ["BTC", "ETH"]
    assert cfg.risk.kill_switch_max_dd == pytest.approx(-0.20)


def test_load_project_config_file():
    """The bundled config/paper_trading_config.yaml parses without errors."""
    cfg = load_config()
    assert isinstance(cfg, PaperTradingConfig)
    assert cfg.starting_nav > 0
    assert len(cfg.symbols) >= 1
