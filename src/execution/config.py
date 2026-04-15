"""Load and validate execution configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "execution_config.yaml"


@dataclass(frozen=True)
class TwapConfig:
    n_slices: int = 5
    window_minutes: int = 30
    limit_offset_bps: int = 5
    market_fallback: bool = True


@dataclass(frozen=True)
class ReconciliationConfig:
    interval_minutes: int = 5
    warn_threshold_pct: float = 0.5
    alert_threshold_pct: float = 2.0
    portfolio_alert_pct: float = 5.0


@dataclass(frozen=True)
class SafetyConfig:
    max_single_trade_usd: float = 5000.0
    max_total_exposure_usd: float = 25000.0
    kill_switch_auto_close: bool = True
    require_confirmation: bool = False


@dataclass(frozen=True)
class RetryConfig:
    max_attempts: int = 3
    backoff_seconds: tuple[float, ...] = (5.0, 15.0, 45.0)
    halt_on_repeated_failure: bool = True


@dataclass(frozen=True)
class VenueCredentials:
    enabled: bool = True
    api_key: str = ""
    api_secret: str = ""
    ws_url: str = ""
    rest_url: str = ""


@dataclass(frozen=True)
class ExecutionConfig:
    mode: str = "shadow"
    twap: TwapConfig = field(default_factory=TwapConfig)
    reconciliation: ReconciliationConfig = field(default_factory=ReconciliationConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    coinbase: VenueCredentials = field(default_factory=VenueCredentials)
    kraken: VenueCredentials = field(default_factory=VenueCredentials)


def load_execution_config(path: Path | None = None) -> ExecutionConfig:
    path = path or _DEFAULT_CONFIG_PATH
    if not path.exists():
        return ExecutionConfig()

    with open(path) as f:
        raw = yaml.safe_load(f)

    ex = raw.get("execution", {})

    cb_raw = ex.get("venues", {}).get("coinbase", {})
    kr_raw = ex.get("venues", {}).get("kraken", {})

    coinbase = VenueCredentials(
        enabled=cb_raw.get("enabled", True),
        api_key=os.environ.get(cb_raw.get("api_key_env", ""), ""),
        api_secret=os.environ.get(cb_raw.get("api_secret_env", ""), ""),
        ws_url=cb_raw.get("ws_url", "wss://advanced-trade-ws-user.coinbase.com"),
        rest_url=cb_raw.get("rest_url", "https://api.coinbase.com"),
    )
    kraken = VenueCredentials(
        enabled=kr_raw.get("enabled", True),
        api_key=os.environ.get(kr_raw.get("api_key_env", ""), ""),
        api_secret=os.environ.get(kr_raw.get("api_secret_env", ""), ""),
        ws_url=kr_raw.get("ws_url", "wss://futures.kraken.com/ws/v1"),
        rest_url=kr_raw.get("rest_url", "https://futures.kraken.com"),
    )

    twap_raw = ex.get("twap", {})
    recon_raw = ex.get("reconciliation", {})
    safety_raw = ex.get("safety", {})
    retry_raw = ex.get("retry", {})

    backoff = retry_raw.get("backoff_seconds", [5.0, 15.0, 45.0])

    return ExecutionConfig(
        mode=ex.get("mode", "shadow"),
        twap=TwapConfig(**{k: v for k, v in twap_raw.items() if k in TwapConfig.__dataclass_fields__}),
        reconciliation=ReconciliationConfig(**{k: v for k, v in recon_raw.items() if k in ReconciliationConfig.__dataclass_fields__}),
        safety=SafetyConfig(**{k: v for k, v in safety_raw.items() if k in SafetyConfig.__dataclass_fields__}),
        retry=RetryConfig(
            max_attempts=retry_raw.get("max_attempts", 3),
            backoff_seconds=tuple(backoff),
            halt_on_repeated_failure=retry_raw.get("halt_on_repeated_failure", True),
        ),
        coinbase=coinbase,
        kraken=kraken,
    )
