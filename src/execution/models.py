"""Pydantic models and enums for the execution layer."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Optional

from pydantic import BaseModel


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"

class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"

class Venue(str, Enum):
    COINBASE_SPOT = "coinbase_spot"
    COINBASE_PERP = "coinbase_perp"
    KRAKEN_FUTURES = "kraken_futures"

class ExecutionMode(str, Enum):
    SHADOW = "shadow"
    LIVE = "live"
    HALTED = "halted"

class OrderStatusEnum(str, Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    FAILED = "failed"

class PlanStatus(str, Enum):
    PLANNED = "planned"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    SHADOW = "shadow"

class ReconciliationStatus(str, Enum):
    OK = "ok"
    WARN = "warn"
    ALERT = "alert"

class PlannedTrade(BaseModel):
    symbol: str
    venue: Venue
    side: OrderSide
    target_weight: Decimal
    delta_weight: Decimal
    notional_usd: Decimal
    contracts: int
    product_id: str

class ExecutionPlan(BaseModel):
    plan_id: str
    rebalance_date: date
    mode: ExecutionMode
    nav: Decimal
    trades: list[PlannedTrade]
    risk_checks: dict
    paper_comparison: Optional[dict] = None
    created_at: datetime

class Order(BaseModel):
    order_id: str
    plan_id: str
    client_order_id: str
    symbol: str
    venue: Venue
    side: OrderSide
    order_type: OrderType
    quantity: Decimal
    limit_price: Optional[Decimal] = None
    status: OrderStatusEnum = OrderStatusEnum.PENDING
    parent_order_id: Optional[str] = None
    exchange_order_id: Optional[str] = None
    filled_quantity: Decimal = Decimal("0")
    avg_fill_price: Optional[Decimal] = None
    total_fees: Decimal = Decimal("0")
    error_message: Optional[str] = None

class Fill(BaseModel):
    fill_id: str
    order_id: str
    symbol: str
    venue: Venue
    side: OrderSide
    price: Decimal
    quantity: Decimal
    fee: Decimal
    fee_currency: str
    filled_at: datetime
    is_maker: bool

class OrderBook(BaseModel):
    product_id: str
    best_bid: Decimal
    best_ask: Decimal
    timestamp: datetime

    @property
    def mid_price(self) -> Decimal:
        return (self.best_bid + self.best_ask) / 2

    @property
    def spread_bps(self) -> Decimal:
        if self.mid_price == 0:
            return Decimal("0")
        return (self.best_ask - self.best_bid) / self.mid_price * 10000

class Position(BaseModel):
    symbol: str
    venue: Venue
    side: OrderSide
    quantity: Decimal
    entry_price: Optional[Decimal] = None
    unrealized_pnl: Optional[Decimal] = None
    product_id: str = ""

class OrderResult(BaseModel):
    success: bool
    order_id: Optional[str] = None
    exchange_order_id: Optional[str] = None
    error_message: Optional[str] = None

class CancelResult(BaseModel):
    success: bool
    error_message: Optional[str] = None

class ExecutionResult(BaseModel):
    plan: ExecutionPlan
    fills: list[Fill]
    total_slippage_bps: Decimal
    total_fees_usd: Decimal
    fill_rate: Decimal
    discrepancies: list[dict]
    duration_seconds: float
