"""Tests for TWAP order manager."""
from __future__ import annotations

from decimal import Decimal

import pytest

from src.execution.models import OrderSide
from src.execution.order_manager import OrderManager


class TestSliceComputation:
    def test_compute_slices_equal_split(self):
        slices = OrderManager.compute_slices(total_quantity=Decimal("0.30"), n_slices=3)
        assert len(slices) == 3
        assert all(s == Decimal("0.10") for s in slices)

    def test_compute_slices_remainder_on_last(self):
        slices = OrderManager.compute_slices(total_quantity=Decimal("1.0"), n_slices=3)
        assert len(slices) == 3
        assert sum(slices) == Decimal("1.0")
        assert slices[-1] >= slices[0]

    def test_compute_slices_single(self):
        slices = OrderManager.compute_slices(total_quantity=Decimal("5.0"), n_slices=1)
        assert slices == [Decimal("5.0")]


class TestLimitPriceComputation:
    def test_buy_limit_above_mid(self):
        price = OrderManager.compute_limit_price(
            mid_price=Decimal("64005"), side=OrderSide.BUY, offset_bps=5,
        )
        assert price > Decimal("64005")
        assert price < Decimal("64100")

    def test_sell_limit_below_mid(self):
        price = OrderManager.compute_limit_price(
            mid_price=Decimal("64005"), side=OrderSide.SELL, offset_bps=5,
        )
        assert price < Decimal("64005")
