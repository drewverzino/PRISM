"""Regime endpoints: current state (v4 posterior + phi) and history."""
from __future__ import annotations

from fastapi import APIRouter

from src.dashboard.api.deps import get_paper_store
from src.dashboard.api.models import RegimeCurrent, RegimeHistoryPoint

router = APIRouter(prefix="/regime", tags=["regime"])


@router.get("/current", response_model=RegimeCurrent)
def get_current_regime():
    store = get_paper_store()
    try:
        last = store.get_last_entry()
        if last is None:
            return RegimeCurrent()

        return RegimeCurrent(
            dominant_regime=last.get("dominant_regime") or last.get("regime_state"),
            exposure_scalar=last.get("exposure_scalar"),
            p_trending=last.get("p_trending"),
            p_choppy=last.get("p_choppy"),
            p_stress=last.get("p_stress"),
            tf_phi=last.get("tf_phi"),
            ct_phi=last.get("ct_phi"),
            fc_phi=last.get("fc_phi"),
            bocpd_pi_t=last.get("bocpd_pi_t"),
        )
    finally:
        store.close()


@router.get("/history", response_model=list[RegimeHistoryPoint])
def get_regime_history():
    store = get_paper_store()
    try:
        df = store.get_all()
        if df.empty:
            return []

        return [
            RegimeHistoryPoint(
                date=row["rebalance_date"],
                dominant_regime=row.get("dominant_regime") or row.get("regime_state"),
                p_trending=row.get("p_trending"),
                p_choppy=row.get("p_choppy"),
                p_stress=row.get("p_stress"),
                tf_phi=row.get("tf_phi"),
                ct_phi=row.get("ct_phi"),
                fc_phi=row.get("fc_phi"),
                exposure_scalar=row.get("exposure_scalar"),
                bocpd_pi_t=row.get("bocpd_pi_t"),
            )
            for _, row in df.iterrows()
        ]
    finally:
        store.close()
