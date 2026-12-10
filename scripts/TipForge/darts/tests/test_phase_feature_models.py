"""Unit tests for strictly pre-match EMA phase timeline and zero-leakage Walk-Forward models."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.phase_feature_models import (
    DEFAULT_TIER_PPR_PRIOR,
    MODEL_SPECS,
    NEUTRAL_PHASE_INDEX,
    PhaseTimeline,
    _compute_model_metrics,
    _shrink_state,
    _update_ema,
    run_walk_forward_pipeline,
)


def test_update_ema_and_shrink_state() -> None:
    """EMA updates ignore None/NaN and shrinkage pulls low-match counts toward tier prior."""
    val = _update_ema(None, 95.0, alpha=0.15)
    assert val == pytest.approx(95.0)
    val2 = _update_ema(val, 105.0, alpha=0.15)
    assert val2 == pytest.approx(0.15 * 105.0 + 0.85 * 95.0)
    assert _update_ema(val2, None, alpha=0.15) == pytest.approx(val2)
    assert _update_ema(val2, float("nan"), alpha=0.15) == pytest.approx(val2)

    # Zero matches -> exact priors
    s0 = _shrink_state(
        {
            "matches_played": 0,
            "ema_ppr": None,
            "ema_tomegeles": None,
            "ema_setup": None,
            "ema_kiszallo": None,
            "ema_befejezes": None,
            "ema_osszesitett": None,
        },
        prior_ppr=92.0,
        prior_weight=5,
    )
    assert s0["ema_ppr"] == pytest.approx(92.0)
    assert s0["ema_tomegeles"] == pytest.approx(NEUTRAL_PHASE_INDEX)

    # 5 matches with prior_weight=5 -> 50/50 blend
    s5 = _shrink_state(
        {
            "matches_played": 5,
            "ema_ppr": 100.0,
            "ema_tomegeles": 70.0,
            "ema_setup": 60.0,
            "ema_kiszallo": 50.0,
            "ema_befejezes": 40.0,
            "ema_osszesitett": 55.0,
        },
        prior_ppr=90.0,
        prior_weight=5,
    )
    assert s5["ema_ppr"] == pytest.approx(95.0)
    assert s5["ema_tomegeles"] == pytest.approx(60.0)


def test_phase_timeline_zero_leakage_and_tier_isolation() -> None:
    """Future matches must not affect earlier lookups, and WDF priors must not pollute PDC."""
    dates = {
        "luke littler": ["2024-03-01", "2024-06-01"],
    }
    states = {
        "luke littler": [
            {
                "matches_played": 0,
                "ema_ppr": None,
                "ema_tomegeles": None,
                "ema_setup": None,
                "ema_kiszallo": None,
                "ema_befejezes": None,
                "ema_osszesitett": None,
            },
            {
                "matches_played": 1,
                "ema_ppr": 102.0,
                "ema_tomegeles": 68.0,
                "ema_setup": 64.0,
                "ema_kiszallo": 60.0,
                "ema_befejezes": 58.0,
                "ema_osszesitett": 62.5,
            },
        ]
    }
    latest_states = {
        "luke littler": {
            "matches_played": 2,
            "ema_ppr": 105.0,
            "ema_tomegeles": 75.0,
            "ema_setup": 70.0,
            "ema_kiszallo": 65.0,
            "ema_befejezes": 62.0,
            "ema_osszesitett": 68.0,
        }
    }
    tier_priors = {
        "pdc": [("2024-03-01", 92.0), ("2024-06-01", 93.0)],
        "wdf": [("2024-03-01", 65.0), ("2024-06-01", 64.0)],
    }

    tl = PhaseTimeline(dates=dates, states=states, latest_states=latest_states, tier_priors_by_date=tier_priors)

    # Before first match: 0 matches played, PDC prior = 92.0 (NOT dragged down by WDF 65.0)
    f_before = tl.get_features_before("luke littler", "2024-03-01", tier="pdc")
    assert f_before["matches_played"] == 0.0
    assert f_before["ema_ppr"] == pytest.approx(92.0)

    # Between match 1 and match 2: must see state after match 1 ONLY (not match 2's 105.0)
    f_mid = tl.get_features_before("luke littler", "2024-05-15", tier="pdc")
    assert f_mid["matches_played"] == 1.0
    # 1 / (1 + 5) * 102 + 5 / 6 * 93 = 17 + 77.5 = 94.5
    assert f_mid["ema_ppr"] == pytest.approx((1.0 * 102.0 + 5.0 * 93.0) / 6.0)

    # Unknown player in PDC vs WDF gets isolated tier prior
    u_pdc = tl.get_features_before("unknown player", "2024-05-15", tier="pdc")
    u_wdf = tl.get_features_before("unknown player", "2024-05-15", tier="wdf")
    assert u_pdc["ema_ppr"] == pytest.approx(93.0)
    assert u_wdf["ema_ppr"] == pytest.approx(64.0)
    assert DEFAULT_TIER_PPR_PRIOR["pdc"] > DEFAULT_TIER_PPR_PRIOR["wdf"]


def _make_synthetic_wf_df(n: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    d_ppr = rng.normal(0.0, 6.0, size=n)
    d_tom = rng.normal(0.0, 10.0, size=n)
    d_set = rng.normal(0.0, 10.0, size=n)
    d_kis = rng.normal(0.0, 10.0, size=n)
    d_bef = rng.normal(0.0, 10.0, size=n)
    logit_sim = 0.08 * d_ppr + rng.normal(0.0, 0.3, size=n)
    logit_mkt = 0.09 * d_ppr + rng.normal(0.0, 0.25, size=n)
    p_true = 1.0 / (1.0 + np.exp(-(0.7 * logit_mkt + 0.02 * d_kis)))
    y = rng.binomial(1, p_true)

    p_mkt = np.clip(1.0 / (1.0 + np.exp(-logit_mkt)), 0.05, 0.95)
    p_sim = np.clip(1.0 / (1.0 + np.exp(-logit_sim)), 0.05, 0.95)

    return pd.DataFrame(
        {
            "mi": [f"op_{i}" for i in range(n)],
            "match_date": [d.strftime("%Y-%m-%d") for d in dates],
            "match_timestamp": [datetime(d.year, d.month, d.day) for d in dates],
            "tournament_group": ["UK Open" if i % 3 == 0 else "PDC TV Majors" for i in range(n)],
            "home_win": y,
            "home_odds": np.round(1.0 / (p_mkt * 1.04), 2).clip(1.05, 15.0),
            "away_odds": np.round(1.0 / ((1.0 - p_mkt) * 1.04), 2).clip(1.05, 15.0),
            "p_mkt_home": p_mkt,
            "p_sim_home": p_sim,
            "logit_mkt_home": logit_mkt,
            "logit_sim_home": logit_sim,
            "d_ema_ppr": d_ppr,
            "d_ema_tomegeles": d_tom,
            "d_ema_setup": d_set,
            "d_ema_kiszallo": d_kis,
            "d_ema_befejezes": d_bef,
            "is_warm": [i % 2 == 0 for i in range(n)],
        }
    )


def test_walk_forward_pca_zero_future_leakage() -> None:
    """Altering future rows must have zero effect on earlier Walk-Forward fold predictions."""
    df_orig = _make_synthetic_wf_df(n=120, seed=11)
    df_corrupt = df_orig.copy()
    # Corrupt the last 30 rows (fold 2+)
    df_corrupt.loc[90:, ["d_ema_ppr", "d_ema_tomegeles", "d_ema_setup", "d_ema_kiszallo", "d_ema_befejezes"]] = 999.0
    df_corrupt.loc[90:, "home_win"] = 1

    pca_spec = next(s for s in MODEL_SPECS if s["key"] == "model_c_pca")
    oos_orig, _ = run_walk_forward_pipeline(df_orig, pca_spec, min_train_size=60, step_size=30)
    oos_corrupt, _ = run_walk_forward_pipeline(df_corrupt, pca_spec, min_train_size=60, step_size=30)

    # Fold 0 (rows 60..89 -> oos indices 0..29) must be bit-for-bit identical
    np.testing.assert_allclose(
        oos_orig.iloc[:30]["p_model_home"].to_numpy(),
        oos_corrupt.iloc[:30]["p_model_home"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_all_seven_models_run_and_produce_valid_metrics() -> None:
    """All 7 model specs execute cleanly on synthetic Walk-Forward data."""
    df = _make_synthetic_wf_df(n=120, seed=42)
    for spec in MODEL_SPECS:
        oos_df, meta = run_walk_forward_pipeline(df, spec, min_train_size=60, step_size=30)
        assert len(oos_df) == 60
        probs = oos_df["p_model_home"].to_numpy()
        assert np.all((probs > 0.0) & (probs < 1.0))

        metrics = _compute_model_metrics(oos_df)
        assert metrics["overall"]["n"] == 60
        assert 0.0 < metrics["overall"]["logloss"] < 2.0
        assert 0.0 <= metrics["overall"]["roc_auc"] <= 1.0
        assert "edge_0.02" in metrics["betting"]
        assert "uk_open_edge_0.02" in metrics["betting"]
        if spec["key"] == "model_c_pca":
            assert len(meta["pca_explained_variance_ratio_mean"]) == 3
