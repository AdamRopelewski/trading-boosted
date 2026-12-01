"""Anti-leakage and backtest correctness unit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import run_backtest
from src.data import load_macro_series, load_wig20tr, merge_wig_and_macro
from src.features import ALL_FEATURE_COLS, build_features


RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def test_features_future_perturbation_no_leakage() -> None:
    """Corrupting all WIG20TR and macro data after cutoff_date must not alter any earlier feature."""
    wig_base, _ = load_wig20tr(RAW_DIR)
    macro_base = load_macro_series(RAW_DIR)

    merged_orig = merge_wig_and_macro(wig_base, macro_base)
    feat_orig, feat_cols, _ = build_features(merged_orig)

    cutoff = pd.Timestamp("2023-06-15")
    wig_pert = wig_base.copy()
    mask_wig = wig_pert["Date"] > cutoff
    wig_pert.loc[mask_wig, ["Open", "High", "Low", "Close", "Volume"]] *= 9.9
    wig_pert.loc[mask_wig, "Close"] += 1234.5

    macro_pert = {}
    for k, mdf in macro_base.items():
        c = mdf.copy()
        m = c["Date"] > cutoff
        c.loc[m, ["Open", "High", "Low", "Close", "AdjClose"]] *= 7.7
        macro_pert[k] = c

    merged_pert = merge_wig_and_macro(wig_pert, macro_pert)
    feat_pert, _, _ = build_features(merged_pert)

    orig_pre = feat_orig[feat_orig["Date"] <= cutoff][["Date"] + feat_cols].reset_index(drop=True)
    pert_pre = feat_pert[feat_pert["Date"] <= cutoff][["Date"] + feat_cols].reset_index(drop=True)

    assert len(orig_pre) > 2000
    assert feat_cols == ALL_FEATURE_COLS
    pd.testing.assert_frame_equal(orig_pre, pert_pre, atol=1e-12, rtol=1e-12)


def test_macro_same_day_no_leakage() -> None:
    """Corrupting macro prices ON date T itself must not alter features on date T (allow_exact_matches=False)."""
    wig_base, _ = load_wig20tr(RAW_DIR)
    macro_base = load_macro_series(RAW_DIR)

    merged_orig = merge_wig_and_macro(wig_base, macro_base)
    feat_orig, feat_cols, _ = build_features(merged_orig)

    target_date = pd.Timestamp("2023-06-15")
    macro_pert = {}
    for k, mdf in macro_base.items():
        c = mdf.copy()
        c.loc[c["Date"] == target_date, "Close"] *= 5.0
        macro_pert[k] = c

    merged_pert = merge_wig_and_macro(wig_base, macro_pert)
    feat_pert, _, _ = build_features(merged_pert)

    row_orig = feat_orig[feat_orig["Date"] == target_date][feat_cols].reset_index(drop=True)
    row_pert = feat_pert[feat_pert["Date"] == target_date][feat_cols].reset_index(drop=True)

    assert len(row_orig) == 1
    pd.testing.assert_frame_equal(row_orig, row_pert, atol=1e-12, rtol=1e-12)


def test_backtest_synthetic_commission_and_belka() -> None:
    """Verify exact commission & Belka 19% accounting (profit year taxed, loss year 0 tax)."""
    # Row 0: decision evening 2023-12-29
    # Day 1 (2024-01-02): Open=100, Close=100 (BUY signal=1 from row 0)
    # Day 2 (2024-06-03): Open=200, Close=200 (SELL signal=0 from day 1 -> realizes +100% profit in 2024)
    # Day 3 (2025-01-02): Open=200, Close=200 (BUY signal=1 from day 2)
    # Day 4 (2025-06-02): Open=100, Close=100 (SELL signal=0 from day 3 -> loss in 2025, 0 tax)
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                ["2023-12-29", "2024-01-02", "2024-06-03", "2025-01-02", "2025-06-02"]
            ),
            "Open": [100.0, 100.0, 200.0, 200.0, 100.0],
            "Close": [100.0, 100.0, 200.0, 200.0, 100.0],
        }
    )
    signals = np.array([1, 0, 1, 0, 0])

    # Zero commission check for exact hand-calculable Belka tax:
    res0 = run_backtest(
        df, signals, initial_capital=10_000.0, commission_rate=0.0, belka_tax_rate=0.19, execution="next_open"
    )
    # 2024 profit = +10_000 -> end of 2024 Belka tax = 1_900 -> start 2025 cash = 18_100
    # 2025 loss = -50% -> end 2025 cash = 9_050, tax in 2025 = 0
    assert np.isclose(res0.metrics["final_capital_gross"], 10_000.0, atol=1e-6)
    assert np.isclose(res0.metrics["total_tax_belka_pln"], 1_900.0, atol=1e-6)
    assert np.isclose(res0.metrics["final_capital_net_belka"], 9_050.0, atol=1e-6)

    # With 0.19% commission, final gross & net must be strictly lower than 0% commission
    res_fee = run_backtest(
        df, signals, initial_capital=10_000.0, commission_rate=0.0019, belka_tax_rate=0.19, execution="next_open"
    )
    assert res_fee.metrics["final_capital_gross"] < res0.metrics["final_capital_gross"]
    assert res_fee.metrics["final_capital_net_belka"] < res0.metrics["final_capital_net_belka"]
    assert res_fee.metrics["n_round_trips"] == 2
    assert res_fee.metrics["win_rate_pct"] == 50.0


def test_backtest_next_open_vs_same_close_gap() -> None:
    """Verify same_close captures overnight gap while next_open executes after the gap on identical signals."""
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "Open": [100.0, 110.0, 110.0],
            "Close": [100.0, 110.0, 110.0],
        }
    )
    # Decision at close of 2024-01-01 is BUY (1). Overnight gap +10% happens between 01-01 Close and 01-02 Open.
    signals = np.array([1, 1, 1])

    res_same = run_backtest(
        df, signals, initial_capital=10_000.0, commission_rate=0.0, belka_tax_rate=0.0, execution="same_close"
    )
    res_next = run_backtest(
        df, signals, initial_capital=10_000.0, commission_rate=0.0, belka_tax_rate=0.0, execution="next_open"
    )
    assert np.isclose(res_same.metrics["final_capital_gross"], 11_000.0, atol=1e-6)
    assert np.isclose(res_next.metrics["final_capital_gross"], 10_000.0, atol=1e-6)


def test_hysteresis_deadband_reduces_churn() -> None:
    """Deadband hysteresis holds current position inside [sell_tau, buy_tau]."""
    from src.models_supervised import apply_hysteresis_signals

    scores = np.array([0.48, 0.53, 0.51, 0.49, 0.50, 0.46, 0.50, 0.54])
    # Single threshold 0.50 flips 4 times; deadband [0.47, 0.52] enters at 0.53, holds through 0.51/0.49/0.50, exits at 0.46, re-enters at 0.54
    sig_h = apply_hysteresis_signals(scores, buy_tau=0.52, sell_tau=0.47)
    assert sig_h.tolist() == [0, 1, 1, 1, 1, 0, 0, 1]


def test_min_hold_days_enforces_minimum_holding_period() -> None:
    """min_hold_days keeps a Long position open for at least N days before exiting."""
    from src.models_supervised import apply_min_hold_signals

    raw = np.array([0, 1, 0, 0, 0, 1, 0, 0, 0])
    # With min_hold_days=3: enters at idx 1 (day1), holds idx 2 (day2), holds idx 3 (day3), exits idx 4 (0), re-enters idx 5 (day1), holds 6, 7, exits 8
    sig_mh = apply_min_hold_signals(raw, min_hold_days=3)
    assert sig_mh.tolist() == [0, 1, 1, 1, 0, 1, 1, 1, 0]


def test_rl_drawdown_penalty_reward_mode() -> None:
    """drawdown_penalty reward mode yields strictly lower reward on a drawdown step than log_return."""
    from src.env_rl import TradingEnv

    X = np.zeros((3, 4), dtype=np.float32)
    opens = np.array([100.0, 100.0, 100.0])
    closes = np.array([100.0, 90.0, 90.0])

    env_log = TradingEnv(X, opens, closes, commission_rate=0.0, reward_mode="log_return")
    env_dd = TradingEnv(X, opens, closes, commission_rate=0.0, reward_mode="drawdown_penalty", dd_penalty_coef=0.5)
    env_log.reset(seed=0)
    env_dd.reset(seed=0)

    _, r_log, _, _, _ = env_log.step(1)
    _, r_dd, _, _, _ = env_dd.step(1)
    assert r_dd < r_log
