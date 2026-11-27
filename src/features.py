"""Leak-free stationary feature engineering and chronological dataset splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import MACRO_FEATURE_COLS

TRAIN_END = "2021-12-31"
VAL_START = "2022-01-01"
VAL_END = "2023-12-31"
TEST_START = "2024-01-01"

FEATURE_GROUPS: dict[str, list[str]] = {
    "A_lags": [
        "ret_1d",
        "ret_2d",
        "ret_3d",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "ret_1d_lag1",
        "ret_1d_lag2",
        "ret_1d_lag3",
    ],
    "B_trend_momentum": [
        "close_to_sma_5",
        "close_to_sma_20",
        "close_to_sma_50",
        "close_to_sma_200",
        "close_to_ema_12",
        "close_to_ema_26",
        "sma20_to_sma50",
        "rsi_14",
        "macd_norm",
        "macd_hist_norm",
        "bb_pos_20",
    ],
    "C_volatility_candles": [
        "vol_5d",
        "vol_20d",
        "vol_ratio_5_20",
        "atr_14_norm",
        "hl_range",
        "co_return",
        "overnight_gap",
        "upper_shadow",
        "lower_shadow",
    ],
    "D_volume": [
        "vol_rel_20",
        "vol_zscore_20",
        "obv_diff_20",
    ],
    "E_calendar": [
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
    ],
    "F_macro": list(MACRO_FEATURE_COLS),
}

ALL_FEATURE_COLS: list[str] = [
    col for cols in FEATURE_GROUPS.values() for col in cols
]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict]:
    """Compute stationary features (groups A-F) and next-day supervised targets without leakage."""
    out = df.sort_values("Date").reset_index(drop=True).copy()

    open_p = out["Open"].astype(float)
    high_p = out["High"].astype(float)
    low_p = out["Low"].astype(float)
    close_p = out["Close"].astype(float)
    vol = out["Volume"].astype(float)

    # A. Lagged log-returns
    ret_1d = np.log(close_p / close_p.shift(1))
    out["ret_1d"] = ret_1d
    for k in (2, 3, 5, 10, 20):
        out[f"ret_{k}d"] = np.log(close_p / close_p.shift(k))
    out["ret_1d_lag1"] = ret_1d.shift(1)
    out["ret_1d_lag2"] = ret_1d.shift(2)
    out["ret_1d_lag3"] = ret_1d.shift(3)

    # B. Trend & momentum
    sma_5 = close_p.rolling(5).mean()
    sma_20 = close_p.rolling(20).mean()
    sma_50 = close_p.rolling(50).mean()
    sma_200 = close_p.rolling(200).mean()
    ema_12 = close_p.ewm(span=12, min_periods=12, adjust=False).mean()
    ema_26 = close_p.ewm(span=26, min_periods=26, adjust=False).mean()

    out["close_to_sma_5"] = close_p / sma_5 - 1.0
    out["close_to_sma_20"] = close_p / sma_20 - 1.0
    out["close_to_sma_50"] = close_p / sma_50 - 1.0
    out["close_to_sma_200"] = close_p / sma_200 - 1.0
    out["close_to_ema_12"] = close_p / ema_12 - 1.0
    out["close_to_ema_26"] = close_p / ema_26 - 1.0
    out["sma20_to_sma50"] = sma_20 / sma_50 - 1.0

    delta = close_p.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = gain / (loss + 1e-12)
    out["rsi_14"] = 100.0 - 100.0 / (1.0 + rs)

    macd_line = ema_12 - ema_26
    macd_sig = macd_line.ewm(span=9, min_periods=9, adjust=False).mean()
    out["macd_norm"] = macd_line / close_p
    out["macd_hist_norm"] = (macd_line - macd_sig) / close_p

    std_20 = close_p.rolling(20).std()
    out["bb_pos_20"] = (close_p - sma_20) / (2.0 * std_20 + 1e-8)

    # C. Volatility & candle structure
    out["vol_5d"] = ret_1d.rolling(5).std()
    out["vol_20d"] = ret_1d.rolling(20).std()
    out["vol_ratio_5_20"] = out["vol_5d"] / (out["vol_20d"] + 1e-8)

    prev_close = close_p.shift(1)
    tr = pd.concat(
        [
            high_p - low_p,
            (high_p - prev_close).abs(),
            (low_p - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    out["atr_14_norm"] = atr_14 / close_p
    out["hl_range"] = (high_p - low_p) / close_p
    out["co_return"] = (close_p - open_p) / open_p
    out["overnight_gap"] = (open_p - prev_close) / prev_close
    out["upper_shadow"] = (high_p - np.maximum(open_p, close_p)) / close_p
    out["lower_shadow"] = (np.minimum(open_p, close_p) - low_p) / close_p

    # D. Volume (strictly stationary transforms)
    vol_sma_20 = vol.rolling(20).mean()
    vol_std_20 = vol.rolling(20).std()
    out["vol_rel_20"] = vol / (vol_sma_20 + 1e-8)
    out["vol_zscore_20"] = (vol - vol_sma_20) / (vol_std_20 + 1e-8)

    signed_vol = np.sign(delta.fillna(0.0)) * vol
    obv = signed_vol.cumsum()
    out["obv_diff_20"] = (obv - obv.rolling(20).mean()) / (vol_sma_20 + 1e-8)

    # E. Cyclical calendar features
    dow = out["Date"].dt.day_of_week.astype(float)
    month = (out["Date"].dt.month - 1).astype(float)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    # Supervised targets (uses shift(-1) — strictly excluded from ALL_FEATURE_COLS)
    next_close = close_p.shift(-1)
    out["target_log_ret"] = np.log(next_close / close_p)
    out["target_up"] = np.where(next_close.notna(), (next_close > close_p).astype(float), np.nan)

    # Drop warm-up rows (mainly SMA200 = first 199 rows)
    rows_before = int(len(out))
    valid_mask = out[ALL_FEATURE_COLS].notna().all(axis=1)
    first_valid_pos = int(np.argmax(valid_mask.to_numpy()))
    clean = out.iloc[first_valid_pos:].copy().reset_index(drop=True)

    if clean[ALL_FEATURE_COLS].isna().any().any():
        bad_cols = clean[ALL_FEATURE_COLS].columns[clean[ALL_FEATURE_COLS].isna().any()].tolist()
        raise ValueError(f"Unexpected NaNs after warm-up in columns: {bad_cols}")
    if not np.isfinite(clean[ALL_FEATURE_COLS].to_numpy()).all():
        raise ValueError("Non-finite feature values found after warm-up")

    feature_audit = {
        "rows_before_warmup": rows_before,
        "warmup_rows_dropped": first_valid_pos,
        "feature_rows": int(len(clean)),
        "feature_start": clean["Date"].iloc[0].strftime("%Y-%m-%d"),
        "feature_end": clean["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "n_features": len(ALL_FEATURE_COLS),
    }
    return clean, list(ALL_FEATURE_COLS), feature_audit


def split_by_date(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Chronological Train / Val / Test splits with 1-row purge on Train & Val supervised targets."""
    dates = df["Date"]
    train_full = df[dates <= pd.Timestamp(TRAIN_END)].copy().reset_index(drop=True)
    val_only = df[(dates >= pd.Timestamp(VAL_START)) & (dates <= pd.Timestamp(VAL_END))].copy().reset_index(drop=True)
    test_only = df[dates >= pd.Timestamp(TEST_START)].copy().reset_index(drop=True)

    # 1-row purge at Train/Val and Val/Test boundaries because target_* uses Close_{t+1}
    train_sup = train_full.iloc[:-1].dropna(subset=["target_log_ret", "target_up"]).copy().reset_index(drop=True)
    val_sup = val_only.iloc[:-1].dropna(subset=["target_log_ret", "target_up"]).copy().reset_index(drop=True)
    test_sup = test_only.dropna(subset=["target_log_ret", "target_up"]).copy().reset_index(drop=True)

    # Backtest windows include 1 preceding decision row so day 1 of Val/Test acts on prior close
    val_bt = pd.concat([train_full.iloc[[-1]], val_only], ignore_index=True)
    test_bt = pd.concat([val_only.iloc[[-1]], test_only], ignore_index=True)

    return {
        "train_full": train_full,
        "val_only": val_only,
        "test_only": test_only,
        "train_sup": train_sup,
        "val_sup": val_sup,
        "test_sup": test_sup,
        "val_bt": val_bt,
        "test_bt": test_bt,
    }
