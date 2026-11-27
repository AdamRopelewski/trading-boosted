"""Data loading, cleaning, macro feature computation, and leak-free alignment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

WIG20TR_CUTOFF_DATE = "2012-12-03"

MACRO_FILES: dict[str, str] = {
    "spx": "spx_d.csv",
    "dax": "dax_d.csv",
    "usdpln": "usdpln_d.csv",
    "vix": "vix_d.csv",
}

MACRO_FEATURE_COLS: list[str] = [
    "spx_ret_1d",
    "spx_ret_5d",
    "spx_vol_20d",
    "dax_ret_1d",
    "dax_ret_5d",
    "usdpln_ret_1d",
    "usdpln_ret_5d",
    "vix_level",
    "vix_chg_1d",
    "vix_rel_20",
]


def _is_flat_ohlc(df: pd.DataFrame) -> pd.Series:
    return (
        (df["Open"] == df["High"])
        & (df["High"] == df["Low"])
        & (df["Low"] == df["Close"])
    )


def load_wig20tr(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Load WIG20TR daily OHLCV, drop pre-2012-12-03 flat candles, and impute 3 missing volumes from WIG20."""
    wig_tr_path = raw_dir / "wig20tr_d.csv"
    wig_price_path = raw_dir / "wig20_d.csv"

    df = pd.read_csv(wig_tr_path)
    df = df.rename(
        columns={
            "Data": "Date",
            "Otwarcie": "Open",
            "Najwyzszy": "High",
            "Najnizszy": "Low",
            "Zamkniecie": "Close",
            "Wolumen": "Volume",
        }
    )
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    raw_rows = int(len(df))
    raw_start = df["Date"].iloc[0].strftime("%Y-%m-%d")
    raw_end = df["Date"].iloc[-1].strftime("%Y-%m-%d")

    flat_mask_all = _is_flat_ohlc(df)
    flat_before_cutoff = int(
        flat_mask_all[df["Date"] < pd.Timestamp(WIG20TR_CUTOFF_DATE)].sum()
    )

    df = df[df["Date"] >= pd.Timestamp(WIG20TR_CUTOFF_DATE)].copy().reset_index(drop=True)
    flat_remaining = int(_is_flat_ohlc(df).sum())
    if flat_remaining != 0:
        raise ValueError(f"Expected 0 flat OHLC rows after {WIG20TR_CUTOFF_DATE}, found {flat_remaining}")

    # Impute missing Volume values using WIG20 (same 20-stock basket volume)
    missing_vol_mask = df["Volume"].isna()
    imputed_volumes: dict[str, float] = {}
    if missing_vol_mask.any():
        wig_price = pd.read_csv(wig_price_path, usecols=["Data", "Wolumen"])
        wig_price["Date"] = pd.to_datetime(wig_price["Data"])
        vol_map = wig_price.set_index("Date")["Wolumen"].to_dict()

        for idx in df.index[missing_vol_mask]:
            dt = df.loc[idx, "Date"]
            if dt not in vol_map or pd.isna(vol_map[dt]):
                raise ValueError(f"Cannot impute Volume for {dt.strftime('%Y-%m-%d')} from wig20_d.csv")
            val = float(vol_map[dt])
            df.loc[idx, "Volume"] = val
            imputed_volumes[dt.strftime("%Y-%m-%d")] = val

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = df[col].astype(float)

    if df[["Date", "Open", "High", "Low", "Close", "Volume"]].isna().any().any():
        raise ValueError("NaN values remain in cleaned WIG20TR DataFrame")

    audit = {
        "wig20tr_raw_rows": raw_rows,
        "wig20tr_raw_start": raw_start,
        "wig20tr_raw_end": raw_end,
        "cutoff_date": WIG20TR_CUTOFF_DATE,
        "dropped_flat_ohlc_rows": flat_before_cutoff,
        "clean_ohlc_rows": int(len(df)),
        "clean_start": df["Date"].iloc[0].strftime("%Y-%m-%d"),
        "clean_end": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "imputed_volumes": imputed_volumes,
    }
    return df, audit


def load_macro_series(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load Yahoo Finance daily macro CSVs."""
    macro_dfs: dict[str, pd.DataFrame] = {}
    for key, fname in MACRO_FILES.items():
        df = pd.read_csv(raw_dir / fname)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        macro_dfs[key] = df
    return macro_dfs


def compute_macro_features(macro_dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Compute stationary features on each macro series' native calendar before alignment."""
    out: dict[str, pd.DataFrame] = {}

    spx = macro_dfs["spx"].sort_values("Date").reset_index(drop=True)
    spx_c = spx["Close"].astype(float)
    spx_ret_1d = np.log(spx_c / spx_c.shift(1))
    out["spx"] = pd.DataFrame(
        {
            "Date": spx["Date"],
            "spx_ret_1d": spx_ret_1d,
            "spx_ret_5d": np.log(spx_c / spx_c.shift(5)),
            "spx_vol_20d": spx_ret_1d.rolling(20).std(),
        }
    )

    dax = macro_dfs["dax"].sort_values("Date").reset_index(drop=True)
    dax_c = dax["Close"].astype(float)
    out["dax"] = pd.DataFrame(
        {
            "Date": dax["Date"],
            "dax_ret_1d": np.log(dax_c / dax_c.shift(1)),
            "dax_ret_5d": np.log(dax_c / dax_c.shift(5)),
        }
    )

    usd = macro_dfs["usdpln"].sort_values("Date").reset_index(drop=True)
    usd_c = usd["Close"].astype(float)
    out["usdpln"] = pd.DataFrame(
        {
            "Date": usd["Date"],
            "usdpln_ret_1d": np.log(usd_c / usd_c.shift(1)),
            "usdpln_ret_5d": np.log(usd_c / usd_c.shift(5)),
        }
    )

    vix = macro_dfs["vix"].sort_values("Date").reset_index(drop=True)
    vix_c = vix["Close"].astype(float)
    out["vix"] = pd.DataFrame(
        {
            "Date": vix["Date"],
            "vix_level": vix_c,
            "vix_chg_1d": np.log(vix_c / vix_c.shift(1)),
            "vix_rel_20": vix_c / vix_c.rolling(20).mean() - 1.0,
        }
    )
    return out


def merge_wig_and_macro(
    wig_df: pd.DataFrame, macro_dfs: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Align strictly prior macro observations (Date_macro < Date_wig) via merge_asof."""
    merged = wig_df.sort_values("Date").reset_index(drop=True).copy()
    macro_feats = compute_macro_features(macro_dfs)

    for key in ["spx", "dax", "usdpln", "vix"]:
        mdf = macro_feats[key].sort_values("Date").reset_index(drop=True)
        merged = pd.merge_asof(
            merged,
            mdf,
            on="Date",
            direction="backward",
            allow_exact_matches=False,
        )
    return merged


def build_clean_dataset(
    raw_dir: Path, processed_dir: Path | None = None
) -> tuple[pd.DataFrame, dict]:
    """Load, clean, compute macro features, and merge into a single base DataFrame."""
    wig_df, audit = load_wig20tr(raw_dir)
    macro_dfs = load_macro_series(raw_dir)
    merged = merge_wig_and_macro(wig_df, macro_dfs)

    audit["macro_series"] = {
        key: {
            "rows": int(len(df)),
            "start": df["Date"].iloc[0].strftime("%Y-%m-%d"),
            "end": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
        }
        for key, df in macro_dfs.items()
    }
    audit["merged_rows"] = int(len(merged))

    if processed_dir is not None:
        processed_dir.mkdir(parents=True, exist_ok=True)
        with open(processed_dir / "audit_stats.json", "w", encoding="utf-8") as fh:
            json.dump(audit, fh, indent=2, ensure_ascii=False)

    return merged, audit
