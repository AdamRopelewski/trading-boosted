"""End-to-end experiment runner for trading-boosted (Experiments 1-3)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from tabulate import tabulate

from src.backtest import run_backtest
from src.data import build_clean_dataset
from src.features import build_features, split_by_date
from src.models_rl import train_and_evaluate_ppo
from src.models_supervised import (
    buy_and_hold_signals,
    sma_crossover_signals,
    train_supervised_classifiers,
    train_supervised_regressors,
)

INITIAL_CAPITAL = 10_000.0
DEFAULT_COMMISSION = 0.0019
BELKA_TAX = 0.19
PPO_SEEDS = (42, 123, 777, 1024, 2025)


def _extract_order_markers(
    df_bt: pd.DataFrame, signals: np.ndarray, execution: str = "next_open"
) -> dict[str, list[dict]]:
    """Extract BUY and SELL entry/exit markers aligned to execution dates & prices."""
    dates = pd.to_datetime(df_bt["Date"]).dt.strftime("%Y-%m-%d").tolist()
    opens = df_bt["Open"].to_numpy(dtype=float)
    closes = df_bt["Close"].to_numpy(dtype=float)

    buys: list[dict] = []
    sells: list[dict] = []
    pos = 0
    for i in range(1, len(df_bt)):
        target = int(signals[i - 1])
        if target != pos:
            price = float(opens[i]) if execution == "next_open" else float(closes[i - 1])
            point = {"date": dates[i], "price": round(price, 2), "close": round(float(closes[i]), 2)}
            if target == 1:
                buys.append(point)
            else:
                sells.append(point)
            pos = target
    return {"buys": buys, "sells": sells}


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    results_dir = root / "results"
    tables_dir = results_dir / "tables"
    models_dir = results_dir / "models"
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading, cleaning, and aligning datasets...")
    merged_df, data_audit = build_clean_dataset(raw_dir, processed_dir)
    feat_df, feature_cols, feat_audit = build_features(merged_df)
    feat_df.to_parquet(processed_dir / "dataset.parquet", index=False)

    splits = split_by_date(feat_df)
    split_audit = {
        name: {
            "rows": int(len(sdf)),
            "start": sdf["Date"].iloc[0].strftime("%Y-%m-%d"),
            "end": sdf["Date"].iloc[-1].strftime("%Y-%m-%d"),
        }
        for name, sdf in splits.items()
    }
    full_audit = {**data_audit, **feat_audit, "splits": split_audit}
    with open(processed_dir / "audit_stats.json", "w", encoding="utf-8") as fh:
        json.dump(full_audit, fh, indent=2, ensure_ascii=False)

    test_bt = splits["test_bt"]

    print("2. Training Supervised Classification & Regression models (Optuna on Validation)...")
    cls_artifacts = train_supervised_classifiers(
        splits, feature_cols, commission_rate=DEFAULT_COMMISSION, seed=42
    )
    reg_artifacts = train_supervised_regressors(
        splits, feature_cols, commission_rate=DEFAULT_COMMISSION, seed=42
    )

    print(f"3. Training PPO agent across {len(PPO_SEEDS)} seeds (log_return & drawdown_penalty) on CPU...")
    ppo_suite = train_and_evaluate_ppo(
        splits,
        feature_cols,
        seeds=PPO_SEEDS,
        total_timesteps=60_000,
        commission_rate=DEFAULT_COMMISSION,
        reward_mode="log_return",
    )
    for sr in ppo_suite.all_seeds:
        sr.model.save(models_dir / f"ppo_seed_{sr.seed}.zip")

    ppo_dd_suite = train_and_evaluate_ppo(
        splits,
        feature_cols,
        seeds=PPO_SEEDS,
        total_timesteps=60_000,
        commission_rate=DEFAULT_COMMISSION,
        reward_mode="drawdown_penalty",
        dd_penalty_coef=0.5,
    )
    for sr in ppo_dd_suite.all_seeds:
        sr.model.save(models_dir / f"ppo_dd_seed_{sr.seed}.zip")

    # Assemble the 6 core strategies' Test signals
    strategy_signals: dict[str, np.ndarray] = {
        "Buy & Hold": buy_and_hold_signals(test_bt),
        "SMA20 > SMA50": sma_crossover_signals(test_bt),
        "LogisticRegression": cls_artifacts["LogisticRegression"].test_signals,
        "LightGBM": cls_artifacts["LightGBM"].test_signals,
        "CatBoost": cls_artifacts["CatBoost"].test_signals,
        "PPO": ppo_suite.best_result.test_signals,
    }

    # --- Experiment 1: Main 6-Strategy Benchmark ---
    print("4. Running Experiment 1: Main 6-Strategy Benchmark (2024-2026, next_open, 0.19% fee)...")
    exp1_rows: list[dict] = []
    equity_curves = pd.DataFrame(
        {
            "Date": pd.to_datetime(test_bt["Date"].iloc[1:]).dt.strftime("%Y-%m-%d").values,
            "Close": test_bt["Close"].iloc[1:].to_numpy(dtype=float),
        }
    )
    trades_payload: dict[str, dict] = {}

    for strat_name, sig in strategy_signals.items():
        bt = run_backtest(
            test_bt,
            sig,
            initial_capital=INITIAL_CAPITAL,
            commission_rate=DEFAULT_COMMISSION,
            belka_tax_rate=BELKA_TAX,
            execution="next_open",
        )
        exp1_rows.append({"strategy": strat_name, **bt.metrics})
        col_safe = strat_name
        equity_curves[f"{col_safe}_equity"] = bt.equity_df["EquityGross"].to_numpy()
        equity_curves[f"{col_safe}_drawdown"] = bt.equity_df["DrawdownPct"].to_numpy()
        trades_payload[strat_name] = {
            "markers": _extract_order_markers(test_bt, sig, execution="next_open"),
            "round_trips": [asdict(t) for t in bt.trades],
        }

    # PPO 3-seed summary and curves
    ppo_seed_rows: list[dict] = []
    ppo_seed_equities: list[np.ndarray] = []
    for sr in ppo_suite.all_seeds:
        ppo_seed_rows.append(
            {
                "seed": sr.seed,
                "is_best_val": sr.seed == ppo_suite.best_seed,
                "val_sharpe": round(sr.val_sharpe, 3),
                "val_exposure_pct": round(sr.val_exposure_pct, 2),
                **sr.test_backtest.metrics,
            }
        )
        eq_arr = sr.test_backtest.equity_df["EquityGross"].to_numpy()
        ppo_seed_equities.append(eq_arr)
        equity_curves[f"PPO_seed{sr.seed}_equity"] = eq_arr

    ppo_mat = np.vstack(ppo_seed_equities)
    equity_curves["PPO_mean_equity"] = np.mean(ppo_mat, axis=0)
    equity_curves["PPO_min_equity"] = np.min(ppo_mat, axis=0)
    equity_curves["PPO_max_equity"] = np.max(ppo_mat, axis=0)

    ppo_seeds_df = pd.DataFrame(ppo_seed_rows)
    ppo_seeds_df.to_csv(tables_dir / "ppo_seeds.csv", index=False)

    ppo_mean_row = {
        "strategy": f"PPO ({len(PPO_SEEDS)}-seed mean ± std)",
        "final_capital_gross": f"{ppo_seeds_df['final_capital_gross'].mean():.2f} ± {ppo_seeds_df['final_capital_gross'].std(ddof=1):.2f}",
        "final_capital_net_belka": f"{ppo_seeds_df['final_capital_net_belka'].mean():.2f} ± {ppo_seeds_df['final_capital_net_belka'].std(ddof=1):.2f}",
        "sharpe_ratio": f"{ppo_seeds_df['sharpe_ratio'].mean():.3f} ± {ppo_seeds_df['sharpe_ratio'].std(ddof=1):.3f}",
        "max_drawdown_pct": f"{ppo_seeds_df['max_drawdown_pct'].mean():.2f} ± {ppo_seeds_df['max_drawdown_pct'].std(ddof=1):.2f}",
        "exposure_pct": f"{ppo_seeds_df['exposure_pct'].mean():.2f} ± {ppo_seeds_df['exposure_pct'].std(ddof=1):.2f}",
        "n_round_trips": f"{ppo_seeds_df['n_round_trips'].mean():.1f} ± {ppo_seeds_df['n_round_trips'].std(ddof=1):.1f}",
    }

    exp1_df = pd.DataFrame(exp1_rows)
    exp1_df.to_csv(tables_dir / "exp1_main_benchmark.csv", index=False)
    equity_curves.to_csv(results_dir / "equity_curves.csv", index=False)

    signals_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(test_bt["Date"]).dt.strftime("%Y-%m-%d"),
            "Open": test_bt["Open"].to_numpy(dtype=float),
            "Close": test_bt["Close"].to_numpy(dtype=float),
            **{k: v for k, v in strategy_signals.items()},
        }
    )
    signals_df.to_csv(results_dir / "signals.csv", index=False)
    with open(results_dir / "trades.json", "w", encoding="utf-8") as fh:
        json.dump(trades_payload, fh, indent=2)

    # Supervised ML metrics & Regression vs Classification comparison
    ml_rows: list[dict] = []
    for name in ["LogisticRegression", "LightGBM", "CatBoost"]:
        art = cls_artifacts[name]
        ml_rows.append(
            {
                "model": name,
                "val_log_loss": art.val_log_loss,
                "val_sharpe": art.val_sharpe,
                "threshold_tau": round(art.threshold, 5),
                **art.test_ml_metrics,
            }
        )
    ml_df = pd.DataFrame(ml_rows)
    ml_df.to_csv(tables_dir / "exp1_ml_metrics.csv", index=False)

    reg_vs_cls_rows: list[dict] = []
    for name in ["LogisticRegression", "LightGBM", "CatBoost"]:
        art = cls_artifacts[name]
        bt_row = next(r for r in exp1_rows if r["strategy"] == name)
        reg_vs_cls_rows.append(
            {
                "family": name,
                "task": "Classification",
                "ic_spearman": art.test_ml_metrics["ic_spearman"],
                "primary_ml_metric": f"AUC={art.test_ml_metrics['roc_auc']:.4f}",
                "threshold_tau": round(art.threshold, 5),
                "final_capital_gross": bt_row["final_capital_gross"],
                "final_capital_net_belka": bt_row["final_capital_net_belka"],
                "sharpe_ratio": bt_row["sharpe_ratio"],
                "max_drawdown_pct": bt_row["max_drawdown_pct"],
                "exposure_pct": bt_row["exposure_pct"],
            }
        )
    for fam, reg_name in [("Ridge", "Ridge"), ("LightGBM", "LGBMRegressor"), ("CatBoost", "CatBoostRegressor")]:
        art = reg_artifacts[reg_name]
        m = art.test_backtest.metrics
        reg_vs_cls_rows.append(
            {
                "family": fam,
                "task": "Regression",
                "ic_spearman": art.test_ml_metrics["ic_spearman"],
                "primary_ml_metric": f"RMSE={art.test_ml_metrics['rmse']:.5f}, R2={art.test_ml_metrics['r2']:.4f}",
                "threshold_tau": round(art.threshold, 6),
                "final_capital_gross": m["final_capital_gross"],
                "final_capital_net_belka": m["final_capital_net_belka"],
                "sharpe_ratio": m["sharpe_ratio"],
                "max_drawdown_pct": m["max_drawdown_pct"],
                "exposure_pct": m["exposure_pct"],
            }
        )
    reg_vs_cls_df = pd.DataFrame(reg_vs_cls_rows)
    reg_vs_cls_df.to_csv(tables_dir / "exp1_reg_vs_cls.csv", index=False)

    # Feature importance
    fi_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "LightGBM": cls_artifacts["LightGBM"].feature_importances.reindex(feature_cols).to_numpy(),
            "CatBoost": cls_artifacts["CatBoost"].feature_importances.reindex(feature_cols).to_numpy(),
        }
    )
    fi_df["mean_importance"] = 0.5 * (fi_df["LightGBM"] + fi_df["CatBoost"])
    fi_df = fi_df.sort_values("mean_importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(tables_dir / "feature_importance.csv", index=False)

    # --- Experiment 2: Commission & Belka Tax Sensitivity ---
    print("5. Running Experiment 2: Commission (0%, 0.10%, 0.19%) & Belka Tax (19%)...")
    exp2_rows: list[dict] = []
    for strat_name, sig in strategy_signals.items():
        bt0 = run_backtest(
            test_bt, sig, initial_capital=INITIAL_CAPITAL, commission_rate=0.0, belka_tax_rate=BELKA_TAX, execution="next_open"
        )
        bt10 = run_backtest(
            test_bt, sig, initial_capital=INITIAL_CAPITAL, commission_rate=0.0010, belka_tax_rate=BELKA_TAX, execution="next_open"
        )
        bt19 = run_backtest(
            test_bt, sig, initial_capital=INITIAL_CAPITAL, commission_rate=0.0019, belka_tax_rate=BELKA_TAX, execution="next_open"
        )
        exp2_rows.append(
            {
                "strategy": strat_name,
                "cost_0pct_gross": bt0.metrics["final_capital_gross"],
                "cost_010pct_gross": bt10.metrics["final_capital_gross"],
                "cost_019pct_gross": bt19.metrics["final_capital_gross"],
                "cost_019pct_net_belka": bt19.metrics["final_capital_net_belka"],
                "commission_019pct_pln": bt19.metrics["total_commission_pln"],
                "belka_tax_pln": bt19.metrics["total_tax_belka_pln"],
                "fee_drag_pln": round(bt0.metrics["final_capital_gross"] - bt19.metrics["final_capital_gross"], 2),
                "sharpe_0pct": bt0.metrics["sharpe_ratio"],
                "sharpe_019pct": bt19.metrics["sharpe_ratio"],
                "n_round_trips": bt19.metrics["n_round_trips"],
            }
        )
    exp2_df = pd.DataFrame(exp2_rows)
    exp2_df.to_csv(tables_dir / "exp2_costs_belka.csv", index=False)

    # --- Experiment 3: Execution Realism (same_close vs next_open) ---
    print("6. Running Experiment 3: Execution Realism (Close_t vs Open_{t+1})...")
    exp3_rows: list[dict] = []
    for strat_name, sig in strategy_signals.items():
        bt_same = run_backtest(
            test_bt, sig, initial_capital=INITIAL_CAPITAL, commission_rate=DEFAULT_COMMISSION, belka_tax_rate=BELKA_TAX, execution="same_close"
        )
        bt_next = run_backtest(
            test_bt, sig, initial_capital=INITIAL_CAPITAL, commission_rate=DEFAULT_COMMISSION, belka_tax_rate=BELKA_TAX, execution="next_open"
        )
        exp3_rows.append(
            {
                "strategy": strat_name,
                "same_close_gross": bt_same.metrics["final_capital_gross"],
                "next_open_gross": bt_next.metrics["final_capital_gross"],
                "gap_cost_pln": round(bt_same.metrics["final_capital_gross"] - bt_next.metrics["final_capital_gross"], 2),
                "same_close_net_belka": bt_same.metrics["final_capital_net_belka"],
                "next_open_net_belka": bt_next.metrics["final_capital_net_belka"],
                "same_close_return_pct": bt_same.metrics["total_return_gross_pct"],
                "next_open_return_pct": bt_next.metrics["total_return_gross_pct"],
                "same_close_sharpe": bt_same.metrics["sharpe_ratio"],
                "next_open_sharpe": bt_next.metrics["sharpe_ratio"],
            }
        )
    exp3_df = pd.DataFrame(exp3_rows)
    exp3_df.to_csv(tables_dir / "exp3_execution_gap.csv", index=False)

    # --- Experiment 4: Overtrading Reduction Ablation (Single Threshold vs Hysteresis vs Min-Hold) ---
    print("7. Running Experiment 4: Hysteresis & Min-Hold Ablation (Overtrading Reduction)...")
    exp4_rows: list[dict] = []
    for name in ["LogisticRegression", "LightGBM", "CatBoost"]:
        art = cls_artifacts[name]
        bt_base = run_backtest(
            test_bt,
            art.test_signals,
            initial_capital=INITIAL_CAPITAL,
            commission_rate=DEFAULT_COMMISSION,
            belka_tax_rate=BELKA_TAX,
            execution="next_open",
        )
        bt_hyst = run_backtest(
            test_bt,
            art.test_signals_hysteresis,
            initial_capital=INITIAL_CAPITAL,
            commission_rate=DEFAULT_COMMISSION,
            belka_tax_rate=BELKA_TAX,
            execution="next_open",
        )
        bt_mh = run_backtest(
            test_bt,
            art.test_signals_min_hold,
            initial_capital=INITIAL_CAPITAL,
            commission_rate=DEFAULT_COMMISSION,
            belka_tax_rate=BELKA_TAX,
            execution="next_open",
        )
        equity_curves[f"{name}_hysteresis_equity"] = bt_hyst.equity_df["EquityGross"].to_numpy()
        equity_curves[f"{name}_min_hold_equity"] = bt_mh.equity_df["EquityGross"].to_numpy()
        exp4_rows.append(
            {
                "model": name,
                "base_tau": round(art.threshold, 5),
                "hyst_sell_tau": round(art.hysteresis_sell_threshold, 5),
                "hyst_buy_tau": round(art.hysteresis_buy_threshold, 5),
                "hyst_delta": round(art.hysteresis_delta, 5),
                "min_hold_days": int(art.min_hold_days),
                "base_gross": bt_base.metrics["final_capital_gross"],
                "hyst_gross": bt_hyst.metrics["final_capital_gross"],
                "min_hold_gross": bt_mh.metrics["final_capital_gross"],
                "diff_hyst_pln": round(
                    bt_hyst.metrics["final_capital_gross"] - bt_base.metrics["final_capital_gross"], 2
                ),
                "diff_min_hold_pln": round(
                    bt_mh.metrics["final_capital_gross"] - bt_base.metrics["final_capital_gross"], 2
                ),
                "base_net_belka": bt_base.metrics["final_capital_net_belka"],
                "hyst_net_belka": bt_hyst.metrics["final_capital_net_belka"],
                "min_hold_net_belka": bt_mh.metrics["final_capital_net_belka"],
                "base_sharpe": bt_base.metrics["sharpe_ratio"],
                "hyst_sharpe": bt_hyst.metrics["sharpe_ratio"],
                "min_hold_sharpe": bt_mh.metrics["sharpe_ratio"],
                "base_max_dd_pct": bt_base.metrics["max_drawdown_pct"],
                "hyst_max_dd_pct": bt_hyst.metrics["max_drawdown_pct"],
                "min_hold_max_dd_pct": bt_mh.metrics["max_drawdown_pct"],
                "base_round_trips": bt_base.metrics["n_round_trips"],
                "hyst_round_trips": bt_hyst.metrics["n_round_trips"],
                "min_hold_round_trips": bt_mh.metrics["n_round_trips"],
                "base_commission_pln": bt_base.metrics["total_commission_pln"],
                "hyst_commission_pln": bt_hyst.metrics["total_commission_pln"],
                "min_hold_commission_pln": bt_mh.metrics["total_commission_pln"],
                "hyst_exposure_pct": bt_hyst.metrics["exposure_pct"],
                "min_hold_exposure_pct": bt_mh.metrics["exposure_pct"],
            }
        )
    exp4_df = pd.DataFrame(exp4_rows)
    exp4_df.to_csv(tables_dir / "exp4_hysteresis.csv", index=False)

    # --- Experiment 5: PPO Reward Shaping Ablation (log_return vs drawdown_penalty, 5 seeds) ---
    print("8. Running Experiment 5: PPO Reward Shaping Ablation (log_return vs drawdown_penalty)...")
    ppo_dd_rows: list[dict] = []
    for sr in ppo_dd_suite.all_seeds:
        ppo_dd_rows.append(
            {
                "seed": sr.seed,
                "is_best_val": sr.seed == ppo_dd_suite.best_seed,
                "val_sharpe": round(sr.val_sharpe, 3),
                "val_exposure_pct": round(sr.val_exposure_pct, 2),
                **sr.test_backtest.metrics,
            }
        )
    ppo_dd_df = pd.DataFrame(ppo_dd_rows)
    ppo_dd_df.to_csv(tables_dir / "ppo_dd_seeds.csv", index=False)

    exp5_rows: list[dict] = []
    for label, sdf, best_seed in [
        ("PPO (log_return)", ppo_seeds_df, ppo_suite.best_seed),
        ("PPO (drawdown_penalty)", ppo_dd_df, ppo_dd_suite.best_seed),
    ]:
        best_r = sdf[sdf["seed"] == best_seed].iloc[0]
        exp5_rows.append(
            {
                "reward_mode": label,
                "n_seeds": len(sdf),
                "best_val_seed": int(best_seed),
                "mean_gross_pln": round(float(sdf["final_capital_gross"].mean()), 2),
                "std_gross_pln": round(float(sdf["final_capital_gross"].std(ddof=1)), 2),
                "mean_net_belka_pln": round(float(sdf["final_capital_net_belka"].mean()), 2),
                "mean_sharpe": round(float(sdf["sharpe_ratio"].mean()), 3),
                "std_sharpe": round(float(sdf["sharpe_ratio"].std(ddof=1)), 3),
                "mean_max_dd_pct": round(float(sdf["max_drawdown_pct"].mean()), 2),
                "std_max_dd_pct": round(float(sdf["max_drawdown_pct"].std(ddof=1)), 2),
                "mean_exposure_pct": round(float(sdf["exposure_pct"].mean()), 2),
                "mean_round_trips": round(float(sdf["n_round_trips"].mean()), 1),
                "best_val_gross_pln": round(float(best_r["final_capital_gross"]), 2),
                "best_val_sharpe": round(float(best_r["sharpe_ratio"]), 3),
                "best_val_max_dd_pct": round(float(best_r["max_drawdown_pct"]), 2),
            }
        )
    exp5_df = pd.DataFrame(exp5_rows)
    exp5_df.to_csv(tables_dir / "exp5_ppo_reward.csv", index=False)

    equity_curves.to_csv(results_dir / "equity_curves.csv", index=False)

    # Save metadata summary JSON
    summary_meta = {
        "audit": full_audit,
        "ppo_seeds": list(PPO_SEEDS),
        "ppo_best_seed": ppo_suite.best_seed,
        "ppo_mean_std": ppo_mean_row,
        "ppo_dd_best_seed": ppo_dd_suite.best_seed,
        "ppo_reward_ablation": exp5_rows,
        "classifiers": {
            k: {
                "threshold": v.threshold,
                "val_log_loss": v.val_log_loss,
                "val_sharpe": v.val_sharpe,
                "hysteresis_buy_threshold": v.hysteresis_buy_threshold,
                "hysteresis_sell_threshold": v.hysteresis_sell_threshold,
                "hysteresis_delta": v.hysteresis_delta,
                "hysteresis_val_sharpe": v.hysteresis_val_sharpe,
                "min_hold_days": v.min_hold_days,
                "min_hold_val_sharpe": v.min_hold_val_sharpe,
                "best_params": v.best_params,
                "test_ml_metrics": v.test_ml_metrics,
            }
            for k, v in cls_artifacts.items()
        },
        "regressors": {
            k: {
                "threshold": v.threshold,
                "val_rmse": v.val_rmse,
                "val_sharpe": v.val_sharpe,
                "best_params": v.best_params,
                "test_ml_metrics": v.test_ml_metrics,
            }
            for k, v in reg_artifacts.items()
        },
        "top_10_features": fi_df.head(10).to_dict(orient="records"),
    }
    with open(results_dir / "summary_meta.json", "w", encoding="utf-8") as fh:
        json.dump(summary_meta, fh, indent=2, ensure_ascii=False)

    print("\n=== EXP 1: MAIN BENCHMARK (2024-2026, next_open, 0.19% fee) ===")
    print(tabulate(exp1_df, headers="keys", tablefmt="github", showindex=False))
    print(f"\n=== PPO {len(PPO_SEEDS)}-SEED STABILITY ===")
    print(tabulate(ppo_seeds_df, headers="keys", tablefmt="github", showindex=False))
    print("\n=== ML METRICS (CLASSIFICATION) ===")
    print(tabulate(ml_df, headers="keys", tablefmt="github", showindex=False))
    print("\n=== REGRESSION VS CLASSIFICATION ===")
    print(tabulate(reg_vs_cls_df, headers="keys", tablefmt="github", showindex=False))
    print("\n=== EXP 2: COMMISSION & BELKA TAX SENSITIVITY ===")
    print(tabulate(exp2_df, headers="keys", tablefmt="github", showindex=False))
    print("\n=== EXP 3: EXECUTION GAP (Close_t vs Open_{t+1}) ===")
    print(tabulate(exp3_df, headers="keys", tablefmt="github", showindex=False))
    print("\n=== EXP 4: HYSTERESIS & MIN-HOLD ABLATION ===")
    print(tabulate(exp4_df, headers="keys", tablefmt="github", showindex=False))
    print("\n=== EXP 5: PPO REWARD SHAPING (5 SEEDS: log_return vs drawdown_penalty) ===")
    print(tabulate(exp5_df, headers="keys", tablefmt="github", showindex=False))
    print("\n=== PPO DRAWDOWN-PENALTY SEEDS ===")
    print(tabulate(ppo_dd_df, headers="keys", tablefmt="github", showindex=False))
    print("\n=== TOP 10 FEATURES (Mean Normalized Importance) ===")
    print(tabulate(fi_df.head(10), headers="keys", tablefmt="github", showindex=False))


if __name__ == "__main__":
    main()
