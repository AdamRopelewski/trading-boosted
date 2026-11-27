"""Baselines and Supervised ML models (LogisticRegression/Ridge, LightGBM, CatBoost)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.backtest import BacktestResult, run_backtest

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class SupervisedClassifierArtifact:
    name: str
    model: object
    threshold: float
    val_log_loss: float
    val_sharpe: float
    best_params: dict
    val_scores: np.ndarray
    test_scores: np.ndarray
    test_signals: np.ndarray
    test_ml_metrics: dict
    hysteresis_buy_threshold: float
    hysteresis_sell_threshold: float
    hysteresis_delta: float
    hysteresis_val_sharpe: float
    test_signals_hysteresis: np.ndarray
    min_hold_days: int
    min_hold_val_sharpe: float
    test_signals_min_hold: np.ndarray
    feature_importances: pd.Series | None = None


@dataclass
class SupervisedRegressorArtifact:
    name: str
    model: object
    threshold: float
    val_rmse: float
    val_sharpe: float
    best_params: dict
    test_preds: np.ndarray
    test_signals: np.ndarray
    test_ml_metrics: dict
    test_backtest: BacktestResult


def buy_and_hold_signals(df: pd.DataFrame) -> np.ndarray:
    """Always invested (1)."""
    return np.ones(len(df), dtype=int)


def sma_crossover_signals(df: pd.DataFrame) -> np.ndarray:
    """Invested (1) when SMA20 > SMA50 at close t, else cash (0)."""
    return (df["sma20_to_sma50"].to_numpy(dtype=float) > 0.0).astype(int)


def apply_hysteresis_signals(
    scores: np.ndarray, buy_tau: float, sell_tau: float
) -> np.ndarray:
    """Deadband hysteresis: enter Long when score > buy_tau, exit to Cash when score < sell_tau."""
    out = np.zeros(len(scores), dtype=int)
    pos = 0
    for i, s in enumerate(scores):
        if pos == 0 and s > buy_tau:
            pos = 1
        elif pos == 1 and s < sell_tau:
            pos = 0
        out[i] = pos
    return out


def _select_hysteresis_on_val(
    val_bt: pd.DataFrame,
    val_scores: np.ndarray,
    base_tau: float,
    commission_rate: float = 0.0019,
    min_exposure_pct: float = 30.0,
    max_exposure_pct: float = 90.0,
    min_round_trips: int = 8,
) -> tuple[float, float, float, float]:
    """Tune moderate deadband delta strictly around frozen base_tau on Validation."""
    s_std = float(np.std(val_scores))
    deltas = (
        np.unique(np.round([m * s_std for m in (0.15, 0.25, 0.35, 0.50, 0.65)], 5))
        if s_std > 1e-6
        else np.array([0.005, 0.01])
    )

    best_buy: float | None = None
    best_sell: float | None = None
    best_delta = 0.0
    best_sharpe = -np.inf

    for d in deltas:
        if d <= 1e-6:
            continue
        buy_t = float(base_tau + d)
        sell_t = float(base_tau - d)
        sig = apply_hysteresis_signals(val_scores, buy_t, sell_t)
        bt = run_backtest(
            val_bt,
            sig,
            commission_rate=commission_rate,
            belka_tax_rate=0.0,
            execution="next_open",
        )
        exp = bt.metrics["exposure_pct"]
        if exp < min_exposure_pct or exp > max_exposure_pct or bt.metrics["n_round_trips"] < min_round_trips:
            continue
        sharpe = bt.metrics["sharpe_ratio"]
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_buy = buy_t
            best_sell = sell_t
            best_delta = float(d)

    if best_buy is None or best_sell is None:
        best_delta = round(max(0.25 * s_std, 0.005), 5)
        best_buy = float(base_tau + best_delta)
        best_sell = float(base_tau - best_delta)
        sig = apply_hysteresis_signals(val_scores, best_buy, best_sell)
        bt = run_backtest(
            val_bt, sig, commission_rate=commission_rate, belka_tax_rate=0.0, execution="next_open"
        )
        best_sharpe = float(bt.metrics["sharpe_ratio"])

    return best_buy, best_sell, best_delta, float(best_sharpe)


def apply_min_hold_signals(raw_signals: np.ndarray, min_hold_days: int) -> np.ndarray:
    """Enforce minimum holding period (in trading days) after entering a Long position."""
    out = np.zeros(len(raw_signals), dtype=int)
    pos = 0
    days_held = 0
    for i, s in enumerate(raw_signals):
        s_int = int(s)
        if pos == 0:
            if s_int == 1:
                pos = 1
                days_held = 1
        else:
            if days_held < min_hold_days:
                days_held += 1
            elif s_int == 0:
                pos = 0
                days_held = 0
            else:
                days_held += 1
        out[i] = pos
    return out


def _select_min_hold_on_val(
    val_bt: pd.DataFrame,
    val_raw_signals: np.ndarray,
    commission_rate: float = 0.0019,
    candidates: tuple[int, ...] = (3, 5, 7, 10),
) -> tuple[int, float]:
    """Select min_hold_days on Validation backtest maximizing Sharpe."""
    best_days = candidates[0]
    best_sharpe = -np.inf
    for d in candidates:
        sig = apply_min_hold_signals(val_raw_signals, d)
        bt = run_backtest(
            val_bt,
            sig,
            commission_rate=commission_rate,
            belka_tax_rate=0.0,
            execution="next_open",
        )
        if bt.metrics["sharpe_ratio"] > best_sharpe:
            best_sharpe = float(bt.metrics["sharpe_ratio"])
            best_days = int(d)
    return best_days, best_sharpe


def _select_threshold_on_val(
    val_bt: pd.DataFrame,
    val_scores: np.ndarray,
    is_prob: bool,
    commission_rate: float = 0.0019,
    min_exposure_pct: float = 15.0,
    max_exposure_pct: float = 90.0,
) -> tuple[float, float]:
    """Choose signal threshold on Validation backtest maximizing Sharpe without collapsing to 0% or 100% hold."""
    if is_prob:
        fixed_grid = np.linspace(0.45, 0.58, 27)
        quant_grid = np.quantile(val_scores, np.linspace(0.15, 0.85, 15))
        candidates = np.unique(np.round(np.concatenate([fixed_grid, quant_grid]), 5))
    else:
        fixed_grid = np.array([-0.001, -0.0005, 0.0, 0.0005, 0.001, 0.002])
        quant_grid = np.quantile(val_scores, np.linspace(0.15, 0.85, 15))
        candidates = np.unique(np.round(np.concatenate([fixed_grid, quant_grid]), 6))

    best_tau: float | None = None
    best_sharpe = -np.inf

    for tau in candidates:
        sig = (val_scores > tau).astype(int)
        bt = run_backtest(
            val_bt,
            sig,
            commission_rate=commission_rate,
            belka_tax_rate=0.0,
            execution="next_open",
        )
        exp = bt.metrics["exposure_pct"]
        if exp < min_exposure_pct or exp > max_exposure_pct or bt.metrics["n_round_trips"] < 2:
            continue
        sharpe = bt.metrics["sharpe_ratio"]
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_tau = float(tau)

    if best_tau is None:
        best_tau = float(np.median(val_scores))
        sig = (val_scores > best_tau).astype(int)
        bt = run_backtest(
            val_bt, sig, commission_rate=commission_rate, belka_tax_rate=0.0, execution="next_open"
        )
        best_sharpe = float(bt.metrics["sharpe_ratio"])

    return best_tau, float(best_sharpe)


def _compute_cls_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    y_ret: np.ndarray,
    threshold: float,
) -> dict:
    preds = (probs > threshold).astype(int)
    ic, pval = spearmanr(probs, y_ret)
    return {
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "ic_spearman": round(float(ic), 4) if np.isfinite(ic) else 0.0,
        "ic_pvalue": round(float(pval), 4) if np.isfinite(pval) else 1.0,
    }


def _compute_reg_metrics(y_true: np.ndarray, preds: np.ndarray) -> dict:
    ic, pval = spearmanr(preds, y_true)
    return {
        "mae": round(float(mean_absolute_error(y_true, preds)), 6),
        "rmse": round(float(root_mean_squared_error(y_true, preds)), 6),
        "r2": round(float(r2_score(y_true, preds)), 5),
        "ic_spearman": round(float(ic), 4) if np.isfinite(ic) else 0.0,
        "ic_pvalue": round(float(pval), 4) if np.isfinite(pval) else 1.0,
    }


def train_supervised_classifiers(
    splits: dict[str, pd.DataFrame],
    feature_cols: list[str],
    commission_rate: float = 0.0019,
    seed: int = 42,
) -> dict[str, SupervisedClassifierArtifact]:
    """Train and Val-tune LogisticRegression, LightGBM, and CatBoost classifiers."""
    tr = splits["train_sup"]
    va = splits["val_sup"]
    te = splits["test_sup"]
    val_bt = splits["val_bt"]
    test_bt = splits["test_bt"]

    X_tr, y_tr = tr[feature_cols], tr["target_up"].to_numpy(dtype=int)
    X_va, y_va = va[feature_cols], va["target_up"].to_numpy(dtype=int)
    X_te, y_te = te[feature_cols], te["target_up"].to_numpy(dtype=int)
    y_te_ret = te["target_log_ret"].to_numpy(dtype=float)

    artifacts: dict[str, SupervisedClassifierArtifact] = {}

    # 1. LogisticRegression
    best_lr_loss = np.inf
    best_lr_model = None
    best_lr_c = 0.1
    for c_val in [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_val, max_iter=2000, random_state=seed)),
            ]
        )
        pipe.fit(X_tr, y_tr)
        val_p = pipe.predict_proba(X_va)[:, 1]
        ll = float(log_loss(y_va, val_p))
        if ll < best_lr_loss:
            best_lr_loss = ll
            best_lr_model = pipe
            best_lr_c = c_val

    lr_val_bt_scores = best_lr_model.predict_proba(val_bt[feature_cols])[:, 1]
    lr_tau, lr_val_sharpe = _select_threshold_on_val(
        val_bt, lr_val_bt_scores, is_prob=True, commission_rate=commission_rate
    )
    lr_h_buy, lr_h_sell, lr_h_delta, lr_h_sharpe = _select_hysteresis_on_val(
        val_bt, lr_val_bt_scores, lr_tau, commission_rate=commission_rate
    )
    lr_mh_days, lr_mh_sharpe = _select_min_hold_on_val(
        val_bt, (lr_val_bt_scores > lr_tau).astype(int), commission_rate=commission_rate
    )
    lr_te_scores = best_lr_model.predict_proba(X_te)[:, 1]
    lr_test_bt_scores = best_lr_model.predict_proba(test_bt[feature_cols])[:, 1]
    lr_test_sig = (lr_test_bt_scores > lr_tau).astype(int)
    artifacts["LogisticRegression"] = SupervisedClassifierArtifact(
        name="LogisticRegression",
        model=best_lr_model,
        threshold=lr_tau,
        val_log_loss=round(best_lr_loss, 5),
        val_sharpe=round(lr_val_sharpe, 3),
        best_params={"C": best_lr_c},
        val_scores=lr_val_bt_scores,
        test_scores=lr_test_bt_scores,
        test_signals=lr_test_sig,
        test_ml_metrics=_compute_cls_metrics(y_te, lr_te_scores, y_te_ret, lr_tau),
        hysteresis_buy_threshold=lr_h_buy,
        hysteresis_sell_threshold=lr_h_sell,
        hysteresis_delta=lr_h_delta,
        hysteresis_val_sharpe=round(lr_h_sharpe, 3),
        test_signals_hysteresis=apply_hysteresis_signals(lr_test_bt_scores, lr_h_buy, lr_h_sell),
        min_hold_days=lr_mh_days,
        min_hold_val_sharpe=round(lr_mh_sharpe, 3),
        test_signals_min_hold=apply_min_hold_signals(lr_test_sig, lr_mh_days),
        feature_importances=None,
    )

    # 2. LightGBM Classifier (Optuna 25 trials)
    def lgbm_obj(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "num_leaves": trial.suggest_int("num_leaves", 4, 24),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 150),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 0.9),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.9),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 50.0, log=True),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        clf = LGBMClassifier(**params)
        clf.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            callbacks=[early_stopping(stopping_rounds=40, verbose=False)],
        )
        p = clf.predict_proba(X_va)[:, 1]
        return float(log_loss(y_va, p))

    lgbm_study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    lgbm_study.optimize(lgbm_obj, n_trials=25)
    lgbm_best_params = {
        **lgbm_study.best_params,
        "subsample_freq": 1,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    lgbm_model = LGBMClassifier(**lgbm_best_params)
    lgbm_model.fit(
        X_tr,
        y_tr,
        eval_X=X_va,
        eval_y=y_va,
        callbacks=[early_stopping(stopping_rounds=40, verbose=False)],
    )
    lgbm_val_loss = float(log_loss(y_va, lgbm_model.predict_proba(X_va)[:, 1]))
    lgbm_val_bt_scores = lgbm_model.predict_proba(val_bt[feature_cols])[:, 1]
    lgbm_tau, lgbm_val_sharpe = _select_threshold_on_val(
        val_bt, lgbm_val_bt_scores, is_prob=True, commission_rate=commission_rate
    )
    lgbm_h_buy, lgbm_h_sell, lgbm_h_delta, lgbm_h_sharpe = _select_hysteresis_on_val(
        val_bt, lgbm_val_bt_scores, lgbm_tau, commission_rate=commission_rate
    )
    lgbm_mh_days, lgbm_mh_sharpe = _select_min_hold_on_val(
        val_bt, (lgbm_val_bt_scores > lgbm_tau).astype(int), commission_rate=commission_rate
    )
    lgbm_te_scores = lgbm_model.predict_proba(X_te)[:, 1]
    lgbm_test_bt_scores = lgbm_model.predict_proba(test_bt[feature_cols])[:, 1]
    lgbm_test_sig = (lgbm_test_bt_scores > lgbm_tau).astype(int)
    lgbm_imp = pd.Series(lgbm_model.feature_importances_, index=feature_cols, dtype=float)
    if lgbm_imp.sum() > 0:
        lgbm_imp = lgbm_imp / lgbm_imp.sum()

    artifacts["LightGBM"] = SupervisedClassifierArtifact(
        name="LightGBM",
        model=lgbm_model,
        threshold=lgbm_tau,
        val_log_loss=round(lgbm_val_loss, 5),
        val_sharpe=round(lgbm_val_sharpe, 3),
        best_params={
            **lgbm_study.best_params,
            "best_iteration": int(lgbm_model.best_iteration_ or lgbm_study.best_params["n_estimators"]),
        },
        val_scores=lgbm_val_bt_scores,
        test_scores=lgbm_test_bt_scores,
        test_signals=lgbm_test_sig,
        test_ml_metrics=_compute_cls_metrics(y_te, lgbm_te_scores, y_te_ret, lgbm_tau),
        hysteresis_buy_threshold=lgbm_h_buy,
        hysteresis_sell_threshold=lgbm_h_sell,
        hysteresis_delta=lgbm_h_delta,
        hysteresis_val_sharpe=round(lgbm_h_sharpe, 3),
        test_signals_hysteresis=apply_hysteresis_signals(lgbm_test_bt_scores, lgbm_h_buy, lgbm_h_sell),
        min_hold_days=lgbm_mh_days,
        min_hold_val_sharpe=round(lgbm_mh_sharpe, 3),
        test_signals_min_hold=apply_min_hold_signals(lgbm_test_sig, lgbm_mh_days),
        feature_importances=lgbm_imp,
    )

    # 3. CatBoost Classifier (Optuna 20 trials)
    def cat_obj(trial: optuna.Trial) -> float:
        params = {
            "iterations": trial.suggest_int("iterations", 200, 800),
            "depth": trial.suggest_int("depth", 2, 5),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 3.0, 50.0, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "random_seed": seed,
            "verbose": 0,
            "allow_writing_files": False,
        }
        clf = CatBoostClassifier(**params)
        clf.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
        p = clf.predict_proba(X_va)[:, 1]
        return float(log_loss(y_va, p))

    cat_study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    cat_study.optimize(cat_obj, n_trials=20)
    cat_best_params = {
        **cat_study.best_params,
        "random_seed": seed,
        "verbose": 0,
        "allow_writing_files": False,
    }
    cat_model = CatBoostClassifier(**cat_best_params)
    cat_model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
    cat_val_loss = float(log_loss(y_va, cat_model.predict_proba(X_va)[:, 1]))
    cat_val_bt_scores = cat_model.predict_proba(val_bt[feature_cols])[:, 1]
    cat_tau, cat_val_sharpe = _select_threshold_on_val(
        val_bt, cat_val_bt_scores, is_prob=True, commission_rate=commission_rate
    )
    cat_h_buy, cat_h_sell, cat_h_delta, cat_h_sharpe = _select_hysteresis_on_val(
        val_bt, cat_val_bt_scores, cat_tau, commission_rate=commission_rate
    )
    cat_mh_days, cat_mh_sharpe = _select_min_hold_on_val(
        val_bt, (cat_val_bt_scores > cat_tau).astype(int), commission_rate=commission_rate
    )
    cat_te_scores = cat_model.predict_proba(X_te)[:, 1]
    cat_test_bt_scores = cat_model.predict_proba(test_bt[feature_cols])[:, 1]
    cat_test_sig = (cat_test_bt_scores > cat_tau).astype(int)
    cat_imp = pd.Series(cat_model.get_feature_importance(), index=feature_cols, dtype=float)
    if cat_imp.sum() > 0:
        cat_imp = cat_imp / cat_imp.sum()

    artifacts["CatBoost"] = SupervisedClassifierArtifact(
        name="CatBoost",
        model=cat_model,
        threshold=cat_tau,
        val_log_loss=round(cat_val_loss, 5),
        val_sharpe=round(cat_val_sharpe, 3),
        best_params={
            **cat_study.best_params,
            "best_iteration": int(cat_model.get_best_iteration() or cat_study.best_params["iterations"]),
        },
        val_scores=cat_val_bt_scores,
        test_scores=cat_test_bt_scores,
        test_signals=cat_test_sig,
        test_ml_metrics=_compute_cls_metrics(y_te, cat_te_scores, y_te_ret, cat_tau),
        hysteresis_buy_threshold=cat_h_buy,
        hysteresis_sell_threshold=cat_h_sell,
        hysteresis_delta=cat_h_delta,
        hysteresis_val_sharpe=round(cat_h_sharpe, 3),
        test_signals_hysteresis=apply_hysteresis_signals(cat_test_bt_scores, cat_h_buy, cat_h_sell),
        min_hold_days=cat_mh_days,
        min_hold_val_sharpe=round(cat_mh_sharpe, 3),
        test_signals_min_hold=apply_min_hold_signals(cat_test_sig, cat_mh_days),
        feature_importances=cat_imp,
    )

    return artifacts


def train_supervised_regressors(
    splits: dict[str, pd.DataFrame],
    feature_cols: list[str],
    commission_rate: float = 0.0019,
    seed: int = 42,
) -> dict[str, SupervisedRegressorArtifact]:
    """Train companion regression models (Ridge, LGBMRegressor, CatBoostRegressor) for Reg vs Cls comparison."""
    tr = splits["train_sup"]
    va = splits["val_sup"]
    te = splits["test_sup"]
    val_bt = splits["val_bt"]
    test_bt = splits["test_bt"]

    X_tr, y_tr = tr[feature_cols], tr["target_log_ret"].to_numpy(dtype=float)
    X_va, y_va = va[feature_cols], va["target_log_ret"].to_numpy(dtype=float)
    X_te, y_te = te[feature_cols], te["target_log_ret"].to_numpy(dtype=float)

    artifacts: dict[str, SupervisedRegressorArtifact] = {}

    # 1. Ridge
    best_ridge_rmse = np.inf
    best_ridge_model = None
    best_alpha = 100.0
    for alpha in [1.0, 10.0, 50.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]:
        pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=alpha))])
        pipe.fit(X_tr, y_tr)
        val_p = pipe.predict(X_va)
        rmse = float(root_mean_squared_error(y_va, val_p))
        if rmse < best_ridge_rmse:
            best_ridge_rmse = rmse
            best_ridge_model = pipe
            best_alpha = alpha

    ridge_val_scores = best_ridge_model.predict(val_bt[feature_cols])
    ridge_tau, ridge_val_sharpe = _select_threshold_on_val(
        val_bt, ridge_val_scores, is_prob=False, commission_rate=commission_rate
    )
    ridge_te_preds = best_ridge_model.predict(X_te)
    ridge_test_scores = best_ridge_model.predict(test_bt[feature_cols])
    ridge_sig = (ridge_test_scores > ridge_tau).astype(int)
    artifacts["Ridge"] = SupervisedRegressorArtifact(
        name="Ridge",
        model=best_ridge_model,
        threshold=ridge_tau,
        val_rmse=round(best_ridge_rmse, 6),
        val_sharpe=round(ridge_val_sharpe, 3),
        best_params={"alpha": best_alpha},
        test_preds=ridge_te_preds,
        test_signals=ridge_sig,
        test_ml_metrics=_compute_reg_metrics(y_te, ridge_te_preds),
        test_backtest=run_backtest(test_bt, ridge_sig, commission_rate=commission_rate),
    )

    # 2. LGBMRegressor
    def lgbm_reg_obj(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "num_leaves": trial.suggest_int("num_leaves", 4, 24),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 150),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 0.9),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.9),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 50.0, log=True),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        reg = LGBMRegressor(**params)
        reg.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            callbacks=[early_stopping(stopping_rounds=40, verbose=False)],
        )
        return float(root_mean_squared_error(y_va, reg.predict(X_va)))

    lgbm_study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    lgbm_study.optimize(lgbm_reg_obj, n_trials=25)
    lgbm_reg = LGBMRegressor(
        **lgbm_study.best_params, subsample_freq=1, random_state=seed, n_jobs=-1, verbose=-1
    )
    lgbm_reg.fit(
        X_tr,
        y_tr,
        eval_X=X_va,
        eval_y=y_va,
        callbacks=[early_stopping(stopping_rounds=40, verbose=False)],
    )
    lgbm_rmse = float(root_mean_squared_error(y_va, lgbm_reg.predict(X_va)))
    lgbm_val_scores = lgbm_reg.predict(val_bt[feature_cols])
    lgbm_tau, lgbm_val_sharpe = _select_threshold_on_val(
        val_bt, lgbm_val_scores, is_prob=False, commission_rate=commission_rate
    )
    lgbm_te_preds = lgbm_reg.predict(X_te)
    lgbm_test_scores = lgbm_reg.predict(test_bt[feature_cols])
    lgbm_sig = (lgbm_test_scores > lgbm_tau).astype(int)
    artifacts["LGBMRegressor"] = SupervisedRegressorArtifact(
        name="LGBMRegressor",
        model=lgbm_reg,
        threshold=lgbm_tau,
        val_rmse=round(lgbm_rmse, 6),
        val_sharpe=round(lgbm_val_sharpe, 3),
        best_params=dict(lgbm_study.best_params),
        test_preds=lgbm_te_preds,
        test_signals=lgbm_sig,
        test_ml_metrics=_compute_reg_metrics(y_te, lgbm_te_preds),
        test_backtest=run_backtest(test_bt, lgbm_sig, commission_rate=commission_rate),
    )

    # 3. CatBoostRegressor
    def cat_reg_obj(trial: optuna.Trial) -> float:
        params = {
            "iterations": trial.suggest_int("iterations", 200, 800),
            "depth": trial.suggest_int("depth", 2, 5),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 3.0, 50.0, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "random_seed": seed,
            "verbose": 0,
            "allow_writing_files": False,
        }
        reg = CatBoostRegressor(**params)
        reg.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
        return float(root_mean_squared_error(y_va, reg.predict(X_va)))

    cat_study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    cat_study.optimize(cat_reg_obj, n_trials=20)
    cat_reg = CatBoostRegressor(
        **cat_study.best_params, random_seed=seed, verbose=0, allow_writing_files=False
    )
    cat_reg.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
    cat_rmse = float(root_mean_squared_error(y_va, cat_reg.predict(X_va)))
    cat_val_scores = cat_reg.predict(val_bt[feature_cols])
    cat_tau, cat_val_sharpe = _select_threshold_on_val(
        val_bt, cat_val_scores, is_prob=False, commission_rate=commission_rate
    )
    cat_te_preds = cat_reg.predict(X_te)
    cat_test_scores = cat_reg.predict(test_bt[feature_cols])
    cat_sig = (cat_test_scores > cat_tau).astype(int)
    artifacts["CatBoostRegressor"] = SupervisedRegressorArtifact(
        name="CatBoostRegressor",
        model=cat_reg,
        threshold=cat_tau,
        val_rmse=round(cat_rmse, 6),
        val_sharpe=round(cat_val_sharpe, 3),
        best_params=dict(cat_study.best_params),
        test_preds=cat_te_preds,
        test_signals=cat_sig,
        test_ml_metrics=_compute_reg_metrics(y_te, cat_te_preds),
        test_backtest=run_backtest(test_bt, cat_sig, commission_rate=commission_rate),
    )

    return artifacts
