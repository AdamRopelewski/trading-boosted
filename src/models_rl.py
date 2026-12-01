"""PPO agent training across multiple seeds and deterministic policy rollout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from src.backtest import BacktestResult, run_backtest
from src.env_rl import TradingEnv


@dataclass
class PPOSeedResult:
    seed: int
    model: PPO
    val_signals: np.ndarray
    val_sharpe: float
    val_exposure_pct: float
    test_signals: np.ndarray
    test_backtest: BacktestResult


@dataclass
class PPOSuiteArtifact:
    scaler: StandardScaler
    best_seed: int
    best_result: PPOSeedResult
    all_seeds: list[PPOSeedResult]


def rollout_ppo_signals(
    model: PPO,
    X_scaled: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    commission_rate: float = 0.0019,
) -> np.ndarray:
    """Run deterministic policy rollout on a chronological window and return 0/1 signals aligned to rows."""
    env = TradingEnv(
        X_scaled=X_scaled,
        opens=opens,
        closes=closes,
        commission_rate=commission_rate,
        random_start=False,
        max_episode_steps=None,
    )
    obs, _ = env.reset(seed=0)
    actions: list[int] = []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        act_int = int(action)
        actions.append(act_int)
        obs, _, terminated, truncated, _ = env.step(act_int)
        done = terminated or truncated

    # actions has length len(X_scaled) - 1 (for steps 0..M-1 -> days 1..M); append final action to match df_window length
    actions.append(actions[-1])
    return np.asarray(actions, dtype=int)


def train_and_evaluate_ppo(
    splits: dict[str, pd.DataFrame],
    feature_cols: list[str],
    seeds: tuple[int, ...] = (42, 123, 777, 1024, 2025),
    total_timesteps: int = 60_000,
    commission_rate: float = 0.0019,
    reward_mode: str = "log_return",
    dd_penalty_coef: float = 0.5,
) -> PPOSuiteArtifact:
    """Train PPO across multiple seeds strictly on Train, select representative on Val, evaluate all on Test."""
    train_df = splits["train_full"]
    val_bt = splits["val_bt"]
    test_bt = splits["test_bt"]

    scaler = StandardScaler()
    X_train = np.clip(scaler.fit_transform(train_df[feature_cols]), -10.0, 10.0)
    X_val = np.clip(scaler.transform(val_bt[feature_cols]), -10.0, 10.0)
    X_test = np.clip(scaler.transform(test_bt[feature_cols]), -10.0, 10.0)

    train_opens = train_df["Open"].to_numpy(dtype=np.float64)
    train_closes = train_df["Close"].to_numpy(dtype=np.float64)
    val_opens = val_bt["Open"].to_numpy(dtype=np.float64)
    val_closes = val_bt["Close"].to_numpy(dtype=np.float64)
    test_opens = test_bt["Open"].to_numpy(dtype=np.float64)
    test_closes = test_bt["Close"].to_numpy(dtype=np.float64)

    # Validate Gymnasium API compliance once
    check_env(
        TradingEnv(
            X_scaled=X_train,
            opens=train_opens,
            closes=train_closes,
            commission_rate=commission_rate,
            reward_mode=reward_mode,
            dd_penalty_coef=dd_penalty_coef,
            random_start=True,
            max_episode_steps=504,
        ),
        warn=True,
    )

    seed_results: list[PPOSeedResult] = []
    for seed in seeds:
        env = TradingEnv(
            X_scaled=X_train,
            opens=train_opens,
            closes=train_closes,
            commission_rate=commission_rate,
            reward_mode=reward_mode,
            dd_penalty_coef=dd_penalty_coef,
            random_start=True,
            max_episode_steps=504,
        )
        model = PPO(
            policy="MlpPolicy",
            env=env,
            device="cpu",
            seed=seed,
            verbose=0,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.02,
            policy_kwargs={"net_arch": [64, 64]},
        )
        model.learn(total_timesteps=total_timesteps)

        val_sig = rollout_ppo_signals(
            model, X_val, val_opens, val_closes, commission_rate=commission_rate
        )
        val_bt_res = run_backtest(
            val_bt, val_sig, commission_rate=commission_rate, belka_tax_rate=0.0, execution="next_open"
        )

        test_sig = rollout_ppo_signals(
            model, X_test, test_opens, test_closes, commission_rate=commission_rate
        )
        test_bt_res = run_backtest(
            test_bt, test_sig, commission_rate=commission_rate, belka_tax_rate=0.19, execution="next_open"
        )

        seed_results.append(
            PPOSeedResult(
                seed=seed,
                model=model,
                val_signals=val_sig,
                val_sharpe=float(val_bt_res.metrics["sharpe_ratio"]),
                val_exposure_pct=float(val_bt_res.metrics["exposure_pct"]),
                test_signals=test_sig,
                test_backtest=test_bt_res,
            )
        )

    # Prefer non-degenerate seeds (0 < exposure < 100 or >= 10% exposure) when picking representative on Val
    active = [r for r in seed_results if 5.0 <= r.val_exposure_pct <= 99.5]
    pool = active if active else seed_results
    best_res = max(pool, key=lambda r: r.val_sharpe)

    return PPOSuiteArtifact(
        scaler=scaler,
        best_seed=best_res.seed,
        best_result=best_res,
        all_seeds=seed_results,
    )
