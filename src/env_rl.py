"""Gymnasium Long-Only trading environment for PPO agent training and rollout."""

from __future__ import annotations

from typing import Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class TradingEnv(gym.Env):
    """Daily Long-Only WIG20TR trading environment with next-open execution and commission."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        X_scaled: np.ndarray,
        opens: np.ndarray,
        closes: np.ndarray,
        commission_rate: float = 0.0019,
        reward_scale: float = 100.0,
        reward_mode: Literal["log_return", "drawdown_penalty"] = "log_return",
        dd_penalty_coef: float = 0.5,
        initial_capital: float = 10_000.0,
        random_start: bool = False,
        max_episode_steps: int | None = None,
    ) -> None:
        super().__init__()
        if len(X_scaled) != len(opens) or len(opens) != len(closes):
            raise ValueError("X_scaled, opens, and closes must have identical length")
        if len(X_scaled) < 2:
            raise ValueError("Need at least 2 rows to simulate steps")

        self.X_scaled = np.asarray(X_scaled, dtype=np.float32)
        self.opens = np.asarray(opens, dtype=np.float64)
        self.closes = np.asarray(closes, dtype=np.float64)
        self.commission_rate = float(commission_rate)
        self.reward_scale = float(reward_scale)
        self.reward_mode = reward_mode
        self.dd_penalty_coef = float(dd_penalty_coef)
        self.initial_capital = float(initial_capital)
        self.random_start = bool(random_start)
        self.max_episode_steps = max_episode_steps

        n_features = self.X_scaled.shape[1]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(n_features + 2,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)

        self.t = 0
        self.end_t = len(self.closes) - 1
        self.pos = 0
        self.cash = self.initial_capital
        self.units = 0.0
        self.equity = self.initial_capital
        self.peak_equity = self.initial_capital
        self.entry_price = 0.0

    def _get_obs(self) -> np.ndarray:
        if self.pos == 1 and self.entry_price > 0.0:
            unrealized = float(np.clip(self.closes[self.t] / self.entry_price - 1.0, -0.5, 0.5))
        else:
            unrealized = 0.0
        portfolio_state = np.array([float(self.pos), unrealized], dtype=np.float32)
        return np.concatenate([self.X_scaled[self.t], portfolio_state])

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        max_idx = len(self.closes) - 1
        if self.random_start and self.max_episode_steps is not None and max_idx > self.max_episode_steps:
            self.t = int(self.np_random.integers(0, max_idx - self.max_episode_steps + 1))
            self.end_t = self.t + self.max_episode_steps
        else:
            self.t = 0
            self.end_t = max_idx

        self.pos = 0
        self.cash = self.initial_capital
        self.units = 0.0
        self.equity = self.initial_capital
        self.peak_equity = self.initial_capital
        self.entry_price = 0.0
        return self._get_obs(), {"equity": self.equity, "pos": self.pos}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        target_pos = int(action)
        prev_equity = self.equity
        prev_dd = max(0.0, 1.0 - prev_equity / max(self.peak_equity, 1e-8))
        next_t = self.t + 1
        exec_price = float(self.opens[next_t])

        if target_pos != self.pos:
            if target_pos == 1:
                notional = self.cash / (1.0 + self.commission_rate)
                self.units = notional / exec_price
                self.cash = 0.0
                self.entry_price = exec_price
                self.pos = 1
            else:
                self.cash = self.units * exec_price * (1.0 - self.commission_rate)
                self.units = 0.0
                self.entry_price = 0.0
                self.pos = 0

        self.t = next_t
        new_equity = float(self.cash + self.units * self.closes[self.t])
        self.peak_equity = max(self.peak_equity, new_equity)
        new_dd = max(0.0, 1.0 - new_equity / max(self.peak_equity, 1e-8))
        dd_increase = max(0.0, new_dd - prev_dd)

        log_ret = float(np.log(max(new_equity, 1e-8) / max(prev_equity, 1e-8)))
        if self.reward_mode == "drawdown_penalty":
            reward = float(self.reward_scale * (log_ret - self.dd_penalty_coef * dd_increase))
        else:
            reward = float(self.reward_scale * log_ret)
        self.equity = new_equity

        terminated = bool(self.t >= self.end_t)
        truncated = False
        return self._get_obs(), reward, terminated, truncated, {"equity": self.equity, "pos": self.pos}
