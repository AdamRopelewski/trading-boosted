"""Portfolio backtest engine (10 000 PLN, Long-Only, GPW commission, Polish 19% Belka tax)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass
class TradeRecord:
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    net_pnl: float
    trade_return_pct: float
    holding_days: int


@dataclass
class BacktestResult:
    equity_df: pd.DataFrame
    trades: list[TradeRecord]
    metrics: dict


def _simulate_ledger(
    dates: pd.DatetimeIndex,
    opens: np.ndarray,
    closes: np.ndarray,
    signals: np.ndarray,
    initial_capital: float,
    commission_rate: float,
    belka_tax_rate: float,
    execution: Literal["next_open", "same_close"],
) -> tuple[np.ndarray, np.ndarray, list[TradeRecord], float, float, int]:
    """Run deterministic Long-Only portfolio simulation from day 1..M (row 0 is prior decision)."""
    n_rows = len(dates)
    equity = np.empty(n_rows - 1, dtype=float)
    positions = np.empty(n_rows - 1, dtype=int)
    trades: list[TradeRecord] = []

    cash = float(initial_capital)
    units = 0.0
    pos = 0
    cost_basis = 0.0
    realized_pnl_year = 0.0
    total_commission = 0.0
    total_tax = 0.0
    n_orders = 0

    entry_date = ""
    entry_price = 0.0
    entry_idx = 0

    for i in range(1, n_rows):
        target_pos = int(signals[i - 1])
        if target_pos not in (0, 1):
            raise ValueError(f"Signal must be 0 or 1, got {target_pos}")

        exec_price = float(opens[i]) if execution == "next_open" else float(closes[i - 1])

        if target_pos != pos:
            if target_pos == 1:
                # BUY: invest entire cash balance minus brokerage commission
                notional = cash / (1.0 + commission_rate)
                fee = cash - notional
                units = notional / exec_price
                cost_basis = cash  # cost basis includes buy fee per PIT-38
                cash = 0.0
                pos = 1
                total_commission += fee
                n_orders += 1
                entry_date = dates[i].strftime("%Y-%m-%d")
                entry_price = exec_price
                entry_idx = i
            else:
                # SELL: liquidate all units minus brokerage commission
                gross_proceeds = units * exec_price
                fee = gross_proceeds * commission_rate
                net_proceeds = gross_proceeds - fee
                pnl = net_proceeds - cost_basis
                realized_pnl_year += pnl
                cash = net_proceeds
                trades.append(
                    TradeRecord(
                        entry_date=entry_date,
                        exit_date=dates[i].strftime("%Y-%m-%d"),
                        entry_price=entry_price,
                        exit_price=exec_price,
                        net_pnl=float(pnl),
                        trade_return_pct=float(net_proceeds / cost_basis - 1.0) * 100.0,
                        holding_days=i - entry_idx,
                    )
                )
                units = 0.0
                cost_basis = 0.0
                pos = 0
                total_commission += fee
                n_orders += 1

        close_i = float(closes[i])
        port_value = cash + units * close_i

        # Year-end Belka tax settlement (for completed calendar years before final test day)
        if belka_tax_rate > 0.0 and i < n_rows - 1 and dates[i + 1].year > dates[i].year:
            if realized_pnl_year > 0.0:
                tax = min(belka_tax_rate * realized_pnl_year, port_value)
                total_tax += tax
                if pos == 0:
                    cash -= tax
                else:
                    units_sold = min(units, tax / close_i)
                    frac_kept = (units - units_sold) / units if units > 0 else 0.0
                    units -= units_sold
                    cost_basis *= frac_kept
                port_value = cash + units * close_i
            realized_pnl_year = 0.0

        equity[i - 1] = port_value
        positions[i - 1] = pos

    # Final day liquidation tax settlement (only when belka_tax_rate > 0)
    if belka_tax_rate > 0.0:
        final_close = float(closes[-1])
        if pos == 1 and units > 0.0:
            gross_proceeds = units * final_close
            fee = gross_proceeds * commission_rate
            net_proceeds = gross_proceeds - fee
            realized_pnl_year += net_proceeds - cost_basis
            cash = net_proceeds
            units = 0.0
            total_commission += fee
        if realized_pnl_year > 0.0:
            tax = min(belka_tax_rate * realized_pnl_year, cash)
            cash -= tax
            total_tax += tax
        equity[-1] = cash

    return equity, positions, trades, total_commission, total_tax, n_orders


def compute_financial_metrics(
    dates: pd.DatetimeIndex,
    equity_gross: np.ndarray,
    equity_net: np.ndarray,
    positions: np.ndarray,
    trades: list[TradeRecord],
    initial_capital: float,
    total_commission: float,
    total_tax: float,
    n_orders: int,
) -> dict:
    """Compute portfolio metrics from gross daily equity series plus final net-of-Belka capital."""
    prev_eq = np.concatenate([[initial_capital], equity_gross[:-1]])
    daily_ret = equity_gross / prev_eq - 1.0

    final_gross = float(equity_gross[-1])
    final_net = float(equity_net[-1])
    total_ret_gross = (final_gross / initial_capital - 1.0) * 100.0
    total_ret_net = (final_net / initial_capital - 1.0) * 100.0

    days = max((dates[-1] - dates[1]).days, 1)
    years = days / 365.25
    cagr = ((final_gross / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if years > 0 else 0.0

    std_ret = float(np.std(daily_ret, ddof=1)) if len(daily_ret) > 1 else 0.0
    mean_ret = float(np.mean(daily_ret))
    sharpe = (mean_ret / std_ret) * np.sqrt(252.0) if std_ret > 1e-12 else 0.0

    downside = np.minimum(daily_ret, 0.0)
    downside_rms = float(np.sqrt(np.mean(downside ** 2)))
    sortino = (mean_ret / downside_rms) * np.sqrt(252.0) if downside_rms > 1e-12 else 0.0

    curve_with_start = np.concatenate([[initial_capital], equity_gross])
    running_max = np.maximum.accumulate(curve_with_start)
    drawdowns = curve_with_start / running_max - 1.0
    max_dd = float(np.min(drawdowns)) * 100.0
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-8 else 0.0

    n_round_trips = len(trades)
    if n_round_trips > 0:
        wins = [t.net_pnl for t in trades if t.net_pnl > 0]
        losses = [abs(t.net_pnl) for t in trades if t.net_pnl < 0]
        win_rate = (len(wins) / n_round_trips) * 100.0
        profit_factor = (sum(wins) / sum(losses)) if sum(losses) > 1e-12 else (np.inf if wins else 0.0)
    else:
        win_rate = 0.0
        profit_factor = 0.0

    exposure = float(np.mean(positions)) * 100.0

    return {
        "final_capital_gross": round(final_gross, 2),
        "total_return_gross_pct": round(total_ret_gross, 2),
        "final_capital_net_belka": round(final_net, 2),
        "total_return_net_belka_pct": round(total_ret_net, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "calmar_ratio": round(calmar, 3),
        "n_orders": int(n_orders),
        "n_round_trips": int(n_round_trips),
        "exposure_pct": round(exposure, 2),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(float(profit_factor), 3) if np.isfinite(profit_factor) else 999.0,
        "total_commission_pln": round(total_commission, 2),
        "total_tax_belka_pln": round(total_tax, 2),
    }


def run_backtest(
    df_window: pd.DataFrame,
    signals: np.ndarray | pd.Series,
    initial_capital: float = 10_000.0,
    commission_rate: float = 0.0019,
    belka_tax_rate: float = 0.19,
    execution: Literal["next_open", "same_close"] = "next_open",
) -> BacktestResult:
    """Evaluate a 0/1 signal sequence on df_window (row 0 = prior decision, rows 1..M = test days)."""
    if len(df_window) < 2:
        raise ValueError("df_window must contain at least 1 prior decision row + 1 evaluation row")
    sig_arr = np.asarray(signals, dtype=int)
    if len(sig_arr) != len(df_window):
        raise ValueError(f"signals length {len(sig_arr)} != df_window length {len(df_window)}")

    dates = pd.DatetimeIndex(pd.to_datetime(df_window["Date"]))
    opens = df_window["Open"].to_numpy(dtype=float)
    closes = df_window["Close"].to_numpy(dtype=float)

    eq_gross, positions, trades, total_comm, _, n_orders = _simulate_ledger(
        dates=dates,
        opens=opens,
        closes=closes,
        signals=sig_arr,
        initial_capital=initial_capital,
        commission_rate=commission_rate,
        belka_tax_rate=0.0,
        execution=execution,
    )
    eq_net, _, _, _, total_tax, _ = _simulate_ledger(
        dates=dates,
        opens=opens,
        closes=closes,
        signals=sig_arr,
        initial_capital=initial_capital,
        commission_rate=commission_rate,
        belka_tax_rate=belka_tax_rate,
        execution=execution,
    )

    curve_with_start = np.concatenate([[initial_capital], eq_gross])
    running_max = np.maximum.accumulate(curve_with_start)
    dd_pct = (curve_with_start[1:] / running_max[1:] - 1.0) * 100.0

    equity_df = pd.DataFrame(
        {
            "Date": dates[1:],
            "Close": closes[1:],
            "Position": positions,
            "EquityGross": eq_gross,
            "EquityNetBelka": eq_net,
            "DrawdownPct": dd_pct,
        }
    )

    metrics = compute_financial_metrics(
        dates=dates,
        equity_gross=eq_gross,
        equity_net=eq_net,
        positions=positions,
        trades=trades,
        initial_capital=initial_capital,
        total_commission=total_comm,
        total_tax=total_tax,
        n_orders=n_orders,
    )
    return BacktestResult(equity_df=equity_df, trades=trades, metrics=metrics)
