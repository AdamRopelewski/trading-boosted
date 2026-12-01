"""Generate publication-quality Polish PNG plots and standalone offline Plotly HTML dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import seaborn as sns

STRATEGIES = [
    "Buy & Hold",
    "SMA20 > SMA50",
    "LogisticRegression",
    "LightGBM",
    "CatBoost",
    "PPO",
]

PALETTE = {
    "Buy & Hold": "#334155",
    "SMA20 > SMA50": "#64748b",
    "LogisticRegression": "#0284c7",
    "LightGBM": "#16a34a",
    "CatBoost": "#ea580c",
    "PPO": "#9333ea",
}


def _setup_matplotlib() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )


def plot_equity_curves(equity_df: pd.DataFrame, plots_dir: Path) -> None:
    dates = pd.to_datetime(equity_df["Date"])
    fig, ax = plt.subplots(figsize=(12, 6.2))

    # PPO 3-seed min-max band
    if {"PPO_min_equity", "PPO_max_equity"}.issubset(equity_df.columns):
        ax.fill_between(
            dates,
            equity_df["PPO_min_equity"],
            equity_df["PPO_max_equity"],
            color=PALETTE["PPO"],
            alpha=0.14,
            label="PPO (zakres min–max z 5 seedów)",
        )

    for strat in STRATEGIES:
        vals = equity_df[f"{strat}_equity"]
        lw = 2.4 if strat in ("Buy & Hold", "LightGBM", "CatBoost", "PPO") else 1.7
        ls = "--" if strat in ("Buy & Hold", "SMA20 > SMA50") else "-"
        final_val = vals.iloc[-1]
        ax.plot(
            dates,
            vals,
            label=f"{strat} ({final_val:,.0f} PLN)",
            color=PALETTE[strat],
            linewidth=lw,
            linestyle=ls,
        )

    ax.axhline(10_000.0, color="#94a3b8", linestyle=":", linewidth=1.2, label="Kapitał początkowy (10 000 PLN)")
    ax.set_title("Krzywe kapitału na WIG20TR (2024–2026) — start 10 000 PLN, prowizja 0.19%, Open_{t+1}")
    ax.set_xlabel("Data")
    ax.set_ylabel("Wartość portfela brutto [PLN]")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(plots_dir / "01_equity_curves.png")
    plt.close(fig)


def plot_drawdowns(equity_df: pd.DataFrame, plots_dir: Path) -> None:
    dates = pd.to_datetime(equity_df["Date"])
    fig, ax = plt.subplots(figsize=(12, 5.5))

    for strat in STRATEGIES:
        dd = equity_df[f"{strat}_drawdown"]
        ls = "--" if strat in ("Buy & Hold", "SMA20 > SMA50") else "-"
        lw = 2.0 if strat in ("Buy & Hold", "LightGBM", "CatBoost", "PPO") else 1.5
        ax.plot(
            dates,
            dd,
            label=f"{strat} (MaxDD: {dd.min():.1f}%)",
            color=PALETTE[strat],
            linewidth=lw,
            linestyle=ls,
        )

    ax.set_title("Obsunięcia kapitału (Drawdown) w okresie testowym 2024–2026")
    ax.set_xlabel("Data")
    ax.set_ylabel("Obsunięcie od szczytu [%]")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(plots_dir / "02_drawdowns.png")
    plt.close(fig)


def plot_costs_and_belka(exp2_df: pd.DataFrame, plots_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(exp2_df))
    width = 0.2

    cols = [
        ("cost_0pct_gross", "0% prowizji (brutto)", "#94a3b8"),
        ("cost_010pct_gross", "0.10% prowizji (brutto)", "#38bdf8"),
        ("cost_019pct_gross", "0.19% prowizji (brutto)", "#2563eb"),
        ("cost_019pct_net_belka", "0.19% + podatek Belki 19% (netto)", "#0f766e"),
    ]

    for idx, (col, label, color) in enumerate(cols):
        bars = ax.bar(x + (idx - 1.5) * width, exp2_df[col], width=width, label=label, color=color)
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:,.0f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90 if h > 10000 else 0,
            )

    ax.axhline(10_000.0, color="#ef4444", linestyle=":", linewidth=1.2, label="Kapitał startowy (10 000 PLN)")
    ax.set_xticks(x)
    ax.set_xticklabels(exp2_df["strategy"], rotation=12, ha="right")
    ax.set_ylabel("Końcowy kapitał [PLN]")
    ax.set_title("Wpływ prowizji maklerskiej oraz podatku Belki (19%) na wynik strategii (2024–2026)")
    ax.set_ylim(0, float(exp2_df[["cost_0pct_gross", "cost_019pct_net_belka"]].to_numpy().max()) * 1.18)
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(plots_dir / "03_costs_and_belka.png")
    plt.close(fig)


def plot_execution_gap(exp3_df: pd.DataFrame, plots_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))
    x = np.arange(len(exp3_df))
    w = 0.35

    b1 = ax1.bar(x - w / 2, exp3_df["same_close_gross"], width=w, label="Close_t (idealizowane)", color="#f59e0b")
    b2 = ax1.bar(x + w / 2, exp3_df["next_open_gross"], width=w, label="Open_{t+1} (realistyczne)", color="#2563eb")
    ax1.axhline(10_000.0, color="#94a3b8", linestyle=":", linewidth=1.1)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.annotate(f"{h:,.0f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(exp3_df["strategy"], rotation=18, ha="right")
    ax1.set_ylabel("Końcowy kapitał brutto [PLN]")
    ax1.set_title("Kapitał końcowy: Close_t vs Open_{t+1}")
    ax1.set_ylim(0, float(exp3_df[["same_close_gross", "next_open_gross"]].to_numpy().max()) * 1.15)
    ax1.legend()

    s1 = ax2.bar(x - w / 2, exp3_df["same_close_sharpe"], width=w, label="Close_t (idealizowane)", color="#f59e0b")
    s2 = ax2.bar(x + w / 2, exp3_df["next_open_sharpe"], width=w, label="Open_{t+1} (realistyczne)", color="#2563eb")
    ax2.axhline(0.0, color="#64748b", linewidth=0.9)
    for b in list(s1) + list(s2):
        h = b.get_height()
        offset = 3 if h >= 0 else -11
        ax2.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, offset), textcoords="offset points", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(exp3_df["strategy"], rotation=18, ha="right")
    ax2.set_ylabel("Sharpe Ratio (annualizowany)")
    ax2.set_title("Sharpe Ratio: wpływ luki nocnej (0.19% prowizji)")
    sharpe_vals = exp3_df[["same_close_sharpe", "next_open_sharpe"]].to_numpy()
    ymin = min(0.0, float(sharpe_vals.min())) * 1.25
    ymax = max(0.2, float(sharpe_vals.max())) * 1.2
    ax2.set_ylim(ymin, ymax)
    ax2.legend()

    fig.suptitle("Eksperyment 3: Realizm egzekucji zleceń (Close_t vs Open_{t+1})", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(plots_dir / "04_execution_gap.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(fi_df: pd.DataFrame, plots_dir: Path) -> None:
    top15 = fi_df.head(15).iloc[::-1]
    y = np.arange(len(top15))
    h = 0.38

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(y + h / 2, top15["LightGBM"] * 100.0, height=h, label="LightGBM", color=PALETTE["LightGBM"])
    ax.barh(y - h / 2, top15["CatBoost"] * 100.0, height=h, label="CatBoost", color=PALETTE["CatBoost"])
    ax.set_yticks(y)
    ax.set_yticklabels(top15["feature"])
    ax.set_xlabel("Znormalizowana ważność cechy [%]")
    ax.set_title("Top 15 najważniejszych cech — LightGBM vs CatBoost")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "05_feature_importance.png")
    plt.close(fig)


def plot_trades_overlay(
    signals_df: pd.DataFrame,
    trades_data: dict,
    exp1_df: pd.DataFrame,
    plots_dir: Path,
) -> None:
    # Pick best supervised model on Test Sharpe
    sup_df = exp1_df[exp1_df["strategy"].isin(["LogisticRegression", "LightGBM", "CatBoost"])]
    best_sup = str(sup_df.sort_values("sharpe_ratio", ascending=False).iloc[0]["strategy"])

    dates = pd.to_datetime(signals_df["Date"].iloc[1:])
    closes = signals_df["Close"].iloc[1:].to_numpy(dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True)
    for ax, strat in zip(axes, [best_sup, "PPO"]):
        ax.plot(dates, closes, color="#1e293b", linewidth=1.4, label="WIG20TR (Close)")
        sig_exec = signals_df[strat].iloc[:-1].to_numpy(dtype=int)
        in_pos = sig_exec == 1
        ax.fill_between(
            dates,
            closes.min() * 0.96,
            closes.max() * 1.03,
            where=in_pos,
            color=PALETTE[strat],
            alpha=0.10,
            label="Pozycja otwarta (Long)",
        )
        markers = trades_data[strat]["markers"]
        if markers["buys"]:
            bd = pd.to_datetime([m["date"] for m in markers["buys"]])
            bc = [m["close"] for m in markers["buys"]]
            ax.scatter(bd, bc, marker="^", s=55, color="#16a34a", zorder=5, label=f"KUP ({len(bd)})")
        if markers["sells"]:
            sd = pd.to_datetime([m["date"] for m in markers["sells"]])
            sc = [m["close"] for m in markers["sells"]]
            ax.scatter(sd, sc, marker="v", s=55, color="#dc2626", zorder=5, label=f"SPRZEDAJ ({len(sd)})")

        ax.set_title(f"Sygnały inwestycyjne na WIG20TR (2024–2026): {strat}")
        ax.set_ylabel("Kurs WIG20TR [pkt]")
        ax.legend(loc="upper left", ncol=4, fontsize=9)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1].set_xlabel("Data")
    fig.tight_layout()
    fig.savefig(plots_dir / "06_trades_overlay.png")
    plt.close(fig)


def plot_hysteresis_ablation(exp4_df: pd.DataFrame, plots_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    x = np.arange(len(exp4_df))
    w = 0.26

    b1 = ax1.bar(x - w, exp4_df["base_gross"], width=w, label="Pojedynczy próg (τ)", color="#64748b")
    b2 = ax1.bar(x, exp4_df["hyst_gross"], width=w, label="Histereza [τ−δ, τ+δ]", color="#16a34a")
    b3 = ax1.bar(x + w, exp4_df["min_hold_gross"], width=w, label="Min. czas trzymania (min_hold)", color="#0284c7")
    ax1.axhline(10_000.0, color="#94a3b8", linestyle=":", linewidth=1.1)
    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        ax1.annotate(f"{h:,.0f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(exp4_df["model"])
    ax1.set_ylabel("Końcowy kapitał brutto [PLN]")
    ax1.set_title("Kapitał brutto (prowizja 0.19%)")
    ax1.set_ylim(0, float(exp4_df[["base_gross", "hyst_gross", "min_hold_gross"]].to_numpy().max()) * 1.18)
    ax1.legend(fontsize=8.5)

    t1 = ax2.bar(x - w, exp4_df["base_round_trips"], width=w, label="Pojedynczy próg (τ)", color="#64748b")
    t2 = ax2.bar(x, exp4_df["hyst_round_trips"], width=w, label="Histereza [τ−δ, τ+δ]", color="#16a34a")
    t3 = ax2.bar(x + w, exp4_df["min_hold_round_trips"], width=w, label="Min. czas trzymania (min_hold)", color="#0284c7")
    for b in list(t1) + list(t2) + list(t3):
        h = b.get_height()
        ax2.annotate(f"{int(h)}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(exp4_df["model"])
    ax2.set_ylabel("Liczba pełnych transakcji (round-trips)")
    ax2.set_title("Redukcja liczby transakcji")
    ax2.set_ylim(0, float(exp4_df[["base_round_trips", "hyst_round_trips", "min_hold_round_trips"]].to_numpy().max()) * 1.18)
    ax2.legend(fontsize=8.5)

    fig.suptitle("Eksperyment 4: Redukcja overtradingu — histereza vs min_hold (2024–2026)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(plots_dir / "07_hysteresis_ablation.png", bbox_inches="tight")
    plt.close(fig)


def plot_ppo_reward_ablation(
    ppo_log_df: pd.DataFrame, ppo_dd_df: pd.DataFrame, plots_dir: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    seeds = [str(s) for s in ppo_log_df["seed"].tolist()]
    x = np.arange(len(seeds))
    w = 0.36

    b1 = ax1.bar(x - w / 2, ppo_log_df["sharpe_ratio"], width=w, label="PPO (log-zwrot)", color="#9333ea")
    b2 = ax1.bar(x + w / 2, ppo_dd_df["sharpe_ratio"], width=w, label="PPO (kara za drawdown)", color="#16a34a")
    ax1.axhline(0.0, color="#64748b", linewidth=0.9)
    for b in list(b1) + list(b2):
        h = b.get_height()
        off = 3 if h >= 0 else -11
        ax1.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, off), textcoords="offset points", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"seed {s}" for s in seeds])
    ax1.set_ylabel("Sharpe Ratio (Test)")
    ax1.set_title("Sharpe Ratio na 5 seedach")
    vals1 = np.concatenate([ppo_log_df["sharpe_ratio"].to_numpy(), ppo_dd_df["sharpe_ratio"].to_numpy()])
    ax1.set_ylim(min(0.0, float(vals1.min())) * 1.25 - 0.1, max(0.3, float(vals1.max())) * 1.2)
    ax1.legend()

    d1 = ax2.bar(x - w / 2, ppo_log_df["max_drawdown_pct"].abs(), width=w, label="PPO (log-zwrot)", color="#9333ea")
    d2 = ax2.bar(x + w / 2, ppo_dd_df["max_drawdown_pct"].abs(), width=w, label="PPO (kara za drawdown)", color="#16a34a")
    for b in list(d1) + list(d2):
        h = b.get_height()
        ax2.annotate(f"-{h:.1f}%", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"seed {s}" for s in seeds])
    ax2.set_ylabel("|Max Drawdown| [%] (mniej = lepiej)")
    ax2.set_title("Maksymalne obsunięcie na 5 seedach")
    vals2 = np.concatenate([ppo_log_df["max_drawdown_pct"].abs().to_numpy(), ppo_dd_df["max_drawdown_pct"].abs().to_numpy()])
    ax2.set_ylim(0, float(vals2.max()) * 1.2)
    ax2.legend()

    fig.suptitle("Eksperyment 5: Funkcja nagrody w PPO (5 seedów, 2024–2026)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(plots_dir / "08_ppo_reward_ablation.png", bbox_inches="tight")
    plt.close(fig)


R0PEL_PLOTLY_PALETTE = {
    "Buy & Hold": "#C2C7D0",
    "SMA20 > SMA50": "#737C87",
    "LogisticRegression": "#67B9AC",
    "LightGBM": "#91D3B6",
    "CatBoost": "#DDB166",
    "PPO": "#C38FD6",
}

R0PEL_PLOTLY_LIGHT_OVERRIDES = {
    "Buy & Hold": "#3B3D4C",
    "SMA20 > SMA50": "#767B85",
    "LogisticRegression": "#1F7A6D",
    "LightGBM": "#27765B",
    "CatBoost": "#9D7016",
    "PPO": "#8F4AAD",
}


def _apply_r0pel_plotly_layout(
    fig: go.Figure,
    *,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    height: int = 440,
    hovermode: str = "x unified",
    barmode: str | None = None,
    show_legend: bool = True,
    margin: dict | None = None,
) -> None:
    layout_kwargs: dict = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, ui-sans-serif, system-ui, sans-serif", color="#E9EBF0", size=12),
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor="#1D2122",
            bordercolor="rgba(255,255,255,0.2)",
            font=dict(color="#E9EBF0", size=12, family="Inter, ui-sans-serif, system-ui, sans-serif"),
        ),
        height=height,
        margin=margin or dict(l=54, r=16, t=44, b=42),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#C2C7D0", size=11.5),
            itemclick="toggle",
            itemdoubleclick="toggleothers",
        ),
        xaxis=dict(
            title=dict(text=xaxis_title or "", font=dict(color="#C2C7D0", size=11.5)),
            tickfont=dict(color="#969EAA", size=11),
            gridcolor="rgba(255,255,255,0.06)",
            zerolinecolor="rgba(255,255,255,0.12)",
            linecolor="rgba(255,255,255,0.12)",
            automargin=True,
        ),
        yaxis=dict(
            title=dict(text=yaxis_title or "", font=dict(color="#C2C7D0", size=11.5)),
            tickfont=dict(color="#969EAA", size=11),
            gridcolor="rgba(255,255,255,0.06)",
            zerolinecolor="rgba(255,255,255,0.14)",
            linecolor="rgba(255,255,255,0.12)",
            automargin=True,
        ),
    )
    if barmode is not None:
        layout_kwargs["barmode"] = barmode
    fig.update_layout(**layout_kwargs)


def _build_benchmark_table_html(exp1_df: pd.DataFrame) -> str:
    columns = [
        ("strategy", "Strategia", "text", lambda v: str(v)),
        ("final_capital_gross", "Brutto [PLN]", "num", lambda v: f"{v:,.0f}"),
        ("total_return_gross_pct", "Zwrot [%]", "num", lambda v: f"{v:+.2f}%"),
        ("final_capital_net_belka", "Netto [PLN]", "num", lambda v: f"{v:,.0f}"),
        ("cagr_pct", "CAGR [%]", "num", lambda v: f"{v:+.2f}%"),
        ("sharpe_ratio", "Sharpe", "num", lambda v: f"{v:.3f}"),
        ("sortino_ratio", "Sortino", "num", lambda v: f"{v:.3f}"),
        ("max_drawdown_pct", "Max DD", "num", lambda v: f"{v:.2f}%"),
        ("calmar_ratio", "Calmar", "num", lambda v: f"{v:.3f}"),
        ("n_round_trips", "Trans.", "num", lambda v: f"{int(v)}"),
        ("exposure_pct", "Ekspoz.", "num", lambda v: f"{v:.1f}%"),
        ("win_rate_pct", "Win Rate", "num", lambda v: "—" if float(v) == 0.0 else f"{v:.1f}%"),
        ("total_commission_pln", "Prowizje", "num", lambda v: f"{v:,.0f}"),
        ("total_tax_belka_pln", "Belka", "num", lambda v: f"{v:,.0f}"),
    ]

    ths = []
    for idx, (col_key, label, col_type, _) in enumerate(columns):
        align_cls = "col-text" if col_type == "text" else "col-num"
        ths.append(
            f'<th class="{align_cls}" aria-sort="none">'
            f'<button type="button" class="sort-btn" data-col-idx="{idx}" data-type="{col_type}">'
            f'<span>{label}</span><span class="sort-ind" aria-hidden="true"></span>'
            f"</button></th>"
        )

    rows_html = []
    for _, row in exp1_df.iterrows():
        strat = str(row["strategy"])
        dot_color = R0PEL_PLOTLY_PALETTE.get(strat, "#969EAA")
        tds = []
        for col_key, _, col_type, fmt in columns:
            raw_val = row[col_key]
            text_val = fmt(raw_val)
            if col_key == "strategy":
                tds.append(
                    f'<td class="col-text sticky-col" data-val="{strat}">'
                    f'<span class="strat-dot" style="background:{dot_color};" data-strat="{strat}"></span>'
                    f'<span class="strat-name">{text_val}</span></td>'
                )
            else:
                num_val = float(raw_val)
                cls_parts = ["col-num", "tabular"]
                if col_key in ("total_return_gross_pct", "cagr_pct"):
                    cls_parts.append("val-good" if num_val > 0 else ("val-bad" if num_val < 0 else ""))
                elif col_key == "max_drawdown_pct":
                    cls_parts.append("val-bad" if num_val < -14.0 else "")
                cls_attr = " ".join(c for c in cls_parts if c)
                tds.append(f'<td class="{cls_attr}" data-val="{num_val:.6f}">{text_val}</td>')
        rows_html.append(f"<tr>{''.join(tds)}</tr>")

    return (
        '<div class="table-wrap" role="region" aria-label="Tabela wyników Eksperymentu 1" tabindex="0">'
        '<table class="metrics-table" id="benchmark-table">'
        f"<thead><tr>{''.join(ths)}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


def build_interactive_dashboard(
    equity_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    trades_data: dict,
    exp1_df: pd.DataFrame,
    exp2_df: pd.DataFrame,
    exp3_df: pd.DataFrame,
    exp4_df: pd.DataFrame,
    ppo_log_df: pd.DataFrame,
    ppo_dd_df: pd.DataFrame,
    fi_df: pd.DataFrame,
    summary_meta: dict,
    out_path: Path,
) -> None:
    dates = equity_df["Date"]
    plotly_cfg = {
        "displaylogo": False,
        "responsive": True,
        "displayModeBar": "hover",
        "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    }

    # 1. Equity curve figure
    fig_eq = go.Figure()
    if {"PPO_min_equity", "PPO_max_equity"}.issubset(equity_df.columns):
        fig_eq.add_trace(
            go.Scatter(
                x=pd.concat([dates, dates[::-1]]),
                y=pd.concat([equity_df["PPO_max_equity"], equity_df["PPO_min_equity"][::-1]]),
                fill="toself",
                fillcolor="rgba(195, 143, 214, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="PPO (zakres 5 seedów)",
            )
        )
    for strat in STRATEGIES:
        dash_style = "dash" if strat == "Buy & Hold" else ("dot" if strat == "SMA20 > SMA50" else "solid")
        fig_eq.add_trace(
            go.Scatter(
                x=dates,
                y=equity_df[f"{strat}_equity"],
                mode="lines",
                name=f"{strat} ({equity_df[f'{strat}_equity'].iloc[-1]:,.0f} PLN)",
                line=dict(
                    color=R0PEL_PLOTLY_PALETTE[strat],
                    width=2.4 if strat in ("Buy & Hold", "LightGBM", "CatBoost", "PPO") else 1.8,
                    dash=dash_style,
                ),
                hovertemplate="%{x}<br>%{fullData.name}<br><b>%{y:,.2f} PLN</b><extra></extra>",
            )
        )
    fig_eq.add_hline(
        y=10_000.0,
        line_dash="dot",
        line_color="rgba(150, 158, 170, 0.45)",
        annotation_text="Start: 10 000 PLN",
        annotation_font=dict(color="#969EAA", size=11),
    )
    _apply_r0pel_plotly_layout(
        fig_eq,
        yaxis_title="Wartość portfela brutto [PLN]",
        height=460,
        hovermode="x unified",
    )

    # 2. Drawdowns figure
    fig_dd = go.Figure()
    for strat in STRATEGIES:
        dash_style = "dash" if strat == "Buy & Hold" else ("dot" if strat == "SMA20 > SMA50" else "solid")
        fig_dd.add_trace(
            go.Scatter(
                x=dates,
                y=equity_df[f"{strat}_drawdown"],
                mode="lines",
                name=f"{strat} ({equity_df[f'{strat}_drawdown'].min():.1f}%)",
                line=dict(
                    color=R0PEL_PLOTLY_PALETTE[strat],
                    width=2.1 if strat in ("Buy & Hold", "LightGBM", "CatBoost", "PPO") else 1.6,
                    dash=dash_style,
                ),
                hovertemplate="%{x}<br>%{fullData.name}: <b>%{y:.2f}%</b><extra></extra>",
            )
        )
    _apply_r0pel_plotly_layout(
        fig_dd,
        yaxis_title="Obsunięcie [%]",
        height=380,
        hovermode="x unified",
    )

    # 3. Trades overlay on WIG20TR (controlled by native segmented tablist in HTML)
    fig_tr = go.Figure()
    sig_dates = signals_df["Date"].iloc[1:]
    sig_closes = signals_df["Close"].iloc[1:]
    fig_tr.add_trace(
        go.Scatter(
            x=sig_dates,
            y=sig_closes,
            mode="lines",
            name="WIG20TR (Close)",
            line=dict(color="#E9EBF0", width=1.9),
            hovertemplate="%{x}<br>WIG20TR: <b>%{y:,.2f} pkt</b><extra></extra>",
        )
    )
    active_strats = ["SMA20 > SMA50", "LogisticRegression", "LightGBM", "CatBoost", "PPO"]
    default_strat = "LightGBM"
    for strat in active_strats:
        visible = strat == default_strat
        markers = trades_data[strat]["markers"]
        fig_tr.add_trace(
            go.Scatter(
                x=[m["date"] for m in markers["buys"]],
                y=[m["close"] for m in markers["buys"]],
                mode="markers",
                name=f"{strat} — KUP",
                marker=dict(symbol="triangle-up", size=10, color="#88C58C", line=dict(color="#0B0D0E", width=0.8)),
                visible=visible,
                hovertemplate="%{x}<br>KUP @ %{y:,.2f} pkt<extra></extra>",
            )
        )
        fig_tr.add_trace(
            go.Scatter(
                x=[m["date"] for m in markers["sells"]],
                y=[m["close"] for m in markers["sells"]],
                mode="markers",
                name=f"{strat} — SPRZEDAJ",
                marker=dict(symbol="triangle-down", size=10, color="#E0787F", line=dict(color="#0B0D0E", width=0.8)),
                visible=visible,
                hovertemplate="%{x}<br>SPRZEDAJ @ %{y:,.2f} pkt<extra></extra>",
            )
        )
    _apply_r0pel_plotly_layout(
        fig_tr,
        yaxis_title="Kurs WIG20TR [pkt]",
        height=430,
        hovermode="closest",
    )

    # 4. Costs & Belka bar chart
    fig_cost = go.Figure()
    for col, label, color in [
        ("cost_0pct_gross", "0% prowizji", "#737C87"),
        ("cost_010pct_gross", "0.10% prowizji", "#67B9AC"),
        ("cost_019pct_gross", "0.19% prowizji", "#91D3B6"),
        ("cost_019pct_net_belka", "0.19% + Belka 19%", "#DDB166"),
    ]:
        fig_cost.add_trace(
            go.Bar(
                x=exp2_df["strategy"],
                y=exp2_df[col],
                name=label,
                marker_color=color,
                hovertemplate="%{x}<br>" + label + ": <b>%{y:,.0f} PLN</b><extra></extra>",
            )
        )
    fig_cost.add_hline(y=10_000.0, line_dash="dot", line_color="rgba(224, 120, 127, 0.55)")
    _apply_r0pel_plotly_layout(
        fig_cost,
        yaxis_title="Końcowy kapitał [PLN]",
        height=410,
        hovermode="x unified",
        barmode="group",
    )

    # 5. Execution gap
    fig_gap = go.Figure()
    fig_gap.add_trace(
        go.Bar(
            x=exp3_df["strategy"],
            y=exp3_df["same_close_gross"],
            name="Close_t (idealizowane)",
            marker_color="#DDB166",
            hovertemplate="%{x}<br>Close_t: <b>%{y:,.0f} PLN</b><extra></extra>",
        )
    )
    fig_gap.add_trace(
        go.Bar(
            x=exp3_df["strategy"],
            y=exp3_df["next_open_gross"],
            name="Open_{t+1} (realistyczne)",
            marker_color="#91D3B6",
            hovertemplate="%{x}<br>Open_{t+1}: <b>%{y:,.0f} PLN</b><extra></extra>",
        )
    )
    fig_gap.add_hline(y=10_000.0, line_dash="dot", line_color="rgba(150, 158, 170, 0.45)")
    _apply_r0pel_plotly_layout(
        fig_gap,
        yaxis_title="Końcowy kapitał brutto [PLN]",
        height=410,
        hovermode="x unified",
        barmode="group",
    )

    # 6. Feature importance
    top15 = fi_df.head(15).iloc[::-1]
    fig_fi = go.Figure()
    fig_fi.add_trace(
        go.Bar(
            y=top15["feature"],
            x=top15["LightGBM"] * 100.0,
            orientation="h",
            name="LightGBM",
            marker_color="#91D3B6",
            hovertemplate="%{y}<br>LightGBM: <b>%{x:.2f}%</b><extra></extra>",
        )
    )
    fig_fi.add_trace(
        go.Bar(
            y=top15["feature"],
            x=top15["CatBoost"] * 100.0,
            orientation="h",
            name="CatBoost",
            marker_color="#DDB166",
            hovertemplate="%{y}<br>CatBoost: <b>%{x:.2f}%</b><extra></extra>",
        )
    )
    _apply_r0pel_plotly_layout(
        fig_fi,
        xaxis_title="Znormalizowana ważność [%]",
        height=480,
        hovermode="y unified",
        barmode="group",
        margin=dict(l=126, r=18, t=44, b=42),
    )

    # 7. Overtrading reduction ablation (Single threshold vs Hysteresis vs Min-Hold)
    fig_hyst = go.Figure()
    fig_hyst.add_trace(
        go.Bar(
            x=exp4_df["model"],
            y=exp4_df["base_gross"],
            name="Pojedynczy próg (τ)",
            marker_color="#737C87",
            customdata=exp4_df[["base_round_trips", "base_sharpe"]].to_numpy(),
            hovertemplate="%{x}<br>Pojedynczy próg: <b>%{y:,.0f} PLN</b><br>Transakcje: %{customdata[0]} · Sharpe: %{customdata[1]:.3f}<extra></extra>",
        )
    )
    fig_hyst.add_trace(
        go.Bar(
            x=exp4_df["model"],
            y=exp4_df["hyst_gross"],
            name="Histereza [τ−δ, τ+δ]",
            marker_color="#91D3B6",
            customdata=exp4_df[["hyst_round_trips", "hyst_sharpe"]].to_numpy(),
            hovertemplate="%{x}<br>Histereza: <b>%{y:,.0f} PLN</b><br>Transakcje: %{customdata[0]} · Sharpe: %{customdata[1]:.3f}<extra></extra>",
        )
    )
    fig_hyst.add_trace(
        go.Bar(
            x=exp4_df["model"],
            y=exp4_df["min_hold_gross"],
            name="Min. czas trzymania (min_hold)",
            marker_color="#67B9AC",
            customdata=exp4_df[["min_hold_round_trips", "min_hold_sharpe", "min_hold_days"]].to_numpy(),
            hovertemplate="%{x}<br>Min-hold (%{customdata[2]} dni): <b>%{y:,.0f} PLN</b><br>Transakcje: %{customdata[0]} · Sharpe: %{customdata[1]:.3f}<extra></extra>",
        )
    )
    fig_hyst.add_hline(y=10_000.0, line_dash="dot", line_color="rgba(150, 158, 170, 0.45)")
    _apply_r0pel_plotly_layout(
        fig_hyst,
        yaxis_title="Końcowy kapitał brutto [PLN]",
        height=390,
        hovermode="x unified",
        barmode="group",
    )

    # 8. PPO reward shaping ablation (5 seeds)
    seed_labels = [f"seed {s}" for s in ppo_log_df["seed"].tolist()]
    fig_ppo = go.Figure()
    fig_ppo.add_trace(
        go.Bar(
            x=seed_labels,
            y=ppo_log_df["sharpe_ratio"],
            name="PPO (log-zwrot)",
            marker_color="#C38FD6",
            customdata=ppo_log_df[["final_capital_gross", "max_drawdown_pct"]].to_numpy(),
            hovertemplate="%{x}<br>log-zwrot Sharpe: <b>%{y:.3f}</b><br>Brutto: %{customdata[0]:,.0f} PLN · Max DD: %{customdata[1]:.2f}%<extra></extra>",
        )
    )
    fig_ppo.add_trace(
        go.Bar(
            x=seed_labels,
            y=ppo_dd_df["sharpe_ratio"],
            name="PPO (kara za drawdown)",
            marker_color="#91D3B6",
            customdata=ppo_dd_df[["final_capital_gross", "max_drawdown_pct"]].to_numpy(),
            hovertemplate="%{x}<br>drawdown_penalty Sharpe: <b>%{y:.3f}</b><br>Brutto: %{customdata[0]:,.0f} PLN · Max DD: %{customdata[1]:.2f}%<extra></extra>",
        )
    )
    fig_ppo.add_hline(y=0.0, line_dash="dot", line_color="rgba(150, 158, 170, 0.45)")
    _apply_r0pel_plotly_layout(
        fig_ppo,
        yaxis_title="Sharpe Ratio (Test)",
        height=390,
        hovermode="x unified",
        barmode="group",
    )

    # Build HTML fragments (embed Plotly JS inline once on the first figure)
    h_eq = pio.to_html(fig_eq, full_html=False, include_plotlyjs=True, div_id="chart-equity", config=plotly_cfg)
    h_dd = pio.to_html(fig_dd, full_html=False, include_plotlyjs=False, div_id="chart-drawdown", config=plotly_cfg)
    h_tr = pio.to_html(fig_tr, full_html=False, include_plotlyjs=False, div_id="chart-trades", config=plotly_cfg)
    h_cost = pio.to_html(fig_cost, full_html=False, include_plotlyjs=False, div_id="chart-costs", config=plotly_cfg)
    h_gap = pio.to_html(fig_gap, full_html=False, include_plotlyjs=False, div_id="chart-gap", config=plotly_cfg)
    h_hyst = pio.to_html(fig_hyst, full_html=False, include_plotlyjs=False, div_id="chart-hysteresis", config=plotly_cfg)
    h_ppo = pio.to_html(fig_ppo, full_html=False, include_plotlyjs=False, div_id="chart-ppo-reward", config=plotly_cfg)
    h_fi = pio.to_html(fig_fi, full_html=False, include_plotlyjs=False, div_id="chart-fi", config=plotly_cfg)

    # Dynamic KPI figures
    best_gross_row = exp1_df.sort_values("final_capital_gross", ascending=False).iloc[0]
    ml_only_df = exp1_df[exp1_df["strategy"].isin(["LogisticRegression", "LightGBM", "CatBoost", "PPO"])]
    best_ml_row = ml_only_df.sort_values("sharpe_ratio", ascending=False).iloc[0]
    lgb_cost_row = exp2_df[exp2_df["strategy"] == "LightGBM"].iloc[0]

    n_sessions = len(equity_df)
    start_date = str(equity_df["Date"].iloc[0])
    end_date = str(equity_df["Date"].iloc[-1])

    default_buys = len(trades_data[default_strat]["markers"]["buys"])
    default_sells = len(trades_data[default_strat]["markers"]["sells"])

    seg_buttons = []
    for idx, strat in enumerate(active_strats):
        is_active = strat == default_strat
        n_b = len(trades_data[strat]["markers"]["buys"])
        n_s = len(trades_data[strat]["markers"]["sells"])
        seg_buttons.append(
            f'<button type="button" role="tab" class="seg-btn" aria-selected="{"true" if is_active else "false"}" '
            f'data-strat-idx="{idx}" data-buys="{n_b}" data-sells="{n_s}">{strat}</button>'
        )

    table_html = _build_benchmark_table_html(exp1_df)
    ppo_stats = summary_meta["ppo_mean_std"]
    dark_colors_json = json.dumps(R0PEL_PLOTLY_PALETTE)
    light_colors_json = json.dumps(R0PEL_PLOTLY_LIGHT_OVERRIDES)

    html_doc = f"""<!DOCTYPE html>
<html lang="pl" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>WIG20TR · Benchmark ML vs RL</title>
<style>
  :root,
  :root[data-theme="dark"] {{
    color-scheme: dark;

    --bg: #0b0d0e;
    --panel: #151819;
    --raised: #1d2122;
    --field: #111516;

    --text: #e9ebf0;
    --soft: #c2c7d0;
    --muted: #969eaa;
    --dim: #737c87;

    --border: #ffffff14;
    --border-strong: #ffffff25;
    --border-soft: #ffffff0c;

    --accent: #91d3b6;
    --accent-2: #82c7ac;
    --accent-ink: #91d3b6;
    --accent-strong: #a8e8cd;
    --accent-wash: #91d3b619;
    --on-accent: #112820;

    --good: #88c58c;
    --good-ink: #b8dfba;
    --bad: #e0787f;
    --bad-ink: #f0adb2;
    --warm: #ddb166;
    --violet: #c38fd6;
    --teal: #67b9ac;

    --overlay: #050708c9;
    --shadow: 0 12px 36px #0006;
    --danger-bg: #6d1f2a55;
    --danger-ink: #f0bac2;

    font-family: Inter, ui-sans-serif, system-ui, sans-serif;
    font-synthesis: none;
    background: var(--bg);
    color: var(--text);
  }}

  :root[data-theme="light"] {{
    color-scheme: light;
    --bg: #f7f7f7;
    --panel: #fbfbfb;
    --raised: #eef1f0;
    --field: #ffffff;
    --text: #1a1b23;
    --soft: #3b3d4c;
    --muted: #5c5f72;
    --dim: #767b85;
    --border: #00000014;
    --border-strong: #00000026;
    --border-soft: #0000000d;
    --accent: #4ca684;
    --accent-2: #39896d;
    --accent-ink: #27765b;
    --accent-strong: #20664f;
    --accent-wash: #4ca68419;
    --on-accent: #ffffff;
    --good: #3f7d3d;
    --good-ink: #2e6332;
    --bad: #c04350;
    --bad-ink: #9c2f3a;
    --warm: #9d7016;
    --violet: #8f4aad;
    --teal: #1f7a6d;
    --overlay: #202b3066;
    --shadow: 0 12px 30px #00000014;
    --danger-bg: #c0435022;
    --danger-ink: #9c2f3a;
  }}

  *, *::before, *::after {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    min-width: 320px;
    background: var(--bg);
    color: var(--text);
    font-size: 0.9375rem;
    line-height: 1.5;
    overflow-x: hidden;
  }}

  :where(button, input, select, textarea, a):focus-visible {{
    outline: 2px solid var(--accent-ink);
    outline-offset: 3px;
  }}
  ::selection {{ background: var(--accent-wash); color: var(--text); }}

  .topbar {{
    position: sticky;
    top: 0;
    z-index: 20;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }}
  .topbar-inner {{
    max-width: 1320px;
    margin: 0 auto;
    padding: 12px 16px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px 20px;
  }}
  .brand {{ min-width: 0; }}
  .page-title {{
    margin: 0;
    font-size: clamp(1.05rem, 1.8vw, 1.25rem);
    font-weight: 600;
    line-height: 1.25;
    letter-spacing: -0.015em;
    color: var(--text);
  }}
  .meta-line {{
    margin: 2px 0 0 0;
    font-size: 0.75rem;
    line-height: 1.4;
    letter-spacing: 0.015em;
    color: var(--muted);
  }}
  .nav-group {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px;
  }}
  .nav-link {{
    color: var(--muted);
    text-decoration: none;
    font-size: 0.8125rem;
    padding: 6px 10px;
    border-radius: 8px;
    border-bottom: 2px solid transparent;
    transition: color 140ms ease, background 140ms ease;
    white-space: nowrap;
  }}
  .nav-link:hover {{ color: var(--text); background: var(--raised); }}
  .nav-link.is-active {{
    color: var(--accent-ink);
    background: var(--accent-wash);
    border-bottom-color: var(--accent-ink);
  }}

  .theme-btn {{
    margin-left: 4px;
    background: var(--field);
    color: var(--soft);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 0.8125rem;
    font-family: inherit;
    cursor: pointer;
    white-space: nowrap;
    transition: background 140ms ease, color 140ms ease, border-color 140ms ease;
  }}
  .theme-btn:hover {{ background: var(--raised); color: var(--text); }}
  .theme-btn:active, .seg-btn:active, .sort-btn:active {{
    transform: scale(0.98);
    transition: transform 100ms ease-out;
  }}

  .container {{
    max-width: 1320px;
    margin: 0 auto;
    padding: 20px 16px 40px 16px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }}

  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }}
  .kpi-cell {{
    padding: 14px 16px;
    border-right: 1px solid var(--border);
    min-width: 0;
  }}
  .kpi-cell:last-child {{ border-right: none; }}
  .kpi-label {{
    font-size: 0.75rem;
    line-height: 1.35;
    letter-spacing: 0.015em;
    color: var(--muted);
    margin: 0 0 4px 0;
  }}
  .kpi-value {{
    font-size: 1.125rem;
    font-weight: 600;
    line-height: 1.25;
    color: var(--text);
    font-variant-numeric: tabular-nums;
    margin: 0 0 2px 0;
  }}
  .kpi-sub {{
    font-size: 0.75rem;
    color: var(--soft);
    font-variant-numeric: tabular-nums;
    margin: 0;
  }}

  .section {{ scroll-margin-top: 72px; }}
  .panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    min-width: 0;
  }}
  .panel-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
  }}
  .panel-title {{
    margin: 0;
    font-size: 1rem;
    font-weight: 600;
    line-height: 1.3;
    letter-spacing: -0.01em;
    color: var(--text);
  }}
  .panel-sub {{
    margin: 3px 0 0 0;
    font-size: 0.8125rem;
    color: var(--muted);
  }}

  .two-col {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }}

  .table-wrap {{
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--field);
  }}
  .metrics-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.78125rem;
  }}
  .metrics-table th, .metrics-table td {{
    padding: 8px 8px;
    border-bottom: 1px solid var(--border-soft);
    white-space: nowrap;
  }}
  .metrics-table th {{
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 0;
  }}
  .metrics-table tbody tr:last-child td {{ border-bottom: none; }}
  .metrics-table tbody tr:hover {{ background: var(--accent-wash); }}
  .col-text {{ text-align: left; }}
  .col-num {{ text-align: right; }}
  .tabular {{ font-variant-numeric: tabular-nums; }}
  .sticky-col {{
    position: sticky;
    left: 0;
    background: var(--field);
    z-index: 1;
    border-right: 1px solid var(--border-soft);
  }}
  .metrics-table th.col-text {{
    position: sticky;
    left: 0;
    z-index: 2;
    border-right: 1px solid var(--border);
  }}
  .metrics-table tbody tr:hover .sticky-col {{ background: var(--raised); }}

  .strat-dot {{
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 99px;
    margin-right: 8px;
    vertical-align: middle;
  }}
  .strat-name {{ font-weight: 600; color: var(--text); }}
  .val-good {{ color: var(--good-ink); }}
  .val-bad {{ color: var(--bad-ink); }}

  .sort-btn {{
    width: 100%;
    background: transparent;
    border: none;
    color: var(--muted);
    font-family: inherit;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 8px 8px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 4px;
    transition: color 140ms ease, background 140ms ease;
  }}
  .col-text .sort-btn {{ justify-content: flex-start; }}
  .sort-btn:hover {{ color: var(--text); background: var(--raised); }}
  th[aria-sort="ascending"] .sort-btn,
  th[aria-sort="descending"] .sort-btn {{ color: var(--accent-ink); }}
  .sort-ind {{ font-size: 0.7rem; min-width: 10px; }}

  .table-footnote {{
    margin: 10px 0 0 0;
    font-size: 0.75rem;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .table-footnote strong {{ color: var(--soft); font-weight: 600; }}

  .controls-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .segmented {{
    display: inline-flex;
    flex-wrap: wrap;
    gap: 4px;
    padding: 4px;
    background: var(--field);
    border: 1px solid var(--border);
    border-radius: 10px;
  }}
  .seg-btn {{
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 6px 11px;
    font-family: inherit;
    font-size: 0.8125rem;
    font-weight: 500;
    cursor: pointer;
    transition: background 140ms ease, color 140ms ease, border-color 140ms ease;
  }}
  .seg-btn:hover {{ color: var(--text); background: var(--raised); }}
  .seg-btn[aria-selected="true"] {{
    background: var(--accent-wash);
    color: var(--accent-strong);
    border-color: var(--accent-ink);
  }}
  .trade-readout {{
    font-size: 0.8125rem;
    color: var(--soft);
    font-variant-numeric: tabular-nums;
  }}

  .chart-box {{ width: 100%; min-width: 0; }}
  .js-plotly-plot .plotly .modebar {{
    right: 4px !important;
    top: 0 !important;
    opacity: 0;
    transition: opacity 140ms ease;
  }}
  .js-plotly-plot:hover .plotly .modebar,
  .js-plotly-plot:focus-within .plotly .modebar {{
    opacity: 0.92;
  }}

  @media (max-width: 1079px) {{
    .two-col {{ grid-template-columns: 1fr; }}
    .kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .kpi-cell:nth-child(2) {{ border-right: none; }}
    .kpi-cell:nth-child(-n+2) {{ border-bottom: 1px solid var(--border); }}
  }}
  @media (max-width: 639px) {{
    .topbar-inner {{ padding: 10px 12px; }}
    .container {{ padding: 14px 12px 28px 12px; gap: 14px; }}
    .panel {{ padding: 14px 12px; }}
    .kpi-strip {{ grid-template-columns: 1fr; }}
    .kpi-cell {{ border-right: none; border-bottom: 1px solid var(--border); }}
    .kpi-cell:last-child {{ border-bottom: none; }}
  }}
  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ scroll-behavior: auto !important; animation: none !important; transition: none !important; }}
  }}
  @media (prefers-contrast: more) {{
    .panel, .kpi-strip, .table-wrap, .segmented, .theme-btn {{ border-color: var(--border-strong); }}
  }}
</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <h1 class="page-title">WIG20TR · Benchmark ML vs RL</h1>
        <p class="meta-line">2024–2026 ({n_sessions} sesji) · Budżet 10 000 PLN · Long-Only · Open<sub>t+1</sub> · Prowizja 0.19% · Belka 19%</p>
      </div>
      <nav class="nav-group" aria-label="Sekcje raportu">
        <a class="nav-link is-active" href="#wyniki">Wyniki</a>
        <a class="nav-link" href="#kapital">Kapitał</a>
        <a class="nav-link" href="#transakcje">Transakcje</a>
        <a class="nav-link" href="#koszty">Koszty i luka</a>
        <a class="nav-link" href="#histereza">Histereza</a>
        <a class="nav-link" href="#cechy">Cechy</a>
        <button type="button" id="theme-toggle" class="theme-btn" aria-pressed="false">Motyw: Ciemny</button>
      </nav>
    </div>
  </header>

  <main class="container">
    <section class="kpi-strip" aria-label="Podsumowanie okresu testowego">
      <div class="kpi-cell">
        <p class="kpi-label">Okres testowy</p>
        <p class="kpi-value">{n_sessions} sesji</p>
        <p class="kpi-sub">{start_date} → {end_date}</p>
      </div>
      <div class="kpi-cell">
        <p class="kpi-label">Najwyższy kapitał brutto</p>
        <p class="kpi-value">{best_gross_row['strategy']} · {best_gross_row['final_capital_gross']:,.0f} PLN</p>
        <p class="kpi-sub">Netto po Belce: {best_gross_row['final_capital_net_belka']:,.0f} PLN ({best_gross_row['total_return_gross_pct']:+.1f}%)</p>
      </div>
      <div class="kpi-cell">
        <p class="kpi-label">Najwyższy Sharpe w ML/RL</p>
        <p class="kpi-value">{best_ml_row['strategy']} · {best_ml_row['sharpe_ratio']:.3f}</p>
        <p class="kpi-sub">Max DD: {best_ml_row['max_drawdown_pct']:.2f}% · Win Rate: {best_ml_row['win_rate_pct']:.1f}%</p>
      </div>
      <div class="kpi-cell">
        <p class="kpi-label">Wpływ prowizji (LightGBM)</p>
        <p class="kpi-value">{lgb_cost_row['cost_0pct_gross']:,.0f} → {lgb_cost_row['cost_019pct_gross']:,.0f} PLN</p>
        <p class="kpi-sub">−{lgb_cost_row['fee_drag_pln']:,.0f} PLN przy {int(lgb_cost_row['n_round_trips'])} transakcjach</p>
      </div>
    </section>

    <section id="wyniki" class="section panel">
      <div class="panel-head">
        <div>
          <h2 class="panel-title">Eksperyment 1 — Benchmark strategii</h2>
          <p class="panel-sub">Sortowanie po kliknięciu nagłówka. Parametry dobrane na 2022–2023.</p>
        </div>
      </div>
      {table_html}
      <p class="table-footnote">
        <strong>PPO (5 seedów: {', '.join(str(s) for s in summary_meta.get('ppo_seeds', [42, 123, 777, 1024, 2025]))}; wybrany na walidacji: seed {summary_meta['ppo_best_seed']}):</strong>
        Brutto = {ppo_stats['final_capital_gross']} PLN · Netto Belka = {ppo_stats['final_capital_net_belka']} PLN ·
        Sharpe = {ppo_stats['sharpe_ratio']} · Max DD = {ppo_stats['max_drawdown_pct']}% · Ekspozycja = {ppo_stats['exposure_pct']}%
      </p>
    </section>

    <section id="kapital" class="section" style="display:flex; flex-direction:column; gap:16px;">
      <div class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Krzywe kapitału brutto (start 10 000 PLN)</h2>
            <p class="panel-sub">Egzekucja Open<sub>t+1</sub>, prowizja 0.19%. Pasmo fioletowe: min–max z 5 seedów PPO.</p>
          </div>
        </div>
        <div class="chart-box">{h_eq}</div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Obsunięcia kapitału (Drawdown)</h2>
            <p class="panel-sub">Spadek wartości portfela względem dotychczasowego maksimum.</p>
          </div>
        </div>
        <div class="chart-box">{h_dd}</div>
      </div>
    </section>

    <section id="transakcje" class="section panel">
      <div class="panel-head">
        <div>
          <h2 class="panel-title">Sygnały KUP / SPRZEDAJ na WIG20TR</h2>
          <p class="panel-sub">Punkty wejścia i wyjścia w okresie 2024–2026.</p>
        </div>
        <div class="controls-bar">
          <div class="segmented" role="tablist" aria-label="Wybór strategii">{''.join(seg_buttons)}</div>
          <span class="trade-readout" id="trade-readout">KUP: {default_buys} · SPRZEDAJ: {default_sells}</span>
        </div>
      </div>
      <div class="chart-box">{h_tr}</div>
    </section>

    <section id="koszty" class="section two-col">
      <div class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Prowizja i podatek Belki (19%)</h2>
            <p class="panel-sub">Kapitał końcowy dla prowizji 0%, 0.10%, 0.19% oraz netto po podatku.</p>
          </div>
        </div>
        <div class="chart-box">{h_cost}</div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Egzekucja Close<sub>t</sub> vs Open<sub>t+1</sub></h2>
            <p class="panel-sub">Kapitał brutto przy prowizji 0.19%.</p>
          </div>
        </div>
        <div class="chart-box">{h_gap}</div>
      </div>
    </section>

    <section id="histereza" class="section two-col">
      <div class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Eksperyment 4 — Redukcja overtradingu (histereza vs min_hold)</h2>
            <p class="panel-sub">Pojedynczy próg τ, pasmo [τ−δ, τ+δ] oraz minimalny czas trzymania (prowizja 0.19%).</p>
          </div>
        </div>
        <div class="chart-box">{h_hyst}</div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Eksperyment 5 — Funkcja nagrody w PPO (5 seedów)</h2>
            <p class="panel-sub">Sharpe Ratio dla czystego log-zwrotu oraz nagrody z karą za drawdown.</p>
          </div>
        </div>
        <div class="chart-box">{h_ppo}</div>
      </div>
    </section>

    <section id="cechy" class="section panel">
      <div class="panel-head">
        <div>
          <h2 class="panel-title">Top 15 cech (LightGBM vs CatBoost)</h2>
          <p class="panel-sub">Znormalizowany udział cech w podziałach drzew.</p>
        </div>
      </div>
      <div class="chart-box">{h_fi}</div>
    </section>
  </main>

<script>
(function() {{
  const DARK_PALETTE = {dark_colors_json};
  const LIGHT_PALETTE = {light_colors_json};
  const STRATEGIES_ORDER = {json.dumps(STRATEGIES)};
  const ACTIVE_STRATS = {json.dumps(active_strats)};
  const CHART_IDS = ["chart-equity", "chart-drawdown", "chart-trades", "chart-costs", "chart-gap", "chart-hysteresis", "chart-ppo-reward", "chart-fi"];

  // 1. Segmented strategy switch for chart-trades
  const segBtns = Array.from(document.querySelectorAll(".seg-btn"));
  const readout = document.getElementById("trade-readout");
  segBtns.forEach((btn) => {{
    btn.addEventListener("click", () => {{
      const idx = Number(btn.dataset.stratIdx);
      segBtns.forEach((b) => b.setAttribute("aria-selected", b === btn ? "true" : "false"));
      if (readout) {{
        readout.textContent = "KUP: " + btn.dataset.buys + " · SPRZEDAJ: " + btn.dataset.sells;
      }}
      const vis = [true];
      for (let i = 0; i < ACTIVE_STRATS.length; i++) {{
        const show = i === idx;
        vis.push(show, show);
      }}
      if (window.Plotly) {{
        Plotly.restyle("chart-trades", {{ visible: vis }});
      }}
    }});
  }});

  // 2. Sortable benchmark table
  const table = document.getElementById("benchmark-table");
  if (table) {{
    const headers = Array.from(table.querySelectorAll("thead th"));
    const tbody = table.querySelector("tbody");
    const sortButtons = Array.from(table.querySelectorAll(".sort-btn"));
    sortButtons.forEach((btn) => {{
      btn.addEventListener("click", () => {{
        const colIdx = Number(btn.dataset.colIdx);
        const type = btn.dataset.type;
        const th = btn.closest("th");
        const current = th.getAttribute("aria-sort");
        const nextDir = current === "descending" ? "ascending" : "descending";

        headers.forEach((h) => {{
          h.setAttribute("aria-sort", h === th ? nextDir : "none");
          const ind = h.querySelector(".sort-ind");
          if (ind) ind.textContent = h === th ? (nextDir === "ascending" ? "↑" : "↓") : "";
        }});

        const rows = Array.from(tbody.querySelectorAll("tr"));
        rows.sort((ra, rb) => {{
          const va = ra.children[colIdx].dataset.val;
          const vb = rb.children[colIdx].dataset.val;
          if (type === "num") {{
            const diff = parseFloat(va) - parseFloat(vb);
            return nextDir === "ascending" ? diff : -diff;
          }}
          const cmp = va.localeCompare(vb, "pl");
          return nextDir === "ascending" ? cmp : -cmp;
        }});
        rows.forEach((r) => tbody.appendChild(r));
      }});
    }});
  }}

  // 3. Explicit Dark/Light theme toggle + Plotly relayout
  const themeBtn = document.getElementById("theme-toggle");
  function applyTheme(theme) {{
    document.documentElement.dataset.theme = theme;
    const isLight = theme === "light";
    if (themeBtn) {{
      themeBtn.textContent = isLight ? "Motyw: Jasny" : "Motyw: Ciemny";
      themeBtn.setAttribute("aria-pressed", isLight ? "true" : "false");
    }}

    const pal = isLight ? LIGHT_PALETTE : DARK_PALETTE;
    document.querySelectorAll(".strat-dot[data-strat]").forEach((dot) => {{
      const s = dot.dataset.strat;
      if (pal[s]) dot.style.background = pal[s];
    }});

    if (!window.Plotly) return;
    const relayoutUpdate = {{
      "font.color": isLight ? "#1a1b23" : "#e9ebf0",
      "legend.font.color": isLight ? "#3b3d4c" : "#c2c7d0",
      "hoverlabel.bgcolor": isLight ? "#ffffff" : "#1d2122",
      "hoverlabel.bordercolor": isLight ? "rgba(0,0,0,0.18)" : "rgba(255,255,255,0.2)",
      "hoverlabel.font.color": isLight ? "#1a1b23" : "#e9ebf0",
      "xaxis.title.font.color": isLight ? "#3b3d4c" : "#c2c7d0",
      "xaxis.tickfont.color": isLight ? "#5c5f72" : "#969eaa",
      "xaxis.gridcolor": isLight ? "rgba(0,0,0,0.06)" : "rgba(255,255,255,0.06)",
      "xaxis.zerolinecolor": isLight ? "rgba(0,0,0,0.14)" : "rgba(255,255,255,0.12)",
      "xaxis.linecolor": isLight ? "rgba(0,0,0,0.14)" : "rgba(255,255,255,0.12)",
      "yaxis.title.font.color": isLight ? "#3b3d4c" : "#c2c7d0",
      "yaxis.tickfont.color": isLight ? "#5c5f72" : "#969eaa",
      "yaxis.gridcolor": isLight ? "rgba(0,0,0,0.06)" : "rgba(255,255,255,0.06)",
      "yaxis.zerolinecolor": isLight ? "rgba(0,0,0,0.14)" : "rgba(255,255,255,0.14)",
      "yaxis.linecolor": isLight ? "rgba(0,0,0,0.14)" : "rgba(255,255,255,0.12)",
    }};
    CHART_IDS.forEach((id) => {{
      const el = document.getElementById(id);
      if (el && el.data) Plotly.relayout(id, relayoutUpdate);
    }});

    // Update WIG20TR price line & marker border in chart-trades
    const trEl = document.getElementById("chart-trades");
    if (trEl && trEl.data) {{
      Plotly.restyle("chart-trades", {{ "line.color": isLight ? "#1a1b23" : "#e9ebf0" }}, [0]);
      const markerIndices = [];
      for (let i = 1; i < trEl.data.length; i++) markerIndices.push(i);
      Plotly.restyle("chart-trades", {{ "marker.line.color": isLight ? "#fbfbfb" : "#0b0d0e" }}, markerIndices);
    }}

    // Update Buy & Hold and LightGBM colors for light contrast
    const eqEl = document.getElementById("chart-equity");
    if (eqEl && eqEl.data) {{
      const offset = eqEl.data.length - STRATEGIES_ORDER.length;
      STRATEGIES_ORDER.forEach((s, idx) => {{
        Plotly.restyle("chart-equity", {{ "line.color": pal[s] }}, [offset + idx]);
      }});
    }}
    const ddEl = document.getElementById("chart-drawdown");
    if (ddEl && ddEl.data) {{
      STRATEGIES_ORDER.forEach((s, idx) => {{
        Plotly.restyle("chart-drawdown", {{ "line.color": pal[s] }}, [idx]);
      }});
    }}
  }}

  if (themeBtn) {{
    themeBtn.addEventListener("click", () => {{
      const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      applyTheme(next);
    }});
  }}

  // 4. Active section nav highlight without layout shift
  const navLinks = Array.from(document.querySelectorAll(".nav-link"));
  const sections = navLinks.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  if ("IntersectionObserver" in window && sections.length) {{
    const observer = new IntersectionObserver(
      (entries) => {{
        entries.forEach((entry) => {{
          if (entry.isIntersecting) {{
            const id = "#" + entry.target.id;
            navLinks.forEach((a) => a.classList.toggle("is-active", a.getAttribute("href") === id));
          }}
        }});
      }},
      {{ rootMargin: "-20% 0px -65% 0px", threshold: 0.01 }}
    );
    sections.forEach((s) => observer.observe(s));
  }}
}})();
</script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    tables_dir = results_dir / "tables"
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    equity_df = pd.read_csv(results_dir / "equity_curves.csv")
    signals_df = pd.read_csv(results_dir / "signals.csv")
    exp1_df = pd.read_csv(tables_dir / "exp1_main_benchmark.csv")
    exp2_df = pd.read_csv(tables_dir / "exp2_costs_belka.csv")
    exp3_df = pd.read_csv(tables_dir / "exp3_execution_gap.csv")
    exp4_df = pd.read_csv(tables_dir / "exp4_hysteresis.csv")
    ppo_log_df = pd.read_csv(tables_dir / "ppo_seeds.csv")
    ppo_dd_df = pd.read_csv(tables_dir / "ppo_dd_seeds.csv")
    fi_df = pd.read_csv(tables_dir / "feature_importance.csv")
    with open(results_dir / "trades.json", encoding="utf-8") as fh:
        trades_data = json.load(fh)
    with open(results_dir / "summary_meta.json", encoding="utf-8") as fh:
        summary_meta = json.load(fh)

    _setup_matplotlib()
    plot_equity_curves(equity_df, plots_dir)
    plot_drawdowns(equity_df, plots_dir)
    plot_costs_and_belka(exp2_df, plots_dir)
    plot_execution_gap(exp3_df, plots_dir)
    plot_feature_importance(fi_df, plots_dir)
    plot_trades_overlay(signals_df, trades_data, exp1_df, plots_dir)
    plot_hysteresis_ablation(exp4_df, plots_dir)
    plot_ppo_reward_ablation(ppo_log_df, ppo_dd_df, plots_dir)

    build_interactive_dashboard(
        equity_df=equity_df,
        signals_df=signals_df,
        trades_data=trades_data,
        exp1_df=exp1_df,
        exp2_df=exp2_df,
        exp3_df=exp3_df,
        exp4_df=exp4_df,
        ppo_log_df=ppo_log_df,
        ppo_dd_df=ppo_dd_df,
        fi_df=fi_df,
        summary_meta=summary_meta,
        out_path=results_dir / "dashboard.html",
    )
    print(f"Saved 8 PNG plots in {plots_dir} and interactive dashboard at {results_dir / 'dashboard.html'}")


if __name__ == "__main__":
    main()
