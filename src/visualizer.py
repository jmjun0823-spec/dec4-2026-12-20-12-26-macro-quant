from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.45


def _annotate_bars(ax, bars, fmt: str = "{:+.2f}", offset: float = 0.04):
    for b in bars:
        h = b.get_height()
        va = "bottom" if h >= 0 else "top"
        y = h + offset if h >= 0 else h - offset
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            y,
            fmt.format(h),
            ha="center",
            va=va,
            fontsize=8.5,
            fontweight="bold",
        )


def plot_all_charts(
    df: pd.DataFrame,
    bt_df: pd.DataFrame,
    mc_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Chart 1: Triple Shock Diagnostics (Micron, BOJ/Ueda, Foreign Flow)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    labels_1a = [
        "AI Large-Cap\n(Guidance Shock)",
        "AI Large-Cap\n(Normal Days)",
        "KOSPI\n(Foreign Sell >3T)",
        "KOSPI\n(Sell Moderated)",
    ]
    vals_1a = [
        df.loc[df["guidance_miss_pct"] < -1.0, "ai_largecap_ret"].mean() * 100.0,
        df.loc[df["guidance_miss_pct"] >= -1.0, "ai_largecap_ret"].mean() * 100.0,
        df.loc[df["foreign_flow_tn"] < -3.0, "kospi_ret"].mean() * 100.0,
        df.loc[df["foreign_sell_moderated"], "kospi_ret"].mean() * 100.0,
    ]
    colors_1a = ["#D62728", "#4E5D6C", "#C0392B", "#009E73"]
    b1 = ax1.bar(labels_1a, vals_1a, color=colors_1a, edgecolor="black", width=0.58)
    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_title("Chart 1A: Micron Guidance Shock & Foreign Flow Rebound", fontweight="bold", fontsize=11)
    ax1.set_ylabel("Mean Daily Return (%)", fontweight="bold")
    ax1.set_ylim(min(vals_1a) - 0.35, max(vals_1a) + 0.35)
    ax1.grid(axis="y")
    _annotate_bars(ax1, b1, fmt="{:+.2f}%", offset=0.04)

    labels_1b = ["Normal\nTrading Days", "BOJ In-Line\nHike (1.50%)", "Ueda Speech\nSurprise"]
    vals_1b = [
        df.loc[~df["boj_expected_hike_day"] & ~df["ueda_surprise_speech"], "usdjpy_abs_vol"].mean(),
        df.loc[df["boj_expected_hike_day"], "usdjpy_abs_vol"].mean(),
        df.loc[df["ueda_surprise_speech"], "usdjpy_abs_vol"].mean(),
    ]
    b2 = ax2.bar(labels_1b, vals_1b, color=["#5B6D82", "#1F6FEB", "#E65100"], edgecolor="black", width=0.52)
    ax2.set_title("Chart 1B: BOJ In-Line Hike vs Ueda Speech USD/JPY Vol", fontweight="bold", fontsize=11)
    ax2.set_ylabel("Mean Abs USD/JPY Move (%)", fontweight="bold")
    ax2.set_ylim(0, max(vals_1b) * 1.25)
    ax2.grid(axis="y")
    _annotate_bars(ax2, b2, fmt="{:.2f}%", offset=0.05)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_1_triple_shock_diagnostics_2006_2026.png")
    plt.close()

    # ------------------------------------------------------------------
    # Chart 2: Double Macro (GDP x Core PCE) 3 Scenarios
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    regimes = ["Goldilocks", "Tightening", "Stagflation"]
    x = np.arange(len(regimes))
    w = 0.25

    ai_r = [df.loc[df["macro_regime"] == r, "ai_largecap_ret"].mean() * 100.0 for r in regimes]
    kp_r = [df.loc[df["macro_regime"] == r, "kospi_ret"].mean() * 100.0 for r in regimes]
    gd_r = [df.loc[df["macro_regime"] == r, "gold_ret"].mean() * 100.0 for r in regimes]

    b_ai = ax1.bar(x - w, ai_r, width=w, label="AI / Large-Cap (%)", color="#1F6FEB", edgecolor="black")
    ax1.bar(x, kp_r, width=w, label="KOSPI (%)", color="#5B6D82", edgecolor="black")
    b_gd = ax1.bar(x + w, gd_r, width=w, label="Gold Defensive (%)", color="#D4AF37", edgecolor="black")
    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["1. Goldilocks\n(GDP↑ PCE↓)", "2. Tightening\n(GDP↑ PCE↑)", "3. Stagflation\n(GDP↓ PCE↑)"])
    ax1.set_title("Chart 2A: Double Macro (GDP × PCE) Asset Returns", fontweight="bold", fontsize=11)
    ax1.set_ylabel("Mean Daily Return (%)", fontweight="bold")
    ax1.set_ylim(-1.35, 1.65)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    _annotate_bars(ax1, b_ai, fmt="{:+.2f}", offset=0.04)
    _annotate_bars(ax1, b_gd, fmt="{:+.2f}", offset=0.04)

    y10_r = [df.loc[df["macro_regime"] == r, "us10y_chg_bp"].mean() for r in regimes]
    dxy_r = [df.loc[df["macro_regime"] == r, "dxy_ret"].mean() * 100.0 * 10.0 for r in regimes]
    b_y10 = ax2.bar(x - 0.18, y10_r, width=0.34, label="US 10Y Chg (bp)", color="#D62728", edgecolor="black")
    ax2.bar(x + 0.18, dxy_r, width=0.34, label="DXY Chg (×10 bp)", color="#009E73", edgecolor="black")
    ax2.axhline(0, color="black", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["1. Goldilocks", "2. Tightening", "3. Stagflation"])
    ax2.set_title("Chart 2B: Bond Yield & Dollar Index Reaction by Regime", fontweight="bold", fontsize=11)
    ax2.set_ylabel("Basis Points (bp)", fontweight="bold")
    ax2.set_ylim(-6.0, 12.0)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    _annotate_bars(ax2, b_y10, fmt="{:+.1f}", offset=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_2_double_macro_scenarios_2006_2026.png")
    plt.close()

    # ------------------------------------------------------------------
    # Chart 3: Thin Liquidity Fake Breakout & Year-End Dividend/Tax Flows
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    thin_fb = df.loc[df["is_thin_liquidity"] & df["intraday_breakout"], "is_fake_breakout"].mean() * 100.0
    norm_fb = df.loc[(~df["is_thin_liquidity"]) & df["intraday_breakout"], "is_fake_breakout"].mean() * 100.0
    thin_vol = df.loc[df["is_thin_liquidity"], "volume_ratio"].mean() * 100.0
    norm_vol = df.loc[~df["is_thin_liquidity"], "volume_ratio"].mean() * 100.0

    cats_3a = ["Relative Volume\n(% of Avg)", "Fake Breakout\nProbability (%)"]
    x3 = np.arange(len(cats_3a))
    b_norm = ax1.bar(x3 - 0.18, [norm_vol, norm_fb], width=0.34, label="Normal Liquidity", color="#5B6D82", edgecolor="black")
    b_thin = ax1.bar(x3 + 0.18, [thin_vol, thin_fb], width=0.34, label="Christmas Thin Liquidity", color="#E65100", edgecolor="black")
    ax1.set_xticks(x3)
    ax1.set_xticklabels(cats_3a)
    ax1.set_title("Chart 3A: Christmas Thin Liquidity & Fake Breakout Surge", fontweight="bold", fontsize=11)
    ax1.set_ylabel("Percentage (%)", fontweight="bold")
    ax1.set_ylim(0, 125)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    _annotate_bars(ax1, b_norm, fmt="{:.1f}%", offset=2.0)
    _annotate_bars(ax1, b_thin, fmt="{:.1f}%", offset=2.0)

    labels_3b = [
        "High-Div\n(Pre-12/28)",
        "KOSDAQ Small\n(Pre-12/28 Tax)",
        "High-Div Price\n(12/29 Ex-Div)",
        "High-Div Total\n(12/29 w/ Div)",
    ]
    vals_3b = [
        df.loc[df["is_pre_exdiv"], "high_div_ret"].mean() * 100.0,
        df.loc[df["is_pre_exdiv"], "kosdaq_small_ret"].mean() * 100.0,
        df.loc[df["is_exdiv_day"], "high_div_ret"].mean() * 100.0,
        df.loc[df["is_exdiv_day"], "high_div_total_ret"].mean() * 100.0,
    ]
    b_3b = ax2.bar(labels_3b, vals_3b, color=["#009E73", "#D62728", "#F39C12", "#1F6FEB"], edgecolor="black", width=0.55)
    ax2.axhline(0, color="black", linewidth=0.9)
    ax2.set_title("Chart 3B: Year-End Dividend Inflows vs Tax-Selling & Ex-Div", fontweight="bold", fontsize=11)
    ax2.set_ylabel("Mean Daily Return (%)", fontweight="bold")
    ax2.set_ylim(min(vals_3b) - 0.55, max(vals_3b) + 0.55)
    ax2.grid(axis="y")
    _annotate_bars(ax2, b_3b, fmt="{:+.2f}%", offset=0.08)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_3_thin_liquidity_and_yearend_flows.png")
    plt.close()

    # ------------------------------------------------------------------
    # Chart 4: 21-Year Strategy Backtest Comparison (Horizontal Bar)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=150)
    y_pos = np.arange(len(bt_df))
    colors_4 = ["#5B6D82", "#D62728", "#E67E22", "#8E44AD", "#1F6FEB", "#009E73"]
    ax.barh(y_pos, bt_df["sharpe_ratio"], color=colors_4, edgecolor="black", height=0.58)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bt_df["strategy"], fontweight="bold", fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Annualized Sharpe Ratio (Risk-Adjusted Return, 2006-2026)", fontweight="bold")
    ax.set_title("Chart 4: Hyean Dec 4th Week Strategy vs Alternative Portfolios (2006-2026)", fontweight="bold", fontsize=11.5)
    ax.set_xlim(min(bt_df["sharpe_ratio"].min() - 0.25, -0.5), bt_df["sharpe_ratio"].max() + 1.05)
    ax.grid(axis="x")

    for i, row in bt_df.iterrows():
        x_val = max(row["sharpe_ratio"], 0.0) + 0.03
        sharpe_v = row["sharpe_ratio"]
        cagr_v = row["cagr_pct"]
        mdd_v = row["max_drawdown_pct"]
        label = f"Sharpe {sharpe_v:+.3f} | CAGR {cagr_v:+.2f}% | MDD {mdd_v:.2f}%"
        ax.text(x_val, i, label, va="center", ha="left", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_dir / "chart_4_strategy_backtest_2006_2026.png")
    plt.close()
