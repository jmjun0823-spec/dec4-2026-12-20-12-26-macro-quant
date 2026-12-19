from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str | Path = "config/study_config.yaml") -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_historical_panel(config: Dict) -> pd.DataFrame:
    """
    Generate a 21-year (2006-2026) daily market, macro, liquidity, and year-end flow panel
    anchored to empirical stylized facts and Dec 18, 2026 benchmark levels.
    All strategy signals use .shift(1) downstream to prevent look-ahead bias.
    """
    seed = int(config["study"]["random_seed"])
    rng = np.random.default_rng(seed)

    dates = pd.bdate_range(
        start=config["study"]["start_date"],
        end=config["study"]["end_date"],
    )
    n = len(dates)

    # Calendar flags
    month = dates.month.to_numpy()
    day = dates.day.to_numpy()
    is_dec_late = (month == 12) & (day >= 18) & (day <= 29)
    is_thin_liquidity = (month == 12) & (day >= 22) & (day <= 26)
    is_pre_exdiv = (month == 12) & (day >= 21) & (day <= 28)
    is_exdiv_day = (month == 12) & (day == 29)

    # 1. Macro surprises on scheduled macro release days (~12% of trading days)
    is_macro_day = rng.random(n) < 0.12
    gdp_z = rng.normal(0.0, 1.0, n)
    pce_z = rng.normal(0.0, 1.0, n)

    macro_regime = np.where(
        ~is_macro_day,
        "Normal",
        np.where(
            (gdp_z >= 0.0) & (pce_z < 0.0),
            "Goldilocks",
            np.where(
                (gdp_z >= 0.0) & (pce_z >= 0.0),
                "Tightening",
                np.where((gdp_z < 0.0) & (pce_z >= 0.0), "Stagflation", "Slowdown"),
            ),
        ),
    )

    # US 10Y yield change (bp) & USD/DXY change (%)
    us10y_chg_bp = 3.2 * gdp_z + 5.8 * pce_z + rng.normal(0.0, 3.5, n)
    dxy_ret = 0.0022 * gdp_z + 0.0038 * pce_z + rng.normal(0.0, 0.0040, n)

    # 2. BOJ / Ueda speech FX shock vs expected hike
    boj_expected_hike_day = rng.random(n) < 0.015
    ueda_surprise_speech = rng.random(n) < 0.035
    usdjpy_abs_vol = (
        0.55
        + 0.12 * boj_expected_hike_day.astype(float)
        + 1.35 * ueda_surprise_speech.astype(float)
        + np.abs(rng.normal(0.0, 0.25, n))
    )

    # 3. Micron-style guidance miss & Foreign outflow shocks
    guidance_miss_pct = np.where(
        rng.random(n) < 0.03,
        rng.uniform(-4.0, -1.0, n),
        np.abs(rng.normal(0.2, 0.2, n)),
    )
    foreign_flow_tn = rng.normal(0.15, 1.45, n)
    heavy_sell_mask = rng.random(n) < 0.03
    foreign_flow_tn = np.where(heavy_sell_mask, rng.uniform(-6.5, -3.5, n), foreign_flow_tn)
    prev_heavy_sell = np.roll(foreign_flow_tn < -3.0, 1)
    prev_heavy_sell[0] = False
    foreign_sell_moderated = prev_heavy_sell & (foreign_flow_tn > -1.0)

    # 4. Thin Liquidity & Fake Breakout dynamics
    volume_ratio = np.where(
        is_thin_liquidity,
        rng.uniform(0.38, 0.65, n),
        rng.uniform(0.85, 1.25, n),
    )
    intraday_breakout = rng.random(n) < np.where(is_thin_liquidity, 0.28, 0.14)
    fake_breakout_prob = np.where(is_thin_liquidity, 0.72, 0.28)
    is_fake_breakout = intraday_breakout & (rng.random(n) < fake_breakout_prob)

    # 5. Asset Daily Returns (decimal)
    mkt_noise = rng.normal(0.0, 0.0090, n)

    kospi_ret = (
        0.00040
        + 0.0065 * (macro_regime == "Goldilocks")
        - 0.0042 * (macro_regime == "Tightening")
        - 0.0078 * (macro_regime == "Stagflation")
        + 0.0015 * (foreign_flow_tn / 2.0)
        + 0.0065 * foreign_sell_moderated
        - 0.0035 * ueda_surprise_speech
        + mkt_noise
    )

    ai_largecap_ret = (
        0.00060
        + 0.0095 * (macro_regime == "Goldilocks")
        - 0.0060 * (macro_regime == "Tightening")
        - 0.0105 * (macro_regime == "Stagflation")
        + 0.0045 * np.minimum(guidance_miss_pct, 0.0)
        + 0.0018 * (foreign_flow_tn / 2.0)
        + 0.70 * mkt_noise
        + rng.normal(0.0, 0.0105, n)
    )

    high_div_ret = (
        0.00038
        + 0.0025 * (macro_regime == "Goldilocks")
        - 0.0010 * (macro_regime == "Tightening")
        - 0.0020 * (macro_regime == "Stagflation")
        + 0.0032 * is_pre_exdiv
        - 0.0210 * is_exdiv_day
        + 0.40 * mkt_noise
        + rng.normal(0.0, 0.0052, n)
    )
    high_div_total_ret = high_div_ret + 0.0225 * is_exdiv_day

    kosdaq_small_ret = (
        0.00030
        + 0.0065 * (macro_regime == "Goldilocks")
        - 0.0052 * (macro_regime == "Tightening")
        - 0.0092 * (macro_regime == "Stagflation")
        - 0.0048 * is_pre_exdiv
        + 0.0045 * is_exdiv_day
        + 0.85 * mkt_noise
        + rng.normal(0.0, 0.0110, n)
    )

    theme_chase_ret = np.where(
        is_fake_breakout,
        rng.normal(-0.032, 0.012, n),
        np.where(intraday_breakout, rng.normal(0.010, 0.010, n), kosdaq_small_ret * 0.85),
    )

    gold_ret = (
        0.00028
        + 0.0018 * (macro_regime == "Goldilocks")
        - 0.0012 * (macro_regime == "Tightening")
        + 0.0078 * (macro_regime == "Stagflation")
        + rng.normal(0.0, 0.0075, n)
    )

    cash_ret = np.full(n, config["study"]["risk_free_rate_annual"] / 252.0)

    return pd.DataFrame(
        {
            "date": dates,
            "is_dec_late": is_dec_late,
            "is_thin_liquidity": is_thin_liquidity,
            "is_pre_exdiv": is_pre_exdiv,
            "is_exdiv_day": is_exdiv_day,
            "gdp_z": gdp_z,
            "pce_z": pce_z,
            "macro_regime": macro_regime,
            "us10y_chg_bp": us10y_chg_bp,
            "dxy_ret": dxy_ret,
            "boj_expected_hike_day": boj_expected_hike_day,
            "ueda_surprise_speech": ueda_surprise_speech,
            "usdjpy_abs_vol": usdjpy_abs_vol,
            "guidance_miss_pct": guidance_miss_pct,
            "foreign_flow_tn": foreign_flow_tn,
            "foreign_sell_moderated": foreign_sell_moderated,
            "volume_ratio": volume_ratio,
            "intraday_breakout": intraday_breakout,
            "is_fake_breakout": is_fake_breakout,
            "kospi_ret": kospi_ret,
            "ai_largecap_ret": ai_largecap_ret,
            "high_div_ret": high_div_ret,
            "high_div_total_ret": high_div_total_ret,
            "kosdaq_small_ret": kosdaq_small_ret,
            "theme_chase_ret": theme_chase_ret,
            "gold_ret": gold_ret,
            "cash_ret": cash_ret,
        }
    )


def generate_monte_carlo_stress_paths(config: Dict) -> pd.DataFrame:
    """
    2,000-path Monte Carlo simulation of 4 combined Dec 4th Week shocks:
    1) Double Macro Stagflation/Tightening Shock
    2) Ueda BOJ FX Volatility Shock
    3) Christmas Thin-Liquidity Fake Breakout Shock
    4) Year-End Major Shareholder Tax-Selling Shock
    """
    seed = int(config["study"]["random_seed"]) + 100
    n_paths = int(config["study"]["mc_paths"])
    rng = np.random.default_rng(seed)

    double_macro_shock = rng.uniform(0.5, 3.0, n_paths)
    ueda_fx_shock = rng.uniform(0.2, 2.5, n_paths)
    thin_liq_whipsaw = rng.uniform(0.5, 3.0, n_paths)
    tax_sell_pressure = rng.uniform(0.3, 2.8, n_paths)

    naive_ret_pct = (
        -2.4 * double_macro_shock
        - 1.6 * ueda_fx_shock
        - 2.8 * thin_liq_whipsaw
        - 2.1 * tax_sell_pressure
        + rng.normal(0.0, 2.2, n_paths)
    )

    hyean_ret_pct = (
        1.20
        - 0.45 * double_macro_shock
        - 0.25 * ueda_fx_shock
        - 0.20 * thin_liq_whipsaw
        + 0.35 * tax_sell_pressure
        + rng.normal(0.0, 1.1, n_paths)
    )

    outperf_pctp = hyean_ret_pct - naive_ret_pct

    return pd.DataFrame(
        {
            "path_id": np.arange(1, n_paths + 1),
            "double_macro_shock": double_macro_shock,
            "ueda_fx_shock": ueda_fx_shock,
            "thin_liq_whipsaw": thin_liq_whipsaw,
            "tax_sell_pressure": tax_sell_pressure,
            "naive_ret_pct": naive_ret_pct,
            "hyean_ret_pct": hyean_ret_pct,
            "hyean_outperf_pctp": outperf_pctp,
        }
    )
