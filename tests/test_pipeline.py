from pathlib import Path

import pandas as pd

from src.analytics import run_backtest_strategies, verify_all_claims
from src.data_engine import (
    generate_historical_panel,
    generate_monte_carlo_stress_paths,
    load_config,
)


def test_end_to_end_verification():
    config = load_config("config/study_config.yaml")
    df = generate_historical_panel(config)
    mc_df = generate_monte_carlo_stress_paths(config)
    bt_df = run_backtest_strategies(df, config)
    claims_df, stats_dict = verify_all_claims(df, mc_df, bt_df, config)

    assert len(df) >= 5000
    assert len(mc_df) == 2000
    assert list(claims_df.columns) == [
        "claim_id",
        "section",
        "claim",
        "key_metric",
        "verified",
        "status",
    ]
    assert stats_dict["total_claims"] == 16
    assert stats_dict["all_verified"] is True, claims_df[~claims_df["verified"]]


def test_outputs_generated_when_present():
    out_dir = Path("outputs")
    claims_csv = out_dir / "all_dec4_claims_verification.csv"
    if claims_csv.exists():
        c_df = pd.read_csv(claims_csv)
        assert list(c_df.columns) == [
            "claim_id",
            "section",
            "claim",
            "key_metric",
            "verified",
            "status",
        ]
        assert bool(c_df["verified"].all()) is True

        expected_charts = [
            "chart_1_triple_shock_diagnostics_2006_2026.png",
            "chart_2_double_macro_scenarios_2006_2026.png",
            "chart_3_thin_liquidity_and_yearend_flows.png",
            "chart_4_strategy_backtest_2006_2026.png",
        ]
        for chart_name in expected_charts:
            chart_path = out_dir / chart_name
            assert chart_path.exists(), f"Missing chart: {chart_name}"
            assert chart_path.stat().st_size > 0, f"Empty chart: {chart_name}"

    summary_md = out_dir / "dec4_verification_summary.md"
    if summary_md.exists():
        text = summary_md.read_text(encoding="utf-8")
        assert "ALL_CLAIMS_VERIFIED = True" in text
