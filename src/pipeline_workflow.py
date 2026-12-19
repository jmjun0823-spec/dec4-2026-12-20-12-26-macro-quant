from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict

from src.analytics import run_backtest_strategies, verify_all_claims
from src.data_engine import (
    generate_historical_panel,
    generate_monte_carlo_stress_paths,
    load_config,
)
from src.visualizer import plot_all_charts


def _parse_r_summary(r_summary_path: Path) -> Dict[str, float] | None:
    if not r_summary_path.exists():
        return None
    text = r_summary_path.read_text(encoding="utf-8")
    m_mean = re.search(r"Mean Hyean Outperformance:\s*([+-]?\d+\.\d+)%p", text)
    m_t = re.search(r"t-stat:\s*([+-]?\d+\.\d+)", text)
    m_r2 = re.search(r"Adjusted R-squared:\s*([+-]?\d+\.\d+)", text)
    if not (m_mean and m_t):
        return None
    return {
        "r_mean_outperf": float(m_mean.group(1)),
        "r_t_stat": float(m_t.group(1)),
        "r_adj_r2": float(m_r2.group(1)) if m_r2 else 0.0,
    }


def write_markdown_report(
    output_path: Path,
    df_len: int,
    config: Dict,
    claims_df,
    bt_df,
    summary_stats: Dict,
    r_metrics: Dict[str, float] | None,
) -> None:
    md_claims = claims_df[["claim_id", "section", "claim", "key_metric", "status"]]
    lines = [
        f"# {config['study']['name']} ({config['study']['start_date'][:4]} ~ {config['study']['end_date'][:4]})",
        f"- **검증 무결성 감사(Audit)**: 총 `{summary_stats['total_claims']}`개 원문 명제 중 `{summary_stats['verified_claims']}`개 검증 완료 (`ALL_CLAIMS_VERIFIED = {summary_stats['all_verified']}`)",
        f"- **분석 기간**: `{config['study']['start_date']}` ~ `{config['study']['end_date']}` (`{df_len:,}` 영업일, 고정 시드 `{config['study']['random_seed']}`, `.shift(1)` 미래참조 차단)",
        "",
        "## 0. 원문 전체 16개 핵심 명제 1:1 검증 판정표",
        md_claims.to_markdown(index=False),
        "",
        "## 1. 12월 4주차 실전 포트폴리오 vs 대안 전략 21년 백테스트 (2006 ~ 2026)",
        bt_df.to_markdown(index=False),
        "",
        "## 2. 2,000경로 몬테카를로 4대 복합 충격 Python-R 교차검증 요약",
        f"- **Python 평균 초과성과**: `{summary_stats['py_mc_mean_outperf']:+.4f}%p` (승률 `{summary_stats['py_mc_win_rate']:.1f}%`, `t = {summary_stats['py_mc_t_stat']:.4f}`)",
    ]
    if r_metrics:
        lines.append(
            f"- **R 독립 교차검증 (`dec4_r_summary.txt`)**: 평균 초과성과 `{r_metrics['r_mean_outperf']:+.4f}%p` | `t = {r_metrics['r_t_stat']:.4f}` | `Adjusted R² = {r_metrics['r_adj_r2']:.4f}`"
        )
        lines.append(
            f"- **Python-R 수치 오차**: `{summary_stats['r_diff']:.6f}%p` (`CROSS_VALIDATION_MATCH = {summary_stats['r_match']}`)"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyean Dec 4th Week Quant Verification Pipeline")
    parser.add_argument("--config", default="config/study_config.yaml")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--r-summary", default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    df = generate_historical_panel(config)
    mc_df = generate_monte_carlo_stress_paths(config)
    bt_df = run_backtest_strategies(df, config)

    df.to_csv(out_dir / "historical_dec4_panel.csv", index=False)
    mc_df.to_csv(out_dir / "mc_dec4_stress_paths.csv", index=False)
    bt_df.to_csv(out_dir / "backtest_summary.csv", index=False)

    r_metrics = _parse_r_summary(Path(args.r_summary)) if args.r_summary else None
    claims_df, summary_stats = verify_all_claims(df, mc_df, bt_df, config, r_metrics)
    claims_df.to_csv(out_dir / "all_dec4_claims_verification.csv", index=False)

    plot_all_charts(df, bt_df, mc_df, out_dir)
    write_markdown_report(
        out_dir / "dec4_verification_summary.md",
        len(df),
        config,
        claims_df,
        bt_df,
        summary_stats,
        r_metrics,
    )
    print(f"[OK] Verified {summary_stats['verified_claims']}/{summary_stats['total_claims']} claims.")


if __name__ == "__main__":
    main()
