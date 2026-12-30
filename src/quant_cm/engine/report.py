"""Interactive Plotly HTML dashboard generator for cross-market strategy comparisons."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant_cm.engine.backtester import BacktestResult
from quant_cm.engine.metrics import PerformanceSummary


def generate_html_report(
    results: list[BacktestResult],
    summaries: list[PerformanceSummary],
    benchmarks: dict[str, pd.Series] | None,
    output_path: str | Path,
) -> Path:
    """Create a standalone interactive HTML backtest comparison dashboard."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    primary = results[0]
    eq_df = primary.equity_curve

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.48, 0.24, 0.28],
        subplot_titles=(
            "累计净值曲线对比（统一基准货币归一化 = 1.0）",
            "动态回撤（Drawdown）",
            f"主策略 [{primary.name}] 市场敞口与仓位结构（CN / HK / US / Cash）",
        ),
    )

    palette = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2", "#64748b"]
    for i, res in enumerate(results):
        norm_eq = res.equity_curve["equity"] / res.equity_curve["equity"].iloc[0]
        color = palette[i % len(palette)]
        width = 2.6 if i == 0 else 1.7
        fig.add_trace(
            go.Scatter(x=norm_eq.index, y=norm_eq, name=res.name, line=dict(color=color, width=width)),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=res.equity_curve.index,
                y=res.equity_curve["drawdown"] * 100.0,
                name=f"{res.name} DD%",
                line=dict(color=color, width=1.4),
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    if benchmarks:
        dash_colors = {"SPY (US)": "#94a3b8", "2800.HK (HK)": "#cbd5e1", "510300.SH (CN)": "#f59e0b"}
        for bname, series in benchmarks.items():
            s = series.dropna()
            if s.empty:
                continue
            s_norm = s / s.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=s_norm.index,
                    y=s_norm,
                    name=f"基准 {bname}",
                    line=dict(color=dash_colors.get(bname, "#94a3b8"), width=1.2, dash="dot"),
                ),
                row=1,
                col=1,
            )

    # Stacked market exposure for primary strategy
    tot = eq_df["equity"].replace(0, pd.NA)
    for col, label, color in [
        ("us_value", "美股 US%", "#3b82f6"),
        ("hk_value", "港股 HK%", "#10b981"),
        ("cn_value", "A股 CN%", "#ef4444"),
        ("cash", "现金 Cash%", "#cbd5e1"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=eq_df.index,
                y=(eq_df[col] / tot * 100.0).fillna(0.0),
                name=label,
                stackgroup="alloc",
                line=dict(width=0.5, color=color),
                fillcolor=color,
            ),
            row=3,
            col=1,
        )

    fig.update_yaxes(title_text="净值倍数", row=1, col=1)
    fig.update_yaxes(title_text="回撤 (%)", row=2, col=1)
    fig.update_yaxes(title_text="仓位占比 (%)", range=[0, 100], row=3, col=1)
    fig.update_layout(
        height=920,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=30, t=80, b=40),
    )

    # Build clean HTML summary table
    table_df = pd.DataFrame([s.to_row() for s in summaries])
    table_html = table_df.to_html(index=False, border=0, classes="metrics-table")

    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>跨市场量化回测对比报告 (A股 + 港股 + 美股)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px auto; max-width: 1280px; color: #0f172a; background: #f8fafc; padding: 0 16px; }}
  h1 {{ font-size: 22px; margin-bottom: 4px; }}
  .subtitle {{ color: #475569; font-size: 14px; margin-bottom: 20px; }}
  .card {{ background: #ffffff; border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(15,23,42,0.08); margin-bottom: 20px; overflow-x: auto; }}
  .metrics-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  .metrics-table th {{ text-align: left; padding: 10px 12px; background: #f1f5f9; border-bottom: 2px solid #e2e8f0; white-space: nowrap; }}
  .metrics-table td {{ padding: 9px 12px; border-bottom: 1px solid #e2e8f0; white-space: nowrap; }}
  .metrics-table tr:first-child td {{ font-weight: 600; background: #eff6ff; }}
</style>
</head>
<body>
  <h1>跨市场日线量化策略回测报告（A股 + 港股 + 美股）</h1>
  <div class="subtitle">50% 核心全球ETF动量轮动 + 50% 卫星龙头波段交易 | 持仓上限 ≤ 10 只 | T日收盘信号 → T+1日开盘成交</div>
  <div class="card">
    <h2 style="font-size:16px;margin-top:0;">多方案绩效对比</h2>
    {table_html}
  </div>
  <div class="card">
    {chart_html}
  </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
