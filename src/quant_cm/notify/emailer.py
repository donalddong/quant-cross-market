"""Resend HTTPS email formatter and sender for cross-market daily signal checklists.

Uses standard HTTPS POST to https://api.resend.com/emails with Authorization: Bearer $RESEND_API_KEY.
Never prints or logs the API key.
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

import requests
import yaml

RESEND_ENDPOINT = "https://api.resend.com/emails"
DEFAULT_FROM_EMAIL = "Quant Signal <onboarding@resend.dev>"
DEFAULT_NOTIFY_CONFIG = {
    "enabled": True,
    "to_email": "audientxxx@gmail.com",
    "from_email": DEFAULT_FROM_EMAIL,
    "api_url": RESEND_ENDPOINT,
    "account_mode": "both",
}


def load_notify_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    cfg = dict(DEFAULT_NOTIFY_CONFIG)
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            for k in ("enabled", "to_email", "from_email", "api_url", "account_mode"):
                if k in raw and raw[k] is not None:
                    cfg[k] = raw[k]
    return cfg


def load_saved_api_key(secret_path: str | Path | None = None) -> str:
    """Resolve API key from environment RESEND_API_KEY first, then local 0600 secret file."""
    env_key = os.environ.get("RESEND_API_KEY", "").strip()
    if env_key:
        return env_key
    if secret_path is not None:
        p = Path(secret_path)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("RESEND_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def save_notify_config(
    config_path: str | Path,
    secret_path: str | Path,
    to_email: str,
    from_email: str | None = None,
    api_url: str | None = None,
    account_mode: str = "both",
    api_key: str | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Persist non-secret notification settings to YAML and optional API key to a 0600 local file."""
    cfg_path = Path(config_path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_data = {
        "enabled": bool(enabled),
        "to_email": to_email.strip(),
        "from_email": (from_email or DEFAULT_FROM_EMAIL).strip() or DEFAULT_FROM_EMAIL,
        "api_url": (api_url or RESEND_ENDPOINT).strip() or RESEND_ENDPOINT,
        "account_mode": account_mode if account_mode in ("unified", "bucketed", "both") else "both",
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    sec_path = Path(secret_path)
    if api_key and api_key.strip():
        sec_path.parent.mkdir(parents=True, exist_ok=True)
        sec_path.write_text(f"RESEND_API_KEY={api_key.strip()}\n", encoding="utf-8")
        try:
            os.chmod(sec_path, 0o600)
        except OSError:
            pass

    return {
        **cfg_data,
        "has_api_key": bool(load_saved_api_key(sec_path)),
    }


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _render_html_table(headers: list[str], rows: list[dict[str, Any]], empty_msg: str) -> str:
    if not rows:
        return (
            f'<p style="margin:8px 0 0 0;padding:12px 14px;background:#f8fafc;border:1px solid #e2e8f0;'
            f'border-radius:8px;color:#475569;font-size:13px;">{_esc(empty_msg)}</p>'
        )

    th_cells = "".join(
        f'<th style="padding:8px 10px;text-align:left;font-size:12px;font-weight:600;color:#475569;'
        f'background:#f1f5f9;border-bottom:1px solid #cbd5e1;white-space:nowrap;">{_esc(h)}</th>'
        for h in headers
    )
    body_rows = []
    for idx, row in enumerate(rows):
        bg = "#ffffff" if idx % 2 == 0 else "#f8fafc"
        tds = []
        for h in headers:
            raw = str(row.get(h, "-"))
            color = "#0f172a"
            weight = "400"
            if h in ("浮盈", "动量分", "20日RS", "距20日新高"):
                if raw.startswith("+"):
                    color = "#15803d"
                    weight = "600"
                elif raw.startswith("-"):
                    color = "#b91c1c"
                    weight = "600"
            elif h == "方向":
                color = "#15803d" if "BUY" in raw or "买入" in raw else "#b91c1c"
                weight = "700"
            elif h == "MA60趋势":
                color = "#15803d" if raw == "通过" else "#b91c1c"
                weight = "600"
            elif h == "代码":
                weight = "600"
            tds.append(
                f'<td style="padding:7px 10px;font-size:12.5px;color:{color};font-weight:{weight};'
                f'border-bottom:1px solid #e2e8f0;white-space:nowrap;">{_esc(raw)}</td>'
            )
        body_rows.append(f'<tr style="background:{bg};">{"".join(tds)}</tr>')

    return (
        '<div style="overflow-x:auto;border:1px solid #e2e8f0;border-radius:8px;margin-top:8px;">'
        '<table style="width:100%;border-collapse:collapse;font-family:-apple-system,BlinkMacSystemFont,'
        '\'Segoe UI\',Roboto,\'PingFang SC\',\'Microsoft YaHei\',sans-serif;">'
        f"<thead><tr>{th_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _render_mode_block(report: dict[str, Any]) -> str:
    derisk_badge = (
        '<span style="display:inline-block;padding:2px 8px;border-radius:999px;background:#fef3c7;'
        'color:#92400e;font-size:12px;font-weight:600;">8%回撤降仓保护：开启（卫星半仓）</span>'
        if report["derisk"]
        else '<span style="display:inline-block;padding:2px 8px;border-radius:999px;background:#dcfce7;'
        'color:#166534;font-size:12px;font-weight:600;">8%回撤降仓保护：关闭（满额运行）</span>'
    )

    orders = report.get("orders", [])
    order_banner = (
        f'<div style="margin:12px 0;padding:10px 14px;border-radius:8px;background:#fffbeb;'
        f'border:1px solid #f59e0b;color:#92400e;font-size:13px;font-weight:600;">'
        f'⚡ 明日开盘共有 {len(orders)} 笔调仓指令，请核对下方订单明细</div>'
        if orders
        else '<div style="margin:12px 0;padding:10px 14px;border-radius:8px;background:#f8fafc;'
        'border:1px solid #cbd5e1;color:#334155;font-size:13px;">'
        '✅ 无新买卖调仓信号，明日开盘维持当前持仓即可</div>'
    )

    orders_html = _render_html_table(
        ["方向", "仓位层", "市场", "代码", "名称", "参考现价", "目标金额", "整手参考", "触发原因"],
        orders,
        "无新调仓信号，下一交易日维持当前持仓。",
    )
    pos_html = _render_html_table(
        ["仓位层", "市场", "代码", "名称", "最新价", "参考股数", "占比", "浮盈", "建仓日", "风控/止损参考"],
        report.get("positions", []),
        "当前空仓。",
    )

    return f"""
    <div style="margin-top:18px;padding:18px;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;border-bottom:1px solid #e2e8f0;padding-bottom:10px;">
        <h2 style="margin:0;font-size:16px;color:#0f172a;">{_esc(report["title"])}</h2>
        {derisk_badge}
      </div>
      <table style="width:100%;border-collapse:collapse;margin-top:12px;">
        <tr>
          <td style="padding:8px;background:#f8fafc;border-radius:8px;width:25%;">
            <div style="font-size:11px;color:#64748b;">模型净值 ({_esc(report["base_currency"])})</div>
            <div style="font-size:16px;font-weight:700;color:#0f172a;margin-top:2px;">{report["equity"]:,.0f}</div>
          </td>
          <td style="width:8px;"></td>
          <td style="padding:8px;background:#f8fafc;border-radius:8px;width:25%;">
            <div style="font-size:11px;color:#64748b;">当前回撤</div>
            <div style="font-size:16px;font-weight:700;color:#b91c1c;margin-top:2px;">{report["drawdown"]:.2%}</div>
          </td>
          <td style="width:8px;"></td>
          <td style="padding:8px;background:#f8fafc;border-radius:8px;width:25%;">
            <div style="font-size:11px;color:#64748b;">持仓数量</div>
            <div style="font-size:16px;font-weight:700;color:#0f172a;margin-top:2px;">{report["n_positions"]} / {report["max_positions"]}</div>
          </td>
          <td style="width:8px;"></td>
          <td style="padding:8px;background:#f8fafc;border-radius:8px;width:25%;">
            <div style="font-size:11px;color:#64748b;">当前现金占比</div>
            <div style="font-size:16px;font-weight:700;color:#0f172a;margin-top:2px;">{report["cash_weight"]:.1%}</div>
          </td>
        </tr>
      </table>
      <div style="margin-top:8px;font-size:12px;color:#475569;">
        三地敞口：美股 <b>{report["us_weight"]:.1%}</b> · 港股 <b>{report["hk_weight"]:.1%}</b> · A股 <b>{report["cn_weight"]:.1%}</b> · 现金 <b>{report["cash_weight"]:.1%}</b>
      </div>
      {order_banner}
      <h3 style="margin:14px 0 4px 0;font-size:13.5px;color:#1e293b;">下一交易日开盘建议调仓订单</h3>
      {orders_html}
      <h3 style="margin:16px 0 4px 0;font-size:13.5px;color:#1e293b;">当前模拟持仓与 ATR 止损参考</h3>
      {pos_html}
    </div>
    """


def build_signal_email_html(
    reports: list[dict[str, Any]],
    sync_note: str | None = None,
) -> tuple[str, str]:
    """Return (subject, html_body) for one or more signal report dicts (unified / bucketed)."""
    if not reports:
        raise ValueError("reports must not be empty")

    primary = reports[0]
    last_date = primary["last_date"]
    total_orders = sum(len(r.get("orders", [])) for r in reports)
    action_tag = f"⚡{total_orders}笔调仓信号" if total_orders > 0 else "维持现仓"
    subject = f"[跨市场量化日报 {last_date}] {action_tag} · 回撤 {primary['drawdown']:.1%}"

    mode_blocks = "".join(_render_mode_block(r) for r in reports)

    core_html = _render_html_table(
        ["代码", "名称", "类别", "最新价", "动量分", "MA60趋势", "20日波动", "目标权重"],
        primary.get("core_ranking", [])[:10],
        "暂无核心 ETF 排名数据。",
    )
    watch_html = _render_html_table(
        ["市场", "代码", "名称", "现价", "距20日新高", "20日RS", "状态"],
        primary.get("watchlist", [])[:6],
        "暂无临近突破候选。",
    )
    sync_html = (
        f'<div style="margin-top:8px;font-size:12px;color:#cbd5e1;">数据状态：{_esc(sync_note)}</div>'
        if sync_note
        else ""
    )

    body = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8" /></head>
<body style="margin:0;padding:16px;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'PingFang SC','Microsoft YaHei',sans-serif;color:#0f172a;">
  <div style="max-width:860px;margin:0 auto;">
    <div style="padding:20px 22px;background:#0f172a;color:#f8fafc;border-radius:12px;">
      <div style="font-size:12px;color:#94a3b8;letter-spacing:0.4px;">CROSS-MARKET DAILY QUANT SIGNAL · CN + HK + US</div>
      <h1 style="margin:6px 0 4px 0;font-size:20px;font-weight:700;">跨市场量化每日信号清单（数据截至 {_esc(last_date)}）</h1>
      <div style="font-size:13px;color:#e2e8f0;">策略配置：B1 抗滞胀核心池（13只 ETF）50% 轮动 + 50% 卫星右侧突破波段 · 持仓上限 ≤10 只</div>
      {sync_html}
    </div>

    {mode_blocks}

    <div style="margin-top:18px;padding:18px;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;">
      <h2 style="margin:0 0 6px 0;font-size:15px;color:#0f172a;">核心抗滞胀 ETF 动量前 10（代码 + 名称 · Top 3 入选）</h2>
      {core_html}
      <h2 style="margin:18px 0 6px 0;font-size:15px;color:#0f172a;">卫星池右侧突破雷达（多头排列 + RS&gt;0 · Top 6）</h2>
      {watch_html}
    </div>

    <div style="margin-top:14px;text-align:center;font-size:11.5px;color:#64748b;">
      纯模型研究参考信号 · 未连接任何券商自动下单 · 请结合自身风控人工复核后执行
    </div>
  </div>
</body>
</html>"""
    return subject, body


def send_signal_email_resend(
    to_email: str,
    subject: str,
    html_body: str,
    text_body: str | None = None,
    from_email: str | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
    timeout: int = 20,
) -> dict[str, Any]:
    """Send an email via Resend-compatible HTTPS API (default https://api.resend.com/emails)."""
    token = (api_key or os.environ.get("RESEND_API_KEY", "")).strip()
    if not token:
        raise RuntimeError("RESEND_API_KEY is not set in the environment.")

    endpoint = (api_url or os.environ.get("RESEND_API_URL", "")).strip() or RESEND_ENDPOINT
    sender = (from_email or os.environ.get("RESEND_FROM_EMAIL", "")).strip() or DEFAULT_FROM_EMAIL
    payload: dict[str, Any] = {
        "from": sender,
        "to": [to_email.strip()],
        "subject": subject,
        "html": html_body,
    }
    if text_body:
        payload["text"] = text_body

    resp = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Email API error HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json()
