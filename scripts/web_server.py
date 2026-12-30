#!/usr/bin/env python3
"""Lightweight local web server for Quant Dashboard with backend config & live email endpoints.

Endpoints:
  GET  /                -> Interactive Quant Dashboard HTML (with Tab 6 email panel)
  GET  /api/health      -> Server & saved API key status
  GET  /api/config      -> Current saved backend notification settings (never returns raw key)
  POST /api/save-config -> Persist to_email/from_email/api_url/account_mode to config/notify.yaml
                           and optional api_key to 0600 local secret file .env.notify for cron use
  POST /api/send-email  -> Immediately dispatch live HTML signal email using provided or saved config

Usage:
    .venv/bin/python scripts/web_server.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from daily_signal import build_signal_report  # noqa: E402
from quant_cm.config import load_strategy_config, load_universe  # noqa: E402
from quant_cm.data.store import LocalDataStore  # noqa: E402
from quant_cm.notify.emailer import (  # noqa: E402
    build_signal_email_html,
    load_notify_config,
    load_saved_api_key,
    save_notify_config,
    send_signal_email_resend,
)


def _make_handler(
    html_path: Path,
    universe_path: Path,
    config_path: Path,
    data_dir: Path,
    notify_path: Path,
    secret_path: Path,
):
    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 64 * 1024))
            return json.loads(raw.decode("utf-8") or "{}")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html", "/quant_dashboard.html"):
                if not html_path.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Missing {html_path}"})
                    return
                body = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "has_saved_key": bool(load_saved_api_key(secret_path)),
                    },
                )
                return

            if self.path == "/api/config":
                cfg = load_notify_config(notify_path)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "config": cfg,
                        "has_saved_key": bool(load_saved_api_key(secret_path)),
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:
            if self.path not in ("/api/save-config", "/api/send-email"):
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                return

            try:
                req = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            if self.path == "/api/save-config":
                to_email = str(req.get("to_email", "")).strip()
                if not to_email or "@" not in to_email:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "请填写有效的收件箱地址"})
                    return
                saved = save_notify_config(
                    config_path=notify_path,
                    secret_path=secret_path,
                    to_email=to_email,
                    from_email=str(req.get("from_email", "")).strip() or None,
                    api_url=str(req.get("api_url", "")).strip() or None,
                    account_mode=str(req.get("account_mode", "both")).strip(),
                    api_key=str(req.get("api_key", "")).strip() or None,
                    enabled=True,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "config": {k: v for k, v in saved.items() if k != "has_api_key"},
                        "has_saved_key": bool(saved.get("has_api_key")),
                    },
                )
                return

            # POST /api/send-email
            saved_cfg = load_notify_config(notify_path)
            to_email = str(req.get("to_email", "")).strip() or str(saved_cfg.get("to_email", "")).strip()
            from_email = str(req.get("from_email", "")).strip() or str(saved_cfg.get("from_email", "")).strip() or None
            api_url = str(req.get("api_url", "")).strip() or str(saved_cfg.get("api_url", "")).strip() or None
            api_key = str(req.get("api_key", "")).strip() or load_saved_api_key(secret_path)
            account_mode = str(req.get("account_mode", "")).strip() or str(saved_cfg.get("account_mode", "both"))
            if account_mode not in ("unified", "bucketed", "both"):
                account_mode = "both"

            if not to_email or "@" not in to_email:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "请填写有效的收件箱地址"})
                return

            try:
                universe = load_universe(universe_path)
                cfg = load_strategy_config(config_path)
                end_str = (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
                cfg.backtest.end_date = end_str
                store = LocalDataStore(data_dir)
                dataset = store.load_aligned_dataset(
                    universe=universe,
                    start_date="2019-08-01",
                    end_date=end_str,
                    base_currency=cfg.backtest.base_currency,
                )

                sections: list[str] = []
                reports: list[dict] = []
                if account_mode in ("unified", "both"):
                    txt, rep = build_signal_report(
                        universe, cfg, dataset, "unified", "B1抗滞胀+突破波段 · 统一资金池"
                    )
                    sections.append(txt)
                    reports.append(rep)
                if account_mode in ("bucketed", "both"):
                    txt, rep = build_signal_report(
                        universe, cfg, dataset, "bucketed", "B1抗滞胀+突破波段 · 双账户分池(35%A股+65%海外)"
                    )
                    sections.append(txt)
                    reports.append(rep)

                subject, html_body = build_signal_email_html(reports)
                resp = send_signal_email_resend(
                    to_email=to_email,
                    subject=subject,
                    html_body=html_body,
                    text_body="\n\n".join(sections),
                    from_email=from_email,
                    api_key=api_key,
                    api_url=api_url,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "id": resp.get("id", "ok"), "subject": subject, "to": to_email},
                )
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"ok": False, "error": str(exc)})

        def log_message(self, fmt: str, *args) -> None:
            print(f"[web_server] {self.address_string()} - {fmt % args}")

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Quant Dashboard with backend email config & send API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--html", default=str(PROJECT_ROOT / "reports" / "quant_dashboard.html"))
    parser.add_argument("--universe", default=str(PROJECT_ROOT / "config" / "universe_crisis_alpha.yaml"))
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "strategy.yaml"))
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data_store"))
    parser.add_argument("--notify-config", default=str(PROJECT_ROOT / "config" / "notify.yaml"))
    parser.add_argument("--secret-file", default=str(PROJECT_ROOT / ".env.notify"))
    args = parser.parse_args()

    handler = _make_handler(
        Path(args.html),
        Path(args.universe),
        Path(args.config),
        Path(args.data_dir),
        Path(args.notify_config),
        Path(args.secret_file),
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Quant Dashboard 已启动: http://{args.host}:{args.port}/ (支持 /api/save-config 与 /api/send-email)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")


if __name__ == "__main__":
    main()
