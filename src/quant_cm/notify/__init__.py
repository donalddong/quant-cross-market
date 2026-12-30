"""Notification channels for daily trading signals (Resend HTTPS email, etc.)."""

from quant_cm.notify.emailer import build_signal_email_html, send_signal_email_resend

__all__ = ["build_signal_email_html", "send_signal_email_resend"]
