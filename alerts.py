"""Telegram / e-mail alerts + daily digest text.  Credentials come from environment variables or Streamlit secrets - never from the code."""
from __future__ import annotations
import os
import smtplib
from email.mime.text import MIMEText

import pandas as pd

KEYS = ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_TO"]


def get_cfg(secrets=None) -> dict:
    cfg = {}
    for k in KEYS:
        v = os.environ.get(k)
        if not v and secrets is not None:
            try:
                v = secrets.get(k)
            except Exception:
                v = None
        if v:
            cfg[k] = str(v)
    return cfg


def configured(cfg: dict) -> dict:
    return {"telegram": bool(cfg.get("TELEGRAM_BOT_TOKEN") and cfg.get("TELEGRAM_CHAT_ID")),
            "email": all(cfg.get(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_TO"))}


def send_telegram(text: str, cfg: dict) -> tuple[bool, str]:
    import requests
    if not configured(cfg)["telegram"]:
        return False, "Telegram not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)"
    url = f"https://api.telegram.org/bot{cfg['TELEGRAM_BOT_TOKEN']}/sendMessage"
    try:
        for i in range(0, len(text), 3800):
            r = requests.post(url, data={"chat_id": cfg["TELEGRAM_CHAT_ID"], "text": text[i:i + 3800], "disable_web_page_preview": True}, timeout=20)
            if r.status_code != 200:
                return False, f"Telegram error {r.status_code}: {r.text[:120]}"
        return True, "sent"
    except Exception as e:
        return False, f"Telegram failed: {e}"


def send_email(subject: str, body: str, cfg: dict) -> tuple[bool, str]:
    if not configured(cfg)["email"]:
        return False, "E-mail not configured (SMTP_HOST / SMTP_USER / SMTP_PASSWORD / ALERT_EMAIL_TO)"
    try:
        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"], msg["From"], msg["To"] = subject, cfg["SMTP_USER"], cfg["ALERT_EMAIL_TO"]
        with smtplib.SMTP(cfg["SMTP_HOST"], int(cfg.get("SMTP_PORT", 587)), timeout=25) as s:
            s.starttls()
            s.login(cfg["SMTP_USER"], cfg["SMTP_PASSWORD"])
            s.send_message(msg)
        return True, "sent"
    except Exception as e:
        return False, f"E-mail failed: {e}"


def notify(subject: str, body: str, cfg: dict) -> dict:
    return {"telegram": send_telegram(f"{subject}\n\n{body}", cfg), "email": send_email(subject, body, cfg)}


def format_digest(board: pd.DataFrame, regime: dict | None, title: str = "Trader Dashboard - daily plan", top: int = 8, journal_note: str = "") -> str:
    lines = [f"📊 {title}"]
    if regime:
        lines.append(f"Market: {regime.get('label', '?')} (score {regime.get('score', 0):+.0f}) · size x{regime.get('size_mult', 1):.2f}")
    if journal_note:
        lines.append(journal_note)
    if board is None or board.empty:
        lines.append("\nNo TAKE-grade setups today - staying in cash is a position.")
        return "\n".join(lines)
    take = board[board["grade"] == "TAKE"].sort_values("conviction", ascending=False)
    lean = board[board["grade"] == "LEAN"].sort_values("conviction", ascending=False)
    label = "TAKE"
    if take.empty and not lean.empty:
        lines.append("\nNo full-size TAKE today. LEAN ideas (half size):")
        take, label = lean, "LEAN"
    elif take.empty:
        lines.append("\nNo TAKE/LEAN setups today. Watchlist candidates:")
        take, label = board[board["grade"] == "WATCH"].sort_values("conviction", ascending=False), "WATCH"
    for _, r in take.head(top).iterrows():
        lines.append(f"\n{'🟢' if r['side'] == 'BUY' else '🔴'} {r['stock']} · {r['strategy']} · {r['side']} · {label} · {r['tier']} · P={r['prob_cal']}%"
                     f"\n   Entry {r['entry']:.2f} | SL {r['stop']:.2f} | T {r['target']:.2f} | {r.get('mode_text', '')}"
                     f"\n   Why: {r.get('why', '')}")
    if label == "TAKE" and not lean.empty:
        lines.append("\nLEAN (half size): " + ", ".join(f"{r['stock']}({r['strategy']})" for _, r in lean.head(6).iterrows()))
    lines.append("\nResearch tool only - not investment advice. Verify before trading.")
    return "\n".join(lines)
