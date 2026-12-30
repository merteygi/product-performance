"""Amsterdam timezone helpers for Product Performance (NL business day)."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd

APP_TZ_NAME = "Europe/Amsterdam"
APP_TZ = ZoneInfo(APP_TZ_NAME)


def now_amsterdam() -> datetime:
    """Current datetime in Europe/Amsterdam (aware)."""
    return datetime.now(APP_TZ).replace(microsecond=0)


def today_amsterdam() -> date:
    """Calendar 'today' in Amsterdam (used for lookback windows / freshness)."""
    return now_amsterdam().date()


def now_iso_amsterdam() -> str:
    """ISO-8601 timestamp with Amsterdam offset, e.g. 2026-10-15T09:47:47+02:00."""
    return now_amsterdam().isoformat()


def today_ts_amsterdam() -> pd.Timestamp:
    """Normalized pandas Timestamp for feature engineering (Amsterdam calendar day)."""
    return pd.Timestamp(today_amsterdam())


def format_amsterdam(value: object | None, *, with_tz_label: bool = True) -> str:
    """Format a stored ISO/datetime for UI display in Amsterdam time."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    # Parse to UTC (naive legacy stamps treated as UTC), then show Amsterdam
    ts = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(ts):
        return str(value)
    local = ts.tz_convert(APP_TZ)
    text = local.strftime("%Y-%m-%d %H:%M:%S")
    if with_tz_label:
        off = local.strftime("%z")  # +0200
        text = f"{text} Amsterdam (UTC{off[:3]}:{off[3:]})"
    return text
