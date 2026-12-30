"""Rolling-window incremental parquet caches for date-keyed tables."""

from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any, Callable

import pandas as pd

from app.cache_io import load_raw_table, raw_parquet_path, save_raw_table
from app.paths import ensure_data_dirs
from app.timeutil import now_iso_amsterdam, today_amsterdam


def max_date(df: pd.DataFrame | None, col: str = "date") -> date | None:
    if df is None or df.empty or col not in df.columns:
        return None
    s = pd.to_datetime(df[col], errors="coerce")
    if s.isna().all():
        return None
    return s.max().date()


def min_date(df: pd.DataFrame | None, col: str = "date") -> date | None:
    if df is None or df.empty or col not in df.columns:
        return None
    s = pd.to_datetime(df[col], errors="coerce")
    if s.isna().all():
        return None
    return s.min().date()


def date_span(df: pd.DataFrame | None, col: str = "date") -> dict[str, Any]:
    """min/max date + distinct day count for status reporting."""
    if df is None or df.empty or col not in df.columns:
        return {"date_col": col, "date_min": None, "date_max": None, "n_days": 0}
    s = pd.to_datetime(df[col], errors="coerce").dropna()
    if s.empty:
        return {"date_col": col, "date_min": None, "date_max": None, "n_days": 0}
    return {
        "date_col": col,
        "date_min": s.min().date().isoformat(),
        "date_max": s.max().date().isoformat(),
        "n_days": int(s.dt.normalize().nunique()),
    }


def prune_to_window(
    df: pd.DataFrame,
    window_start: date,
    window_end_inclusive: date,
    col: str = "date",
) -> pd.DataFrame:
    if df is None or df.empty:
        return df if df is not None else pd.DataFrame()
    out = df.copy()
    out[col] = pd.to_datetime(out[col], errors="coerce")
    d = out[col].dt.date
    return out.loc[(d >= window_start) & (d <= window_end_inclusive)].reset_index(drop=True)


def merge_incremental(
    cached: pd.DataFrame | None,
    fresh: pd.DataFrame,
    window_start: date,
    window_end_inclusive: date,
    col: str = "date",
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    if cached is not None and not cached.empty:
        c = cached.copy()
        c[col] = pd.to_datetime(c[col], errors="coerce")
        if not fresh.empty:
            overlap = set(pd.to_datetime(fresh[col], errors="coerce").dt.date.unique())
            c = c[~c[col].dt.date.isin(overlap)]
        parts.append(c)
    if fresh is not None and not fresh.empty:
        f = fresh.copy()
        f[col] = pd.to_datetime(f[col], errors="coerce")
        parts.append(f)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return prune_to_window(out, window_start, window_end_inclusive, col=col)


def fetch_date_table(
    name: str,
    *,
    lookback_days: int,
    query_fn: Callable[[date, date], pd.DataFrame],
    force_full: bool = False,
    end_inclusive: date | None = None,
    today: date | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Incremental fetch for a table keyed by ``date``.

    - Queries only missing days after cached max date
    - Always prunes rows outside [end - lookback + 1, end]
    """
    ensure_data_dirs()
    today = today or today_amsterdam()
    end = end_inclusive or (today - timedelta(days=1))
    window_start = end - timedelta(days=lookback_days - 1)

    meta: dict[str, Any] = {
        "table": name,
        "window_start": window_start.isoformat(),
        "window_end_inclusive": end.isoformat(),
        "force_full": force_full,
    }

    cached: pd.DataFrame | None = None
    path = raw_parquet_path(name)
    if not force_full and path.is_file():
        try:
            cached = load_raw_table(name)
        except Exception:
            cached = None

    max_cached = max_date(cached)
    meta["cached_max_date"] = max_cached.isoformat() if max_cached else None

    now_iso = now_iso_amsterdam()

    if cached is not None and not cached.empty and max_cached is not None and max_cached >= end:
        out = prune_to_window(cached, window_start, end)
        meta["mode"] = "cache_hit_prune"
        meta["rows_fetched"] = 0
        meta["rows_total"] = int(len(out))
        meta["rows_pruned"] = int(len(cached) - len(out))
        meta.update(date_span(out))
        meta["updated_at"] = now_iso
        save_raw_table(name, out)
        return out, meta

    if cached is None or cached.empty or max_cached is None or force_full:
        date_from = window_start
        meta["mode"] = "full"
        cached = None
    else:
        date_from = max_cached + timedelta(days=1)
        meta["mode"] = "incremental"
        if date_from < window_start:
            date_from = window_start
            cached = None
            meta["mode"] = "full_gap_fill"

    if date_from > end:
        out = prune_to_window(cached if cached is not None else pd.DataFrame(), window_start, end)
        meta["rows_fetched"] = 0
        meta["rows_total"] = int(len(out))
        meta.update(date_span(out))
        meta["updated_at"] = now_iso
        save_raw_table(name, out)
        return out, meta

    t0 = time.perf_counter()
    fresh = query_fn(date_from, end)
    meta["fetch_seconds"] = round(time.perf_counter() - t0, 2)
    meta["rows_fetched"] = int(len(fresh))
    meta["query_from"] = date_from.isoformat()
    meta["query_to_inclusive"] = end.isoformat()

    if meta["mode"] == "incremental" and cached is not None:
        out = merge_incremental(cached, fresh, window_start, end)
    else:
        out = prune_to_window(fresh, window_start, end)

    meta["rows_total"] = int(len(out))
    meta.update(date_span(out))
    meta["max_date"] = meta.get("date_max")
    meta["updated_at"] = now_iso
    if meta["mode"] in ("full", "full_gap_fill"):
        meta["last_full_at"] = now_iso
        meta["last_full_query_from"] = date_from.isoformat()
        meta["last_full_query_to"] = end.isoformat()
    elif meta["mode"] == "incremental":
        meta["last_incremental_at"] = now_iso
    save_raw_table(name, out)
    return out, meta
