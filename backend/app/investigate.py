"""Single-SKU investigation views from cached raw parquet (no live SQL)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from app.cache_io import load_raw_table, load_processed
from app.features import filter_main_competitors


def _fmt_sku(value: object) -> str:
    """Human SKU string — never 'nan' / 'None' / '218.0'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, str):
        s = value.strip()
        if not s or s.lower() in ("nan", "none", "<na>"):
            return ""
        return s
    try:
        f = float(value)
        if pd.isna(f):
            return ""
        if f == int(f):
            return str(int(f))
        return str(value).strip()
    except (TypeError, ValueError):
        s = str(value).strip()
        return "" if s.lower() in ("nan", "none", "<na>") else s


def sku_options(scored: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Product picker: one row per conf_id, sorted by pricing_score ascending.

    Labels always prefer real SKU text. Dedupe on conf_id (never on sku — null
    skus would collapse).
    """
    df = scored if scored is not None else load_processed("scored")
    cols = [c for c in ("sku", "name", "conf_id", "brand", "type", "pricing_score") if c in df.columns]
    out = df[cols].drop_duplicates(subset=["conf_id"]).copy()
    if "pricing_score" in out.columns:
        out = out.sort_values("pricing_score", ascending=True, na_position="last")
    else:
        out = out.sort_values("conf_id")

    score_txt = (
        out["pricing_score"].map(lambda x: f"{float(x):+.3f}" if pd.notna(x) else "n/a")
        if "pricing_score" in out.columns
        else pd.Series(["n/a"] * len(out), index=out.index)
    )
    codes = out["sku"].map(_fmt_sku) if "sku" in out.columns else pd.Series([""] * len(out), index=out.index)
    # Fallback only if PIM truly has no product_code
    codes = codes.where(codes.astype(str).str.len() > 0, "SKU-missing")

    out["label"] = (
        score_txt.astype(str)
        + " · "
        + codes.astype(str)
        + " — "
        + out["name"].fillna("").astype(str).str.slice(0, 55)
    )
    out["sku_display"] = codes
    return out.reset_index(drop=True)


def product_snapshot(conf_id: int, scored: pd.DataFrame | None = None) -> dict[str, Any]:
    df = scored if scored is not None else load_processed("scored")
    row = df.loc[df["conf_id"] == conf_id]
    if row.empty:
        return {}
    snap = row.iloc[0].to_dict()
    snap["sku_display"] = _fmt_sku(snap.get("sku")) or "SKU-missing"
    return snap


def _filter_conf(df: pd.DataFrame, conf_id: int) -> pd.DataFrame:
    if df is None or df.empty or "conf_id" not in df.columns:
        return pd.DataFrame()
    out = df.loc[pd.to_numeric(df["conf_id"], errors="coerce") == conf_id].copy()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        out = out.sort_values("date")
    return out


def sales_series(conf_id: int) -> pd.DataFrame:
    return _filter_conf(load_raw_table("sales"), conf_id)


def price_series(conf_id: int) -> pd.DataFrame:
    return _filter_conf(load_raw_table("daily_prices"), conf_id)


def competitor_series(conf_id: int, *, main_only: bool = True) -> pd.DataFrame:
    df = _filter_conf(load_raw_table("competitor"), conf_id)
    if df.empty:
        return df
    if main_only:
        df = filter_main_competitors(df)
    for col in ("price_without_shipping", "price_with_shipping"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def gss_series(conf_id: int) -> pd.DataFrame:
    df = _filter_conf(load_raw_table("gss"), conf_id)
    for col in ("impressions", "clicks", "cost", "conversions", "conversion_value"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def stock_coming_for(conf_id: int) -> pd.DataFrame:
    df = load_raw_table("stock_coming")
    if df.empty:
        return df
    out = df.loc[pd.to_numeric(df["conf_id"], errors="coerce") == conf_id].copy()
    if "date_expected" in out.columns:
        out["date_expected"] = pd.to_datetime(out["date_expected"], errors="coerce")
        out = out.sort_values("date_expected")
    return out


def price_vs_competitors(conf_id: int) -> pd.DataFrame:
    """
    Daily frame: our min_sale_price + cheapest main competitor + spread.
    """
    ours = price_series(conf_id)
    comps = competitor_series(conf_id, main_only=True)
    if ours.empty:
        return pd.DataFrame()

    our_daily = (
        ours.groupby("date", as_index=False)
        .agg(our_min_price=("min_sale_price", "min"), our_max_price=("max_sale_price", "max"))
    )
    if comps.empty:
        our_daily["min_comp_price"] = pd.NA
        our_daily["comp_names"] = None
        return our_daily

    comp_daily = (
        comps.groupby("date", as_index=False)
        .agg(
            min_comp_price=("price_without_shipping", "min"),
            n_competitors=("name", "nunique"),
        )
    )
    # names at cheapest offer that day
    idx = comps.groupby("date")["price_without_shipping"].idxmin()
    cheapest = (
        comps.loc[idx.dropna()]
        [["date", "name", "price_without_shipping"]]
        .rename(columns={"name": "cheapest_competitor", "price_without_shipping": "cheapest_price"})
    )
    out = our_daily.merge(comp_daily, on="date", how="left").merge(cheapest, on="date", how="left")
    out["gap_vs_comp"] = pd.to_numeric(out["our_min_price"], errors="coerce") - pd.to_numeric(
        out["min_comp_price"], errors="coerce"
    )
    return out


def competitor_pivot(conf_id: int) -> pd.DataFrame:
    """Wide table date × competitor min price (main competitors)."""
    comps = competitor_series(conf_id, main_only=True)
    if comps.empty:
        return comps
    piv = (
        comps.groupby(["date", "name"], as_index=False)["price_without_shipping"]
        .min()
        .pivot(index="date", columns="name", values="price_without_shipping")
        .sort_index()
    )
    return piv.reset_index()
