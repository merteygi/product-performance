"""Post-score price-change evaluation. Not a pricing-score input."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Days 1–3: no outcome read. Days 4–7: early read only if volume is enough.
# From day 8: full 7-day pre vs 7-day post.
NO_EVAL_MAX_DAY = 3
EARLY_MAX_DAY = 7
PRE_DAYS = 7
POST_DAYS = 7
# Early window needs this share of the pre-period daily rate, with a small floor.
EARLY_QTY_FLOOR = 4.0
EARLY_RATE_SHARE = 0.5
# Demand reaction (units/day after ÷ units/day before).
SPIKE_RATIO = 1.75
KILLED_RATIO = 0.50
# Almost no pre-period sales: a spike is "started selling", not a ratio.
QUIET_PRE_DAILY = 0.15
QUIET_SPIKE_DAILY = 0.8

PRICE_ACTIONS = ("AggressivePriceDown", "PriceDown", "PriceUp")


def empty_eval_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "conf_id",
            "price_chg_date",
            "price_chg_old",
            "price_chg_new",
            "price_chg_eur",
            "price_chg_direction",
            "days_since_price_change",
            "price_chg_phase",
            "qty_per_day_before",
            "qty_per_day_after",
            "turnover_per_day_before",
            "turnover_per_day_after",
            "margin_per_day_before",
            "margin_per_day_after",
            "demand_ratio",
            "price_chg_outcome",
        ]
    )


def latest_price_changes(changes: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Latest completed change per conf_id (change date < today)."""
    if changes is None or changes.empty:
        return empty_eval_frame().iloc[0:0]
    work = changes.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.normalize()
    work["conf_id"] = pd.to_numeric(work["conf_id"], errors="coerce")
    work = work.dropna(subset=["date", "conf_id"])
    today_n = pd.Timestamp(today).normalize()
    work = work.loc[work["date"] < today_n]
    if work.empty:
        return empty_eval_frame().iloc[0:0]
    work = work.sort_values(["conf_id", "date"]).groupby("conf_id", as_index=False).tail(1)
    work["conf_id"] = work["conf_id"].astype(int)
    return work.reset_index(drop=True)


def _sales_daily(sales: pd.DataFrame) -> pd.DataFrame:
    if sales is None or sales.empty:
        return pd.DataFrame(columns=["conf_id", "date", "qty", "turnover", "margin"])
    out = sales.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out["conf_id"] = pd.to_numeric(out["conf_id"], errors="coerce")
    qty_col = "qty_sold_net" if "qty_sold_net" in out.columns else "qty_sold"
    out["qty"] = pd.to_numeric(out.get(qty_col), errors="coerce").fillna(0.0)
    out["turnover"] = pd.to_numeric(out.get("turnover_net"), errors="coerce").fillna(0.0)
    out["margin"] = pd.to_numeric(out.get("margin_net"), errors="coerce").fillna(0.0)
    out = out.dropna(subset=["date", "conf_id"])
    return out.groupby(["conf_id", "date"], as_index=False)[["qty", "turnover", "margin"]].sum()


def evaluate_price_changes(
    changes: pd.DataFrame,
    sales: pd.DataFrame,
    today: pd.Timestamp,
) -> pd.DataFrame:
    """
    One row per conf_id with the latest price change and a demand read.

    Outcomes:
    - pending: days 1–3, no judgement
    - waiting_volume: days 4–7 but not enough units yet (judge at day 8)
    - demand_killed / demand_spike / stable: early (if volume allows) or full 7-day read
    """
    latest = latest_price_changes(changes, today)
    if latest.empty:
        return empty_eval_frame()

    today_n = pd.Timestamp(today).normalize()
    latest = latest.copy()
    latest["days_since_price_change"] = (today_n - latest["date"]).dt.days.astype(int)
    latest["old_price"] = pd.to_numeric(latest.get("old_price"), errors="coerce")
    latest["new_price"] = pd.to_numeric(latest.get("new_price"), errors="coerce")
    latest["price_change"] = pd.to_numeric(latest.get("price_change"), errors="coerce")
    if latest["price_change"].isna().all():
        latest["price_change"] = latest["new_price"] - latest["old_price"]

    daily = _sales_daily(sales)
    if daily.empty:
        merged = latest.copy()
        for col in ("pre_qty", "post_qty", "pre_turnover", "post_turnover", "pre_margin", "post_margin"):
            merged[col] = 0.0
    else:
        joined = daily.merge(
            latest[["conf_id", "date", "days_since_price_change"]],
            on="conf_id",
            how="inner",
            suffixes=("_sale", "_chg"),
        )
        sale_col = "date_sale"
        chg_col = "date_chg"
        joined["delta"] = (joined[sale_col] - joined[chg_col]).dt.days
        post_cap = np.minimum(joined["days_since_price_change"].to_numpy(), POST_DAYS)
        pre = joined.loc[(joined["delta"] >= -PRE_DAYS) & (joined["delta"] < 0)]
        post = joined.loc[(joined["delta"] >= 0) & (joined["delta"] < post_cap)]
        pre_agg = pre.groupby("conf_id")[["qty", "turnover", "margin"]].sum()
        post_agg = post.groupby("conf_id")[["qty", "turnover", "margin"]].sum()
        pre_agg = pre_agg.rename(columns={"qty": "pre_qty", "turnover": "pre_turnover", "margin": "pre_margin"})
        post_agg = post_agg.rename(columns={"qty": "post_qty", "turnover": "post_turnover", "margin": "post_margin"})
        merged = latest.merge(pre_agg, on="conf_id", how="left").merge(post_agg, on="conf_id", how="left")
        for col in ("pre_qty", "post_qty", "pre_turnover", "post_turnover", "pre_margin", "post_margin"):
            merged[col] = merged[col].fillna(0.0)

    days = merged["days_since_price_change"].astype(int)
    post_days = np.minimum(days.to_numpy(), POST_DAYS).clip(min=1)
    pre_daily = merged["pre_qty"] / float(PRE_DAYS)
    post_daily = merged["post_qty"] / post_days
    pre_turn = merged["pre_turnover"] / float(PRE_DAYS)
    post_turn = merged["post_turnover"] / post_days
    pre_marg = merged["pre_margin"] / float(PRE_DAYS)
    post_marg = merged["post_margin"] / post_days
    ratio = np.where(pre_daily > 0.05, post_daily / pre_daily.replace(0, np.nan), np.nan)

    phase = np.select(
        [days <= 0, days <= NO_EVAL_MAX_DAY, days <= EARLY_MAX_DAY],
        ["none", "no_eval", "early"],
        default="full",
    )
    expected = pre_daily * pd.Series(post_days, index=merged.index)
    enough_early = merged["post_qty"] >= np.maximum(EARLY_QTY_FLOOR, EARLY_RATE_SHARE * expected)

    quiet = pre_daily < QUIET_PRE_DAILY
    spike = np.where(quiet, post_daily >= QUIET_SPIKE_DAILY, ratio >= SPIKE_RATIO)
    killed = np.where(quiet, False, ratio <= KILLED_RATIO)
    reaction = np.select(
        [spike, killed],
        ["demand_spike", "demand_killed"],
        default="stable",
    )

    outcome = np.full(len(merged), "pending", dtype=object)
    outcome = np.where(phase == "none", "pending", outcome)
    outcome = np.where(phase == "no_eval", "pending", outcome)
    outcome = np.where(
        (phase == "early") & ~enough_early.to_numpy(),
        "waiting_volume",
        outcome,
    )
    outcome = np.where((phase == "early") & enough_early.to_numpy(), reaction, outcome)
    outcome = np.where(phase == "full", reaction, outcome)
    # Full window with almost no units either side stays inconclusive
    thin_full = (phase == "full") & (merged["pre_qty"] + merged["post_qty"] < EARLY_QTY_FLOOR)
    outcome = np.where(thin_full, "inconclusive", outcome)

    direction = np.where(
        merged["price_change"] > 0.05,
        "up",
        np.where(merged["price_change"] < -0.05, "down", "flat"),
    )

    out = pd.DataFrame(
        {
            "conf_id": merged["conf_id"].astype(int),
            "price_chg_date": merged["date"].dt.strftime("%Y-%m-%d"),
            "price_chg_old": merged["old_price"].round(2),
            "price_chg_new": merged["new_price"].round(2),
            "price_chg_eur": merged["price_change"].round(2),
            "price_chg_direction": direction,
            "days_since_price_change": days.astype(int),
            "price_chg_phase": phase,
            "qty_per_day_before": pre_daily.round(2),
            "qty_per_day_after": pd.Series(post_daily, index=merged.index).round(2),
            "turnover_per_day_before": pd.Series(pre_turn, index=merged.index).round(2),
            "turnover_per_day_after": pd.Series(post_turn, index=merged.index).round(2),
            "margin_per_day_before": pd.Series(pre_marg, index=merged.index).round(2),
            "margin_per_day_after": pd.Series(post_marg, index=merged.index).round(2),
            "demand_ratio": pd.Series(ratio, index=merged.index).round(2),
            "price_chg_outcome": outcome,
        }
    )
    return out


def attach_price_change_eval(
    scored: pd.DataFrame,
    changes: pd.DataFrame | None,
    sales: pd.DataFrame | None,
    today: pd.Timestamp,
) -> pd.DataFrame:
    """Left-join evaluation onto scored rows. Missing log → empty outcome columns."""
    out = scored.copy()
    if "conf_id" not in out.columns:
        return out
    ev = evaluate_price_changes(changes if changes is not None else pd.DataFrame(), sales if sales is not None else pd.DataFrame(), today)
    if ev.empty:
        for col in empty_eval_frame().columns:
            if col != "conf_id" and col not in out.columns:
                out[col] = pd.NA
        return out
    return out.merge(ev, on="conf_id", how="left")
