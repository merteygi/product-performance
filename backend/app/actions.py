"""Recommended actions — price is only one lever (inspired by EOL multi-status model)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.formula import FormulaConfig
from app.price_change import PRICE_ACTIONS
from app.price_ladder import map_custom_price

# Display order for dashboards / exports (primary actionable levers only)
ACTION_ORDER = [
    "ProtectDemand",
    "AdjustPrice",
    "PriceChangePending",
    "AggressivePriceDown",
    "PriceDown",
    "CompetitorReview",
    "CancelOrDelayInbound",
    "FixSizeCurve",
    "BoostAds",
    "PriceUp",
    "Watch",
    "Hold",
]


def _apply_price_change_labels(
    df: pd.DataFrame,
    primary: pd.Series,
    reason: pd.Series,
    flags: list[str],
) -> tuple[pd.Series, pd.Series, list[str]]:
    """
    After the score-based label:

    - Days 1–3, or days 4–7 without enough units: do not repeat Price Up/Down.
    - Days 4–7 with enough units, or from day 8: a sharp drop or jump becomes AdjustPrice.
    """
    if "price_chg_outcome" not in df.columns:
        return primary, reason, flags

    outcome = df["price_chg_outcome"].astype("string").fillna("")
    phase = df["price_chg_phase"].astype("string").fillna("") if "price_chg_phase" in df.columns else ""
    direction = (
        df["price_chg_direction"].astype("string").fillna("")
        if "price_chg_direction" in df.columns
        else ""
    )
    days = _col(df, "days_since_price_change", default=np.nan)
    eur = _col(df, "price_chg_eur", default=np.nan)

    hold = outcome.isin(["pending", "waiting_volume"]) & phase.isin(["no_eval", "early"])
    extreme = outcome.isin(["demand_killed", "demand_spike"])
    price_now = primary.isin(PRICE_ACTIONS)

    # Repeat price advice is noise while the last move is still in the buffer.
    demote = hold & price_now
    primary = primary.where(~demote, "PriceChangePending")
    why_hold = []
    for i in df.index:
        if not bool(demote.loc[i]):
            why_hold.append(None)
            continue
        d = days.loc[i]
        d_txt = f"{int(d)}d" if pd.notna(d) else "recent"
        move = direction.loc[i] if isinstance(direction, pd.Series) else ""
        delta = eur.loc[i]
        delta_txt = f"{delta:+.2f}€" if pd.notna(delta) else "price change"
        if str(outcome.loc[i]) == "waiting_volume":
            why_hold.append(
                f"Price already moved {move} ({delta_txt}, {d_txt}) — "
                "days 4–7 do not have enough units yet; judge at day 8"
            )
        else:
            why_hold.append(
                f"Price already moved {move} ({delta_txt}, {d_txt}) — "
                "no new price up/down in the first 3 days"
            )
    reason = reason.where(~demote, pd.Series(why_hold, index=df.index))

    # Sharp demand reaction → AdjustPrice, even if the score still wants another cut/rise.
    adjust = extreme & (price_now | demote | primary.isin(["Watch", "Hold", "PriceChangePending"]))
    primary = primary.where(~adjust, "AdjustPrice")
    why_adj = []
    for i in df.index:
        if not bool(adjust.loc[i]):
            why_adj.append(None)
            continue
        move = str(direction.loc[i]) if isinstance(direction, pd.Series) else ""
        kind = str(outcome.loc[i])
        verb = "dropped" if kind == "demand_killed" else "jumped"
        why_adj.append(f"Price moved {move} and units/day {verb} sharply")
    reason = reason.where(~adjust, pd.Series(why_adj, index=df.index))

    # Keep the original price pressure visible as a flag when we held or adjusted it.
    new_flags: list[str] = []
    for i, raw in zip(df.index, flags):
        parts = [p for p in str(raw).split(",") if p] if raw else []
        if bool(demote.loc[i]) or bool(adjust.loc[i]):
            prev = None
            # original primary before overwrite is not stored; flag from outcome
            if str(outcome.loc[i]) in ("demand_killed", "demand_spike"):
                parts.append("DemandReaction")
            parts.append("RecentPriceChange")
        # drop flags that now match the new primary
        parts = [p for p in parts if p != primary.loc[i]]
        new_flags.append(",".join(dict.fromkeys(parts)))
    return primary, reason, new_flags


def _col(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    if name not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[name], errors="coerce")


def assign_recommended_actions(df: pd.DataFrame, cfg: FormulaConfig) -> pd.DataFrame:
    """
    Assign ``primary_action`` + ``action_flags`` using YAML ``actions``.

    Primary = what to *do* (price, inbound cancel, ads, protect, …).
    Status-like facts (PostEolInbound, NearOrPastEOL, LowSalesChoice) go in
    ``action_flags``, not as the primary action.

    Priority (first match wins as primary):
    ProtectDemand → Aggressive/PriceDown → CompetitorReview →
    CancelOrDelayInbound → FixSizeCurve → BoostAds → PriceUp → Watch → Hold.

    Pricing / competitor beat cancel-PO: if we're clearly expensive, cut or review
    price first; inbound cancel stays a secondary flag unless post-EOL.
    """
    out = df.copy()
    n = len(out)
    if n == 0:
        out["primary_action"] = pd.Series(dtype=str)
        out["action_flags"] = pd.Series(dtype=str)
        out["action_reason"] = pd.Series(dtype=str)
        return out

    rules = cfg.actions or {}
    pd_rules = rules.get("price_down") or {}
    pu_rules = rules.get("price_up") or {}
    extra = rules.get("levers") or {}

    score = _col(out, "pricing_score")
    st_sig = _col(out, "ST_signal")
    ctr_sig = _col(out, "CTR_signal")
    stock_sig = _col(out, "stock_signal")
    coming_sig = _col(out, "coming_14d_signal")
    comp_sig = _col(out, "competitor_signal")
    sell_through = _col(out, "sell_through")
    since_fs = _col(out, "since_fs", default=np.nan)
    qty_coming = _col(out, "qty_coming")
    qty_after_eol = _col(out, "qty_coming_after_eol")
    stock_qty = _col(out, "mw_stock_qty")
    sales_choice = _col(out, "sales_choice", default=np.nan)
    days_to_eol = _col(out, "days_to_eol", default=np.nan)

    # Absolute ST% cutoffs are tuned for 7d — scale for 14/28 windows
    st_scale = float(cfg.st_window_scale)

    score_max = float(pd_rules.get("score_max", -0.25))
    aggressive = float(pd_rules.get("aggressive_score_max", -0.55))
    max_st = float(pd_rules.get("max_accepted_st", 3)) * st_scale
    min_since = float(pd_rules.get("min_since_fs_days", 14))
    exclude_teamwear = bool(pd_rules.get("exclude_teamwear", True))
    exclude_types = set(pd_rules.get("exclude_types") or [])
    # Near/past EOL: allow markdown even on teamwear (clearance overrides TW holdout)
    tw_allow_near_eol = bool(extra.get("allow_teamwear_markdown_near_eol", True))
    # Badly expensive vs comps: override TW holdout — price is the demand killer
    tw_allow_expensive = bool(extra.get("allow_teamwear_markdown_when_expensive", True))
    comp_markdown_max = float(extra.get("comp_markdown_signal_max", -0.50))

    score_min_up = float(pu_rules.get("score_min", 0.25))
    min_sc = float(pu_rules.get("min_accepted_sales_choice", 35))
    min_st_up = float(pu_rules.get("min_accepted_st", 5)) * st_scale

    # Lever thresholds (YAML-tunable)
    protect_st_min = float(extra.get("protect_st_signal_min", 0.35))
    protect_stock_sig_min = float(extra.get("protect_stock_signal_min", 0.25))
    protect_stock_qty_max = float(extra.get("protect_stock_qty_max", 25))
    protect_min_variety = float(extra.get("protect_min_sales_choice", 40))

    cancel_coming_sig_max = float(extra.get("cancel_coming_signal_max", -0.25))
    cancel_st_sig_max = float(extra.get("cancel_st_signal_max", -0.15))
    cancel_qty_coming_min = float(extra.get("cancel_qty_coming_min", 1))

    size_max = float(extra.get("size_variety_sales_choice_max", 35))
    size_stock_min = float(extra.get("size_variety_stock_qty_min", 8))

    ads_ctr_max = float(extra.get("ads_ctr_signal_max", -0.30))
    ads_st_min = float(extra.get("ads_st_signal_min", -0.15))
    ads_stock_min = float(extra.get("ads_stock_qty_min", 5))
    ads_min_variety = float(extra.get("ads_min_sales_choice", 40))

    comp_sig_max = float(extra.get("competitor_signal_max", -0.35))

    watch_score_max = float(extra.get("watch_score_max", -0.10))
    near_eol_days = float(extra.get("near_eol_days", 90))
    post_eol_qty_min = float(extra.get("post_eol_qty_min", 1))

    is_teamwear = (
        pd.to_numeric(out["is_teamwear"], errors="coerce").fillna(0).astype(int) == 1
        if "is_teamwear" in out.columns
        else pd.Series(False, index=out.index)
    )
    type_ok = (
        ~out["type"].isin(exclude_types)
        if "type" in out.columns and exclude_types
        else pd.Series(True, index=out.index)
    )
    age_ok = since_fs.isna() | (since_fs > min_since)
    st_ok = sell_through.notna()  # fresh / low-exposure → ST NaN (not actionable)

    # Near / past EOL → clearance mode
    near_or_past_eol = days_to_eol.notna() & (days_to_eol <= near_eol_days)
    m_post_eol = qty_after_eol >= post_eol_qty_min

    # Clear competitive miss (e.g. +€6 on an €18 shirt) — price first, not cancel-PO
    severe_comp = comp_sig <= comp_markdown_max
    m_comp = comp_sig <= comp_sig_max

    # Too early to evaluate hard levers (still allow Protect / severe CompetitorReview / post-EOL)
    m_too_early = since_fs.notna() & (since_fs < min_since) & ~near_or_past_eol

    markdown_eligible = type_ok & age_ok & st_ok & (sell_through < max_st)
    if exclude_teamwear:
        tw_clearance_ok = tw_allow_near_eol & near_or_past_eol
        tw_price_ok = tw_allow_expensive & severe_comp
        tw_block = is_teamwear & ~(tw_clearance_ok | tw_price_ok)
        markdown_eligible = markdown_eligible & ~tw_block

    price_trend_ok = pd.Series(True, index=out.index)
    if pu_rules.get("exclude_recent_price_change", True) and "price_trend" in out.columns:
        price_trend_ok = ~out["price_trend"].isin(["up", "down"])
    not_at_rrp = pd.Series(True, index=out.index)
    if pu_rules.get("require_not_at_rrp", True) and {"sale_price", "rrp"}.issubset(out.columns):
        not_at_rrp = out["sale_price"].round(1) != out["rrp"].round(1)

    # --- actionable rule masks ---
    m_protect = (
        st_ok
        & (st_sig >= protect_st_min)
        & ((stock_sig >= protect_stock_sig_min) | (stock_qty <= protect_stock_qty_max))
        & (sales_choice.isna() | (sales_choice >= protect_min_variety))
        & ~near_or_past_eol  # don't "protect" clearance leftovers
    )
    # Cancel inbound only when qty is material; tiny POs (< min) are noise.
    # Post-EOL inbound still counts, but only above the same qty floor.
    m_cancel = (qty_coming >= cancel_qty_coming_min) & (
        ((coming_sig <= cancel_coming_sig_max) & st_ok & (st_sig <= cancel_st_sig_max)) | m_post_eol
    )
    # Don't lead with cancel-PO when the smoking gun is price vs comps
    m_cancel_primary = m_cancel & (m_post_eol | ~m_comp)
    m_size = (
        sales_choice.notna()
        & (sales_choice < size_max)
        & (stock_qty >= size_stock_min)
        & ~near_or_past_eol  # near EOL → prefer price clearance over fixing curve
    )
    m_agg_down = markdown_eligible & (
        (score < aggressive) | (near_or_past_eol & (score < score_max)) | (severe_comp & (score < score_max))
    )
    m_down = markdown_eligible & (score < score_max) & ~m_agg_down
    # Comp-driven cut: weak score + expensive, even if score just misses aggressive band
    m_comp_down = markdown_eligible & m_comp & (score < score_max) & ~m_agg_down & ~m_down
    ctr_reliable = (
        out["ctr_reliable"].fillna(False).astype(bool)
        if "ctr_reliable" in out.columns
        else pd.Series(False, index=out.index)
    )
    m_ads = (
        ctr_reliable
        & (ctr_sig <= ads_ctr_max)
        & (st_sig >= ads_st_min)
        & (stock_qty >= ads_stock_min)
        & (sales_choice.isna() | (sales_choice >= ads_min_variety))
        & ~m_protect
        & ~near_or_past_eol
        & ~m_too_early
    )
    # Expensive vs comps — primary when we aren't already cutting price
    m_comp_primary = m_comp & ~m_agg_down & ~m_down & ~m_comp_down & ~m_protect
    m_up = (
        (score > score_min_up)
        & (sales_choice >= min_sc)
        & st_ok
        & (sell_through >= min_st_up)
        & price_trend_ok
        & not_at_rrp
    )
    m_watch = (score < watch_score_max) & ~m_down & ~m_agg_down & ~m_comp_down & ~m_protect & ~m_size

    primary = pd.Series(["Hold"] * n, index=out.index, dtype=object)
    reason = pd.Series([""] * n, index=out.index, dtype=object)

    def _set(mask: pd.Series, label: str, why: str) -> None:
        nonlocal primary, reason
        take = mask.fillna(False) & (primary == "Hold")
        primary = primary.where(~take, label)
        reason = reason.where(~take, why)

    _set(m_protect, "ProtectDemand", "Strong ST + thin stock + OK Sales Choice — protect availability")
    _set(
        m_agg_down & severe_comp,
        "AggressivePriceDown",
        "Far above competitors + weak score — cut price hard (inbound is secondary)",
    )
    _set(
        m_agg_down & ~severe_comp,
        "AggressivePriceDown",
        "Very weak pricing_score / near-EOL clearance — cut price hard",
    )
    _set(
        m_down & m_comp,
        "PriceDown",
        "Expensive vs comps + weak score — reduce price",
    )
    _set(m_down & ~m_comp, "PriceDown", "Weak pricing_score + slow ST — reduce price")
    _set(
        m_comp_down,
        "PriceDown",
        "Clearly expensive vs main competitors — reduce price",
    )
    _set(
        m_comp_primary,
        "CompetitorReview",
        "Expensive vs comps — review price position before other levers",
    )
    _set(
        m_cancel_primary & m_post_eol,
        "CancelOrDelayInbound",
        "Inbound after EOL — cancel / redirect PO",
    )
    _set(
        m_cancel_primary & ~m_post_eol,
        "CancelOrDelayInbound",
        "Weak ST + inbound coming — review / delay PO",
    )
    _set(
        m_size,
        "FixSizeCurve",
        "Low Sales Choice with stock — missing sizes, not only a price problem",
    )
    _set(m_ads, "BoostAds", "Weak CTR with OK ST, stock, and Sales Choice — visibility lever")
    _set(m_up, "PriceUp", "Strong score + ST + full-enough Sales Choice; room under RRP")
    _set(m_watch, "Watch", "Mildly weak score — monitor, no hard lever yet")

    # Fresh: demote hard levers → Watch (keep CompetitorReview / Protect / post-EOL cancel)
    early_ok = primary.isin(["ProtectDemand", "CompetitorReview", "Watch", "Hold"]) | (
        m_post_eol.fillna(False) & (primary == "CancelOrDelayInbound")
    )
    demote_early = m_too_early.fillna(False) & ~early_ok
    primary = primary.where(~demote_early, "Watch")
    reason = reason.where(
        ~demote_early,
        "Too early to evaluate — product younger than min age; ST not reliable yet",
    )

    low_st_exp = (~st_ok) & ~m_too_early.fillna(False)  # mature but thin exposure
    pay_ok = (
        out["payment_reliable"].fillna(True).astype(bool)
        if "payment_reliable" in out.columns
        else pd.Series(True, index=out.index)
    )
    coming_ok = (
        out["coming_reliable"].fillna(True).astype(bool)
        if "coming_reliable" in out.columns
        else pd.Series(True, index=out.index)
    )
    # Cancel / competitor / assortment still surface as flags when price already won.
    flag_defs = [
        (m_too_early, "TooEarly"),
        (low_st_exp, "LowSTExposure"),
        # Flag only partial/noisy CTR (some ads but below min impr) — not "no ads at all"
        (
            ~ctr_reliable & (_col(out, "impr_total").fillna(0) > 0),
            "LowCTRExposure",
        ),
        (~pay_ok, "LowPaymentExposure"),
        (~coming_ok & (_col(out, "qty_coming_in_14d") > 0), "LowComingBase"),
        (m_post_eol, "PostEolInbound"),
        (m_cancel, "CancelOrDelayInbound"),
        (m_agg_down | m_down | m_comp_down, "PricePressure"),
        (m_comp, "CompetitorReview"),
        (m_size | ((sales_choice < size_max) & sales_choice.notna()), "LowSalesChoice"),
        (near_or_past_eol, "NearOrPastEOL"),
        (m_ads, "BoostAds"),
        (m_protect, "ProtectDemand"),
    ]
    flags: list[str] = []
    for i in out.index:
        f: list[str] = []
        for mask, label in flag_defs:
            if not bool(mask.loc[i]):
                continue
            # Don't repeat the primary label in flags
            if primary.loc[i] == label:
                continue
            # PricePressure is redundant when primary is already a price action
            if label == "PricePressure" and primary.loc[i] in ("AggressivePriceDown", "PriceDown"):
                continue
            f.append(label)
        flags.append(",".join(dict.fromkeys(f)))

    primary, reason, flags = _apply_price_change_labels(out, primary, reason, flags)

    out["primary_action"] = primary
    out["action_flags"] = flags
    out["action_reason"] = reason

    out["PriceDownAction"] = np.where(
        primary == "AggressivePriceDown",
        "AggressivePriceDown",
        np.where(primary == "PriceDown", "PriceDown", ""),
    )
    return out


def build_price_down(df: pd.DataFrame, cfg: FormulaConfig) -> pd.DataFrame:
    work = df.copy()
    if "primary_action" not in work.columns:
        work = assign_recommended_actions(work, cfg)
    work = work.loc[work["primary_action"].isin(["PriceDown", "AggressivePriceDown"])].copy()
    return work.sort_values("pricing_score")


def build_price_up(df: pd.DataFrame, cfg: FormulaConfig) -> pd.DataFrame:
    rules = cfg.actions.get("price_up") or {}
    increase_min = float(rules.get("increase_min", 0.02))
    increase_max = float(rules.get("increase_max", 0.08))
    vat = float(cfg.constants.get("vat_default", 1.21))

    work = df.copy()
    if "primary_action" not in work.columns:
        work = assign_recommended_actions(work, cfg)
    work = work.loc[work["primary_action"] == "PriceUp"].copy()
    if work.empty:
        return work

    work = (
        work.assign(st_rank=lambda d: d["sell_through"].rank(pct=True))
        .assign(calc_price_ch_pct=lambda d: increase_min + d["st_rank"] * (increase_max - increase_min))
        .assign(
            target_sale_price=lambda d: (
                d["sale_price"] * (1 + d["calc_price_ch_pct"])
            ).map(lambda x: map_custom_price(x, direction="up"))
        )
        .assign(target_sale_price=lambda x: x["target_sale_price"].clip(upper=x["rrp"]))
        .eval("price_change_abs = target_sale_price - sale_price")
        .eval("price_change_pct = target_sale_price / sale_price - 1")
        .eval(
            f"margin_rate_after_ch = (target_sale_price/{vat}-mw_avg_ph_price)/(target_sale_price/{vat})*100"
        )
        .assign(
            price_change_command=lambda d: (
                d["sku"].astype(str) + " - " + d["target_sale_price"].map(lambda x: f"{x:.2f}")
            )
        )
        .round(
            {
                "pricing_score": 2,
                "margin_rate_after_ch": 2,
                "st_rank": 2,
                "calc_price_ch_pct": 2,
                "price_change_pct": 2,
            }
        )
        .sort_values("pricing_score", ascending=False)
    )
    return work


def actions_by_type(df: pd.DataFrame) -> pd.DataFrame:
    """Count rows per primary_action in stable order."""
    if df.empty or "primary_action" not in df.columns:
        return pd.DataFrame(columns=["primary_action", "count"])
    vc = df["primary_action"].value_counts()
    rows = [{"primary_action": a, "count": int(vc.get(a, 0))} for a in ACTION_ORDER]
    for a, c in vc.items():
        if a not in ACTION_ORDER:
            rows.append({"primary_action": a, "count": int(c)})
    return pd.DataFrame(rows)
