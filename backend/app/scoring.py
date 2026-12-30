"""Score products from cached raw tables using the dynamic formula."""

from __future__ import annotations

from typing import Any

import pandas as pd  # noqa: I001

from app.actions import (
    actions_by_type,
    assign_recommended_actions,
    build_price_down,
    build_price_up,
)
from app.cache_io import (
    load_raw_table,
    load_raw_tables,
    processed_meta_path,
    save_processed,
    write_meta,
)
from app.features import build_payments, build_perf_conf
from app.price_change import attach_price_change_eval
from app.formula import (
    FormulaConfig,
    add_pricing_score,
    compute_continuous_signals,
    display_flags_from_continuous,
    load_formula,
)
from app.timeutil import APP_TZ_NAME, now_iso_amsterdam, today_ts_amsterdam


def score_from_tables(
    tables: dict[str, pd.DataFrame],
    cfg: FormulaConfig | None = None,
    today: pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_formula()
    today = today or today_ts_amsterdam()
    pay_days = int(cfg.constants.get("num_days_for_paying_bill", 45))
    pay_min = float(cfg.constants.get("payment_min_weighted", 100))

    payments = build_payments(
        tables["inbounded"],
        tables["sales"],
        num_days_for_paying_bill=pay_days,
        today=today,
        payment_min_weighted=pay_min,
    )
    perf = build_perf_conf(tables, payments, cfg, today=today)
    signals = compute_continuous_signals(perf.set_index("conf_id"), cfg)
    scored = (
        perf.set_index("conf_id")
        .join(signals, how="left", rsuffix="_sig")
        .pipe(add_pricing_score, cfg)
        .pipe(display_flags_from_continuous)
        .reset_index()
    )

    # Drop duplicate helper columns from join if any
    scored = scored.loc[:, ~scored.columns.duplicated()]

    # Keep continuous signals as floats with readable precision (not integers)
    sig_cols = [c for c in scored.columns if c.endswith("_signal") or c.endswith("_input") or c.endswith("_rank_pct")]
    if sig_cols:
        scored[sig_cols] = scored[sig_cols].astype("float64").round(4)
    if "pricing_score" in scored.columns:
        scored["pricing_score"] = scored["pricing_score"].astype("float64").round(4)

    # Weekly qty as readable list string: [3, 5, 0, 3]
    if "qty_sold_weekly" in scored.columns:
        scored["qty_sold_weekly"] = scored["qty_sold_weekly"].map(_fmt_weekly_qty)

    # Price-change log is NOT a score input — it only steers action labels.
    changes = tables.get("price_changes")
    if changes is None:
        try:
            changes = load_raw_table("price_changes")
        except FileNotFoundError:
            changes = None
    scored = attach_price_change_eval(scored, changes, tables.get("sales"), today)

    scored = assign_recommended_actions(scored, cfg)
    price_down = build_price_down(scored, cfg)
    price_up = build_price_up(scored, cfg)
    action_summary = actions_by_type(scored)
    return {
        "payments": payments,
        "perf_conf": perf,
        "scored": scored,
        "price_down": price_down,
        "price_up": price_up,
        "action_summary": action_summary,
    }


def _fmt_weekly_qty(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)):
        parts = ["null" if v is None or (isinstance(v, float) and pd.isna(v)) else str(int(v)) for v in val]
        return "[" + ", ".join(parts) + "]"
    return str(val)


def rebuild_scores(cfg: FormulaConfig | None = None) -> dict[str, Any]:
    """Load latest raw parquet caches, score, write processed outputs."""
    cfg = cfg or load_formula()
    tables = load_raw_tables()
    results = score_from_tables(tables, cfg=cfg)

    for name in ("payments", "perf_conf", "scored", "price_down", "price_up", "action_summary"):
        # save_processed → _parquet_safe stringifies list columns (Arrow-safe)
        save_processed(name, results[name])

    meta = {
        "built_at": now_iso_amsterdam(),
        "timezone": APP_TZ_NAME,
        "formula_version": cfg.version,
        "sales_for_n_days": int(cfg.sales_for_n_days),
        "weight_preset": str((cfg.raw or {}).get("_weight_preset") or "Default"),
        "weights": cfg.normalized_weights().round(4).to_dict(),
        "row_counts": {k: int(len(v)) for k, v in results.items()},
        "actions": {
            str(r["primary_action"]): int(r["count"])
            for _, r in results["action_summary"].iterrows()
            if int(r["count"]) > 0
        },
    }
    write_meta(processed_meta_path(), meta)
    return meta


def load_dashboard_frames() -> dict[str, pd.DataFrame]:
    from app.cache_io import load_processed

    out = {
        "scored": load_processed("scored"),
        "price_down": load_processed("price_down"),
        "price_up": load_processed("price_up"),
    }
    try:
        out["action_summary"] = load_processed("action_summary")
    except FileNotFoundError:
        scored = out["scored"]
        if "primary_action" in scored.columns:
            out["action_summary"] = actions_by_type(scored)
        else:
            out["action_summary"] = pd.DataFrame(columns=["primary_action", "count"])
    return out
