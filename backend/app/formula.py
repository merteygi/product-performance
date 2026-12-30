"""Load / apply the dynamic continuous pricing-score formula."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from app.paths import formula_config_path


@dataclass
class FormulaConfig:
    raw: dict[str, Any]
    version: int = 1
    weights: dict[str, float] = field(default_factory=dict)
    signals: dict[str, dict[str, Any]] = field(default_factory=dict)
    actions: dict[str, Any] = field(default_factory=dict)
    constants: dict[str, Any] = field(default_factory=dict)
    st_cat_cols: list[str] = field(default_factory=list)
    ctr_cat_cols: list[str] = field(default_factory=list)
    st_boost: float = 1.0
    st_cat_min_qty_sold: float = 25.0
    ctr_cat_min_impr: float = 10.0

    def normalized_weights(self) -> pd.Series:
        w = pd.Series({k: float(v) for k, v in self.weights.items()}, dtype=float)
        total = float(w.sum())
        if total <= 0:
            raise ValueError("Formula weights must sum to a positive number")
        return w / total

    def to_dict(self) -> dict[str, Any]:
        return deepcopy(self.raw)

    def with_weight_overrides(self, overrides: dict[str, float]) -> FormulaConfig:
        raw = deepcopy(self.raw)
        weights = dict(raw.get("weights") or {})
        for k, v in overrides.items():
            if k in weights:
                weights[k] = float(v)
        raw["weights"] = weights
        return parse_formula_dict(raw)

    def with_sales_window(self, days: int) -> FormulaConfig:
        """Set sell-through / qty-sold lookback (7 / 14 / 28)."""
        allowed = {7, 14, 28}
        n = int(days)
        if n not in allowed:
            raise ValueError(f"sales_for_n_days must be one of {sorted(allowed)}, got {n}")
        raw = deepcopy(self.raw)
        constants = dict(raw.get("constants") or {})
        constants["sales_for_n_days"] = n
        raw["constants"] = constants
        return parse_formula_dict(raw)

    @property
    def sales_for_n_days(self) -> int:
        return int(self.constants.get("sales_for_n_days", 7))

    @property
    def st_window_scale(self) -> float:
        """Scale absolute ST %-thresholds from the 7-day baseline."""
        return max(self.sales_for_n_days, 1) / 7.0


def parse_formula_dict(raw: dict[str, Any]) -> FormulaConfig:
    return FormulaConfig(
        raw=raw,
        version=int(raw.get("version") or 1),
        weights={k: float(v) for k, v in (raw.get("weights") or {}).items()},
        signals=dict(raw.get("signals") or {}),
        actions=dict(raw.get("actions") or {}),
        constants=dict(raw.get("constants") or {}),
        st_cat_cols=list(raw.get("st_cat_cols") or ["type", "is_teamwear", "brand_cat"]),
        ctr_cat_cols=list(raw.get("ctr_cat_cols") or ["type", "is_teamwear", "brand_cat"]),
        st_boost=float(raw.get("st_boost") or 1.0),
        st_cat_min_qty_sold=float(raw.get("st_cat_min_qty_sold") or 25),
        ctr_cat_min_impr=float(raw.get("ctr_cat_min_impr") or 10),
    )


def load_formula(path: Path | None = None) -> FormulaConfig:
    p = path or formula_config_path()
    if not p.is_file():
        raise FileNotFoundError(f"Formula config not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid formula YAML: {p}")
    return parse_formula_dict(raw)


def save_formula(cfg: FormulaConfig, path: Path | None = None) -> Path:
    p = path or formula_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def _knots_to_arrays(knots: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    xs = np.asarray([float(k[0]) for k in knots], dtype=float)
    ys = np.asarray([float(k[1]) for k in knots], dtype=float)
    order = np.argsort(xs)
    return xs[order], ys[order]


def interp_knots(values: pd.Series, knots: list[list[float]], missing: float = 0.0) -> pd.Series:
    """Piecewise-linear continuous mapping via YAML knots (float64, not rounded)."""
    xs, ys = _knots_to_arrays(knots)
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    out = np.full(arr.shape, float(missing), dtype=float)
    mask = np.isfinite(arr)
    if mask.any():
        out[mask] = np.interp(arr[mask], xs, ys)
    return pd.Series(out, index=values.index, dtype="float64")


def add_category_baselines(df: pd.DataFrame, cfg: FormulaConfig) -> pd.DataFrame:
    """Attach ST_cat and CTR_cat peer baselines (continuous score inputs)."""
    out = df.copy()
    st_cols = [c for c in cfg.st_cat_cols if c in out.columns]
    min_qty_sold = float(cfg.st_cat_min_qty_sold) * float(cfg.st_window_scale)
    if st_cols and "qty_sold_7d" in out.columns and "mw_stock_qty" in out.columns:
        st_cat = (
            out.groupby(st_cols, dropna=False)
            .agg(mw_stock_qty=("mw_stock_qty", "sum"), qty_sold_7d=("qty_sold_7d", "sum"))
            .assign(
                ST_cat=lambda d: np.where(
                    d["qty_sold_7d"] <= min_qty_sold,
                    np.nan,
                    d["qty_sold_7d"] / (d["qty_sold_7d"] + d["mw_stock_qty"]) * 100,
                )
            )[["ST_cat"]]
            .round(2)
        )
        out = out.drop(columns=[c for c in ("ST_cat",) if c in out.columns], errors="ignore")
        out = out.join(st_cat, on=st_cols, how="left")
    else:
        out["ST_cat"] = np.nan

    ctr_cols = [c for c in cfg.ctr_cat_cols if c in out.columns]
    if ctr_cols and "impr" in out.columns and "clicks" in out.columns:
        ctr_cat = (
            out.groupby(ctr_cols, dropna=False)
            .agg(impr=("impr", "sum"), clicks=("clicks", "sum"))
            .query(f"impr > {cfg.ctr_cat_min_impr}")
            .assign(CTR_cat=lambda d: d["clicks"] / d["impr"] * 100)[["CTR_cat"]]
            .round(2)
        )
        out = out.drop(columns=[c for c in ("CTR_cat",) if c in out.columns], errors="ignore")
        out = out.join(ctr_cat, on=ctr_cols, how="left")
    else:
        out["CTR_cat"] = np.nan
    return out


def add_coming_score(df: pd.DataFrame, cfg: FormulaConfig | None = None) -> pd.DataFrame:
    """
    Inbound pressure score in [0, 2].

    - no inbound → 0 (best / least pressure)
    - stock value ≥ min → ratio coming/stock (clipped)
    - thin stock but large PO (€) → 2 (real pressure)
    - thin stock + tiny PO → NaN (ratio not meaningful → neutral signal)
    """
    out = df.copy()
    min_sv = float((cfg.constants if cfg else {}).get("coming_min_stock_value", 50))
    min_abs = float((cfg.constants if cfg else {}).get("coming_min_value_abs", 100))
    if "value_coming_in_14d" in out.columns and "mw_stock_value" in out.columns:
        vc = pd.to_numeric(out["value_coming_in_14d"], errors="coerce").fillna(0.0)
        sv = pd.to_numeric(out["mw_stock_value"], errors="coerce").fillna(0.0)
        ratio = (vc / sv.replace(0, np.nan)).clip(lower=0, upper=2)
        out["coming_14d_score"] = np.select(
            [vc <= 0, sv >= min_sv, vc >= min_abs],
            [0.0, ratio, 2.0],
            default=np.nan,
        )
        out["coming_reliable"] = vc.le(0) | (sv >= min_sv) | (vc >= min_abs)
    else:
        out["coming_14d_score"] = np.nan
        out["coming_reliable"] = False
    return out


def _tanh_map(series: pd.Series, *, center: float, scale: float, amp: float, missing: float) -> pd.Series:
    """Smooth continuous map into [-amp, +amp] (default amp=1 → [-1, 1])."""
    scale = float(scale) if float(scale) != 0 else 1.0
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(arr.shape, float(missing), dtype=float)
    mask = np.isfinite(arr)
    if mask.any():
        out[mask] = float(amp) * np.tanh((arr[mask] - float(center)) / scale)
    return pd.Series(out, index=series.index, dtype="float64")


def _rank_signed(
    work: pd.DataFrame,
    *,
    value_col: str,
    group_cols: list[str] | None,
    tiebreak_cols: list[dict] | None,
    ascending: bool,
    amp: float,
    missing: float,
    fillna: float | None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Percentile-rank signal in [-amp, +amp].

    Higher ``value_col`` → higher signal when ``ascending=True``.
    Tie-breaks differentiate equal primaries (e.g. many SKUs with sell_through=0).
    ``fillna``: value used for NaN inputs before ranking; if None, NaNs get ``missing`` signal
    and are excluded from the percentile ranking of non-nulls.
    Returns (raw_input, rank_pct, signal).
    """
    raw = (
        pd.to_numeric(work[value_col], errors="coerce")
        if value_col in work.columns
        else pd.Series(np.nan, index=work.index)
    )

    if fillna is not None:
        base = raw.fillna(float(fillna))
        valid = pd.Series(True, index=work.index)
    else:
        base = raw
        valid = raw.notna()

    effective = base.where(valid, np.nan).astype(float)
    # For ranking, temporarily fill invalid with a sentinel that sorts last within group
    rank_base = effective.copy()
    if not ascending:
        rank_base = -rank_base

    for i, tb in enumerate(tiebreak_cols or []):
        col = tb.get("col")
        if not col or col not in work.columns:
            continue
        tb_asc = bool(tb.get("ascending", True))
        s = pd.to_numeric(work[col], errors="coerce").fillna(0.0)
        r = s.rank(pct=True, method="average")
        if not tb_asc:
            r = 1.0 - r
        rank_base = rank_base + (1e-4 ** (i + 1)) * r

    # Rank only valid rows; invalid → NaN rank
    rank_pct = pd.Series(np.nan, index=work.index, dtype="float64")
    if valid.any():
        rb = rank_base.where(valid, np.nan)
        gcols = [c for c in (group_cols or []) if c in work.columns]
        if gcols:
            ranked = rb.groupby([work[c] for c in gcols], dropna=False).rank(
                pct=True, method="average"
            )
        else:
            ranked = rb.rank(pct=True, method="average")
        rank_pct = ranked.astype("float64")

    signal = (float(amp) * (2.0 * rank_pct - 1.0)).astype("float64")
    signal = signal.where(valid, float(missing))
    return raw, rank_pct, signal


def compute_continuous_signals(df: pd.DataFrame, cfg: FormulaConfig) -> pd.DataFrame:
    """
    Build continuous ``*_signal`` columns from formula YAML.

    Preferred for spread: ``rank_signed`` (percentile → [-1, 1]).
    Also: ``tanh``, ``tanh_ratio``, ``share_signed``, knot kinds.
    """
    work = add_coming_score(add_category_baselines(df, cfg), cfg)
    # Relative competitor gap (%) for smoother competitor signal
    if "comp_price_diff" in work.columns and "sale_price" in work.columns:
        sp = pd.to_numeric(work["sale_price"], errors="coerce").replace(0, np.nan)
        gap = pd.to_numeric(work["comp_price_diff"], errors="coerce") / sp
        # Gap% only when we have a real competitor price (unknown → NaN → signal 0)
        if "min_comp_price" in work.columns:
            has_comp = pd.to_numeric(work["min_comp_price"], errors="coerce").notna()
            gap = gap.where(has_comp, np.nan)
        work["comp_price_gap_pct"] = gap

    signals_out = pd.DataFrame(index=work.index)

    for name, spec in cfg.signals.items():
        kind = (spec.get("kind") or "").strip()
        missing = float(spec.get("missing", 0.0))
        knots = spec.get("knots") or []
        col_name = f"{name}_signal"
        amp = float(spec.get("amp", 1.0))
        center = float(spec.get("center", 0.0))
        scale = float(spec.get("scale", 1.0))

        if kind == "rank_signed":
            fillna_raw = spec.get("fillna", None)
            fillna_val = float(fillna_raw) if fillna_raw is not None else None
            raw, rank_pct, signal = _rank_signed(
                work,
                value_col=str(spec["value_col"]),
                group_cols=list(spec.get("group_cols") or []),
                tiebreak_cols=list(spec.get("tiebreak_cols") or []),
                ascending=bool(spec.get("ascending", True)),
                amp=amp,
                missing=missing,
                fillna=fillna_val,
            )
            signals_out[f"{name}_input"] = raw
            signals_out[f"{name}_rank_pct"] = rank_pct
            signals_out[col_name] = signal

        elif kind in ("relative_ratio", "tanh_ratio"):
            num = work[spec["numerator_col"]] if spec["numerator_col"] in work.columns else np.nan
            den = work[spec["denominator_col"]] if spec["denominator_col"] in work.columns else np.nan
            den = pd.to_numeric(den, errors="coerce").astype(float)
            if spec.get("apply_boost"):
                den = den * float(cfg.st_boost)
            ratio = pd.to_numeric(num, errors="coerce").astype(float) / den.replace(0, np.nan)
            signals_out[f"{name}_input"] = ratio
            if kind == "tanh_ratio":
                signals_out[col_name] = _tanh_map(
                    ratio, center=float(spec.get("center", 1.0)), scale=scale, amp=amp, missing=missing
                )
            else:
                signals_out[col_name] = interp_knots(ratio, knots, missing=missing)

        elif kind in ("absolute", "tanh"):
            value_col = spec["value_col"]
            series = work[value_col] if value_col in work.columns else pd.Series(np.nan, index=work.index)
            series = pd.to_numeric(series, errors="coerce")
            signals_out[f"{name}_input"] = series
            if kind == "tanh":
                signals_out[col_name] = _tanh_map(
                    series, center=center, scale=scale, amp=amp, missing=missing
                )
            else:
                signals_out[col_name] = interp_knots(series, knots, missing=missing)

        elif kind in ("cumulative_share", "share_signed"):
            value_col = spec["value_col"]
            series = (
                pd.to_numeric(work[value_col], errors="coerce").fillna(0.0)
                if value_col in work.columns
                else pd.Series(0.0, index=work.index)
            )
            ascending = bool(spec.get("ascending", False))
            ordered = series.sort_values(ascending=ascending)
            total = float(ordered.sum())
            if total <= 0:
                signals_out[f"{name}_input"] = 0.0
                signals_out[col_name] = float(missing)
            else:
                cum = (ordered.cumsum() / total).reindex(work.index)
                signals_out[f"{name}_input"] = cum
                if kind == "share_signed":
                    signals_out[col_name] = (amp * (1.0 - 2.0 * cum.fillna(0.0))).astype("float64")
                else:
                    signals_out[col_name] = interp_knots(cum, knots, missing=missing)

        else:
            raise ValueError(f"Unknown signal kind {kind!r} for {name!r}")

    for helper in (
        "ST_cat",
        "CTR_cat",
        "coming_14d_score",
        "comp_price_gap_pct",
        "coming_reliable",
        "ctr_reliable",
        "payment_reliable",
        "st_reliable",
    ):
        if helper in work.columns:
            signals_out[helper] = work[helper]
    return signals_out


def add_pricing_score(df_with_signals: pd.DataFrame, cfg: FormulaConfig, score_col: str = "pricing_score") -> pd.DataFrame:
    out = df_with_signals.copy()
    weights = cfg.normalized_weights()
    out[score_col] = 0.0
    for signal_name, w in weights.items():
        col = f"{signal_name}_signal"
        if col in out.columns:
            out[score_col] = out[score_col] + out[col].fillna(0.0) * float(w)
    return out


def display_flags_from_continuous(df: pd.DataFrame) -> pd.DataFrame:
    """Optional human-readable buckets (not used for scoring)."""
    out = df.copy()

    def bucket_st(sig: float) -> str:
        if pd.isna(sig):
            return "Moderate_ST"
        if sig >= 0.35:
            return "Good_ST"
        if sig <= -0.35:
            return "Bad_ST"
        return "Moderate_ST"

    def bucket_stock(sig: float) -> str:
        if pd.isna(sig):
            return "Moderate_stock"
        if sig <= -0.50:
            return "High_stock"
        if sig <= 0.0:
            return "Moderate_stock"
        return "Low_stock"

    def bucket_ctr(sig: float) -> str:
        if pd.isna(sig):
            return "Modarate_CTR"
        if sig >= 0.35:
            return "Good_CTR"
        if sig <= -0.35:
            return "Bad_CTR"
        return "Modarate_CTR"

    def bucket_pay(sig: float) -> str:
        if pd.isna(sig):
            return "Modarate_Payment"
        if sig >= 0.35:
            return "Good_Payment"
        if sig <= -0.35:
            return "Bad_Payment"
        return "Modarate_Payment"

    def bucket_comp(sig: float) -> str:
        if pd.isna(sig):
            return "unknown"
        if sig >= 0.5:
            return "our_cheap"
        if sig <= -0.5:
            return "our_expensive"
        return "similar"

    mapping = {
        "ST_signal": ("ST_flag", bucket_st),
        "stock_signal": ("stock_flag", bucket_stock),
        "CTR_signal": ("CTR_flag", bucket_ctr),
        "payment_signal": ("payment_flag", bucket_pay),
        "competitor_signal": ("competitor_flag", bucket_comp),
    }
    for sig_col, (flag_col, fn) in mapping.items():
        if sig_col in out.columns:
            out[flag_col] = out[sig_col].map(fn)

    if "coming_14d_signal" in out.columns:
        sig = out["coming_14d_signal"]
        none_mask = sig.isna()
        if "value_coming_in_14d" in out.columns:
            none_mask = none_mask | out["value_coming_in_14d"].isna()
        out["coming_14d_flag"] = np.select(
            [none_mask, sig <= -0.35, sig <= -0.10],
            ["None_Coming14d", "High_Coming14d", "Modarate_Coming14d"],
            default="Low_Coming14d",
        )
    return out
