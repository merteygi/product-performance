"""Feature engineering: payments + df_perf_conf (from notebook)."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from app.formula import FormulaConfig

ATTR_COLUMNS = [
    "product_type",
    "main_category",
    "type",
    "name",
    "sku",
    "rrp",
    "sale_price",
    "sales_choice",
    "is_teamwear",
    "brand",
    "brand_cat",
    "first_day_on_sale",
    "release_date",
    "end_of_life",
    "first_sale_date",
    "since_fs",
    "league",
    "team",
    "sale_price_exc_vat",
]

COMPETITOR_KEYWORDS = ["Northlane", "Fieldhouse", "Westport"]

def filter_main_competitors(df_competitor: pd.DataFrame) -> pd.DataFrame:
    if df_competitor.empty or "name" not in df_competitor.columns:
        return df_competitor.copy()
    pattern = "|".join(rf"\b{k}\b" for k in COMPETITOR_KEYWORDS).lower()
    return df_competitor[df_competitor["name"].str.lower().str.contains(pattern, na=False)].copy()


def _to_num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def build_payments(
    df_inbounded_raw: pd.DataFrame,
    df_sales: pd.DataFrame,
    num_days_for_paying_bill: int = 45,
    today: pd.Timestamp | None = None,
    payment_min_weighted: float = 100.0,
) -> pd.DataFrame:
    from app.timeutil import today_ts_amsterdam

    today = today or today_ts_amsterdam()
    if df_inbounded_raw is None or df_inbounded_raw.empty:
        return pd.DataFrame(
            columns=[
                "conf_id",
                "total_payment",
                "weighted_payment",
                "payment_score",
                "tot_turnover",
            ]
        )

    raw = df_inbounded_raw.copy()
    raw["date"] = pd.to_datetime(raw["date"])
    raw["qty_inbounded"] = pd.to_numeric(raw.get("qty_inbounded"), errors="coerce").fillna(0)
    raw["value_inbounded"] = pd.to_numeric(raw.get("value_inbounded"), errors="coerce").fillna(0.0)
    sales = df_sales.copy()
    sales["date"] = pd.to_datetime(sales["date"])
    for col in ("qty_sold_net", "turnover_net", "margin_net"):
        if col in sales.columns:
            sales[col] = pd.to_numeric(sales[col], errors="coerce")

    df_payments = (
        raw.groupby(["conf_id", "date"])
        .agg(
            qty_inbounded=("qty_inbounded", "sum"),
            value_inbounded=("value_inbounded", "sum"),
        )
        .reset_index()
        .assign(
            payment_date=lambda d: d["date"] + pd.to_timedelta(num_days_for_paying_bill - 1, unit="D"),
            days_since_inbounded=lambda d: (today - d["date"]).dt.days.astype(float),
            weighted_payment=lambda d: (
                d["days_since_inbounded"].astype(float)
                / float(num_days_for_paying_bill)
                * d["value_inbounded"].astype(float)
            ),
        )
        .round(2)
        .groupby("conf_id")
        .agg(
            first_inbound_date=("date", "min"),
            n_inbound_flows=("date", "count"),
            total_qty_inbounded=("qty_inbounded", "sum"),
            total_payment=("value_inbounded", "sum"),
            weighted_payment=("weighted_payment", "sum"),
            last_payment_date=("payment_date", "max"),
        )
        .query("total_payment > 0")
        .eval("remaining_payment = total_payment - weighted_payment")
        .assign(
            remaining_days=lambda d: (d["last_payment_date"] - today).dt.days + 1,
            date_range=lambda x: x.apply(
                lambda r: pd.date_range(
                    r["first_inbound_date"],
                    today - timedelta(days=1),
                    freq="D",
                ),
                axis=1,
            ),
        )
    )

    _sales_turnover_daily = sales.groupby(["conf_id", "date"]).agg(turnover=("turnover_net", "sum"))

    df_payments_accumulated = (
        df_payments.drop(columns=["date_range"])
        .join(
            (
                df_payments[["date_range"]]
                .reset_index()
                .rename(columns={"date_range": "date"})
                .explode("date")
                .join(_sales_turnover_daily, on=["conf_id", "date"], how="left")
                .groupby("conf_id")
                .agg(tot_turnover=("turnover", "sum"))
            ),
            on="conf_id",
            how="left",
        )
        .eval("turnover_after_wpayment = tot_turnover.fillna(0) - weighted_payment.fillna(0)")
        .assign(
            payment_reliable=lambda d: pd.to_numeric(d["weighted_payment"], errors="coerce").fillna(0)
            >= float(payment_min_weighted),
            payment_score=lambda d: np.where(
                d["payment_reliable"],
                (pd.to_numeric(d["tot_turnover"], errors="coerce") / d["weighted_payment"]).clip(0, 2),
                np.nan,
            ),
        )
        .round(2)
        .reset_index()
    )
    return df_payments_accumulated


def build_perf_conf(
    tables: dict[str, pd.DataFrame],
    payments: pd.DataFrame,
    cfg: FormulaConfig,
    today: pd.Timestamp | None = None,
) -> pd.DataFrame:
    from app.timeutil import today_ts_amsterdam

    today = today or today_ts_amsterdam()
    sales_n = int(cfg.constants.get("sales_for_n_days", 7))
    coming_n = int(cfg.constants.get("coming_soon_n_days", 14))

    df_attr = tables["attr"].copy().set_index("conf_id")
    for col in ("first_day_on_sale", "release_date", "end_of_life"):
        if col in df_attr.columns:
            df_attr[col] = pd.to_datetime(df_attr[col], errors="coerce")

    df_stock = _to_num(
        tables["stock"].copy(),
        ["avg_ph_price", "stock_qty", "stock_value", "conf_id"],
    )
    df_stock_coming = _to_num(
        tables["stock_coming"].copy(),
        ["qty_coming", "value_coming", "conf_id"],
    )
    df_stock_coming["date_expected"] = pd.to_datetime(df_stock_coming["date_expected"], errors="coerce")

    df_sales = _to_num(
        tables["sales"].copy(),
        ["qty_sold_gross", "qty_sold_net", "turnover_net", "margin_net", "conf_id"],
    )
    df_sales["date"] = pd.to_datetime(df_sales["date"], errors="coerce")

    df_gss = _to_num(
        tables["gss"].copy(),
        ["impressions", "clicks", "cost", "conversions", "conversion_value", "conf_id"],
    )
    df_gss["date"] = pd.to_datetime(df_gss["date"], errors="coerce")

    df_daily_prices = _to_num(
        tables["daily_prices"].copy(),
        ["min_sale_price", "max_sale_price", "conf_id"],
    )
    df_daily_prices["date"] = pd.to_datetime(df_daily_prices["date"], errors="coerce")

    df_main_competitor = filter_main_competitors(tables["competitor"].copy())
    if not df_main_competitor.empty:
        df_main_competitor = _to_num(
            df_main_competitor,
            ["price_without_shipping", "price_with_shipping", "conf_id", "competitor_id"],
        )
        df_main_competitor["date"] = pd.to_datetime(df_main_competitor["date"], errors="coerce")

    for col in ("rrp", "sale_price", "sale_price_exc_vat", "sales_choice", "vat_perc", "special_price"):
        if col in df_attr.columns:
            df_attr[col] = pd.to_numeric(df_attr[col], errors="coerce")
    # SKU must stay text (ARC001 etc.) — never float
    if "sku" in df_attr.columns:
        df_attr["sku"] = (
            df_attr["sku"]
            .map(lambda x: pd.NA if x is None or (isinstance(x, float) and pd.isna(x)) else str(x).strip())
            .replace({"": pd.NA, "None": pd.NA, "nan": pd.NA, "<NA>": pd.NA})
            .astype("string")
        )

    sale_date_end = df_sales["date"].max() + timedelta(days=1) if not df_sales.empty else today
    df_freq = "W-" + pd.Timestamp(sale_date_end).strftime("%a").upper()
    gss_end_date = sale_date_end

    _df_attr_enriched = (
        df_attr.assign(
            first_sale_date=lambda d: d["first_day_on_sale"].fillna(d["release_date"]),
            since_fs=lambda d: (today - d["first_sale_date"]).dt.days,
        )
    )
    # Keep practical EOL only (null / far-future = no useful EOL)
    if "end_of_life" in _df_attr_enriched.columns:
        eol = pd.to_datetime(_df_attr_enriched["end_of_life"], errors="coerce")
        far = pd.Timestamp("2099-01-01")
        eol = eol.where(eol.notna() & (eol < far), pd.NaT)
        _df_attr_enriched["end_of_life"] = eol
    keep_cols = [c for c in ATTR_COLUMNS if c in _df_attr_enriched.columns]
    _df_attr_enriched = _df_attr_enriched[keep_cols]

    _stock_coming_inbound = df_stock_coming.query("warehouse == 'ARRIVALS'")

    ctr_min_impr = int(cfg.constants.get("ctr_min_impressions", 100))
    if df_gss.empty:
        _gss_last_week = pd.DataFrame(
            columns=[
                "impr",
                "clicks",
                "conv",
                "CTR",
                "CVR",
                "impr_score",
                "clicks_score",
                "impr_total",
                "ctr_reliable",
            ]
        )
        _gss_last_week.index.name = "conf_id"
    else:
        _gss_last_week = (
            df_gss.query(f"date >= '{gss_end_date - pd.Timedelta(days=7)}'")
            .groupby("conf_id")
            .agg(
                n_dates=("date", "nunique"),
                impr_total=("impressions", "sum"),
                clicks_total=("clicks", "sum"),
                conv_total=("conversions", "sum"),
            )
            .assign(
                ctr_reliable=lambda d: d["impr_total"] >= ctr_min_impr,
                # CTR blank when too few impressions (1 click / 3 impr is noise)
                CTR=lambda d: np.where(
                    d["ctr_reliable"],
                    d["clicks_total"] / d["impr_total"].replace(0, np.nan) * 100,
                    np.nan,
                ),
                CVR=lambda d: np.where(
                    d["ctr_reliable"] & (d["clicks_total"] > 0),
                    d["conv_total"] / d["clicks_total"] * 100,
                    np.nan,
                ),
                impr=lambda d: d["impr_total"] / d["n_dates"].replace(0, np.nan),
                clicks=lambda d: d["clicks_total"] / d["n_dates"].replace(0, np.nan),
                conv=lambda d: d["conv_total"] / d["n_dates"].replace(0, np.nan),
            )
            .assign(
                impr_score=lambda d: np.where(
                    d["impr"].max() == d["impr"].min(),
                    100.0,
                    (d["impr"] - d["impr"].min()) / (d["impr"].max() - d["impr"].min()) * 100,
                ),
                clicks_score=lambda d: np.where(
                    d["clicks"].max() == d["clicks"].min(),
                    100.0,
                    (d["clicks"] - d["clicks"].min()) / (d["clicks"].max() - d["clicks"].min()) * 100,
                ),
            )
            .drop(columns=["n_dates", "clicks_total", "conv_total"])
            .round(2)
        )

    _sales_last_n = (
        df_sales.query(f"'{today - pd.Timedelta(days=sales_n)}' <= date < '{today}'")
        .groupby("conf_id")
        .agg(qty_sold=("qty_sold_net", "sum"), turnover=("turnover_net", "sum"), margin=("margin_net", "sum"))
        .eval("margin_rate = margin / turnover * 100")
        .add_suffix(f"_{sales_n}d")
    )

    weeks = pd.date_range(end=sale_date_end, periods=5, freq=df_freq)[:-1]
    first_sale = _df_attr_enriched["first_sale_date"]

    if df_sales.empty or len(weeks) == 0:
        _sales_weekly = pd.DataFrame({"qty_sold_weekly": pd.Series(dtype=object)})
        _sales_weekly.index.name = "conf_id"
    else:
        _sales_weekly = (
            df_sales.query(f"'{weeks[0]}' <= date < '{sale_date_end}'")
            .groupby(["conf_id", pd.Grouper(key="date", freq=df_freq, label="left", closed="left")])["qty_sold_net"]
            .sum()
            .reindex(
                pd.MultiIndex.from_product([first_sale.index, weeks], names=["conf_id", "date"]),
                fill_value=0,
            )
            .reset_index()
            .assign(
                qty_sold=lambda d: d["qty_sold_net"]
                .where(
                    d["conf_id"].map(first_sale).isna()
                    | (d["date"] + pd.Timedelta(days=7) > d["conf_id"].map(first_sale))
                )
                .astype("Int64")
            )
            .groupby("conf_id")
            .agg(
                qty_sold_weekly=(
                    "qty_sold",
                    lambda x: [int(v) if pd.notna(v) else None for v in x],
                )
            )
        )

    _price_trend = (
        df_daily_prices.query(f"'{today - pd.Timedelta(days=sales_n)}' <= date < '{today}'")
        .sort_values(["conf_id", "date"])
        .groupby("conf_id")
        .agg(
            n_min_sale_price=("min_sale_price", "nunique"),
            min_sale_price_list=("min_sale_price", list),
        )
        .assign(
            price_trend=lambda d: d["min_sale_price_list"].apply(
                lambda x: (
                    "insufficient_data"
                    if x is None or len(x) < 4
                    else "up"
                    if x[-1] > x[-4]
                    else "down"
                    if x[-1] < x[-4]
                    else "same"
                )
            )
        )
    )

    if df_main_competitor.empty:
        _comp_latest = pd.DataFrame(columns=["min_comp_price", "comp_prices", "comp_names"])
        _comp_latest.index.name = "conf_id"
    else:
        _comp_latest = (
            df_main_competitor.loc[
                lambda d: d["date"].dt.normalize().eq(d["date"].dt.normalize().max())
            ]
            .sort_values(["date", "conf_id", "price_without_shipping"])
            .groupby("conf_id")
            .agg(
                min_comp_price=("price_without_shipping", "min"),
                comp_prices=("price_without_shipping", list),
                comp_names=("name", list),
            )
        )

    pay = payments.set_index("conf_id") if "conf_id" in payments.columns else payments
    pay_cols = [
        c
        for c in ("total_payment", "weighted_payment", "payment_score", "payment_reliable")
        if c in pay.columns
    ]

    def _plain_int_list(series: pd.Series) -> list[int]:
        out: list[int] = []
        for x in series:
            if pd.isna(x):
                continue
            try:
                out.append(int(x))
            except (TypeError, ValueError):
                continue
        return out

    def _plain_date_list(series: pd.Series) -> list[str]:
        out: list[str] = []
        for x in series:
            if pd.isna(x):
                continue
            try:
                out.append(str(pd.Timestamp(x).date()))
            except Exception:
                s = str(x).strip()
                if s and s.lower() not in ("nan", "nat", "none"):
                    out.append(s[:10] if len(s) >= 10 else s)
        return out

    coming_all = (
        _stock_coming_inbound.sort_values("date_expected")
        .groupby("conf_id")
        .agg(
            value_coming=("value_coming", "sum"),
            qty_coming_list=("qty_coming", _plain_int_list),
            dates_coming_list=("date_expected", _plain_date_list),
            qty_coming=("qty_coming", "sum"),
        )
        if not _stock_coming_inbound.empty
        else pd.DataFrame(
            columns=["value_coming", "qty_coming_list", "dates_coming_list", "qty_coming"]
        )
    )
    if coming_all.index.name != "conf_id" and "conf_id" not in getattr(coming_all, "columns", []):
        coming_all.index.name = "conf_id"

    coming_soon = (
        _stock_coming_inbound.query(f"date_expected <= '{today + pd.Timedelta(days=coming_n)}'")
        .query("date_expected.dt.weekday != 6")
        .groupby("conf_id")
        .agg(value_coming=("value_coming", "sum"), qty_coming=("qty_coming", "sum"))
        .add_suffix(f"_in_{coming_n}d")
        if not _stock_coming_inbound.empty
        else pd.DataFrame(columns=[f"value_coming_in_{coming_n}d", f"qty_coming_in_{coming_n}d"])
    )

    # Inbound expected after product EOL (EOL dashboard pattern)
    if (
        not _stock_coming_inbound.empty
        and "end_of_life" in _df_attr_enriched.columns
    ):
        _inc_eol = _stock_coming_inbound.join(
            _df_attr_enriched[["end_of_life"]], on="conf_id", how="left"
        )
        _post = _inc_eol.loc[
            _inc_eol["end_of_life"].notna()
            & _inc_eol["date_expected"].notna()
            & (_inc_eol["date_expected"] > _inc_eol["end_of_life"])
        ]
        coming_after_eol = (
            _post.groupby("conf_id")
            .agg(qty_coming_after_eol=("qty_coming", "sum"), value_coming_after_eol=("value_coming", "sum"))
            if not _post.empty
            else pd.DataFrame(columns=["qty_coming_after_eol", "value_coming_after_eol"])
        )
        if coming_after_eol.index.name != "conf_id":
            coming_after_eol.index.name = "conf_id"
    else:
        coming_after_eol = pd.DataFrame(columns=["qty_coming_after_eol", "value_coming_after_eol"])

    df_perf_conf = (
        df_stock.query("warehouse in ('CENTRAL')")
        .groupby("conf_id")
        .agg(stock_value=("stock_value", "sum"), stock_qty=("stock_qty", "sum"))
        .eval("avg_ph_price = stock_value / stock_qty")
        .eval("importance = stock_value / stock_value.sum() * 100")
        .add_prefix("mw_")
        .join(_df_attr_enriched, how="left")
        .join(pay[pay_cols], how="left")
        .join(coming_all, how="left")
        .join(coming_soon, how="left")
        .join(coming_after_eol, how="left")
        .join(_gss_last_week, how="left")
        .join(_sales_last_n, how="left")
        .join(_sales_weekly, how="left")
        .join(_price_trend, how="left")
        .join(_comp_latest, how="left")
        .fillna(
            {
                f"qty_sold_{sales_n}d": 0,
                "qty_coming": 0,
                f"qty_coming_in_{coming_n}d": 0,
                "qty_coming_after_eol": 0,
                "value_coming_after_eol": 0,
            }
        )
        .eval("comp_price_diff = sale_price - min_comp_price")
        .assign(
            days_to_eol=lambda d: (
                (pd.to_datetime(d["end_of_life"], errors="coerce") - today).dt.days
                if "end_of_life" in d.columns
                else pd.Series(np.nan, index=d.index)
            ),
            price_position=lambda d: np.select(
                [
                    d["comp_price_diff"] > 0.5,
                    d["comp_price_diff"] < -0.5,
                    d["comp_price_diff"].notna(),
                ],
                ["our_expensive", "our_cheap", "similar"],
                default="unknown",
            ),
            product_age_flag=lambda d: np.select(
                [d["since_fs"] < 2 * 7, d["since_fs"] < 6 * 7, d["since_fs"] > 75 * 7],
                ["Fresh", "New", "Legacy"],
                default="Mature",
            ),
            lifecycle_status=lambda d: np.select(
                [
                    d["days_to_eol"].isna(),
                    d["days_to_eol"] < 0,
                    d["days_to_eol"] <= int(cfg.actions.get("levers", {}).get("near_eol_days", 90)),
                    d["days_to_eol"] <= 180,
                ],
                ["NO_EOL", "EOL_PASSED", "NEAR_EOL", "APPROACHING_EOL"],
                default="ACTIVE",
            ),
        )
        .eval("unit_margin = sale_price_exc_vat - mw_avg_ph_price")
        .eval("unit_margin_rate = unit_margin / sale_price_exc_vat * 100")
        .assign(unit_margin_rate=lambda d: d["unit_margin_rate"].clip(-60, +100))
        .round(
            {
                "mw_importance": 4,
                "unit_margin": 2,
                "unit_margin_rate": 2,
                f"margin_rate_{sales_n}d": 2,
                "mw_avg_ph_price": 2,
            }
        )
        .sort_values("mw_stock_value", ascending=False)
        .reset_index()
    )

    # Convenience alias used by formula YAML tie-breaks (name kept for compat)
    qty_col = f"qty_sold_{sales_n}d"
    if qty_col in df_perf_conf.columns:
        df_perf_conf["qty_sold_7d"] = df_perf_conf[qty_col]
    df_perf_conf["sales_for_n_days"] = int(sales_n)

    # Sell-through: NaN when too fresh or exposure too thin (ratio not meaningful).
    # ST signal treats NaN as missing → 0 (neutral), and excludes them from peer ranks.
    st_min_age = int(cfg.constants.get("st_min_age_days", 14))
    st_min_exp = int(cfg.constants.get("st_min_exposure_qty", 8))
    qty = pd.to_numeric(df_perf_conf.get(qty_col, 0), errors="coerce").fillna(0.0)
    stock = pd.to_numeric(df_perf_conf.get("mw_stock_qty", 0), errors="coerce").fillna(0.0)
    since = pd.to_numeric(df_perf_conf.get("since_fs"), errors="coerce")
    exposure = qty.clip(lower=0) + stock.clip(lower=0)
    too_fresh = since.notna() & (since < st_min_age)
    low_exposure = exposure < st_min_exp
    st_reliable = ~(too_fresh | low_exposure)
    denom = qty + stock
    st_raw = np.where(qty < 0, -1.0, np.where(denom == 0, np.nan, qty / denom * 100.0))
    df_perf_conf["sell_through"] = np.where(st_reliable, st_raw, np.nan)
    df_perf_conf["sell_through"] = pd.to_numeric(df_perf_conf["sell_through"], errors="coerce").round(2)
    df_perf_conf["st_reliable"] = st_reliable.astype(bool)
    df_perf_conf["st_unreliable_reason"] = np.select(
        [too_fresh & low_exposure, too_fresh, low_exposure],
        ["fresh+low_exposure", "fresh", "low_exposure"],
        default="",
    )

    # Payment: no inbound history → break-even 1.0; thin weighted € stays NaN
    if "weighted_payment" in df_perf_conf.columns:
        no_pay_hist = df_perf_conf["weighted_payment"].isna()
        df_perf_conf.loc[no_pay_hist, "payment_score"] = 1.0
        df_perf_conf.loc[no_pay_hist, "payment_reliable"] = True
    if "payment_reliable" in df_perf_conf.columns:
        pr = df_perf_conf["payment_reliable"]
        df_perf_conf["payment_reliable"] = pr.where(pr.notna(), False).astype(bool)
    else:
        df_perf_conf["payment_reliable"] = True

    if "ctr_reliable" in df_perf_conf.columns:
        cr = df_perf_conf["ctr_reliable"]
        df_perf_conf["ctr_reliable"] = cr.where(cr.notna(), False).astype(bool)
    else:
        df_perf_conf["ctr_reliable"] = False

    return df_perf_conf
