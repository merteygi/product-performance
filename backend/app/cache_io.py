"""Read/write parquet caches + meta JSON for the fetch pipeline."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.paths import ensure_data_dirs, inbound_dir, processed_dir, raw_dir
from app.timeutil import now_iso_amsterdam

RAW_TABLES = (
    "attr",
    "stock",
    "stock_coming",
    "sales",
    "daily_prices",
    "gss",
    "competitor",
    "inbounded",
)


def _now_iso() -> str:
    return now_iso_amsterdam()


def write_meta(path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def read_meta(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def raw_parquet_path(name: str) -> Path:
    return raw_dir() / f"{name}.parquet"


def raw_meta_path() -> Path:
    return raw_dir() / "fetch_meta.json"


def processed_parquet_path(name: str) -> Path:
    return processed_dir() / f"{name}.parquet"


def processed_meta_path() -> Path:
    return processed_dir() / "score_meta.json"


# Never numeric-coerce these — alphanumeric SKUs (ARC001) become NaN otherwise
_STRING_IDENTITY_COLS = frozenset(
    {
        "sku",
        "name",
        "brand",
        "brand_cat",
        "type",
        "main_category",
        "product_type",
        "league",
        "team",
        "warehouse",
        "item_code",
        "price_change_on_date",
        "price_chg_date",
        "price_chg_direction",
        "price_chg_phase",
        "price_chg_outcome",
        "price_position",
        "primary_action",
        "action_reason",
        "action_flags",
        "label",
    }
)


_NP_WRAPPER_RE = re.compile(r"np\.(?:int64|int32|int16|float64|float32)\(([^)]+)\)")


def _plain_scalar(value: object) -> str:
    """Native scalar text for Excel/CSV (no np.int64(...) wrappers)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, str):
        return value.strip()
    # numpy / pandas scalar → Python
    if hasattr(value, "item") and not isinstance(value, (bytes, bytearray)):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, pd.Timestamp):
        return str(value.date())
    if isinstance(value, datetime):
        return str(value.date())
    if isinstance(value, date):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (int, float, bool)):
        return str(value)
    return str(value)


def format_list_cell(value: object) -> object:
    """
    Flatten list-like / already-stringified list cells for export.

    ``[np.int64(493), np.int64(389)]`` → ``493, 389``
    empty / nan → pandas NA
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NA
    if isinstance(value, str):
        s = value.strip()
        if not s or s.lower() in ("nan", "none", "nat", "[]"):
            return pd.NA
        s = _NP_WRAPPER_RE.sub(r"\1", s)
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1].strip()
        return s if s else pd.NA
    if isinstance(value, (list, tuple, set)):
        parts = [_plain_scalar(v) for v in value]
        parts = [p for p in parts if p and p.lower() not in ("nan", "none", "nat")]
        return ", ".join(parts) if parts else pd.NA
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        try:
            as_list = value.tolist()
            if isinstance(as_list, list):
                return format_list_cell(as_list)
        except Exception:
            pass
    return value


def _stringify_cell(value: object) -> object:
    return format_list_cell(value)


def _stringify_nested_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert list/tuple columns to plain strings before parquet write.

    Avoids Arrow ``list<item: string>`` dtypes that break on some
    pandas/pyarrow version mixes (seen on Linux shared venv).
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        series = out[col]
        # pandas ArrowDtype list / object holding lists
        dtype_str = str(series.dtype)
        if "list<" in dtype_str or dtype_str.startswith("list["):
            out[col] = series.map(_stringify_cell).astype("string")
            continue
        if series.dtype != object:
            continue
        sample = series.dropna().head(30)
        if sample.empty:
            continue
        if any(isinstance(v, (list, tuple, set)) for v in sample):
            out[col] = series.map(_stringify_cell).astype("string")
    return out


def _parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce mixed object columns so pyarrow can write parquet."""
    if df is None or df.empty:
        return df
    out = _stringify_nested_columns(df)
    date_ish = ("date", "first_day", "release", "end_of_life", "expected", "built_at")
    for col in out.columns:
        name = str(col).lower()
        if name in _STRING_IDENTITY_COLS or name.endswith("_flag"):
            # Keep as string (strip float artifacts like 218.0 if already numeric)
            if pd.api.types.is_numeric_dtype(out[col]):
                out[col] = (
                    out[col]
                    .map(lambda x: "" if pd.isna(x) else str(int(x)) if float(x) == int(x) else str(x))
                    .astype("string")
                )
            else:
                out[col] = out[col].astype("string")
            continue
        if out[col].dtype != object:
            continue
        sample = out[col].dropna().head(20)
        if sample.empty:
            continue
        # Prefer numeric when values look numeric (incl. Decimal leftovers)
        as_num = pd.to_numeric(out[col], errors="coerce")
        if as_num.notna().sum() >= max(1, int(0.8 * len(sample))):
            out[col] = as_num
            continue
        if not any(h in name for h in date_ish):
            continue
        if any(x in name for x in ("days_to", "after_eol", "coming_14d", "since_fs")):
            continue
        as_dt = pd.to_datetime(out[col], errors="coerce", format="ISO8601")
        if as_dt.isna().all():
            as_dt = pd.to_datetime(out[col], errors="coerce", format="mixed")
        if as_dt.notna().sum() >= max(1, int(0.8 * len(sample))):
            out[col] = as_dt
    return out


def read_parquet_compat(path: Path) -> pd.DataFrame:
    """
    Read parquet; if pandas chokes on Arrow list extension dtypes, stringify those
    columns via pyarrow and retry.
    """
    try:
        return pd.read_parquet(path)
    except (TypeError, ValueError, NotImplementedError):
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        arrays = []
        names = []
        for field in table.schema:
            col = table.column(field.name)
            t = col.type
            if pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
                pylist = col.to_pylist()
                arrays.append(
                    pa.array(
                        [None if v is None else str(v) for v in pylist],
                        type=pa.string(),
                    )
                )
            else:
                arrays.append(col)
            names.append(field.name)
        return pa.table(arrays, names=names).to_pandas()


def save_raw_table(name: str, df: pd.DataFrame) -> Path:
    ensure_data_dirs()
    path = raw_parquet_path(name)
    _parquet_safe(df).to_parquet(path, index=False)
    return path


def load_raw_table(name: str) -> pd.DataFrame:
    path = raw_parquet_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw table cache: {path}. Run prepare.py first.")
    return read_parquet_compat(path)


def load_raw_tables(names: tuple[str, ...] | None = None) -> dict[str, pd.DataFrame]:
    names = names or RAW_TABLES
    return {n: load_raw_table(n) for n in names}


def inbound_store_path() -> Path:
    return inbound_dir() / "inbounded_raw.parquet"


def inbound_meta_path() -> Path:
    return inbound_dir() / "inbound_meta.json"


def load_inbound_cache() -> pd.DataFrame | None:
    path = inbound_store_path()
    if not path.is_file():
        return None
    return read_parquet_compat(path)


def save_inbound_cache(df: pd.DataFrame, meta: dict[str, Any]) -> None:
    ensure_data_dirs()
    _parquet_safe(df).to_parquet(inbound_store_path(), index=False)
    write_meta(inbound_meta_path(), meta)


def inbound_max_date(df: pd.DataFrame | None) -> date | None:
    if df is None or df.empty or "date" not in df.columns:
        return None
    s = pd.to_datetime(df["date"])
    if s.isna().all():
        return None
    return s.max().date()


def save_processed(name: str, df: pd.DataFrame) -> Path:
    ensure_data_dirs()
    path = processed_parquet_path(name)
    _parquet_safe(df).to_parquet(path, index=False)
    return path


def load_processed(name: str) -> pd.DataFrame:
    path = processed_parquet_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing processed cache: {path}. Run fetch + score first.")
    return read_parquet_compat(path)


def latest_fetch_meta() -> dict[str, Any] | None:
    return read_meta(raw_meta_path())


def latest_score_meta() -> dict[str, Any] | None:
    return read_meta(processed_meta_path())


def stamp_fetch_meta(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = {
        "built_at": _now_iso(),
        "tables": {},
    }
    if extra:
        meta.update(extra)
    write_meta(raw_meta_path(), meta)
    return meta
