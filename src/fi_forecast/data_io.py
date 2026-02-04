from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .schema import missing_required_columns


@dataclass(frozen=True)
class DataPaths:
    unified_excel: Path = Path("data/ethiopia_fi_unified_data.xlsx")
    reference_excel: Path = Path("data/reference_codes.xlsx")

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")

    raw_unified_csv: Path = Path("data/raw/ethiopia_fi_unified_data.csv")
    raw_impact_csv: Path = Path("data/raw/impact_links.csv")
    raw_reference_csv: Path = Path("data/raw/reference_codes.csv")


def _coerce_dates(df: pd.DataFrame, date_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in date_cols:
        if c in out.columns:
            out[c] = pd.to_datetime(out[c], errors="coerce")
    return out


def load_unified_excel(path: Path | str = DataPaths().unified_excel) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      - data_df: the main unified sheet (observations/events/targets)
      - impact_df: the impact_links sheet
    """
    path = Path(path)
    xls = pd.ExcelFile(path)
    # tolerate minor naming differences, but default to expected sheets
    data_sheet = "ethiopia_fi_unified_data"
    impact_sheet = "Impact_sheet"
    if data_sheet not in xls.sheet_names:
        data_sheet = xls.sheet_names[0]
    if impact_sheet not in xls.sheet_names:
        impact_sheet = xls.sheet_names[1] if len(xls.sheet_names) > 1 else xls.sheet_names[0]

    data_df = pd.read_excel(path, sheet_name=data_sheet)
    impact_df = pd.read_excel(path, sheet_name=impact_sheet)

    data_df = _coerce_dates(data_df, ["observation_date", "period_start", "period_end", "collection_date"])
    impact_df = _coerce_dates(impact_df, ["observation_date", "period_start", "period_end", "collection_date"])

    return data_df, impact_df


def load_reference_codes_excel(path: Path | str = DataPaths().reference_excel) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_excel(path, sheet_name=0)
    return df


def validate_unified_df(df: pd.DataFrame) -> None:
    missing = missing_required_columns(df.columns)
    if missing:
        raise ValueError(f"Unified dataset is missing required columns: {missing}")


def ensure_dirs(*paths: Path) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def export_raw_csvs(
    data_df: pd.DataFrame,
    impact_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    paths: DataPaths = DataPaths(),
) -> None:
    ensure_dirs(paths.raw_dir, paths.processed_dir)

    validate_unified_df(data_df)
    # impact_df uses a slightly different schema (has parent_id). We export as-is.

    data_df.to_csv(paths.raw_unified_csv, index=False)
    impact_df.to_csv(paths.raw_impact_csv, index=False)
    reference_df.to_csv(paths.raw_reference_csv, index=False)
