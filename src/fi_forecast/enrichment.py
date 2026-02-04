from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class EnrichmentConfig:
    collected_by: str = "tiegi"
    collection_date: str = date.today().isoformat()


def _next_rec_id(existing: pd.Series, prefix: str) -> str:
    ids = existing.dropna().astype(str)
    nums = (
        ids[ids.str.startswith(prefix + "_")]
        .str.split("_")
        .str[-1]
        .str.extract(r"(\d+)", expand=False)
        .dropna()
        .astype(int)
    )
    n = int(nums.max()) + 1 if len(nums) else 1
    return f"{prefix}_{n:04d}"


def add_observation(
    df: pd.DataFrame,
    *,
    pillar: str,
    indicator: str,
    indicator_code: str,
    value_numeric: float,
    unit: str,
    observation_date: str,
    source_name: str,
    source_type: str,
    source_url: str,
    confidence: str,
    value_type: str = "percentage",
    gender: str = "all",
    location: str = "national",
    region: str | None = None,
    notes: str | None = None,
    original_text: str | None = None,
    cfg: EnrichmentConfig = EnrichmentConfig(),
) -> pd.DataFrame:
    rec_id = _next_rec_id(df["record_id"], "REC")
    row = {c: pd.NA for c in df.columns}
    row.update(
        {
            "record_id": rec_id,
            "record_type": "observation",
            "category": pd.NA,
            "pillar": pillar,
            "indicator": indicator,
            "indicator_code": indicator_code,
            "indicator_direction": "higher_better",
            "value_numeric": float(value_numeric),
            "value_text": pd.NA,
            "value_type": value_type,
            "unit": unit,
            "observation_date": pd.to_datetime(observation_date),
            "period_start": pd.NA,
            "period_end": pd.NA,
            "fiscal_year": pd.NA,
            "gender": gender,
            "location": location,
            "region": region if region is not None else pd.NA,
            "source_name": source_name,
            "source_type": source_type,
            "source_url": source_url,
            "confidence": confidence,
            "related_indicator": pd.NA,
            "relationship_type": pd.NA,
            "impact_direction": pd.NA,
            "impact_magnitude": pd.NA,
            "impact_estimate": pd.NA,
            "lag_months": pd.NA,
            "evidence_basis": pd.NA,
            "comparable_country": pd.NA,
            "collected_by": cfg.collected_by,
            "collection_date": pd.to_datetime(cfg.collection_date),
            "original_text": original_text if original_text is not None else pd.NA,
            "notes": notes if notes is not None else pd.NA,
        }
    )
    out = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    return out


def apply_minimal_enrichment(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    log: list[dict[str, str]] = []
    out = df.copy()

    # Add missing 2011 account ownership baseline (from challenge doc's Ethiopia trajectory).
    if not (
        (out["record_type"] == "observation")
        & (out["indicator_code"] == "ACC_OWNERSHIP")
        & (pd.to_datetime(out["observation_date"], errors="coerce").dt.year == 2011)
    ).any():
        out = add_observation(
            out,
            pillar="ACCESS",
            indicator="Account Ownership Rate",
            indicator_code="ACC_OWNERSHIP",
            value_numeric=14.0,
            unit="%",
            observation_date="2011-12-31",
            source_name="Global Findex 2011 (trajectory figure in KAIM Week 10 doc)",
            source_type="survey",
            source_url="https://www.worldbank.org/en/publication/globalfindex",
            confidence="medium",
            notes="Added to complete 2011–2024 trajectory mentioned in the challenge document.",
            original_text="2011: 14% (Account ownership) — Ethiopia trajectory table in the challenge doc.",
        )
        log.append(
            {
                "record_type": "observation",
                "indicator_code": "ACC_OWNERSHIP",
                "observation_date": "2011-12-31",
                "value_numeric": "14.0",
                "why": "Baseline for forecasting sparse Findex series.",
            }
        )

    # Add 2024 digital payment adoption (~35%) from the challenge doc (if missing).
    if "USG_DIGITAL_PAYMENT" not in out["indicator_code"].astype(str).unique():
        out = add_observation(
            out,
            pillar="USAGE",
            indicator="Made or Received a Digital Payment (past 12 months)",
            indicator_code="USG_DIGITAL_PAYMENT",
            value_numeric=35.0,
            unit="%",
            observation_date="2024-11-29",
            source_name="Global Findex 2024 (approx in KAIM Week 10 doc)",
            source_type="survey",
            source_url="https://www.worldbank.org/en/publication/globalfindex",
            confidence="low",
            notes="Challenge doc states ~35% for 2024; treat as approximate until replaced with exact Findex value.",
            original_text="2024: Made or received digital payment: ~35% (challenge doc).",
        )
        log.append(
            {
                "record_type": "observation",
                "indicator_code": "USG_DIGITAL_PAYMENT",
                "observation_date": "2024-11-29",
                "value_numeric": "35.0",
                "why": "Core USAGE target needed for forecasts (2025–2027).",
            }
        )

    return out, log
