from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class UnifiedSchema:
    required_columns: tuple[str, ...] = (
        "record_id",
        "record_type",
        "category",
        "pillar",
        "indicator",
        "indicator_code",
        "indicator_direction",
        "value_numeric",
        "value_text",
        "value_type",
        "unit",
        "observation_date",
        "period_start",
        "period_end",
        "fiscal_year",
        "gender",
        "location",
        "region",
        "source_name",
        "source_type",
        "source_url",
        "confidence",
        "related_indicator",
        "relationship_type",
        "impact_direction",
        "impact_magnitude",
        "impact_estimate",
        "lag_months",
        "evidence_basis",
        "comparable_country",
        "collected_by",
        "collection_date",
        "original_text",
        "notes",
    )


def missing_required_columns(columns: Iterable[str]) -> list[str]:
    cols = set(columns)
    required = set(UnifiedSchema().required_columns)
    return sorted(required - cols)
