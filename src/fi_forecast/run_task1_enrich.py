from __future__ import annotations

from pathlib import Path

from .data_io import DataPaths, load_unified_excel
from .enrichment import apply_minimal_enrichment


def write_enrichment_log(entries: list[dict[str, str]], path: Path) -> None:
    lines = [
        "## Data enrichment log",
        "",
        "This file documents additions made during Task 1.",
        "",
        "| record_type | indicator_code | observation_date | value_numeric | why |",
        "|---|---|---:|---:|---|",
    ]
    for e in entries:
        lines.append(
            f"| {e['record_type']} | {e['indicator_code']} | {e['observation_date']} | {e['value_numeric']} | {e['why']} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    paths = DataPaths()
    data_df, impact_df = load_unified_excel(paths.unified_excel)

    enriched_df, log_entries = apply_minimal_enrichment(data_df)

    out_csv = Path(paths.processed_dir) / "ethiopia_fi_unified_enriched.csv"
    out_impact = Path(paths.processed_dir) / "impact_links.csv"
    out_log = Path("data_enrichment_log.md")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(out_csv, index=False)
    impact_df.to_csv(out_impact, index=False)
    write_enrichment_log(log_entries, out_log)

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_impact}")
    print(f"Wrote: {out_log}")


if __name__ == "__main__":
    main()
