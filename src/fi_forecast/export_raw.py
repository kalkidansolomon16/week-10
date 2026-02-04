from __future__ import annotations

from .data_io import DataPaths, export_raw_csvs, load_reference_codes_excel, load_unified_excel


def main() -> None:
    paths = DataPaths()
    data_df, impact_df = load_unified_excel(paths.unified_excel)
    ref_df = load_reference_codes_excel(paths.reference_excel)
    export_raw_csvs(data_df, impact_df, ref_df, paths=paths)
    print(f"Wrote: {paths.raw_unified_csv}")
    print(f"Wrote: {paths.raw_impact_csv}")
    print(f"Wrote: {paths.raw_reference_csv}")


if __name__ == "__main__":
    main()
