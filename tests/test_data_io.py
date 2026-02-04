from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.fi_forecast.data_io import DataPaths, load_unified_excel
from src.fi_forecast.schema import missing_required_columns


def test_unified_excel_loads_and_has_required_columns() -> None:
    paths = DataPaths()
    if not Path(paths.unified_excel).exists():
        return

    data_df, impact_df = load_unified_excel(paths.unified_excel)
    assert isinstance(data_df, pd.DataFrame)
    assert isinstance(impact_df, pd.DataFrame)
    assert len(data_df) > 0
    assert missing_required_columns(data_df.columns) == []
