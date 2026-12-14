from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from src.common import Settings, settings


@pytest.fixture
def cfg(tmp_path: Path) -> Settings:
    c = replace(settings(Path(__file__).parents[1] / "config.yaml"), base=tmp_path)
    c.reports.mkdir()
    c.data.update(start_date="2023-01-03", end_date="2023-01-06", warmup_sessions=1)
    c.fetch.update(retries=1, backoff_seconds=0, interval_seconds=0, overlap_sessions=1)
    c.quality.update(comparison_start="2023-01-03", min_compare_sessions=2, min_active_stocks=1)
    return c


@pytest.fixture
def bars() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2023-01-03", "2023-01-04", "2023-01-05"],
            "open": [10.0, 5.0, 5.5],
            "high": [11.0, 5.5, 5.6],
            "low": [9.0, 5.0, 5.4],
            "close": [10.0, 5.5, 5.5],
            "volume": [100.0, 120.0, 100.0],
            "amount": [100000.0, 62000.0, 55000.0],
            "turnover": [1.0, 2.0, 2.0],
            "pct_chg": [None, 10.0, 0.0],
            "is_st": [0, 0, 0],
            "source": "fixture",
        }
    )
