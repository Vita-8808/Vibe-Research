from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "scripts"))
import volume_watch as watch


def sample():
    rows = [SimpleNamespace(code="600001", name="样本", date=f"2026-01-{n:02}",
                            volume=100, amount=1000, high=10.1, low=9.8,
                            close=10, prev_close=10) for n in range(1,21)]
    rows[15].high = rows[15].close = 11
    rows[15].volume = 200
    for r in rows[16:]:
        r.high, r.low, r.close = 10.7, 10.1, 10.3
    return rows


def test_pullback_and_low_break():
    rows = sample()
    assert watch.pattern(rows)["phase"] == "缩量回调待核"
    rows[-2].low = 9.7
    assert watch.pattern(rows)["phase"] == "跌破启动低点"


@pytest.mark.parametrize("field", ["amount","volume","close","high","prev_close"])
def test_missing(field):
    rows = sample()
    setattr(rows[0], field, float("nan"))
    assert watch.pattern(rows) is None


def test_duplicate_session():
    rows = sample()
    rows[1].date = rows[0].date
    with pytest.raises(ValueError):
        watch.pattern(rows)


def test_top_by_shares_and_boundary_tie():
    data = pd.DataFrame([dict(code=prefix+str(i).zfill(3),market=m,volume=i*10+k+1,
                              date="2026-12-14",amount=10000-i,prev_close=2,close=2)
                         for k,(prefix,m) in enumerate([("600","sh"),("601","sh"),("000","sz"),
                                                        ("002","sz"),("920","bj")]) for i in range(950)])
    top = watch.rank(data)
    assert len(top)==300 and top.volume.is_monotonic_decreasing and top.volume.iloc[0]==9495
    data.loc[data.volume==8895,"volume"]=8901
    with pytest.raises(ValueError):
        watch.rank(data)
