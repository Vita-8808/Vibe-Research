from __future__ import annotations

import pandas as pd
import pytest

from src.common import Settings, json_write
from src.data_clean import clean_pair, save_views
from src.data_fetch import Requests, normalize, pair
from src.triage import audit
from src.verify import verify


@pytest.mark.parametrize(
    "complete,n_sina,n_tx,ok",
    [
        (True, 20, 20, True),
        (False, 20, 20, False),
        (True, 19, 19, False),
        (True, 1, 1, False),
        (True, 20, 0, False),
        (True, 20, 19, False),
    ],
)
def test_gate(
    cfg: Settings, bars: pd.DataFrame, complete: bool, n_sina: int, n_tx: int, ok: bool
) -> None:
    cfg.quality["sample_by_board"] = {"main": 20}
    codes = [str(600000 + i) for i in range(20)]
    cfg.save(bars[["date"]], cfg.clean / "calendar.parquet")
    cfg.save(
        pd.DataFrame(
            dict(code=codes, board="main", listed="2000-01-01", delisted=None, ambiguous=False)
        ),
        cfg.clean / "listings.parquet",
    )
    pd.DataFrame(dict(code=codes, status="ok")).to_csv(
        cfg.reports / "archive_stocks.csv", index=False
    )
    q = dict(
        complete=complete,
        start=bars.date.min(),
        through=bars.date.max(),
        sessions=3,
        stocks=20,
        rows=60,
        unresolved_identity=[],
        suspended=0,
        missing=0,
        rejected=0,
        unknown_st=0,
        turnover_missing=0,
        warnings=0,
        checked=40,
        warning_rate=0.0,
        tail=dict(days=1, missing=[]),
    )
    json_write(cfg.reports / "archive_quality.json", q)
    for i, code in enumerate(codes):
        cfg.save(
            bars.assign(close_hfq=bars.close), cfg.clean / "archive" / "daily" / f"{code}.parquet"
        )
        for vendor, n in [("sina", n_sina), ("tx", n_tx)]:
            root = cfg.raw / "compare" / vendor
            cfg.save(bars, root / f"{code}_raw.parquet")
            cfg.save(bars.assign(close=bars.close + (i >= n)), root / f"{code}_hfq.parquet")
    out = verify(cfg, "archive", True)
    assert out["accepted"] is ok
    assert out["by_source"]["tx"]["passed"] == n_tx
    assert out["passed"] == min(n_sina, n_tx)


def test_isolation(cfg: Settings, bars: pd.DataFrame) -> None:
    x = bars.copy()
    for col in ["open", "high", "low", "close"]:
        x[col + "_hfq"] = x[col]
    x["pct_chg"] = x.close.pct_change() * 100
    x["source"] = "baostock_archive_unanchored"
    x, s, _ = clean_pair(cfg, x, "600000", "A", bars.date.tolist(), pd.DataFrame(), set())
    assert (
        x[["factor", "open_hfq", "high_hfq", "low_hfq", "close_hfq", "ref_price"]]
        .isna()
        .all()
        .all()
    )
    assert not x.quality_ok.any()
    days = bars.date.tolist() + ["2023-01-06", "2023-01-09"]
    save_views(cfg, cfg.clean, "600000", x, days, {"2023-01-06"})
    assert pd.read_parquet(cfg.clean / "tradable/600000.parquet").empty
    assert len(pd.read_parquet(cfg.clean / "quarantine/600000.parquet")) == 3
    status = pd.read_parquet(cfg.clean / "status/600000.parquet")
    assert status.halted.tolist()[-2:] == [True, False] and status["missing"].tolist()[-2:] == [
        False,
        True,
    ]


def test_unknown_st_is_blocked(cfg: Settings, bars: pd.DataFrame) -> None:
    x = bars.assign(is_st=pd.NA)
    for col in ["open", "high", "low", "close"]:
        x[col + "_hfq"] = x[col]
    x["pct_chg"] = x.close.pct_change() * 100
    result, _, _ = clean_pair(cfg, x, "600000", "A", bars.date.tolist(), pd.DataFrame(), set())
    assert not result.quality_ok.any() and result.error_pp.notna().sum() == 2


def test_suspension_is_not_a_trade(cfg: Settings, bars: pd.DataFrame) -> None:
    x = normalize(bars.assign(tradestatus=["1", "0", "1"]), "baostock", "600000", False, cfg)
    assert x.date.tolist() == bars.date.tolist()[::2]


def test_empty_symbols_do_not_disable(cfg: Settings) -> None:
    client = Requests(cfg)
    for _ in range(3):
        with pytest.raises(ValueError):
            client.call("em", pd.DataFrame)
    assert not client.disabled


def test_volume_revision(
    cfg: Settings, bars: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def get(c, src, code, start, end, adj):
        return bars[bars.date.between(start, end)].copy()

    monkeypatch.setattr("src.data_fetch.query", get)
    client = Requests(cfg)
    pair(cfg, client, "em", "600000", bars.date.tolist()[:2])
    bars.loc[1, "volume"] += 1
    with pytest.raises(ValueError, match="volume"):
        pair(cfg, client, "em", "600000", bars.date.tolist())


def test_event_shift_and_missing_factor(cfg: Settings, bars: pd.DataFrame) -> None:
    x = bars.assign(
        factor=[1.0, 2.0, 2.0],
        close_hfq=[10.0, 11.0, 11.0],
        quoted=[10.0, 11.0, 11.0],
        ref_price=[float("nan"), 5.0, 5.5],
    )
    f = pd.Series([1.0, 2.0, 2.0], index=x.date)
    assert not audit(cfg, x, f).event_bad.any()
    f.iloc[1:] *= 1.002
    assert audit(cfg, x, f).event_bad.tolist() == [False, True, False]
    assert audit(cfg, x, f.iloc[:1]).event_bad.tolist() == [False, True, False]


def test_rounding_sensitive_diagnostic(cfg: Settings, bars: pd.DataFrame) -> None:
    from src.actions import project

    x = bars.assign(
        code="600000",
        session=[0, 1, 2],
        listed="2020-01-01",
        anchor_factor=[1.0, None, None],
        prev_close=[10.0, 9.99, 5.5],
    )
    div = pd.DataFrame(
        [
            dict(
                code="600000",
                date=x.date.iloc[1],
                cash=0.15,
                rights_price=0.0,
                bonus=0.0,
                rights=0.0,
            )
        ]
    )
    y = project(cfg, x, div, x.date.iloc[0])
    assert y.ref_rounded.iloc[0] == 9.99 and y.rounded_error_pp.iloc[0] == 0
    assert y.error_pp.iloc[0] > 0
