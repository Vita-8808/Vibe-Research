from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src import data_fetch as d
from src.archive import unpack


def test_version_and_function_signatures(cfg):
    ak = d.check_ak(cfg)
    assert ak.__version__ == cfg.fetch["akshare_version"]
    cfg.fetch["akshare_version"] = "unverified"
    with pytest.raises(RuntimeError):
        d.check_ak(cfg)


def test_close_cutoff_and_warmup(cfg):
    cfg.data["end_date"] = "latest"
    z = ZoneInfo("Asia/Shanghai")
    assert cfg.cutoff(datetime(2023, 1, 5, 10, tzinfo=z)) == "2023-01-04"
    assert cfg.cutoff(datetime(2023, 1, 5, 19, tzinfo=z)) == "2023-01-05"
    cfg.data["end_date"] = "2023-01-06"
    a = pd.DataFrame(
        {"trade_date": ["2022-12-29", "2022-12-30", "2023-01-03", "2023-01-06", "2023-01-09"]}
    )
    assert d.calendar(cfg, a) == ["2022-12-30", "2023-01-03", "2023-01-06"]
    with pytest.raises(ValueError):
        d.calendar(cfg, a.iloc[2:])


def test_stock_universe(cfg):
    assert cfg.symbol("000001") == "sz000001" and cfg.symbol("688001") == "sh688001"
    for invalid in ["920001", "400001", "800001", "302132", "00001", "../"]:
        with pytest.raises(ValueError):
            cfg.symbol(invalid)


def test_sh_stock_type_prevents_dual_listing_confusion(cfg):
    raw = pd.DataFrame(
        {
            "STOCK_TYPE": ["2", "1"],
            "A_STOCK_CODE": ["600190"] * 2,
            "COMPANY_ABBR": ["甲", "甲"],
            "LIST_DATE": ["19980519", "19990609"],
            "DELIST_DATE": ["20250728"] * 2,
        }
    )
    a = d.resolve_sh(cfg, raw, pd.DataFrame({"公司代码": ["600190"] * 2}))
    assert a["上市日期"].tolist() == ["1999-06-09"]


def test_retry_and_empty_response(cfg, bars):
    client = d.Requests(cfg)
    it = iter([pd.DataFrame(), bars])
    assert client.call("a", lambda: next(it)) is bars
    cfg.fetch["max_consecutive_failures"] = 1
    with pytest.raises(ValueError):
        client.call("a", pd.DataFrame)
    assert "a" not in client.disabled

    def timeout():
        raise TimeoutError()

    with pytest.raises(TimeoutError):
        client.call("a", timeout)
    assert "a" in client.disabled


def test_archive_hash_before_extract(cfg, tmp_path: Path):
    f = tmp_path / "a.tar"
    f.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="SHA256"):
        unpack(cfg, f)


def test_vendor_units_and_code(cfg, bars):
    x = bars.copy()
    x["code"] = "sh.600000"
    assert d.normalize(x, "baostock", "600000", False, cfg).volume.iloc[0] == 1
    assert d.normalize(x, "em", "600000", False, cfg).volume.iloc[0] == 100
    s = d.normalize(x, "sina", "600000", False, cfg)
    assert s.turnover.iloc[0] == 100 and s.pct_chg.isna().all()
    with pytest.raises(ValueError):
        d.normalize(x, "em", "000001", False, cfg)


def test_incremental_and_restart_between_legs(cfg, bars, monkeypatch):
    calls = []

    def query(c, source, code, start, end, adj):
        calls.append((start, end, adj))
        if adj and end == "2023-01-04" and len(calls) <= 3:
            raise TimeoutError()
        return bars[bars.date.between(start, end)].copy()

    monkeypatch.setattr(d, "query", query)
    req = d.Requests(cfg)
    dates = bars.date.tolist()
    with pytest.raises(TimeoutError):
        d.pair(cfg, req, "em", "600000", dates[:2])
    d.pair(cfg, req, "em", "600000", dates[:2])
    assert sum(not a[-1] for a in calls) == 1
    calls.clear()
    x, y = d.pair(cfg, req, "em", "600000", dates)
    assert len(x) == len(y) == 3 and calls == [
        (dates[1], dates[2], False),
        (dates[1], dates[2], True),
    ]
    calls.clear()
    d.pair(cfg, req, "em", "600000", dates)
    assert not calls


def test_cache_rejects_revised_history(cfg, bars, monkeypatch):
    def query(c, source, code, start, end, adj):
        return bars[bars.date.between(start, end)].copy()

    monkeypatch.setattr(d, "query", query)
    dates = bars.date.tolist()
    d.pair(cfg, d.Requests(cfg), "em", "600000", dates[:2])
    bars.loc[1, "close"] = 999
    with pytest.raises(ValueError, match="修订"):
        d.pair(cfg, d.Requests(cfg), "em", "600000", dates)


def test_cutoff_filters_cache_from_longer_run(cfg, bars, monkeypatch):
    def query(c, source, code, start, end, adj):
        return bars[bars.date.between(start, end)].copy()

    monkeypatch.setattr(d, "query", query)
    dates = bars.date.tolist()
    d.pair(cfg, d.Requests(cfg), "em", "600000", dates)
    a, b = d.pair(cfg, d.Requests(cfg), "em", "600000", dates[:2])
    assert a.date.tolist() == b.date.tolist() == dates[:2]


def test_raw_hfq_cross_source_never_mixed(cfg, bars, monkeypatch):
    cfg.data["sources"] = ["em", "sina"]
    stocks = pd.DataFrame(
        {
            "code": ["600000"],
            "listed": [bars.date.iloc[0]],
            "delisted": [None],
            "ambiguous": [False],
        }
    )

    def query(c, source, code, start, end, adj):
        if source == "em" and adj:
            raise ValueError("second leg unavailable")
        x = bars.copy()
        if source == "em":
            x["close"] = 999
        return x

    monkeypatch.setattr(d, "query", query)
    d.direct(cfg, d.Requests(cfg), bars.date.tolist(), stocks, ["600000"])
    out = pd.read_parquet(cfg.raw / "pairs" / "600000.parquet")
    assert out.source.eq("sina").all() and out.close.tolist() == bars.close.tolist()


def test_atomic_write_preserves_prior_file(cfg, bars, monkeypatch):
    file = cfg.raw / "x.parquet"
    cfg.save(bars, file)

    def fail(*a, **kw):
        raise OSError("interrupted")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    with pytest.raises(OSError):
        cfg.save(bars.iloc[:1], file)
    pd.testing.assert_frame_equal(pd.read_parquet(file), bars)


def test_tdx_archive_request_and_resume(cfg, monkeypatch):
    import sys
    from types import ModuleType

    from src import archive

    monkeypatch.setattr(archive, "repo_sources", lambda c: c.base)
    monkeypatch.setattr(archive, "unpack", lambda c, p: None)
    calls = []
    fake = ModuleType("sources.astock_ported")

    def daily(day: str) -> pd.DataFrame:
        calls.append(day)
        return pd.DataFrame({"date": ["2026-09-24"]})

    fake.tdx_daily_package = daily
    monkeypatch.setitem(sys.modules, "sources.astock_ported", fake)
    cfg.raw.mkdir(parents=True)
    (cfg.raw / "seed.tar").touch()
    for _ in range(2):
        archive.bootstrap(cfg, d.Requests(cfg), ["2026-09-23", "2026-09-24"])
    assert calls == ["20260924"]
