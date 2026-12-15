from __future__ import annotations

import pandas as pd
import pytest

from src.actions import FIELDS, events, factor_series, project, supplement, with_capital
from src.archive import archive_pair
from src.common import Settings
from src.data_clean import clean_pair
from src.data_fetch import Requests, prepare, universe
from src.recheck import compare_gap
from src.verify import remove_halts


def test_identity_boundaries(cfg: Settings) -> None:
    raw = pd.DataFrame(
        {
            "A股代码": ["001872", "001914", "302132"],
            "A股简称": ["甲", "乙", "丙"],
            "A股上市日期": ["1993-05-05", "1994-09-28", "2010-08-27"],
        }
    )
    old = pd.DataFrame(
        {
            "公司代码": ["600190", "600656", "600111"],
            "公司简称": ["丁", "戊", "己"],
            "上市日期": ["1999-06-09", "1990-12-19", "2000-01-01"],
            "暂停上市日期": ["2025-07-28", "2016-05-13", "2021-01-04"],
        }
    )
    x = universe(cfg, {"sz": raw, "sh_out": old}, ["2015-01-01", "2026-01-01"]).set_index("code")
    assert x.at["000022", "valid_until"] == x.at["001872", "valid_from"] == "2018-12-26"
    assert x.at["000043", "valid_until"] == x.at["001914", "valid_from"] == "2019-12-16"
    assert x.at["000043", "listed"] == x.at["001914", "listed"] == "1994-09-28"
    assert "302132" not in x.index and x.at["300114", "valid_until"] == "2025-02-17"
    assert x.at["600190", "valid_until"] == "2025-07-19"
    assert x.at["600656", "valid_until"] == "2016-05-12"
    assert x.at["600111", "valid_until"] == "2021-01-04"
    assert not x.ambiguous.any()


def test_halts_require_zero_volume_and_evidence(bars: pd.DataFrame) -> None:
    bars.loc[[0, 1], ["volume", "amount"]] = 0
    a, b, n = remove_halts(bars, bars, set(bars.date.iloc[1:]))
    assert n == 1
    assert a.date.tolist() == b.date.tolist() == ["2023-01-03", "2023-01-05"]


def bulletin() -> pd.DataFrame:
    return pd.DataFrame(
        [
            [1, "600000", 20230104, 5, 0.0, 0.0, 2.0, 5.0],
            [1, "600000", 20230105, 5, 0.0, 0.0, 7.0, 6.0],
            [1, "600000", 20230106, 5, 0.0, 0.0, 3.0, 6.0],
            [1, "600000", 20230104, 1, 0.0, 0.0, 10.0, 0.0],
            [1, "600000", 20230106, 1, 2.0, 0.0, 0.0, 0.0],
            [0, "600000", 20230104, 5, 0.0, 0.0, 4.0, 5.0],
        ],
        columns=["market", "code", "datetime", "category", *FIELDS],
    )


def test_capital_has_no_backfill(cfg: Settings, bars: pd.DataFrame) -> None:
    caps, div = events(cfg, bulletin(), "2023-01-05")
    assert len(caps) == 2 and len(div) == 1
    x = with_capital(cfg, bars.assign(code="600000"), caps)
    assert pd.isna(x.turnover_est.iloc[0]) and pd.isna(x.turnover_est.iloc[2])
    assert x.turnover_est.iloc[1] == 60 and x.float_mktcap_est.iloc[1] == 110000


def test_capital_conflict(cfg: Settings) -> None:
    a = bulletin()
    a.loc[2, "datetime"] = 20230104
    caps, _ = events(cfg, a, "2023-01-05")
    assert caps.float_shares.isna().all()


def chain(bars: pd.DataFrame) -> pd.DataFrame:
    return bars.assign(
        code="600000",
        session=[0, 1, 2],
        listed="2020-01-02",
        anchor_factor=[2.0, None, None],
        prev_close=[10.0, 5.0, 5.5],
    )


def test_projection_causality(cfg: Settings, bars: pd.DataFrame) -> None:
    _, div = events(cfg, bulletin(), "2023-01-06")
    x = chain(bars)
    a = project(cfg, x, div, x.date.iloc[0])
    b = project(cfg, x.iloc[:2], div.iloc[:1], x.date.iloc[0])
    pd.testing.assert_frame_equal(b, a.iloc[:1])
    assert a.ref_est.tolist() == [5.0, 5.5] and a.close_hfq_est.tolist() == [22.0, 22.0]
    assert not a.quality_ok.any() and a.provisional.all()
    changed = project(cfg, x.assign(prev_close=1.0), div, x.date.iloc[0])
    pd.testing.assert_series_equal(changed.factor_est, a.factor_est)
    assert changed.error_pp.ne(a.error_pp).all()


def test_chain_breaks_at_gap(cfg: Settings, bars: pd.DataFrame) -> None:
    _, div = events(cfg, bulletin(), "2023-01-05")
    x = chain(bars)
    assert project(cfg, x.iloc[[0, 2]], div, x.date.iloc[0]).factor_est.isna().all()
    assert project(cfg, x.iloc[1:], div, x.date.iloc[0]).factor_est.isna().all()


def test_action_units(cfg: Settings, bars: pd.DataFrame) -> None:
    _, div = events(cfg, bulletin(), "2023-01-05")
    x = chain(bars)
    div.loc[:, list(FIELDS.values())] = [1.0, 3.0, 2.0, 1.0]
    a = project(cfg, x, div, x.date.iloc[0])
    assert a.ref_est.iloc[0] == pytest.approx((100 - 1 + 3) / 13)


def test_alternate_anchor_has_cutoff(cfg: Settings) -> None:
    f = pd.DataFrame({"date": ["2023-01-04", "2023-01-06"], "hfq_factor": [2.0, 9.0]})
    with pytest.raises(ValueError):
        factor_series(f, "2023-01-03")
    cfg.save(f, cfg.raw / "actions" / "anchors" / "600000.parquet")
    raw = pd.DataFrame(
        {
            "code": ["600000"],
            "factor": [1.0],
            "source": ["baostock_archive_unanchored"],
            "quality_ok": [False],
        }
    )
    check = supplement(cfg, raw, "2023-01-05", True)
    assert check.factor.iloc[0] == 2.0 and check.anchor_source.iloc[0] == "sina_asof"
    assert not check.quality_ok.iloc[0] and raw.factor.iloc[0] == 1.0


def test_initial_factor_cannot_be_assumed(cfg: Settings, bars: pd.DataFrame) -> None:
    raw = bars.assign(code="sh.600000", tradestatus="1", adjustflag="3")
    cfg.save(raw, cfg.raw / "seed" / "bars_daily" / "600000.parquet")
    f = pd.DataFrame(
        {"code": ["sh.600000"], "dividOperateDate": ["2023-01-05"], "backAdjustFactor": [12.0]}
    )
    cfg.save(f, cfg.raw / "seed" / "adj_factors" / "600000.parquet")
    frames = []
    for days in (raw.date.tolist()[:2], raw.date.tolist()):
        a, halts = archive_pair(cfg, "600000", days)
        x, stats, _ = clean_pair(cfg, a, "600000", "A", days, pd.DataFrame(), halts)
        assert stats["unanchored"] == 2 and not x.quality_ok.iloc[:2].any()
        frames.append(x)
    pd.testing.assert_frame_equal(frames[0], frames[1].iloc[:2])


def test_quote_pair_requires_matching_dates_and_prices(cfg: Settings, bars: pd.DataFrame) -> None:
    quotes = bars.assign(code="600000")
    raw = bars.assign(code="sh600000", adjust="none")
    hfq = raw.assign(adjust="hfq")
    raw.loc[0, "low"] = 8.0
    out = compare_gap(cfg, quotes, raw, hfq.iloc[:2], "600000")
    assert out.matched.tolist() == [False, True, False]
    assert not out.quality_ok.any()
    with pytest.raises(ValueError):
        compare_gap(cfg, quotes, raw, hfq.assign(code="sh600001"), "600000")


def test_refresh_invalidates_stale_decision(cfg: Settings) -> None:
    approval = cfg.reports / "acceptance.json"
    approval.write_text('{"accepted":true}')
    cfg.fetch["akshare_version"] = "unverified"
    with pytest.raises(RuntimeError):
        prepare(cfg, Requests(cfg), cached=True)
    assert not approval.exists()
