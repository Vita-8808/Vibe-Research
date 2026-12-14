import pandas as pd
import pytest

from src.archive import prices_from_factor
from src.common import Settings
from src.data_clean import clean_pair, summary
from src.verify import score_comparison


def adjusted(x: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame({"dividOperateDate": ["2023-01-04"], "backAdjustFactor": [2.0]})
    return prices_from_factor(x.copy(), f)


def clean(c: Settings, x: pd.DataFrame, days: list[str] | None = None):
    return clean_pair(
        c, adjusted(x), "600000", "ST今日名称", days or x.date.tolist(), pd.DataFrame(), set()
    )


def test_ex_date_reference_and_cap(cfg, bars):
    x, s, _ = clean(cfg, bars)
    assert pd.isna(x.ref_price.iloc[0])
    assert x.ref_price.iloc[1] == pytest.approx(5.0)
    assert x.pct_chg_calc.iloc[1] == pytest.approx(10.0)
    assert x.float_mktcap.iloc[0] == pytest.approx(10_000_000.0)
    assert s["checked"] == 2 and s["warnings"] == 0


def test_future_edit_does_not_change_prior_rows(cfg, bars):
    x, _, _ = clean(cfg, bars.iloc[:2])
    bars.loc[2, "high"] = 300
    y, _, _ = clean(cfg, bars)
    pd.testing.assert_frame_equal(x, y.iloc[:2])


def test_no_future_factor_bfill(bars):
    assert adjusted(bars).close_hfq.tolist() == [10.0, 11.0, 11.0]


def test_flag_and_segment(cfg, bars):
    bars.loc[1, "pct_chg"] = 9.84
    x, s, issues = clean(cfg, bars)
    assert s["warnings"] == 1 and not x.quality_ok.iloc[1]
    assert x.segment.tolist() == [1, 2, 2] and "ref_warning" in issues.issue.tolist()


def test_missing_and_suspension_are_different(cfg, bars):
    a = bars.drop(index=1)
    x, s, _ = clean(cfg, a, bars.date.tolist())
    assert s["missing"] == 1 and pd.isna(x.ref_price.iloc[1])
    z, t, _ = clean_pair(
        cfg, adjusted(a), "600000", "A", bars.date.tolist(), pd.DataFrame(), {"2023-01-04"}
    )
    assert t["suspended"] == 1 and t["missing"] == 0 and z.ref_price.iloc[1] == 5.0


@pytest.mark.parametrize(
    "field,value,issue",
    [
        ("low", 0, "bad_prices"),
        ("high", 1, "bad_range"),
        ("volume", float("inf"), "bad_volume"),
        ("volume", 0, "bad_volume"),
        ("amount", -1, "bad_volume"),
    ],
)
def test_quarantine(cfg, bars, field, value, issue):
    bars.loc[1, field] = value
    x, s, _ = clean(cfg, bars)
    assert len(x) == 2 and s[issue] == 1 and s["rejected"] == 1


def test_duplicate_rejects_both(cfg, bars):
    x, s, _ = clean(cfg, pd.concat([bars, bars.iloc[:1]]), bars.date.tolist())
    assert s["duplicate_rows"] == 2 and x.date.is_unique and len(x) == 2


def test_absent_turnover_does_not_create_infinite_market_cap(cfg, bars):
    bars.loc[1, "turnover"] = 0
    x, s, _ = clean(cfg, bars)
    assert pd.isna(x.float_mktcap.iloc[1]) and s["turnover_missing"] == 1


def test_name_changes_asof_only(cfg, bars):
    bars["is_st"] = pd.NA
    changes = pd.DataFrame({"date": ["2023-01-04", "2023-01-05"], "name": ["*ST示例", "普通"]})
    x, _, _ = clean_pair(
        cfg, adjusted(bars), "600000", "ST现名", bars.date.tolist(), changes, set()
    )
    assert pd.isna(x.is_st.iloc[0]) and x.is_st.iloc[1:].tolist() == [1, 0]


def test_derived_return_must_not_self_validate(cfg, bars):
    bars["pct_chg"] = float("nan")
    x, s, _ = clean(cfg, bars)
    assert x.pct_chg_calc.notna().any() and s["checked"] == 0
    q = summary(cfg, pd.DataFrame([{**s, "status": "ok"}]), "archive", bars.date.tolist(), [])
    assert q["warning_rate"] is None and not q["reference_ok"]


def test_relative_match_cannot_replace_absolute_price(cfg, bars):
    z = adjusted(bars)
    other = z.copy()
    other.close_hfq *= 10
    row = score_comparison(cfg, z, bars, other)
    assert row["relative_ok"] and not row["hfq_ok"] and not row["passed"]
    assert score_comparison(cfg, z, bars, z)["passed"]
    assert not score_comparison(cfg, z, bars.iloc[:2], z)["passed"]


def test_factor_revisions_must_not_use_next_day(cfg, bars):
    f = pd.DataFrame({"dividOperateDate": ["2023-01-06"], "backAdjustFactor": [12.0]})
    pd.testing.assert_series_equal(
        prices_from_factor(bars.copy(), f).close_hfq, bars.close, check_names=False
    )


def test_incomplete_manifest_never_reuses_previous_pair(cfg):
    from src.common import json_write
    from src.data_clean import run

    cfg.save(pd.DataFrame({"date": ["2023-01-03"]}), cfg.clean / "calendar.parquet")
    cfg.save(
        pd.DataFrame({"listed": ["2023-01-03"], "ambiguous": [False], "code": ["600000"]}),
        cfg.clean / "listings.parquet",
    )
    cfg.save(pd.DataFrame(columns=["code"]), cfg.clean / "name_changes.parquet")
    json_write(cfg.reports / "fetch_state.json", {"finished": False})
    with pytest.raises(RuntimeError, match="本次抓取"):
        run(cfg, "direct")


def test_large_move_marks_anomaly_only_on_or_after_move(cfg, bars):
    bars.loc[2, "volume"] = 1000000
    _, _, events = clean(cfg, bars)
    assert list(events.loc[events.issue == "volume_jump", "date"]) == ["2023-01-05"]
