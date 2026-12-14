from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "scripts"))

import score_ashare_candidates as screen
import export_ashare_snapshot as exporter
import backtest_ashare_event_study as event_study


def _bars():
    dates = pd.bdate_range(end="2026-12-14", periods=80)
    close = [10.0 * (1.0015 ** i) * (1 + (0.002 if i % 4 == 0 else -0.0005)) for i in range(80)]
    rows = []
    for i, (day, price) in enumerate(zip(dates, close)):
        rows.append({
            "date": day.strftime("%Y-%m-%d"),
            "open": price * 0.997,
            "high": price * 1.01,
            "low": price * 0.99,
            "close": price,
            "volume": 1000 + (i % 7) * 30,
        })
    return rows


def test_screen_drops_future_bars_before_calculating_indicators():
    rows = _bars()
    as_of_close = rows[-1]["close"]
    rows.append({
        "date": "2026-12-15", "open": 999, "high": 1200, "low": 900,
        "close": 1100, "volume": 1000000,
    })
    stock = {
        "code": "300308", "market": "SZ", "name": "测试股票",
        "industry": "通信设备", "change_pct": 1.0,
        "turnover_rate_pct": 2.0, "turnover_amount": 2_000_000_000,
    }
    result = screen.score_one(stock, rows, "2026-12-14", {"通信设备": 1})
    assert result is not None
    assert result["as_of"] == "2026-12-14"
    assert result["close_qfq"] == round(as_of_close, 3)


def test_screen_rejects_stale_kline_date():
    rows = _bars()[:-1]
    stock = {
        "code": "600519", "market": "SH", "name": "测试股票",
        "industry": "白酒", "change_pct": 0.5,
        "turnover_rate_pct": 1.0, "turnover_amount": 1_000_000_000,
    }
    assert screen.score_one(stock, rows, "2026-12-14", {}) is None


def test_limit_bands_are_board_specific():
    assert screen.limit_pct("600519", "SH") == 10.0
    assert screen.limit_pct("300308", "SZ") == 20.0
    assert screen.limit_pct("688981", "SH") == 20.0
    assert screen.limit_pct("920118", "BJ") == 30.0



def test_turnover_rank_can_enrich_industry_labels(tmp_path):
    fetch_dir = tmp_path / "fetch"
    fetch_dir.mkdir()
    payload = {
        "status": "ok",
        "evidence": [
            {
                "field": "turnover_rank",
                "record_key": "stock|600519",
                "note": "贵州茅台(600519)·白酒Ⅱ;成交额榜第 1 名(全市场 5000 只)",
            },
            {
                "field": "turnover_rank",
                "record_key": "stock|300308",
                "note": "中际旭创(300308)·通信设备;成交额榜第 2 名(全市场 5000 只)",
            },
        ],
    }
    (fetch_dir / "em_turnover_rank.json").write_text(
        __import__("json").dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    assert exporter._turnover_industry_map(tmp_path) == {
        "600519": "白酒Ⅱ",
        "300308": "通信设备",
    }



def test_event_study_uses_only_past_bars_for_signal_features():
    rows = _bars()
    rows.append({
        "date": "2026-12-15", "open": 999, "high": 1200, "low": 900,
        "close": 1100, "volume": 1000000,
    })
    frame = event_study._signal_frame(rows, "2026-12-14")
    assert not frame.empty
    assert frame.iloc[-1]["date"].strftime("%Y-%m-%d") == "2026-12-14"
    expected_prior_high = max(row["high"] for row in rows[-22:-2])
    assert abs(frame.iloc[-1]["prior20_high"] - expected_prior_high) < 1e-9
    expected_volume_ratio = rows[-2]["volume"] / (sum(row["volume"] for row in rows[-7:-2]) / 5)
    assert abs(frame.iloc[-1]["volume_ratio_5d"] - expected_volume_ratio) < 1e-9
