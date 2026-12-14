from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from sources import market_universe, mappers_market


def _row(code: str, cap: int):
    return {
        "f12": code, "f14": f"股票{code}", "f2": "10", "f3": "1.2",
        "f6": "100000000", "f8": "2.5", "f20": str(cap),
        "f21": str(cap // 2), "f100": "测试行业",
    }


def test_market_cap_rank_pages_and_checks_order(monkeypatch):
    pages = {
        "1": {"data": {"total": 4, "diff": [_row("600001", 1000), _row("000001", 900)]}},
        "2": {"data": {"total": 4, "diff": [_row("300001", 800), _row("830001", 700)]}},
    }
    requested = []

    def fake(path, **kwargs):
        requested.append(kwargs["params"]["pn"])
        assert kwargs["params"]["fid"] == "f20"
        return pages[kwargs["params"]["pn"]]

    monkeypatch.setattr(market_universe, "_push2_json", fake)
    result = market_universe.market_cap_rank(top_n=3)
    assert requested == ["1", "2"]
    assert result["total"] == 4 and result["returned"] == 3 and result["expected"] == 3
    assert [r["code"] for r in result["rows"]] == ["600001", "000001", "300001"]
    assert [r["market"] for r in result["rows"]] == ["SH", "SZ", "SZ"]


def test_market_cap_rank_rejects_bad_order(monkeypatch):
    def fake(path, **kwargs):
        return {"data": {"total": 2, "diff": [_row("600001", 900), _row("600002", 1000)]}}

    monkeypatch.setattr(market_universe, "_push2_json", fake)
    try:
        market_universe.market_cap_rank(top_n=2)
    except RuntimeError as exc:
        assert "降序" in str(exc)
    else:
        raise AssertionError("non-descending page must be rejected")


def test_market_cap_rank_mapper_keeps_full_universe_and_raw_ref(monkeypatch):
    rows = [{"rank": 1, "code": "600001", "market": "SH", "name": "股票600001",
             "price": 10.0, "change_pct": 1.2, "turnover_amount": 100000000.0,
             "turnover_rate_pct": 2.5, "total_market_cap": 100000000000.0,
             "float_market_cap": 50000000000.0, "industry": "测试行业"}]
    ctx = {"script": "em_market_cap_rank", "symbol": "MARKET", "market": "CN",
           "source": "eastmoney", "endpoint": "market cap rank", "raw_ref": None,
           "raws": [], "as_of": None, "args": {}, "ep": {"id": "em_market_cap_rank"}}
    monkeypatch.setattr(mappers_market, "extracted", lambda ctx, obj: "raw/universe.json")
    result = mappers_market.market_cap_rank_map(
        {"sort_by": "total_market_cap", "total": 1, "returned": 1,
         "expected": 1, "pages": 1, "rows": rows}, ctx
    )
    assert result["status"] == "ok"
    assert result["extra"]["rows"][0]["code"] == "600001"
    assert result["extra"]["extracted_raw_ref"]
    assert all(e["market"] == "CN" for e in result["evidence"])
    assert any(e["field"] == "total_market_cap" for e in result["evidence"])
