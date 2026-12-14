"""Evidence mapper for the point-in-time A-share market-cap universe."""
from __future__ import annotations

from sources.mappers import ev, extracted, out
from common import today_str


def market_cap_rank_map(result: dict, ctx: dict) -> dict:
    rows = (result or {}).get("rows") or []
    total = int((result or {}).get("total") or 0)
    returned = len(rows)
    expected = (result or {}).get("expected")
    day = today_str()
    raw_ref = extracted(ctx, result)
    ictx = {**ctx, "symbol": "MARKET", "market": "CN", "source": (result or {}).get("source_used") or ctx["source"]}
    evidence = [
        ev(ictx, "market_cap_universe_total", total, "只", day, currency="n/a", raw_ref=raw_ref),
        ev(ictx, "market_cap_universe_returned", returned, "只", day, currency="n/a", raw_ref=raw_ref),
    ]
    for row in rows[:10]:
        code = row["code"]
        note = f"{row['name']}({code})·{row.get('industry') or '行业未知'}"
        evidence.append(ev(ictx, "market_cap_rank", row["rank"], "名", day, record_key=code, note=note, raw_ref=raw_ref))
        evidence.append(ev(ictx, "total_market_cap", row["total_market_cap"], "元", day, record_key=code, note=note, raw_ref=raw_ref))
    missing = []
    source_used = (result or {}).get("source_used") or ctx["source"]
    if source_used != "eastmoney":
        missing.append({
            "field": "industry_board_change_pct",
            "period": day,
            "reason": "东财市值榜不可用，已切换新浪 hs_a 备用源；新浪不提供行业字段，股票池覆盖口径与东财不保证完全一致",
        })
    if isinstance(expected, int) and returned < expected:
        missing.append({
            "field": "market_cap_rank",
            "period": day,
            "reason": f"沪深京 A 股共 {total} 只，应取前 {expected} 名，实际只取得 {returned} 名",
        })
    status = "partial" if missing else ("ok" if rows else "failed")
    return out(
        evidence,
        extra={
            "sort_by": (result or {}).get("sort_by"),
            "source_used": source_used,
            "total": total,
            "returned": returned,
            "expected": expected,
            "pages": (result or {}).get("pages"),
            "rows": rows,
            "extracted_raw_ref": raw_ref,
            "universe_definition": "沪深京 A 股按总市值降序的当日快照",
        },
        missing=missing,
        status=status,
    )
