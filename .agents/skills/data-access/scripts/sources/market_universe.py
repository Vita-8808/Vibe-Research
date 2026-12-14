"""Point-in-time A-share market-cap universe from Eastmoney's public quote list."""
from __future__ import annotations

import math

from sources.eastmoney import _A_SHARE_FS, _push2_json, UA


def _num(value):
    if value in (None, "", "-"):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _market(code: str) -> str:
    if code.startswith(("4", "8", "92")):
        return "BJ"
    if code.startswith("6"):
        return "SH"
    return "SZ"


def market_cap_rank(top_n: int = 2000, sort_by: str = "total_market_cap") -> dict:
    """沪深京 A 股按总市值或流通市值降序取前 N；当前快照，不是历史成分回溯。"""
    top_n = int(top_n)
    if not 1 <= top_n <= 5000:
        raise ValueError("top_n 须在 1~5000 之间")
    sort_fields = {"total_market_cap": "f20", "float_market_cap": "f21"}
    if sort_by not in sort_fields:
        raise ValueError("sort_by 只允许 total_market_cap / float_market_cap")

    fid = sort_fields[sort_by]
    base = {
        "pz": "100", "po": "1", "np": "1", "fltt": "2", "invt": "2",
        "fid": fid, "fs": _A_SHARE_FS,
        "fields": "f12,f14,f2,f3,f6,f8,f20,f21,f100",
    }

    items = []
    total = 0
    page_size = 0
    previous_last_cap = None
    max_pages = math.ceil(top_n / 100) + 2
    pages = 0
    for pn in range(1, max_pages + 1):
        payload = _push2_json(
            "/api/qt/clist/get",
            params={**base, "pn": str(pn)},
            headers={"User-Agent": UA},
            timeout=20,
        ).get("data") or {}
        diff = payload.get("diff") or []
        if pn == 1:
            total = int(payload.get("total") or 0)
            if not diff:
                raise RuntimeError("东财市值榜第一页为空，不能建立全市场股票池")
            page_size = len(diff)
        if not diff:
            break

        page_caps = [_num(row.get(fid)) for row in diff]
        if any(value is None or value <= 0 for value in page_caps):
            raise RuntimeError(f"东财市值榜第 {pn} 页存在缺失或非正市值，不能确认排名")
        if any(page_caps[i] < page_caps[i + 1] for i in range(len(page_caps) - 1)):
            raise RuntimeError(f"东财市值榜第 {pn} 页未按 {fid} 降序返回")
        if previous_last_cap is not None and page_caps[0] > previous_last_cap:
            raise RuntimeError(f"东财市值榜第 {pn} 页与上一页排序不连续")
        previous_last_cap = page_caps[-1]

        items.extend(diff)
        pages = pn
        if len(items) >= top_n or len(diff) < page_size:
            break

    selected = items[:top_n]
    rows = []
    seen = set()
    for index, item in enumerate(selected, 1):
        code = str(item.get("f12") or "").strip()
        name = str(item.get("f14") or "").strip()
        if len(code) != 6 or not code.isdigit() or not name:
            raise RuntimeError(f"东财市值榜第 {index} 行代码或名称缺失")
        if code in seen:
            raise RuntimeError(f"东财市值榜出现重复代码 {code}")
        seen.add(code)
        total_cap = _num(item.get("f20"))
        float_cap = _num(item.get("f21"))
        if total_cap is None or total_cap <= 0:
            raise RuntimeError(f"东财市值榜 {code} 缺少有效总市值")
        rows.append({
            "rank": index,
            "code": code,
            "market": _market(code),
            "name": name,
            "price": _num(item.get("f2")),
            "change_pct": _num(item.get("f3")),
            "turnover_amount": _num(item.get("f6")),
            "turnover_rate_pct": _num(item.get("f8")),
            "total_market_cap": total_cap,
            "float_market_cap": float_cap,
            "industry": str(item.get("f100") or ""),
        })

    expected = min(top_n, total) if total else None
    return {
        "sort_by": sort_by,
        "total": max(total, len(rows)),
        "returned": len(rows),
        "expected": expected,
        "pages": pages,
        "rows": rows,
    }
