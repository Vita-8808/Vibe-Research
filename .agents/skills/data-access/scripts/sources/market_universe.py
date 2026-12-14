"""Point-in-time A-share market-cap universe from Eastmoney, with Sina fallback."""
from __future__ import annotations

import math
import time

from sources.eastmoney import _A_SHARE_FS, _push2_json, UA
from sources.sina import _sina_list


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


def _eastmoney_rank(top_n: int, sort_by: str) -> dict:
    fid = {"total_market_cap": "f20", "float_market_cap": "f21"}[sort_by]
    base = {
        "pz": "100", "po": "1", "np": "1", "fltt": "2", "invt": "2",
        "fid": fid, "fs": _A_SHARE_FS,
        "fields": "f12,f14,f2,f3,f6,f8,f20,f21,f100",
    }
    items = []
    total = 0
    page_size = 0
    previous_last_cap = None
    pages = 0
    max_pages = math.ceil(top_n / 100) + 2
    for pn in range(1, max_pages + 1):
        payload = None
        last_error = None
        for attempt in range(3):
            try:
                payload = _push2_json(
                    "/api/qt/clist/get",
                    params={**base, "pn": str(pn)},
                    headers={"User-Agent": UA},
                    timeout=20,
                )
                break
            except Exception as exc:
                last_error = exc
                message = str(exc)
                transient = any(token in message for token in ("HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "ConnectionError", "Timeout"))
                if not transient or attempt == 2:
                    break
                time.sleep(1 + attempt * 2)
        if payload is None:
            raise RuntimeError(f"东财市值榜第 {pn} 页失败：{type(last_error).__name__}: {last_error}")
        data = payload.get("data") or {}
        diff = data.get("diff") or []
        if pn == 1:
            total = int(data.get("total") or 0)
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

    return _normalise_rows(items[:top_n], total, top_n, pages, "eastmoney", sort_by, eastmoney=True)


def _sina_rank(top_n: int, sort_by: str) -> dict:
    sort_field = {"total_market_cap": "mktcap", "float_market_cap": "nmc"}[sort_by]
    page_size = 100
    items = []
    total = None
    previous_last_cap = None
    pages = 0
    for pn in range(1, math.ceil(top_n / page_size) + 1):
        page = _sina_list(
            "Market_Center.getHQNodeData",
            {"page": pn, "num": page_size, "sort": sort_field, "asc": 0,
             "node": "hs_a", "symbol": "", "_s_r_a": "page"},
        )
        if pn == 1 and not page:
            raise RuntimeError("新浪市值榜第一页为空")
        if not page:
            break
        caps = [_num(row.get(sort_field)) for row in page]
        if any(value is None or value <= 0 for value in caps):
            raise RuntimeError(f"新浪市值榜第 {pn} 页存在缺失或非正市值")
        if any(caps[i] < caps[i + 1] for i in range(len(caps) - 1)):
            raise RuntimeError(f"新浪市值榜第 {pn} 页未按 {sort_field} 降序返回")
        if previous_last_cap is not None and caps[0] > previous_last_cap:
            raise RuntimeError(f"新浪市值榜第 {pn} 页与上一页排序不连续")
        previous_last_cap = caps[-1]
        items.extend(page)
        pages = pn
        if len(page) < page_size or len(items) >= top_n:
            break

    try:
        from sources.sina import _SINA_JSON, _SINA_HDR
        from sources._http import http_get
        total = int(str(http_get(
            _SINA_JSON + "Market_Center.getHQNodeStockCount",
            params={"node": "hs_a"}, headers=_SINA_HDR, timeout=10, ext="json",
        ).text).strip().strip('"'))
    except (TypeError, ValueError, OSError, RuntimeError):
        total = None

    return _normalise_rows(items[:top_n], total or 0, top_n, pages, "sina", sort_by, eastmoney=False)


def _normalise_rows(items: list, total: int, top_n: int, pages: int, source: str, sort_by: str, *, eastmoney: bool) -> dict:
    rows = []
    seen = set()
    for index, item in enumerate(items, 1):
        code = str(item.get("f12") if eastmoney else item.get("code") or "").strip()
        name = str(item.get("f14") if eastmoney else item.get("name") or "").strip()
        if len(code) != 6 or not code.isdigit() or not name:
            raise RuntimeError(f"{source} 市值榜第 {index} 行代码或名称缺失")
        if code in seen:
            raise RuntimeError(f"{source} 市值榜出现重复代码 {code}")
        seen.add(code)

        total_raw = item.get("f20") if eastmoney else item.get("mktcap")
        float_raw = item.get("f21") if eastmoney else item.get("nmc")
        multiplier = 1.0 if eastmoney else 1e4  # 新浪 mktcap/nmc 单位为万元，东财为元
        total_cap = _num(total_raw)
        float_cap = _num(float_raw)
        total_cap = total_cap * multiplier if total_cap is not None else None
        float_cap = float_cap * multiplier if float_cap is not None else None
        if total_cap is None or total_cap <= 0:
            raise RuntimeError(f"{source} 市值榜 {code} 缺少有效总市值")

        rows.append({
            "rank": index,
            "code": code,
            "market": _market(code),
            "name": name,
            "price": _num(item.get("f2") if eastmoney else item.get("trade")),
            "change_pct": _num(item.get("f3") if eastmoney else item.get("changepercent")),
            "turnover_amount": _num(item.get("f6") if eastmoney else item.get("amount")),
            "turnover_rate_pct": _num(item.get("f8") if eastmoney else item.get("turnoverratio")),
            "total_market_cap": total_cap,
            "float_market_cap": float_cap,
            "industry": str(item.get("f100") or "") if eastmoney else "",
        })

    expected = min(top_n, total) if total else top_n
    return {
        "sort_by": sort_by,
        "source_used": source,
        "total": max(total, len(rows)),
        "returned": len(rows),
        "expected": expected,
        "pages": pages,
        "rows": rows,
    }


def market_cap_rank(top_n: int = 2000, sort_by: str = "total_market_cap") -> dict:
    """沪深京 A 股按总市值或流通市值降序取前 N；当前快照，不是历史成分回溯。"""
    top_n = int(top_n)
    if not 1 <= top_n <= 5000:
        raise ValueError("top_n 须在 1~5000 之间")
    if sort_by not in ("total_market_cap", "float_market_cap"):
        raise ValueError("sort_by 只允许 total_market_cap / float_market_cap")

    try:
        return _eastmoney_rank(top_n, sort_by)
    except Exception as eastmoney_error:
        try:
            return _sina_rank(top_n, sort_by)
        except Exception as sina_error:
            raise RuntimeError(
                f"东财与新浪市值榜均失败；东财={type(eastmoney_error).__name__}: {eastmoney_error}; "
                f"新浪={type(sina_error).__name__}: {sina_error}"
            ) from sina_error
