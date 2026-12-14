#!/usr/bin/env python3
"""Export the daily top-2000 A-share market-cap snapshot and a conservative liquidity watchlist."""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path


FIELDS = [
    "rank", "code", "market", "name", "total_market_cap", "float_market_cap",
    "price", "change_pct", "turnover_amount", "turnover_rate_pct", "industry",
]


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SystemExit(f"缺少取数文件：{path}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"取数文件格式不正确：{path}")
    return value


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _limit_pct(row: dict) -> float:
    code = str(row.get("code") or "").zfill(6)
    if row.get("market") == "BJ":
        return 30.0
    if code.startswith(("300", "301", "688", "689")):
        return 20.0
    return 10.0


def _exclusion_reasons(row: dict) -> list[str]:
    name = str(row.get("name") or "").upper()
    market = str(row.get("market") or "")
    price = row.get("price")
    change = row.get("change_pct")
    turnover = row.get("turnover_amount")
    turnover_rate = row.get("turnover_rate_pct")
    reasons = []
    if "ST" in name or "退" in name:
        reasons.append("ST或退市风险标记")
    if market == "BJ":
        reasons.append("北交所波动限制较宽")
    if price is None or float(price) < 2:
        reasons.append("股价低于2元或缺失")
    if turnover is None or float(turnover) < 100_000_000:
        reasons.append("成交额低于1亿元或缺失")
    if turnover_rate is None or float(turnover_rate) > 20:
        reasons.append("换手率超过20%或缺失")
    if change is None or abs(float(change)) >= _limit_pct(row) - 0.2:
        reasons.append("当日接近涨跌停或涨跌幅缺失")
    return reasons


def _market_summary(run_dir: Path) -> dict:
    path = run_dir / "fetch" / "em_market_breadth.json"
    if not path.exists():
        return {}
    envelope = read_json(path)
    totals = {"up": 0, "down": 0, "flat": 0, "amount": 0.0}
    seen = {"up": 0, "down": 0, "flat": 0, "amount": 0}
    for evidence in envelope.get("evidence") or []:
        field = evidence.get("field")
        key = {
            "market_up_count": "up",
            "market_down_count": "down",
            "market_flat_count": "flat",
            "market_turnover_amount": "amount",
        }.get(field)
        if key and isinstance(evidence.get("value"), (int, float)):
            totals[key] += evidence["value"]
            seen[key] += 1
    result = {
        "date": (envelope.get("extra") or {}).get("date"),
        "up": int(totals["up"]) if seen["up"] else None,
        "down": int(totals["down"]) if seen["down"] else None,
        "flat": int(totals["flat"]) if seen["flat"] else None,
        "turnover_amount_yuan": round(totals["amount"], 2) if seen["amount"] else None,
    }
    if result["up"] is not None and result["down"] is not None:
        result["up_down_ratio"] = round(result["up"] / max(result["down"], 1), 3)
    return result


def _turnover_industry_map(run_dir: Path) -> dict[str, str]:
    path = run_dir / "fetch" / "em_turnover_rank.json"
    if not path.exists():
        return {}
    envelope = read_json(path)
    mapping = {}
    for evidence in envelope.get("evidence") or []:
        if evidence.get("field") != "turnover_rank":
            continue
        record_key = str(evidence.get("record_key") or "")
        code = record_key.split("|")[-1]
        note = str(evidence.get("note") or "")
        match = re.search(r"·(.+?);成交额榜", note)
        if len(code) == 6 and code.isdigit() and match:
            mapping[code] = match.group(1).strip()
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    envelope = read_json(run_dir / "fetch" / "em_market_cap_rank.json")
    extra = envelope.get("extra") or {}
    rows = extra.get("rows") or []
    if envelope.get("status") not in ("ok", "partial") or not rows:
        raise SystemExit("市值排名端点失败或没有返回股票行")

    captured_at = envelope.get("fetched_at") or ""
    data_date = captured_at[:10] if len(captured_at) >= 10 else datetime.now().strftime("%Y-%m-%d")
    universe_rows = sorted(rows, key=lambda row: int(row.get("rank") or 0))
    turnover_industry = _turnover_industry_map(run_dir)
    industry_enrichment_count = 0
    for row in universe_rows:
        code = str(row.get("code") or "").zfill(6)
        if not row.get("industry") and code in turnover_industry:
            row["industry"] = turnover_industry[code]
            industry_enrichment_count += 1
    write_csv(run_dir / "universe_top2000_by_market_cap.csv", universe_rows, FIELDS)

    eligible = []
    excluded_counts = {}
    for row in universe_rows:
        reasons = _exclusion_reasons(row)
        if reasons:
            for reason in reasons:
                excluded_counts[reason] = excluded_counts.get(reason, 0) + 1
        else:
            eligible.append(row)

    liquid = sorted(
        eligible,
        key=lambda row: float(row.get("turnover_amount") or 0),
        reverse=True,
    )[:200]
    liquid = [dict(row) for row in liquid]
    for index, row in enumerate(liquid, 1):
        row["liquidity_rank"] = index
    write_csv(run_dir / "liquidity_watch_top200.csv", liquid, ["liquidity_rank", *FIELDS[1:]])

    expected = extra.get("expected")
    returned = extra.get("returned", len(rows))
    source_used = extra.get("source_used") or envelope.get("primary_source")
    complete = envelope.get("status") in ("ok", "partial") and (expected is None or returned >= expected)
    source_quality = "primary" if source_used == "eastmoney" else "fallback_partial"
    industry = read_json(run_dir / "fetch" / "em_industry_comparison.json") if (run_dir / "fetch" / "em_industry_comparison.json").exists() else {}
    industry_top = ((industry.get("extra") or {}).get("top") or [])[:5]
    industry_available_count = sum(bool(row.get("industry")) for row in universe_rows)
    industry_factor_available = bool(industry_available_count and (industry.get("evidence") or []))
    if source_quality == "fallback_partial":
        source_coverage_note = f"本次市值排名使用新浪 hs_a 备用源；新浪返回的股票总数与东财口径可能不同。已从东财成交额前100榜补充 {industry_enrichment_count} 只行业标签，其余股票仍可能缺行业信息；2000行完整仅表示在新浪返回列表中取得前2000，不等同于东财全市场口径。"
    else:
        source_coverage_note = "本次市值排名使用东财主源；行业字段仍以行业比较端点是否成功为准。"
    breadth = _market_summary(run_dir)
    ths = read_json(run_dir / "fetch" / "ths_hot_reason.json") if (run_dir / "fetch" / "ths_hot_reason.json").exists() else {}
    ths_count = next((e.get("value") for e in ths.get("evidence") or [] if e.get("field") == "strong_stock_count"), None)

    manifest = {
        "data_date": data_date,
        "captured_at": captured_at,
        "status": envelope.get("status"),
        "complete": complete,
        "universe_definition": "沪深京 A 股按总市值降序的当日快照",
        "market_total": extra.get("total"),
        "expected": expected,
        "returned": returned,
        "pages": extra.get("pages"),
        "sort_by": extra.get("sort_by"),
        "source_used": source_used,
        "source_quality": source_quality,
        "source_coverage_note": source_coverage_note,
        "industry_available_count": industry_available_count,
        "industry_enrichment_from_eastmoney_turnover_top100": industry_enrichment_count,
        "industry_factor_available": industry_factor_available,
        "industry_endpoint_status": industry.get("status") if industry else "missing",
        "watchlist_definition": "总市值前2000中，剔除ST/退市标记、北交所、股价低于2元、成交额低于1亿元、换手率高于20%、接近涨跌停的股票后，按成交额排序前200",
        "watchlist_returned": len(liquid),
        "watchlist_excluded_counts": excluded_counts,
        "market_breadth": breadth,
        "industry_top5": industry_top,
        "ths_strong_stock_count": ths_count,
        "files": ["universe_top2000_by_market_cap.csv", "liquidity_watch_top200.csv"],
        "important_limit": "这是当前时点的市值排名快照，不是历史逐日成分名单；不能用它直接回填2026年初的股票池或声称消除了幸存者偏差。观察池不是买入信号。",
    }
    (run_dir / "snapshot_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = [
        f"# A股每日股票池快照 {data_date}",
        "",
        f"- 抓取时间：{captured_at}",
        f"- 市值前2000：{returned}/{expected or '未知'}，来源：{manifest['source_used']}（{source_quality}）",
        f"- 过滤后流动性观察池：{len(liquid)}只（非买入信号）",
        f"- 个股行业字段：{industry_available_count}/2000；行业因子可用：{industry_factor_available}",
        f"- 数据覆盖说明：{source_coverage_note}",
    ]
    if breadth:
        summary += [
            f"- 全市场上涨/下跌/平盘：{breadth.get('up')} / {breadth.get('down')} / {breadth.get('flat')}",
            f"- 沪深京成交额合计：{(breadth.get('turnover_amount_yuan') or 0) / 1e12:.3f} 万亿元",
        ]
    if industry_top:
        summary += ["", "## 行业涨幅前五"]
        summary += [f"- {x.get('name')}：{x.get('change_pct')}%，上涨 {x.get('up_count')} 只 / 下跌 {x.get('down_count')} 只" for x in industry_top]
    summary += ["", "## 数据限制", f"- {manifest['important_limit']}"]
    (run_dir / "daily_market_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False))
    if not complete:
        raise SystemExit("市值排名不完整：CSV 已导出，但本次不能作为完整股票池样本")


if __name__ == "__main__":
    main()
