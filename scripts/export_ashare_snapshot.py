#!/usr/bin/env python3
"""Export the daily top-2000 A-share market-cap snapshot into phone-friendly CSV files."""
from __future__ import annotations

import argparse
import csv
import json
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
    write_csv(run_dir / "universe_top2000_by_market_cap.csv", universe_rows, FIELDS)

    liquid = sorted(
        universe_rows,
        key=lambda row: float(row.get("turnover_amount") or 0),
        reverse=True,
    )
    liquid = liquid[:200]
    for index, row in enumerate(liquid, 1):
        row["liquidity_rank"] = index
    write_csv(run_dir / "liquidity_watch_top200.csv", liquid, ["liquidity_rank", *FIELDS[1:]])

    expected = extra.get("expected")
    returned = extra.get("returned", len(rows))
    complete = envelope.get("status") == "ok" and (expected is None or returned >= expected)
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
        "files": ["universe_top2000_by_market_cap.csv", "liquidity_watch_top200.csv"],
        "important_limit": "这是当前时点的市值排名快照，不是历史逐日成分名单；不能用它直接回填 2026 年初的股票池或声称消除了幸存者偏差。",
    }
    (run_dir / "snapshot_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False))
    if not complete:
        raise SystemExit("市值排名不完整：CSV 已导出，但本次不能作为完整股票池样本")


if __name__ == "__main__":
    main()
