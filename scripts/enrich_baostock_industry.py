#!/usr/bin/env python3
"""Batch-enrich the top liquid watchlist with Baostock CSRC industry labels."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DATA_SCRIPTS = ROOT / ".agents" / "skills" / "data-access" / "scripts"
sys.path.insert(0, str(DATA_SCRIPTS))

from common import bs_code, bs_paging_error, quiet_stdout, save_raw  # noqa: E402


def _read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    if "industry_csrc" not in fields:
        fields.append("industry_csrc")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--top-n", type=int, default=60)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    watch_path = run_dir / "liquidity_watch_top200.csv"
    watchlist = _read_rows(watch_path)[:args.top_n]
    requested = []
    errors = []
    result_rows = []

    try:
        import baostock as bs
        with quiet_stdout():
            login = bs.login()
        if login.error_code != "0":
            raise RuntimeError(f"baostock login failed {login.error_code}: {login.error_msg}")
        try:
            for stock in watchlist:
                code = str(stock.get("code") or "").zfill(6)
                market = str(stock.get("market") or "").upper()
                if market not in ("SH", "SZ") or len(code) != 6 or not code.isdigit():
                    errors.append({"code": code, "reason": f"unsupported market/code {market}/{code}"})
                    continue
                requested.append(code)
                try:
                    with quiet_stdout():
                        rs = bs.query_stock_industry(code=bs_code(code, market))
                        if rs.error_code != "0":
                            raise RuntimeError(f"{rs.error_code} {rs.error_msg}")
                        rows = []
                        while rs.next():
                            rows.append(dict(zip(rs.fields, rs.get_row_data())))
                    paging_error = bs_paging_error(rs)
                    if paging_error:
                        raise RuntimeError(f"paging error: {paging_error}")
                    if not rows:
                        raise RuntimeError("query_stock_industry returned no rows")
                    latest = sorted(rows, key=lambda row: str(row.get("updateDate") or ""))[-1]
                    result_rows.append({
                        "code": code,
                        "market": market,
                        "industry_csrc": str(latest.get("industry") or ""),
                        "industry_classification": str(latest.get("industryClassification") or ""),
                        "update_date": str(latest.get("updateDate") or ""),
                    })
                except Exception as exc:
                    errors.append({"code": code, "reason": f"{type(exc).__name__}: {str(exc)[:180]}"})
        finally:
            with quiet_stdout():
                bs.logout()
    except Exception as exc:
        errors.append({"code": "*", "reason": f"{type(exc).__name__}: {str(exc)[:240]}"})

    mapping = {row["code"]: row for row in result_rows}
    for csv_path in (run_dir / "universe_top2000_by_market_cap.csv", watch_path):
        if not csv_path.exists():
            continue
        rows = _read_rows(csv_path)
        for row in rows:
            code = str(row.get("code") or "").zfill(6)
            if code in mapping:
                row["industry_csrc"] = mapping[code]["industry_csrc"]
        _write_rows(csv_path, rows)

    payload = {
        "script": "baostock_industry_batch",
        "status": "ok" if not errors and result_rows else ("partial" if result_rows else "failed"),
        "fetched_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "requested": len(watchlist),
        "queried": len(requested),
        "returned": len(result_rows),
        "errors": errors,
        "rows": result_rows,
        "note": "当前证监会行业分类；不是历史行业归属回溯，不用于历史回测。",
    }
    raw_ref = save_raw(
        run_dir, "baostock", "query_stock_industry_batch",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        "json", kind="extracted",
    )["raw_ref"]
    payload["raw_ref"] = raw_ref
    fetch_dir = run_dir / "fetch"
    fetch_dir.mkdir(parents=True, exist_ok=True)
    (fetch_dir / "baostock_industry.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    manifest_path = run_dir / "snapshot_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["industry_csrc_requested"] = len(watchlist)
        manifest["industry_csrc_returned"] = len(result_rows)
        manifest["industry_csrc_status"] = payload["status"]
        manifest["industry_csrc_errors"] = len(errors)
        manifest["industry_csrc_raw_ref"] = raw_ref
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: v for k, v in payload.items() if k not in ("rows", "errors")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
