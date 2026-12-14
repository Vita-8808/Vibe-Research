#!/usr/bin/env python3
"""Fetch 320-bar daily Tencent qfq K-lines for the most liquid eligible A-share names."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FETCH = ROOT / ".agents" / "skills" / "data-access" / "scripts" / "fetch_endpoint.py"


def _read_watchlist(path: Path, top_n: int) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[:top_n]


def _extract_rows(out_dir: Path, envelope: dict) -> list[dict]:
    refs = (envelope.get("extra") or {}).get("raw_files") or []
    extracted = next((ref for ref in refs if Path(str(ref)).name.startswith("extracted_")), None)
    if not extracted:
        matches = sorted((out_dir / "raw").glob("extracted_*.json"))
        extracted = str(matches[-1].relative_to(out_dir)) if matches else None
    if not extracted:
        return []
    payload = json.loads((out_dir / extracted).read_text(encoding="utf-8"))
    return payload.get("rows") or []


def _fetch_one(row: dict, run_dir: Path, timeout: int) -> dict:
    code = str(row.get("code") or "").strip().zfill(6)
    market = str(row.get("market") or "").upper()
    prefix = {"SH": "sh", "SZ": "sz"}.get(market)
    if not prefix or len(code) != 6 or not code.isdigit():
        return {"code": code, "status": "skipped", "reason": f"unsupported market/code: {market}/{code}"}

    symbol = prefix + code
    out_dir = run_dir / "klines" / code
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(FETCH), "--endpoint", "tx_kline",
        "--symbol", symbol, "--out-dir", str(out_dir),
    ]
    try:
        proc = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"code": code, "name": row.get("name"), "status": "failed", "reason": f"timeout after {timeout}s"}

    envelope_path = out_dir / "fetch" / "tx_kline.json"
    if not envelope_path.exists():
        detail = (proc.stderr or proc.stdout or "no envelope").strip()[-500:]
        return {"code": code, "name": row.get("name"), "status": "failed", "reason": detail}

    try:
        envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
        status = envelope.get("status")
        if proc.returncode != 0 or status not in ("ok", "partial"):
            reason = (envelope.get("reason") or envelope.get("extra", {}).get("traceback_tail")
                      or proc.stderr or proc.stdout or f"fetch status={status}")
            return {"code": code, "name": row.get("name"), "status": "failed", "reason": str(reason)[-500:]}
        rows = _extract_rows(out_dir, envelope)
        if len(rows) < 60:
            return {"code": code, "name": row.get("name"), "status": "failed",
                    "reason": f"history too short: {len(rows)} bars"}
        last_date = str(rows[-1].get("date") or "")[:10]
        return {
            "code": code, "name": row.get("name"), "market": market,
            "status": "ok", "bars": len(rows), "last_date": last_date,
            "adjust": (envelope.get("extra") or {}).get("adjust"),
            "out_dir": str(out_dir.relative_to(run_dir)),
        }
    except Exception as exc:
        return {"code": code, "name": row.get("name"), "status": "failed",
                "reason": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    watchlist = _read_watchlist(run_dir / "liquidity_watch_top200.csv", args.top_n)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_fetch_one, row, run_dir, args.timeout) for row in watchlist]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            item = results[-1]
            print(f"{item['status']:7s} {item.get('code','')} {item.get('bars','')} {item.get('reason','')[:100]}", flush=True)

    results.sort(key=lambda item: item.get("code", ""))
    summary = {
        "requested": len(watchlist),
        "succeeded": sum(item["status"] == "ok" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
        "skipped": sum(item["status"] == "skipped" for item in results),
        "results": results,
        "note": "腾讯日线默认前复权，最多取最近320根；北交所不在本轮候选池。",
    }
    target = run_dir / "klines" / "fetch_summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
