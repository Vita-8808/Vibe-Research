"""Audit all model observations against later sessions without affecting selection."""

import argparse
import json
from math import isfinite
from pathlib import Path


def audit(report, sessions, cost_bps):
    if not isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("invalid round-trip cost")
    dates = [d["date"] for d in sessions]
    if len(dates) != 3 or [report["date"], *dates] != sorted(set([report["date"], *dates])):
        raise ValueError("need the next three distinct trading days")
    rows = []
    seen = set()
    for signal in report["candidates"]:
        key = signal["model"], signal["code"]
        if not signal["research_only"] or key in seen:
            continue
        seen.add(key)
        result = dict(model=key[0], code=key[1], date=report["date"], score=signal["score"])
        rows.append(result)
        bars = [s["bars"].get(key[1]) for s in sessions]
        if any(
            not b
            or not all(
                type(b.get(k)) in (int, float) and isfinite(b[k]) and b[k] > 0
                for k in ("open", "high", "low", "close")
            )
            or not b["low"] <= min(b["open"], b["close"]) <= max(b["open"], b["close"]) <= b["high"]
            for b in bars
        ):
            result["status"] = "缺行情"
            continue
        if bars[0].get("can_enter") is not True or bars[0]["high"] == bars[0]["low"]:
            result["status"] = "开盘成交未确认"
            continue
        entry = bars[0]["open"]
        result["day1_mark"] = bars[0]["close"] / entry - 1
        peak = entry
        drawdown = 0
        for b in bars:
            # Conservative daily-bar bound: intraday high before low.
            peak = max(peak, b["high"])
            drawdown = min(drawdown, b["low"] / peak - 1)
        result["drawdown_bound"] = drawdown
        if bars[-1].get("can_exit") is not True:
            result["status"] = "第三日退出未确认"
            continue
        result.update(status="模拟", net_day3=bars[-1]["close"] / entry - 1 - cost_bps / 10000)
    return dict(
        dates=dates,
        cost_bps=cost_bps,
        rows=rows,
        signals=len(rows),
        simulated=sum("net_day3" in row for row in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("sessions", type=Path)
    parser.add_argument("--cost-bps", required=True, type=float)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(
                json.loads(args.report.read_text(encoding="utf8")),
                json.loads(args.sessions.read_text(encoding="utf8")),
                args.cost_bps,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
