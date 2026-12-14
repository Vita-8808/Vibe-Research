#!/usr/bin/env python3
"""Exploratory 1/2/3-day event study for the current liquid A-share sample.

Signals use information available at the signal-day close; entry is next-day open.
The current top-60 universe is not point-in-time for earlier 2026 dates, so results
are explicitly exploratory and must not be presented as an unbiased full-market backtest.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from score_ashare_candidates import limit_pct, load_history


ROUND_TRIP_COST = 0.002
HOLD_DAYS = (1, 2, 3)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _signal_frame(rows: list[dict], as_of: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty or "date" not in frame:
        return pd.DataFrame()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    frame = frame[frame["date"] <= pd.Timestamp(as_of)].sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        if col not in frame:
            return pd.DataFrame()
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(drop=True)
    frame = frame[(frame[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
    if len(frame) < 60:
        return pd.DataFrame()

    close = frame["close"]
    high = frame["high"]
    volume = frame["volume"]
    ma5 = close.rolling(5).mean()
    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, pd.NA)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask(loss == 0, 100.0)

    frame["ma5"] = ma5
    frame["ma10"] = ma10
    frame["ma20"] = ma20
    frame["ma20_slope"] = ma20 / ma20.shift(5) - 1
    frame["ret1"] = close.pct_change()
    frame["ret5"] = close / close.shift(5) - 1
    frame["ret20"] = close / close.shift(20) - 1
    frame["rsi14"] = rsi
    frame["prior20_high"] = high.shift(1).rolling(20).max()
    frame["volume_ratio_5d"] = volume / volume.shift(1).rolling(5).mean()
    frame["breakout"] = close / frame["prior20_high"] - 1
    return frame


def _passes(row: pd.Series, code: str, market: str) -> bool:
    vals = [row.get(k) for k in ("ma5", "ma10", "ma20", "ma20_slope", "ret1", "ret5", "ret20", "rsi14", "breakout", "volume_ratio_5d")]
    if any(pd.isna(v) for v in vals):
        return False
    close = float(row["close"])
    trend = close > row["ma20"] and row["ma5"] > row["ma10"] > row["ma20"] and row["ma20_slope"] > 0
    momentum = 0.02 <= row["ret5"] <= 0.12 and 0.03 <= row["ret20"] <= 0.20
    volume = 1.2 <= row["volume_ratio_5d"] <= 3.5
    rsi = 50 <= row["rsi14"] <= 75
    breakout = row["breakout"] >= -0.02
    not_near_limit = abs(row["ret1"] * 100) < limit_pct(code, market) - 0.2
    return bool(trend and momentum and volume and rsi and breakout and not_near_limit)


def _summarize(trades: list[dict], horizon: int) -> dict:
    sample = [t for t in trades if t["hold_days"] == horizon]
    returns = [float(t["net_return_pct"]) for t in sample]
    wins = [r for r in returns if r > 0]
    losses = [r for r in returns if r < 0]
    positive_sum = sum(wins)
    negative_sum = abs(sum(losses))
    return {
        "hold_days": horizon,
        "trade_count": len(sample),
        "win_rate_pct": round(100 * len(wins) / len(sample), 2) if sample else None,
        "mean_net_return_pct": round(sum(returns) / len(returns), 3) if returns else None,
        "median_net_return_pct": round(float(pd.Series(returns).median()), 3) if returns else None,
        "profit_factor": round(positive_sum / negative_sum, 3) if negative_sum > 0 else (None if not positive_sum else "inf"),
        "best_net_return_pct": round(max(returns), 3) if returns else None,
        "worst_net_return_pct": round(min(returns), 3) if returns else None,
    }


def run_event_study(run_dir: Path, start_date: str, as_of: str) -> tuple[list[dict], dict]:
    with (run_dir / "liquidity_watch_top200.csv").open(encoding="utf-8-sig", newline="") as handle:
        watchlist = {str(row["code"]).zfill(6): row for row in csv.DictReader(handle)}
    fetch_summary = read_json(run_dir / "klines" / "fetch_summary.json")
    requested = [x for x in (fetch_summary.get("results") or []) if x.get("status") == "ok"]

    all_trades = []
    failures = []
    valid_kline_count = 0
    signal_counts = {h: 0 for h in HOLD_DAYS}
    skipped_limit = {h: 0 for h in HOLD_DAYS}
    for item in requested:
        code = str(item.get("code") or "").zfill(6)
        stock = watchlist.get(code)
        if not stock:
            continue
        market = str(stock.get("market") or "")
        rows = load_history(run_dir, code)
        frame = _signal_frame(rows, as_of)
        if frame.empty or frame.iloc[-1]["date"].strftime("%Y-%m-%d") != as_of:
            failures.append({"code": code, "name": stock.get("name"), "reason": "insufficient, invalid or stale daily bars"})
            continue
        valid_kline_count += 1
        frame = frame[frame["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)
        if len(frame) < 5:
            continue

        for horizon in HOLD_DAYS:
            i = 0
            while i < len(frame) - horizon:
                signal = frame.iloc[i]
                signal_date = signal["date"].strftime("%Y-%m-%d")
                if signal_date < start_date or not _passes(signal, code, market):
                    i += 1
                    continue
                signal_counts[horizon] += 1
                entry_i = i + 1
                exit_i = i + horizon
                entry = frame.iloc[entry_i]
                exit_row = frame.iloc[exit_i]
                previous_close = float(signal["close"])
                entry_open = float(entry["open"])
                if entry_open <= 0 or previous_close <= 0:
                    i += 1
                    continue
                entry_gap_pct = (entry_open / previous_close - 1) * 100
                if entry_gap_pct >= limit_pct(code, market) - 0.2:
                    skipped_limit[horizon] += 1
                    i += 1
                    continue
                exit_close = float(exit_row["close"])
                gross = exit_close / entry_open - 1
                net = gross - ROUND_TRIP_COST
                exit_day_change = float(exit_row["ret1"]) * 100 if pd.notna(exit_row["ret1"]) else None
                all_trades.append({
                    "code": code,
                    "name": stock.get("name"),
                    "market": market,
                    "signal_date": signal_date,
                    "entry_date": entry["date"].strftime("%Y-%m-%d"),
                    "exit_date": exit_row["date"].strftime("%Y-%m-%d"),
                    "hold_days": horizon,
                    "signal_close": round(previous_close, 4),
                    "entry_open": round(entry_open, 4),
                    "exit_close": round(exit_close, 4),
                    "entry_gap_pct": round(entry_gap_pct, 3),
                    "gross_return_pct": round(gross * 100, 3),
                    "net_return_pct": round(net * 100, 3),
                    "signal_ret5_pct": round(float(signal["ret5"]) * 100, 3),
                    "signal_ret20_pct": round(float(signal["ret20"]) * 100, 3),
                    "signal_volume_ratio_5d": round(float(signal["volume_ratio_5d"]), 3),
                    "signal_rsi14": round(float(signal["rsi14"]), 2),
                    "exit_near_limit_down": bool(exit_day_change is not None and exit_day_change <= -limit_pct(code, market) + 0.2),
                })
                # The next signal may occur on the exit-day close; it enters at the following day's open.
                i = exit_i

    summaries = [_summarize(all_trades, h) for h in HOLD_DAYS]
    report = {
        "data_date": as_of,
        "sample_start": start_date,
        "sample_end": as_of,
        "sample_universe": "当前快照流动性观察池前200中，本轮实际取得K线的前60只",
        "klines_requested": len(fetch_summary.get("results") or []),
        "klines_fetch_succeeded": int(fetch_summary.get("succeeded") or 0),
        "klines_used_and_date_matched": valid_kline_count,
        "signal_counts_before_entry_filter": signal_counts,
        "skipped_next_open_near_limit_up": skipped_limit,
        "summaries": summaries,
        "transaction_cost_assumption_round_trip_pct": ROUND_TRIP_COST * 100,
        "historical_liquidity_filters": "历史成交额和换手率字段不可用，未应用历史成交额/换手率过滤；仅对当前观察池做了当日流动性筛选。",
        "industry_factor": "未纳入：历史个股行业映射与板块收益数据不完整。",
        "execution_assumption": "信号在 T 日收盘后计算，T+1 开盘价入场，持有 1/2/3 个交易日后在对应日收盘价退出；不按 T 日收盘价成交。",
        "lookahead_control": "每个信号只使用该信号日及之前的K线；此前20日高点和前5日均量均排除当前日；入场使用下一交易日开盘价。",
        "bias_warning": "严重限制：股票样本是以当前时点的市值/成交额筛出的前60只，再回看2026年历史，存在幸存者偏差和当前成分选择偏差。这不是无偏的全市场策略回测，不能据此宣称策略有效。",
        "other_limits": "不含止损/止盈、涨跌停封单成交模拟、组合仓位约束、历史行业因子和历史换手率/成交额过滤；0.2%往返成本是研究假设，不是用户券商的实测费率。",
        "data_failures": failures,
    }
    return all_trades, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--start-date", default="2026-01-01")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    manifest = read_json(run_dir / "snapshot_manifest.json")
    as_of = manifest["data_date"]
    trades, report = run_event_study(run_dir, args.start_date, as_of)

    fields = list(trades[0].keys()) if trades else [
        "code", "name", "signal_date", "entry_date", "exit_date", "hold_days",
        "gross_return_pct", "net_return_pct",
    ]
    with (run_dir / "event_study_trades.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(trades)

    (run_dir / "event_study_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        f"# 1–3日超短线探索性事件研究 {as_of}", "",
        f"- 样本区间：{args.start_date} 至 {as_of}",
        f"- 样本股票：当前流动性观察池中成功取得且日期匹配的日线 {report['klines_used_and_date_matched']} 只",
        f"- 假设往返成本：{report['transaction_cost_assumption_round_trip_pct']}%",
        "", "|持有天数|交易数|胜率|平均净收益|中位净收益|盈利因子|", "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["summaries"]:
        lines.append(
            f"|{row['hold_days']}|{row['trade_count']}|{row['win_rate_pct']}%|"
            f"{row['mean_net_return_pct']}%|{row['median_net_return_pct']}%|{row['profit_factor']}|"
        )
    lines += ["", "## 方法与限制", report["execution_assumption"], report["lookahead_control"], report["historical_liquidity_filters"], report["bias_warning"], report["other_limits"]]
    (run_dir / "event_study_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"summaries": report["summaries"], "trade_rows": len(trades), "bias_warning": report["bias_warning"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
