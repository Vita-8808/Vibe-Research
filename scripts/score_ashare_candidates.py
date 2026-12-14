#!/usr/bin/env python3
"""Point-in-time technical screen for the daily A-share liquidity watchlist.

All indicators use bars dated on or before the snapshot date. This is a research
watchlist only; thresholds are provisional and have not yet passed out-of-sample
backtesting.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import pandas as pd


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_history(run_dir: Path, code: str) -> list[dict]:
    base = run_dir / "klines" / code
    envelope_path = base / "fetch" / "tx_kline.json"
    if not envelope_path.exists():
        return []
    envelope = read_json(envelope_path)
    if envelope.get("status") not in ("ok", "partial"):
        return []
    refs = (envelope.get("extra") or {}).get("raw_files") or []
    extracted = next((ref for ref in refs if Path(str(ref)).name.startswith("extracted_")), None)
    if not extracted:
        matches = sorted((base / "raw").glob("extracted_*.json"))
        extracted = str(matches[-1].relative_to(base)) if matches else None
    if not extracted:
        return []
    payload = read_json(base / extracted)
    return payload.get("rows") or []


def limit_pct(code: str, market: str) -> float:
    code = str(code).zfill(6)
    if market == "BJ":
        return 30.0
    if code.startswith(("300", "301", "688", "689")):
        return 20.0
    return 10.0


def rsi14(close: pd.Series) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    last_gain = gain.iloc[-1]
    last_loss = loss.iloc[-1]
    if pd.isna(last_gain) or pd.isna(last_loss):
        return float("nan")
    if last_loss == 0:
        return 100.0
    rs = last_gain / last_loss
    return float(100 - 100 / (1 + rs))


def score_one(stock: dict, rows: list[dict], as_of: str, industry_rank: dict) -> dict | None:
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    if "date" not in frame.columns:
        return None
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    frame = frame[frame["date"] <= pd.Timestamp(as_of)].sort_values("date").drop_duplicates("date")
    for column in ("open", "high", "low", "close", "volume"):
        if column not in frame:
            return None
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close", "volume"])
    frame = frame[(frame[["open", "high", "low", "close"]] > 0).all(axis=1)]
    if len(frame) < 60 or frame.iloc[-1]["date"].strftime("%Y-%m-%d") != as_of:
        return None

    close, high, volume = frame["close"], frame["high"], frame["volume"]
    ma5 = close.rolling(5).mean()
    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()
    ret5 = close.iloc[-1] / close.iloc[-6] - 1
    ret20 = close.iloc[-1] / close.iloc[-21] - 1
    ma20_slope = ma20.iloc[-1] / ma20.iloc[-6] - 1 if pd.notna(ma20.iloc[-6]) else float("nan")
    prior20_high = high.iloc[-21:-1].max()
    breakout = close.iloc[-1] / prior20_high - 1 if prior20_high > 0 else float("nan")
    previous_volume_mean = volume.iloc[-6:-1].mean()
    volume_ratio = volume.iloc[-1] / previous_volume_mean if previous_volume_mean > 0 else float("nan")
    rsi = rsi14(close)

    code = str(stock.get("code") or "").zfill(6)
    market = str(stock.get("market") or "")
    current_change = float(stock.get("change_pct") or 0)
    turnover_rate = float(stock.get("turnover_rate_pct") or 0)
    turnover_amount = float(stock.get("turnover_amount") or 0)
    industry = str(stock.get("industry") or "")
    sector_rank = industry_rank.get(industry)
    close_last = float(close.iloc[-1])
    ma5_last, ma10_last, ma20_last = float(ma5.iloc[-1]), float(ma10.iloc[-1]), float(ma20.iloc[-1])

    checks = {
        "trend": close_last > ma20_last and ma5_last > ma10_last > ma20_last and ma20_slope > 0,
        "momentum": 0.02 <= ret5 <= 0.12 and 0.03 <= ret20 <= 0.20,
        "volume": 1.2 <= volume_ratio <= 3.5,
        "rsi": 50 <= rsi <= 75,
        "breakout": breakout >= -0.02,
        "not_near_limit": abs(current_change) < limit_pct(code, market) - 0.2,
        "liquidity": turnover_amount >= 100_000_000 and turnover_rate <= 20,
    }

    score = 0
    score += 10 if close_last > ma20_last else 0
    score += 10 if ma5_last > ma10_last > ma20_last else 0
    score += 10 if ma20_slope > 0 else 0
    score += 10 if 0.02 <= ret5 <= 0.12 else (5 if ret5 > 0 else 0)
    score += 10 if 0.03 <= ret20 <= 0.20 else (5 if ret20 > 0 else 0)
    score += 5 if breakout >= 0 else (3 if breakout >= -0.02 else 0)
    score += 15 if 1.2 <= volume_ratio <= 3.5 else (8 if 1.0 <= volume_ratio < 1.2 else 0)
    score += 10 if 50 <= rsi <= 70 else (5 if 70 < rsi <= 75 else 0)
    score += 10 if sector_rank is not None and sector_rank <= 10 else 0
    score += 10 if turnover_amount >= 1_000_000_000 else (7 if turnover_amount >= 500_000_000 else 4)

    risk = []
    if turnover_rate > 15:
        risk.append("换手率偏高")
    if abs(current_change) >= limit_pct(code, market) - 0.5:
        risk.append("当日接近涨跌停")
    if rsi > 75:
        risk.append("RSI偏热")
    if volume_ratio > 3.5:
        risk.append("放量过大，注意分歧")
    if ma20_slope <= 0:
        risk.append("20日均线未上行")
    if not checks["breakout"]:
        risk.append("未接近20日高点")

    return {
        "code": code,
        "market": market,
        "name": stock.get("name"),
        "industry": industry,
        "industry_rank": sector_rank,
        "score": round(score, 1),
        "close_qfq": round(close_last, 3),
        "ma5": round(ma5_last, 3),
        "ma10": round(ma10_last, 3),
        "ma20": round(ma20_last, 3),
        "ma20_slope_pct": round(ma20_slope * 100, 2) if math.isfinite(ma20_slope) else None,
        "return_5d_pct": round(ret5 * 100, 2),
        "return_20d_pct": round(ret20 * 100, 2),
        "volume_ratio_5d": round(volume_ratio, 2) if math.isfinite(volume_ratio) else None,
        "rsi14": round(rsi, 1) if math.isfinite(rsi) else None,
        "breakout_vs_prior20d_high_pct": round(breakout * 100, 2) if math.isfinite(breakout) else None,
        "change_pct": round(current_change, 2),
        "turnover_rate_pct": round(turnover_rate, 2),
        "turnover_amount_yuan": round(turnover_amount, 0),
        "all_entry_checks_pass": all(checks.values()),
        "failed_checks": ",".join(key for key, passed in checks.items() if not passed),
        "risk_factors": ",".join(risk),
        "as_of": as_of,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0].keys()) if rows else [
        "code", "market", "name", "industry", "score", "all_entry_checks_pass", "failed_checks", "risk_factors", "as_of"
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    manifest = read_json(run_dir / "snapshot_manifest.json")
    as_of = manifest["data_date"]
    with (run_dir / "liquidity_watch_top200.csv").open(encoding="utf-8-sig", newline="") as handle:
        watchlist = list(csv.DictReader(handle))

    industry = read_json(run_dir / "fetch" / "em_industry_comparison.json") if (run_dir / "fetch" / "em_industry_comparison.json").exists() else {}
    industry_rank = {
        str(item.get("name")): int(item.get("rank"))
        for item in ((industry.get("extra") or {}).get("top") or [])
        if item.get("name") is not None and item.get("rank") is not None
    }

    scores = []
    failed = []
    stale = []
    for stock in watchlist:
        code = str(stock.get("code") or "").zfill(6)
        rows = load_history(run_dir, code)
        scored = score_one(stock, rows, as_of, industry_rank)
        if scored is None:
            result_path = run_dir / "klines" / code / "fetch" / "tx_kline.json"
            reason = "missing / short / stale K-line"
            if result_path.exists():
                envelope = read_json(result_path)
                reason = str(envelope.get("reason") or envelope.get("status") or reason)
            failed.append({"code": code, "name": stock.get("name"), "reason": reason})
            continue
        scores.append(scored)

    scores.sort(key=lambda item: (item["score"], item["turnover_amount_yuan"]), reverse=True)
    candidates = [item for item in scores if item["all_entry_checks_pass"]]
    candidates.sort(key=lambda item: item["score"], reverse=True)
    write_csv(run_dir / "technical_scores_top100.csv", scores)
    write_csv(run_dir / "technical_watch_candidates.csv", candidates[:20])

    report = {
        "data_date": as_of,
        "universe": "当日总市值前2000中的流动性观察池前200",
        "klines_evaluated": len(scores),
        "klines_failed_or_stale": len(failed),
        "technical_watch_candidates": len(candidates),
        "candidate_file_rows": min(20, len(candidates)),
        "method_version": "provisional-0.1",
        "entry_checks": {
            "trend": "收盘价>MA20 且 MA5>MA10>MA20，MA20五日斜率为正",
            "momentum": "5日收益 2%~12%，20日收益 3%~20%",
            "volume": "当日成交量/前5日均量 1.2~3.5",
            "rsi": "RSI14 50~75",
            "breakout": "收盘价距此前20日最高价不超过2%",
            "not_near_limit": "当日涨跌幅不接近该板块涨跌停",
            "liquidity": "成交额至少1亿元，换手率不高于20%",
        },
        "lookahead_control": "K线仅保留日期<=数据日；成交量基准和20日高点均排除当前日后再计算；信号只在收盘后形成，不能按当日收盘价假设成交。",
        "failed_or_stale": failed,
        "important_limit": "这是未经回测验证的试验性观察筛选，不是买入信号或收益承诺。历史回测不能用当前市值前2000名单回填全年，否则会有幸存者偏差。仓位、止损、止盈和1-3日退出规则需在无未来函数的回测中验证后才能定稿。",
    }
    (run_dir / "technical_screen_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        f"# A股超短线技术观察筛选 {as_of}", "",
        f"- K线成功且日期匹配：{len(scores)}只",
        f"- K线失败或日期不匹配：{len(failed)}只",
        f"- 满足全部观察条件：{len(candidates)}只",
        "- 说明：此为未回测验证的研究观察池，不是买入信号。",
        "", "## 观察候选（最多20只）",
    ]
    if candidates:
        lines += ["|代码|名称|评分|5日收益|20日收益|量比|RSI14|行业|风险|",
                  "|---|---|---:|---:|---:|---:|---:|---|---|"]
        for item in candidates[:20]:
            lines.append(
                f"|{item['code']}|{item['name']}|{item['score']}|{item['return_5d_pct']}%|"
                f"{item['return_20d_pct']}%|{item['volume_ratio_5d']}|{item['rsi14']}|"
                f"{item['industry']}|{item['risk_factors']}|"
            )
    else:
        lines.append("本次没有股票满足全部观察条件；不为凑数放宽阈值。")
    lines += ["", "## 限制", report["important_limit"]]
    (run_dir / "technical_screen_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "failed_or_stale"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
