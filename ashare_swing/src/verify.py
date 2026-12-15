"""Reproducible cross-source validation; an incomplete run never passes."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import pandas as pd

from .common import Settings, json_write, log_setup, settings
from .data_fetch import Requests, normalize, pair, sample


def remove_halts(
    raw: pd.DataFrame, hfq: pd.DataFrame, suspended: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    # A quote from just one leg or any positive volume is still a discrepancy.
    mask = raw.date.isin(suspended) & raw.volume.eq(0) & raw.amount.eq(0)
    drop = set(raw.loc[mask, "date"]) & set(hfq.date)
    return raw[~raw.date.isin(drop)], hfq[~hfq.date.isin(drop)], len(drop)


def score_comparison(
    c: Settings, reference: pd.DataFrame, raw: pd.DataFrame, hfq: pd.DataFrame
) -> dict[str, Any]:
    q = c.quality
    if (
        "source" in reference
        and (
            reference.date.ge(q["comparison_start"])
            & reference.source.eq("baostock_archive_unanchored")
        ).any()
    ):
        raise ValueError("对照期含未锚定日")
    a = reference[["date", "close", "close_hfq"]].sort_values("date").copy()
    x = a.merge(
        raw[["date", "close"]].rename(columns={"close": "vendor"}), how="outer", validate="1:1"
    )
    x = x.merge(
        hfq[["date", "close_hfq"]].rename(columns={"close_hfq": "vendor_hfq"}),
        how="outer",
        validate="1:1",
    )
    x = x[(x.date >= q["comparison_start"]) & (x.date <= a.date.max())].sort_values("date")
    z = x.dropna().copy()
    if z.empty or not (z.drop(columns="date") > 0).all().all():
        raise ValueError("无有效重叠日")
    raw_diff = (z.close - z.vendor).abs()
    absolute = (z.close_hfq - z.vendor_hfq).abs()
    ratio = z.close_hfq / z.vendor_hfq
    # These two diagnostics serve different purposes. Rebasing is never a substitute
    # for an absolute adjusted price check and is never fed into the clean data.
    relative = (ratio / ratio.iloc[0] - 1).abs()
    events = (z.close_hfq / z.close).pct_change(fill_method=None).abs() > q[
        "factor_change_threshold"
    ]
    raw_ok = bool(raw_diff.max() <= q["price_tolerance"])
    absolute_ok = bool(absolute.max() <= q["price_tolerance"])
    relative_ok = bool(relative.max() <= q["hfq_relative_tolerance"])
    complete = len(x) == len(z) and len(z) >= q["min_compare_sessions"]
    return dict(
        sessions=len(z),
        unmatched=len(x) - len(z),
        end=z.date.iloc[-1],
        raw_max=raw_diff.max(),
        hfq_max=absolute.max(),
        relative_max=relative.max(),
        factor_events=int(events.sum()),
        event_hfq_max=absolute[events].max() if events.any() else None,
        raw_ok=raw_ok,
        hfq_ok=absolute_ok,
        relative_ok=relative_ok,
        complete=complete,
        passed=complete and raw_ok and absolute_ok and relative_ok,
    )


def verify(c: Settings, mode: str, offline: bool) -> dict[str, Any]:
    (c.reports / "acceptance.json").unlink(missing_ok=True)
    quality = json.loads((c.reports / f"{mode}_quality.json").read_text(encoding="utf8"))
    q = c.quality
    client = Requests(c)
    days = [
        d for d in pd.read_parquet(c.clean / "calendar.parquet").date if d >= q["comparison_start"]
    ]
    stocks = pd.read_parquet(c.clean / "listings.parquet")
    sample_codes = sample(c, stocks)
    results = []
    audit = pd.read_csv(c.reports / f"{mode}_stocks.csv", dtype={"code": str})
    allowed = set(audit.loc[audit.status == "ok", "code"])
    for code in sample_codes:
        for source in q["comparison_sources"]:
            row = {"code": code, "board": c.board(code), "vendor": source}
            try:
                if code not in allowed:
                    raise ValueError("样本清洗未通过")
                ref = pd.read_parquet(c.clean / mode / "daily" / f"{code}.parquet")
                if ref.source.eq(source).any():
                    raise ValueError("同源不能作独立验证")
                if offline:
                    base = c.raw / "compare" / source
                    a = normalize(
                        pd.read_parquet(base / f"{code}_raw.parquet"), source, code, False, c
                    )
                    b = normalize(
                        pd.read_parquet(base / f"{code}_hfq.parquet"), source, code, True, c
                    )
                else:
                    a, b = pair(c, client, source, code, days, comparison=True)
                if mode == "archive":
                    seed = c.raw / "seed" / "bars_daily" / f"{code}.parquet"
                    cache = c.raw / "compare" / "halts" / f"{code}.parquet"
                    if seed.exists():
                        orig = pd.read_parquet(seed, columns=["date", "tradestatus"])
                        c.save(orig[orig.tradestatus.eq("0")], cache)
                    if cache.exists():
                        h = pd.read_parquet(cache)
                        a, b, n = remove_halts(a, b, set(h.loc[h.tradestatus.eq("0"), "date"]))
                        row["suspension_placeholders"] = n
                row.update(score_comparison(c, ref, a, b))
            except Exception as exc:
                row.update(error=type(exc).__name__, passed=False)
                logging.warning("%s %s 样本待核 %s", code, source, type(exc).__name__)
            results.append(row)
    df = pd.DataFrame(results)
    df.to_csv(c.reports / "sample_validation.csv", index=False, float_format="%.8f")
    by_source = {}
    for source, group in df.groupby("vendor"):
        by_source[source] = {
            k: int(group[k].eq(True).sum()) if k in group else 0
            for k in ["raw_ok", "hfq_ok", "relative_ok", "complete", "passed"]
        }
    sources = set(q["comparison_sources"])
    # Missing vendors, duplicate evidence and stale quality reports fail closed.
    passed = sum(
        len(group) == len(sources)
        and set(group.vendor) == sources
        and bool(group.passed.eq(True).all())
        for _, group in df.groupby("code")
    )
    approved = (
        quality["complete"] is True
        and bool(sources)
        and len(sources) == len(q["comparison_sources"])
        and len(set(sample_codes)) == len(sample_codes) == q["sample_size"]
        and passed == q["sample_size"]
    )
    result = dict(
        mode=mode,
        sample=q["sample_size"],
        passed=passed,
        by_source=by_source,
        accepted=bool(approved),
    )
    if mode == "archive":
        result["accepted"] = bool(
            result["accepted"] and quality.get("tail", {}).get("missing") == []
        )
        approved = result["accepted"]
    json_write(c.reports / "acceptance.json", result)
    rate = quality["warning_rate"]
    text = [
        "# A 股日线数据质量报告",
        "",
        "**" + ("阶段 1 通过" if approved else "阶段 1 未通过，禁止进入下一阶段") + "**",
        "",
        f"统计区间 {quality['start']} 至 {quality['through']}，包含预热期，共 {quality['sessions']:,} 个交易日。",
        f"成功处理 {quality['stocks']:,} 只，保留 {quality['rows']:,} 条有效日线。身份待核 {len(quality['unresolved_identity'])} 只。",
        f"已确认停牌 {quality['suspended']:,} 行，缺口 {quality['missing']:,} 行，隔离 {quality['rejected']:,} 行。其中 {quality.get('delist_boundary', 0)} 个缺口位于摘牌日。缺口含被隔离日期，不可相加。",
        f"ST 状态未知 {quality['unknown_st']:,} 行，换手率无效或缺失 {quality['turnover_missing']:,} 行。",
        "",
        f"缺可见绝对复权因子 {quality.get('unanchored', 0):,} 行，保留原始观测和告警，禁止用于信号。",
        "",
        f"参考价偏差超过 {q['ref_warning_pp']} 个百分点的有 {quality['warnings']:,} 行，分母为可独立核对的 {quality['checked']:,} 行。",
        f"告警率 {rate:.5%}，要求低于 {q['warning_rate_limit']:.2%}。"
        if rate is not None
        else "无可核对样本，告警率不可计算。",
        "",
        f"按板块分层随机抽取 {len(sample_codes)} 只，所有配置对照源均满足全部条件的有 {passed} 只。",
        "绝对价格误差和首日归一化后的相对误差分别统计。相对走势一致不能代替绝对价格一致。",
        "",
        "| 对照行情 | 收盘价通过 | 后复权绝对价通过 | 后复权相对走势通过 | 日期完整 | 全部通过 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, v in by_source.items():
        text.append(
            f"| {s} | {v['raw_ok']} | {v['hfq_ok']} | {v['relative_ok']} | {v['complete']} | {v['passed']} |"
        )
    if "tail" in quality:
        tail = quality["tail"]
        text += [
            "",
            "## 待核日包",
            "",
            f"通达信共 {tail['days']} 个有效日包，含与历史快照重叠的基准日。",
            f"缺失日期 {tail['missing'] or '无'}。日包缺独立复权价及换手率，单独隔离，不进入上述验收分母。",
        ]
    (c.reports / "data_quality.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--mode", choices=["archive", "direct"], default="direct")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    c = settings(a.config)
    log_setup(c)
    status = verify(c, a.mode, a.offline)
    print(json.dumps(status, ensure_ascii=False))
    if not status["accepted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
