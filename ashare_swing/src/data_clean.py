"""One stock at a time. Raw files stay immutable and all QA denominators are explicit."""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .archive import archive_pair, recent
from .common import Settings, json_write, log_setup, settings
from .data_fetch import OHLC


def clean_pair(
    c: Settings,
    frame: pd.DataFrame,
    code: str,
    name: str,
    expected: list[str],
    names: pd.DataFrame,
    suspended: set[str],
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    q = c.quality
    x = frame.copy().sort_values("date").reset_index(drop=True)
    prices = OHLC + [col + "_hfq" for col in OHLC]
    numeric = prices + ["volume", "amount", "turnover", "pct_chg"]
    x[numeric] = x[numeric].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    duplicate = x.date.duplicated(keep=False)
    price = (x[prices].isna() | (x[prices] <= q["min_price"])).any(axis=1)
    bounds = pd.Series(False, index=x.index)
    for s in ("", "_hfq"):
        bounds |= (x["high" + s] < x[["open" + s, "close" + s, "low" + s]].max(axis=1)) | (
            x["low" + s] > x[["open" + s, "close" + s]].min(axis=1)
        )
    volume = ~(x.volume.gt(0) & x.amount.gt(0))
    allowed = [d for d in expected if d not in suspended]
    outside = ~x.date.isin(allowed)
    invalid = duplicate | price | bounds | volume | outside
    issues = {
        "duplicate_rows": duplicate,
        "bad_prices": price,
        "bad_range": bounds,
        "bad_volume": volume,
        "outside": outside,
    }
    stats: dict[str, Any] = {
        "code": code,
        "expected": len(expected),
        "suspended": len(set(expected) & suspended),
        "rejected": int(invalid.sum()),
        **{k: int(v.sum()) for k, v in issues.items()},
    }
    events = [(code, d, k) for k, v in issues.items() for d in x.loc[v, "date"]]
    x = x.loc[~invalid].copy().reset_index(drop=True)
    missing = set(allowed) - set(x.date)
    events.extend((code, d, "missing") for d in sorted(missing))
    x["code"] = code
    x["name"] = name  # Display only. The snapshot name must never determine a historical ST flag.
    flag = pd.to_numeric(x.is_st, errors="coerce")
    x["is_st"] = flag.where(flag.isin([0, 1])).astype("Int8")
    x["st_basis"] = np.where(x.is_st.notna(), "vendor", "unknown")
    if not names.empty:
        # Only names already in effect at t can supply approximate ST status.
        dated = (
            names.set_index("date")
            .name.sort_index()
            .reindex(x.date, method="ffill")
            .reset_index(drop=True)
        )
        mask = dated.notna() & x.is_st.isna()
        x.loc[mask, "is_st"] = dated[mask].str.contains(r"^\*?ST", case=False).astype("Int8")
        x.loc[mask, "st_basis"] = "name_change"
        x["name"] = dated.fillna(name)
    # A gap of unknown origin is not a verified suspension. No shift across such gaps.
    contiguous = x.date.map({d: i for i, d in enumerate(allowed)}).diff().eq(1)
    x["factor"] = x.close_hfq / x.close
    x["ref_price"] = (x.close.shift(1) * x.factor.shift(1) / x.factor).where(contiguous)
    x["pct_chg_calc"] = (x.close / x.ref_price - 1) * 100
    x["error_pp"] = (x.pct_chg_calc - x.pct_chg).abs()
    warn = x.error_pp.gt(q["ref_warning_pp"])
    jumps = x.volume.gt(x.volume.shift(1) * q["volume_jump_multiple"]) & contiguous
    turn = x.turnover.gt(0) & x.turnover.le(q["max_turnover_pct"])
    x["float_mktcap"] = (
        x.close * x.volume * c.data["shares_per_lot"] / (x.turnover.where(turn) / 100)
    )
    for label, mask in [("ref_warning", warn), ("volume_jump", jumps), ("turnover_missing", ~turn)]:
        events.extend((code, d, label) for d in x.loc[mask, "date"])
    # Downstream rolling features must restart after a suspect jump or an unverified hole.
    x["ref_warning"] = warn
    x["segment"] = (warn | ~contiguous).cumsum()
    unanchored = x.source.eq("baostock_archive_unanchored")
    x["quality_ok"] = ~unanchored & ~warn & turn & x.error_pp.notna() & x.is_st.notna()
    audit_max = x.error_pp.max()
    # Preserve the original warning audit separately. No invented level in daily output.
    x.loc[unanchored, ["factor", *[k + "_hfq" for k in OHLC]]] = np.nan
    first_after = unanchored.shift(fill_value=False) & ~unanchored
    x.loc[unanchored | first_after, ["ref_price", "pct_chg_calc", "error_pp"]] = np.nan
    x.loc[first_after, "quality_ok"] = False
    if warn.any():
        logging.warning("%s 参考价告警 %d 行，最大偏差 %.5f 个百分点", code, warn.sum(), audit_max)
    stats.update(
        rows=len(x),
        unanchored=int(unanchored.sum()),
        missing=len(missing),
        checked=int(x.error_pp.notna().sum()),
        audit_warnings=int(warn.sum()),
        warnings=int((warn & x.error_pp.notna()).sum()),
        turnover_missing=int((~turn).sum()),
        st_unknown=int(x.is_st.isna().sum()),
        volume_jumps=int(jumps.sum()),
        first=x.date.min() if len(x) else "",
        last=x.date.max() if len(x) else "",
    )
    return x, stats, pd.DataFrame(events, columns=["code", "date", "issue"])


def save_views(
    c: Settings, folder: Path, code: str, x: pd.DataFrame, days: list[str], suspended: set[str]
) -> None:
    status = pd.DataFrame({"date": days, "code": code})
    status["halted"] = status.date.isin(suspended)
    status["missing"] = ~status.halted & ~status.date.isin(x.date)
    status["quality_ok"] = status.date.isin(x.loc[x.quality_ok, "date"])
    # Never join runs across rejected observations. This is not an execution flag.
    seq = (~x.quality_ok | x.segment.ne(x.segment.shift())).cumsum()
    safe = x.assign(segment=seq).loc[x.quality_ok].copy()
    for view, table in [("tradable", safe), ("status", status), ("quarantine", x[~x.quality_ok])]:
        c.save(table, folder / view / f"{code}.parquet")


def process(
    job: tuple[str, str, str, str, pd.DataFrame], *, c: Settings, all_days: list[str], mode: str
) -> dict[str, Any]:
    code, name, valid_from, valid_until, changes = job
    days = [d for d in all_days if valid_from <= d < valid_until]
    folder = c.clean / mode
    path = folder / "daily" / f"{code}.parquet"
    try:
        if mode == "archive":
            frame, suspended = archive_pair(c, code, days)
        else:
            frame = pd.read_parquet(c.raw / "pairs" / f"{code}.parquet")
            suspended = set()
            if frame.source.eq("baostock").all():
                orig = pd.read_parquet(c.raw / "daily" / "baostock" / f"{code}_raw.parquet")
                suspended = set(orig.loc[orig.tradestatus.astype(str) == "0", "date"])
        x, stats, issues = clean_pair(c, frame, code, name, days, changes, suspended)
        if x.empty:
            raise ValueError("无有效成交")
        c.save(x, path)
        save_views(c, folder, code, x, days, suspended)
        issue_path = folder / "issues" / path.name
        if len(issues):
            c.save(issues, issue_path)
        else:
            issue_path.unlink(missing_ok=True)
        stats["status"] = "ok"
        return stats
    except Exception as exc:
        path.unlink(missing_ok=True)
        for view in ("tradable", "status", "quarantine"):
            (folder / view / path.name).unlink(missing_ok=True)
        logging.error("%s 未完成 %s %s", code, type(exc).__name__, str(exc)[:100])
        return dict(
            code=code, status=type(exc).__name__, rows=0, expected=len(days), missing=len(days)
        )


def summary(
    c: Settings, df: pd.DataFrame, mode: str, days: list[str], gaps: list[str]
) -> dict[str, Any]:
    def total(col: str) -> int:
        return int(df[col].sum()) if col in df else 0

    checked = total("checked")
    rate = total("warnings") / checked if checked else None
    rows = total("rows")
    coverage = checked / rows if rows else 0.0
    result = dict(
        mode=mode,
        start=days[0],
        through=days[-1],
        sessions=len(days),
        requested=len(df),
        stocks=int((df.status == "ok").sum()),
        rows=rows,
        unanchored=total("unanchored"),
        checked=checked,
        audit_warnings=total("audit_warnings"),
        reference_coverage=coverage,
        warnings=total("warnings"),
        warning_rate=rate,
        missing=total("missing"),
        delist_boundary=total("delist_boundary"),
        suspended=total("suspended"),
        rejected=total("rejected"),
        unknown_st=total("st_unknown"),
        turnover_missing=total("turnover_missing"),
        unresolved_identity=gaps,
        reference_ok=rate is not None
        and rate < c.quality["warning_rate_limit"]
        and coverage >= c.quality["min_reference_coverage"],
    )
    result["complete"] = bool(
        rows
        and result["stocks"] == len(df)
        and not gaps
        and not result["missing"]
        and not result["rejected"]
        and not result["unknown_st"]
        and not result["turnover_missing"]
        and not result["unanchored"]
        and result["reference_ok"]
        and days[-1] == pd.read_parquet(c.clean / "calendar.parquet").date.max()
        and not json.loads((c.reports / "metadata.json").read_text())["issues"]
    )
    return result


def run(c: Settings, mode: str) -> dict[str, Any]:
    (c.reports / "acceptance.json").unlink(missing_ok=True)
    (c.reports / f"{mode}_quality.json").unlink(missing_ok=True)
    all_days = pd.read_parquet(c.clean / "calendar.parquet").date.tolist()
    days = [d for d in all_days if mode != "archive" or d <= c.data["seed"]["end"]]
    if not days:
        raise ValueError("区间无可用日历")
    stocks = pd.read_parquet(c.clean / "listings.parquet")
    stocks = stocks[stocks.listed.isna() | (stocks.listed <= days[-1])]
    if "valid_from" in stocks:
        stocks = stocks[
            (stocks.valid_from.isna() | (stocks.valid_from <= days[-1]))
            & (stocks.valid_until.isna() | (stocks.valid_until > days[0]))
        ]
    changes = {k: v for k, v in pd.read_parquet(c.clean / "name_changes.parquet").groupby("code")}
    gaps = sorted(set(stocks.loc[stocks.ambiguous, "code"]))
    if mode == "direct":
        state = json.loads((c.reports / "fetch_state.json").read_text())
        if not state["finished"] or state["start"] != days[0] or state["end"] != days[-1]:
            raise RuntimeError("本次抓取未完成或日期不匹配")
        manifest = pd.read_csv(c.reports / "fetch.csv", dtype={"code": str})
        if manifest.loc[manifest.status == "ok", "source"].nunique() != 1:
            raise RuntimeError("数据源混用或缺失")
        ready = set(manifest.loc[manifest.status == "ok", "code"])
        gaps.extend(sorted(set(stocks.code) - ready))
        stocks = stocks[stocks.code.isin(ready)]
        if stocks.empty:
            raise RuntimeError("没有成功配对的数据")
    if mode == "archive":
        known = set(stocks.code)
        for path in sorted((c.raw / "seed" / "bars_daily").glob("*.parquet")):
            if path.stem in known or not c.board(path.stem):
                continue
            days_present = pd.read_parquet(path, columns=["date"]).date
            if days_present.between(days[0], days[-1]).any():
                gaps.append(path.stem)
    jobs = [
        (
            s.code,
            s.name,
            s.valid_from,
            s.valid_until if pd.notna(s.valid_until) else "9999-12-31",
            changes.get(s.code, pd.DataFrame()),
        )
        for s in stocks.itertuples()
        if not s.ambiguous
    ]
    worker = partial(process, c=c, all_days=days, mode=mode)
    results = []
    with ProcessPoolExecutor(max_workers=c.fetch["archive_workers"]) as pool:
        for n, row in enumerate(pool.map(worker, jobs, chunksize=c.fetch["worker_batch"]), 1):
            results.append(row)
            if n % 500 == 0:
                logging.info("清洗进度 %s/%s", n, len(jobs))
    df = pd.DataFrame(results)
    df.to_csv(c.reports / f"{mode}_stocks.csv", index=False)
    report = summary(c, df, mode, days, gaps)
    if mode == "archive":
        report["tail"] = recent(c, all_days)
    json_write(c.reports / f"{mode}_quality.json", report)
    logging.info("质量汇总 %s", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["archive", "direct"], default="direct")
    args = parser.parse_args()
    c = settings(args.config)
    log_setup(c)
    if not run(c, args.mode)["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
