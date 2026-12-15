"""Compare interrupted series without splicing quotes from incompatible conventions."""

from __future__ import annotations

import argparse
import json
import logging
from functools import partial

import numpy as np
import pandas as pd

from .common import Settings, json_write, log_setup, settings
from .data_fetch import OHLC, Requests, repo_sources


def compare_gap(
    c: Settings, quotes: pd.DataFrame, raw: pd.DataFrame, hfq: pd.DataFrame, code: str
) -> pd.DataFrame:
    x = quotes[["date", "code", *OHLC]].copy()
    if not x.code.eq(code).all():
        raise ValueError("待核股票不匹配")
    for table, kind, suffix in [(raw, "none", ""), (hfq, "hfq", "_hfq")]:
        if not table.code.eq(c.symbol(code)).all() or not table.adjust.eq(kind).all():
            raise ValueError("代码或复权口径不一致")
        part = table[["date", *OHLC]].rename(columns={k: "tx_" + k + suffix for k in OHLC})
        x = x.merge(part, on="date", how="left", validate="1:1")
    prices = x.filter(regex="^tx_")
    x["matched"] = (prices.gt(0) & np.isfinite(prices)).all(axis=1)
    for field in OHLC:
        x["matched"] &= (x[field] - x["tx_" + field]).abs().le(c.quality["price_tolerance"])
    x["quality_ok"] = False
    x["provisional"] = True
    return x


def run(c: Settings, offline: bool) -> dict[str, int]:
    report = c.reports / "interruptions.json"
    report.unlink(missing_ok=True)
    info = json.loads((c.reports / "diagnostics.json").read_text())
    folder = c.clean / "diagnostic"
    x = pd.read_parquet(folder / "estimates.parquet", columns=["code", "date", *OHLC, "factor_est"])
    start, end = c.data["seed"]["end"], x.date.max()
    if end != info["as_of"] or len(x) != info["estimates"]["rows"]:
        raise ValueError("诊断日期或行数与报告不符")
    if not offline:
        repo_sources(c)
        from sources.astock_ported import tencent_kline
    missing = x[x.factor_est.isna()]
    client = Requests(c)
    results = []
    errors = []
    for code, quotes in missing.groupby("code"):
        try:
            tables = []
            for kind in ("none", "hfq"):
                target = c.raw / "interruptions" / end / f"{code}_{kind}.parquet"
                if target.exists() or offline:
                    df = pd.read_parquet(target)
                else:
                    df = client.call(
                        "tx",
                        partial(
                            tencent_kline,
                            code,
                            adjust="" if kind == "none" else kind,
                            start=start,
                            end=end,
                        ),
                    )
                    c.save(df, target)
                tables.append(df)
            results.append(compare_gap(c, quotes, tables[0], tables[1], code))
        except Exception as exc:
            errors.append(code)
            logging.warning("补充报价缺失 %s %s", code, type(exc).__name__)
    out = pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=["matched"])
    c.save(out, folder / "alternate_pairs.parquet")
    result = dict(
        requested=int(missing.code.nunique()),
        failed=len(errors),
        rows=len(missing),
        matched=int(out.matched.sum()),
        accepted_rows=0,
    )
    json_write(report, {**result, "failed_codes": errors})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    c = settings(args.config)
    log_setup(c)
    outcome = run(c, args.offline)
    print(outcome)
    if outcome["matched"] != outcome["rows"]:
        raise SystemExit(2)
