"""Audit only. Never feed full-window diagnostics into the signal data."""

from __future__ import annotations

import json

import pandas as pd

from .actions import factor_series
from .common import Settings, settings
from .data_fetch import normalize


def audit(c: Settings, x: pd.DataFrame, f: pd.Series) -> pd.DataFrame:
    q = c.quality
    x = x.sort_values("date").copy()
    x["sina_factor"] = f.reindex(x.date, method="ffill").to_numpy()
    if (
        x.date.duplicated().any()
        or x[["close_hfq", "quoted", "factor", "sina_factor"]].isna().any().any()
    ):
        raise ValueError("日期或复权序列不完整")
    a = x.factor.pct_change(fill_method=None)
    b = x.sina_factor.pct_change(fill_method=None)
    x["event"] = a.abs().gt(q["path_epsilon"]) | b.abs().gt(q["path_epsilon"])
    x["step_error"] = ((1 + a) / (1 + b) - 1).abs()
    x["step_limit"] = q["vendor_tick"] / 2 / x.ref_price + q["factor_precision"]
    x["event_bad"] = x.event & (x.step_error.gt(x.step_limit) | x.step_limit.isna())
    x["return_error"] = (
        x.close_hfq.pct_change(fill_method=None) - x.quoted.pct_change(fill_method=None)
    ).abs()
    x["return_limit"] = q["vendor_tick"] / x.quoted.shift() + q["path_epsilon"]
    x["path_bad"] = x.return_error.gt(x.return_limit)
    x["quoted_jump"] = (
        (x.close_hfq / x.quoted).pct_change(fill_method=None).abs().gt(q["ratio_jump"])
    )
    x["off_event_jump"] = ~x.event & x.quoted_jump
    x["factor_jump"] = x.step_error.gt(q["ratio_jump"])
    # Bound both endpoint rounding errors plus the change in factor scale.
    exact = x.close * x.sina_factor
    gross = exact / exact.shift()
    x["rounding_bound"] = (
        gross * x.step_error
        + q["vendor_tick"] / 2 * (1 + gross) / x.quoted.shift()
        + q["path_epsilon"]
    )
    x["unexplained"] = x.return_error.gt(x.rounding_bound) | x.event_bad
    x["unanchored"] = x.source.eq("baostock_archive_unanchored")
    return x


def run(c: Settings) -> None:
    rows = []
    for code in json.loads((c.reports / "metadata.json").read_text())["sample"]:
        root = c.raw / "compare" / "sina"
        hist = pd.read_parquet(c.clean / "archive" / "daily" / f"{code}.parquet")
        hist = hist[hist.date >= c.quality["comparison_start"]]
        f = factor_series(pd.read_parquet(root / f"{code}_factor.parquet"), hist.date.max())
        other = normalize(pd.read_parquet(root / f"{code}_hfq.parquet"), "sina", code, True, c)
        x = hist.merge(
            other[["date", "close_hfq"]].rename(columns={"close_hfq": "quoted"}),
            on="date",
            how="left",
            validate="1:1",
        )
        rows.append(audit(c, x, f))
    df = pd.concat(rows, ignore_index=True)
    cols = [
        "unanchored",
        "event",
        "event_bad",
        "path_bad",
        "quoted_jump",
        "off_event_jump",
        "factor_jump",
        "unexplained",
    ]
    out = df.groupby("code")[cols].sum()
    out["sessions"] = df.groupby("code").size()
    out["claude_pass"] = out.path_bad.eq(0) & out.quoted_jump.eq(0)
    out["level_ratio"] = (df.close_hfq / df.quoted).groupby(df.code).median()
    out.to_csv(c.reports / "triage.csv")
    df[
        [
            "code",
            "date",
            "close",
            "close_hfq",
            "quoted",
            "factor",
            "sina_factor",
            "ref_price",
            "step_error",
            "step_limit",
            "return_error",
            "return_limit",
            "rounding_bound",
            *cols,
        ]
    ].to_csv(c.reports / "triage_days.csv", index=False)
    print(out.to_string())
    print(out.sum(), out.gt(0).sum())


if __name__ == "__main__":
    run(settings())
