"""Check vendor preclose across traded sessions. No inferring levels from later events."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd

from .common import Settings, settings


def inspect_code(item: tuple[str, str, str], c: Settings) -> tuple[str, int, int, int, int]:
    code, start, end = item
    root = c.raw / "seed"
    x = pd.read_parquet(
        root / "bars_daily" / f"{code}.parquet",
        columns=["date", "tradestatus", "preclose", "close"],
    )
    x = x[x.tradestatus.eq("1") & x.date.between(start, end)].sort_values("date")
    f = pd.read_parquet(root / "adj_factors" / f"{code}.parquet")
    prev = pd.to_numeric(x.close, errors="coerce").shift()
    pre = pd.to_numeric(x.preclose, errors="coerce")
    event = pd.Series(False, index=x.index)
    if len(f):
        event = (
            pd.Series(
                f.dividOperateDate.sort_values().searchsorted(x.date, side="right"), index=x.index
            )
            .diff()
            .gt(0)
        )
    valid = prev.gt(0) & pre.gt(0)
    ordinary = ~event & valid
    bad = ordinary & (prev - pre).abs().gt(c.quality["preclose_tolerance"])
    return code, int(ordinary.sum()), int(event.sum()), int(bad.sum()), int((~valid).iloc[1:].sum())


def run(c: Settings) -> None:
    a = pd.read_csv(c.reports / "archive_stocks.csv", dtype={"code": str})
    jobs = list(
        a.loc[a.status.eq("ok"), ["code", "first", "last"]].itertuples(index=False, name=None)
    )
    with ProcessPoolExecutor(c.fetch["archive_workers"]) as pool:
        out = pd.DataFrame(
            pool.map(partial(inspect_code, c=c), jobs, chunksize=c.fetch["worker_batch"]),
            columns=["code", "ordinary", "event_sessions", "breaks", "invalid_pairs"],
        )
    out.to_csv(c.reports / "continuity.csv", index=False)
    print(out.iloc[:, 1:].sum(), len(out), int(out.breaks.gt(0).sum()))


if __name__ == "__main__":
    run(settings())
