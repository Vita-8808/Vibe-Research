"""Annual raw price checks on separate active, renamed and delisted instruments."""

from __future__ import annotations

import argparse
import json
import logging
import random
from functools import partial

import pandas as pd

from .common import Settings, settings
from .data_fetch import Requests, normalize, query


def run(c: Settings, offline: bool) -> None:
    q = c.quality
    audit = pd.read_csv(c.reports / "archive_stocks.csv", dtype={"code": str})
    lst = pd.read_parquet(c.clean / "listings.parquet").merge(audit, on="code")
    meta = json.loads((c.reports / "metadata.json").read_text())
    y0 = int(c.data["start_date"][:4])
    end = c.data["seed"]["end"]
    chosen = set(c.data["final_sessions"])
    for change in c.data["code_changes"]:
        chosen.update([change["old"], change["new"]])
    # Keep fixed validation codes out of the holdout. No resampling on failure.
    rng = random.Random(q["holdout_seed"])
    pool = lst[~lst.code.isin(meta["sample"]) & ~lst.code.isin(chosen)]
    quota = q["holdout_quota"]
    for board, count in quota.items():
        group = pool[pool.board.eq(board) & pool["last"].eq(end)]
        if group.empty:
            continue
        cutoff = max(str(y0), group["first"].min()[:4]) + "-12-31"
        eligible = sorted(group.loc[group["first"].le(cutoff), "code"])
        chosen.update(rng.sample(eligible, min(count, len(eligible))))
    # Backstop the years before STAR opened, without replacing any failed cases.
    early = pool[
        (pool["first"] <= str(y0) + "-12-31") & pool["last"].eq(end) & ~pool.code.isin(chosen)
    ]
    chosen.update(rng.sample(sorted(early.code), quota["star"]))
    client = Requests(c)
    rows = []
    for code in sorted(chosen):
        if not c.board(code):
            continue
        ref = pd.read_parquet(
            c.clean / "archive" / "daily" / f"{code}.parquet", columns=["date", "close"]
        )
        ref = ref[ref.date.ge(c.data["start_date"])]
        if ref.empty:
            continue
        path = c.raw / "holdout" / end / f"{code}.parquet"
        try:
            if not offline and not path.exists():
                raw = client.call(
                    "sina", partial(query, c, "sina", code, c.data["start_date"], end, False)
                )
                c.save(raw, path)
            x = normalize(pd.read_parquet(path), "sina", code, False, c)
            x = x[x.date.between(ref.date.min(), ref.date.max())]
            z = ref.merge(x[["date", "close"]], on="date", how="outer", validate="1:1")
            z["error"] = (z.close_x - z.close_y).abs()
            for year, g in z.groupby(z.date.str[:4]):
                rows.append(
                    [
                        code,
                        year,
                        len(g),
                        int(g.error.isna().sum()),
                        int(g.error.gt(q["price_tolerance"]).sum()),
                        g.error.max(),
                        "ok",
                    ]
                )
        except Exception as e:
            logging.warning("%s %s", code, type(e).__name__)
            rows.append([code, None, len(ref), len(ref), None, None, type(e).__name__])
    pd.DataFrame(
        rows, columns=["code", "year", "rows", "unmatched", "bad", "max_error", "status"]
    ).to_csv(c.reports / "holdout.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true")
    run(settings(), p.parse_args().offline)
