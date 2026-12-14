"""Cross-check the bridge day and all later TDX sample closes without appending them."""

from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

from .common import Settings, json_write, settings
from .data_fetch import normalize


def compare(c: Settings) -> dict[str, Any]:
    meta = json.loads((c.reports / "metadata.json").read_text(encoding="utf-8"))
    bridge = c.data["seed"]["end"]
    day_files = sorted((c.clean / "tdx_unverified").glob("*.parquet"))
    days = pd.read_parquet(c.clean / "calendar.parquet").date
    valid = set(days[days >= bridge])
    tdx = pd.concat(
        [
            pd.read_parquet(p, columns=["code", "date", "close"])
            for p in day_files
            if p.stem in valid
        ],
        ignore_index=True,
    )
    tdx = tdx.rename(columns={"close": "tdx_close"})
    if tdx.duplicated(["code", "date"]).any():
        raise ValueError("日包代码日期重复")
    history = pd.read_csv(c.reports / "archive_stocks.csv", dtype={"code": str})
    traded = history.loc[(history.status == "ok") & (history["last"] == bridge), "code"]
    rows = []
    for code in traded:
        x = pd.read_parquet(
            c.clean / "archive" / "daily" / f"{code}.parquet", columns=["date", "close"]
        )
        if x.date.iloc[-1] != bridge:
            raise ValueError("审计清单与行情日期不符")
        rows.append((code, x.close.iloc[-1]))
    ref = pd.DataFrame(rows, columns=["code", "archive_close"])
    match = tdx[tdx.date == bridge].merge(ref, on="code", how="outer", validate="1:1")
    match["absolute_error"] = (match.tdx_close - match.archive_close).abs()
    match.to_csv(c.reports / "bridge.csv", index=False)
    checks = []
    for code in meta["sample"]:
        for vendor in c.quality["comparison_sources"]:
            file = c.raw / "compare" / vendor / f"{code}_raw.parquet"
            if not file.is_file():
                continue
            x = normalize(pd.read_parquet(file), vendor, code, False, c)
            x = x.loc[(x.date > bridge) & (x.date <= meta["end"]), ["date", "close"]]
            z = tdx[(tdx.code == code) & (tdx.date > bridge)].merge(
                x, on="date", how="outer", validate="1:1"
            )
            z["code"] = code
            z["vendor"] = vendor
            z["absolute_error"] = (z.close - z.tdx_close).abs()
            checks.append(z)
    comp = pd.concat(checks, ignore_index=True)
    comp.to_csv(c.reports / "tail_sample.csv", index=False)

    def report(df: pd.DataFrame) -> dict[str, int]:
        return {
            "pairs": int(df.absolute_error.count()),
            "unmatched": int(df.absolute_error.isna().sum()),
            "failed": int(df.absolute_error.gt(c.quality["price_tolerance"]).sum()),
        }

    out: dict[str, Any] = {
        "date": bridge,
        "overlap": report(match),
        "tail": {s: report(g) for s, g in comp.groupby("vendor")},
    }
    json_write(c.reports / "overlap.json", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    print(compare(settings(parser.parse_args().config)))
