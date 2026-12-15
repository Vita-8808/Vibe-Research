"""Optional, explicitly selected public snapshot and TDX day packages."""

from __future__ import annotations

import hashlib
import logging
import re
import tarfile
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import requests

from .common import Settings
from .data_fetch import OHLC, normalize, repo_sources

if TYPE_CHECKING:
    from .data_fetch import Requests


def unpack(c: Settings, file: Path) -> None:
    seed = c.data["seed"]
    with file.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != seed["sha256"]:
            raise ValueError("历史快照 SHA256 不匹配")
    counts: dict[str, set[str]] = {"bars_daily": set(), "adj_factors": set()}
    with tarfile.open(file, "r:") as tar:
        for entry in tar:
            match = re.fullmatch(
                r"raw/(bars_daily|adj_factors)/CN_(?:SSE|SZSE)_(\d{6})\.parquet", entry.name
            )
            if not match or not entry.isfile():
                continue
            table, code = match.groups()
            if code in counts[table]:
                raise ValueError("历史快照存在重复代码")
            counts[table].add(code)
            out = c.raw / "seed" / table / f"{code}.parquet"
            out.parent.mkdir(exist_ok=True, parents=True)
            stream = tar.extractfile(entry)
            if stream is None:
                raise ValueError("快照成员缺失")
            tmp = out.with_suffix(".tmp")
            tmp.write_bytes(stream.read())
            tmp.replace(out)
    if (
        counts["bars_daily"] != counts["adj_factors"]
        or len(counts["bars_daily"]) < seed["min_files"]
    ):
        raise ValueError("历史快照文件不完整")


def bootstrap(c: Settings, client: Requests, days: list[str]) -> None:
    seed = c.data["seed"]
    file = c.raw / "seed.tar"
    if not file.exists():
        part_file = file.with_suffix(".part")
        with requests.get(seed["url"], stream=True, timeout=c.fetch["bulk_timeout_seconds"]) as r:
            r.raise_for_status()
            with part_file.open("wb") as f:
                for block in r.iter_content(1024 * 1024):
                    f.write(block)
        part_file.replace(file)
    unpack(c, file)
    repo_sources(c)
    from sources.astock_ported import tdx_daily_package

    missed = []
    for date in days:
        if date < seed["end"]:
            continue
        d = date.replace("-", "")
        target = c.raw / "tdx" / (d + ".parquet")
        try:
            if target.exists():
                old = pd.read_parquet(target, columns=["date"])
                if len(old) >= c.quality["min_active_stocks"] and old.date.eq(date).all():
                    continue
            x = client.call("tdx", partial(tdx_daily_package, d))
            if not x.date.eq(date).all():
                raise ValueError("日包日期不匹配")
            c.save(x, target)
        except Exception as exc:
            missed.append(date)
            logging.warning("缺日包 %s %s", d, type(exc).__name__)
    if missed:
        raise RuntimeError(f"缺 {len(missed)} 个日包，重跑可续传")


def prices_from_factor(raw: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    # No backfill: an ex-date factor is usable only on that date and later.
    if factors.empty:
        mult = np.ones(len(raw))
    else:
        f = factors.set_index("dividOperateDate").backAdjustFactor.astype(float).sort_index()
        if f.index.has_duplicates or not np.isfinite(f).all() or (f <= 0).any():
            raise ValueError("复权因子异常")
        mult = f.reindex(raw.date, method="ffill").fillna(1.0).to_numpy()
    for col in OHLC:
        raw[col + "_hfq"] = pd.to_numeric(raw[col], errors="coerce") * mult
    return raw


def archive_pair(c: Settings, code: str, sessions: list[str]) -> tuple[pd.DataFrame, set[str]]:
    path = c.raw / "seed"
    raw = pd.read_parquet(path / "bars_daily" / f"{code}.parquet")
    if raw.empty:
        raise ValueError("历史快照无记录")
    if not raw.adjustflag.eq("3").all() or not raw.tradestatus.isin(["0", "1"]).all():
        raise ValueError("复权或交易状态不明确")
    raw = raw[(raw.date >= sessions[0]) & (raw.date <= sessions[-1])]
    if raw.empty:
        raise ValueError("快照请求区间为空")
    suspended = set(raw.loc[raw.tradestatus == "0", "date"])
    x = normalize(raw, "baostock", code, False, c)
    f = pd.read_parquet(path / "adj_factors" / f"{code}.parquet")
    if not f.empty and not f.code.eq(c.symbol(code)[:2] + "." + code).all():
        raise ValueError("复权因子代码不一致")
    x = prices_from_factor(x, f)
    # A unit multiplier without an observed factor is only a placeholder.
    # Never backfill it with a later corporate action.
    x["source"] = "baostock_archive_factor"
    if f.empty:
        x["source"] = "baostock_archive_unanchored"
    else:
        x.loc[x.date < f.dividOperateDate.min(), "source"] = "baostock_archive_unanchored"
    return x, suspended


def recent(c: Settings, days: list[str]) -> dict[str, object]:
    # TDX only supplies price/volume, not an independently observed return or turnover.
    # Quarantine the tail. Calculating F from prev_close and auditing it against the
    # same prev_close would manufacture a 0% warning rate.
    missing = []
    rows = []
    folder = c.clean / "tdx_unverified"
    for d in days:
        if d < c.data["seed"]["end"]:
            continue
        file = c.raw / "tdx" / (d.replace("-", "") + ".parquet")
        if not file.exists():
            missing.append(d)
            continue
        x = pd.read_parquet(file)
        mask = pd.Series(False, index=x.index)
        for m, prefixes in c.data["exchange_prefixes"].items():
            mask |= (x.market == m) & x.code.str.startswith(tuple(prefixes))
        x = x[mask].copy()
        if (
            x.code.duplicated().any()
            or not x.date.eq(d).all()
            or len(x) < c.quality["min_active_stocks"]
        ):
            missing.append(d)
            continue
        x["volume"] /= c.data["shares_per_lot"]
        x["is_st"] = x.name.str.contains(r"^\*?ST", case=False)
        x["provisional"] = True
        good = (
            (x.volume > 0)
            & (x.amount > 0)
            & (x[OHLC].min(axis=1) > 0)
            & (x.high >= x[["open", "close", "low"]].max(axis=1))
            & (x.low <= x[["open", "close"]].min(axis=1))
        )
        rows.append(
            dict(date=d, stocks=len(x), traded=int(good.sum()), excluded=int((~good).sum()))
        )
        c.save(x[good], folder / f"{d}.parquet")
    pd.DataFrame(rows).to_csv(c.reports / "tdx_coverage.csv", index=False)
    return dict(days=len(rows), missing=missing, latest=rows[-1] if rows else None)
