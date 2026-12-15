"""Quarantined corporate-action and adjusted-price diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import tempfile
from functools import partial
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from .common import Settings, dates, json_write, log_setup, settings
from .data_fetch import OHLC, Requests, check_ak, normalize

FIELDS = {
    "hongli_panqianliutong": "cash",
    "peigujia_qianzongguben": "rights_price",
    "songgu_qianzongguben": "bonus",
    "peigu_houzongguben": "rights",
}


def fetch(c: Settings, client: Requests, codes: list[str]) -> None:
    from pytdx.reader.gbbq_reader import GbbqReader

    ak = check_ak(c)
    cfg = c.data["actions"]
    folder = c.raw / "actions"
    folder.mkdir(parents=True, exist_ok=True)

    def bulletin() -> pd.DataFrame:
        buf = io.BytesIO()
        with requests.get(cfg["url"], timeout=c.fetch["bulk_timeout_seconds"], stream=True) as res:
            res.raise_for_status()
            for block in res.iter_content(65536):
                if buf.tell() + len(block) > cfg["max_download_bytes"]:
                    raise ValueError("股本压缩包超限")
                buf.write(block)
        digest = hashlib.sha256(buf.getvalue()).hexdigest()
        if digest != cfg["sha256"]:
            logging.warning("股本包已变化，须核验新版本 %s", digest)
            raise ValueError("股本包 SHA256 不匹配")
        with ZipFile(buf) as z, tempfile.TemporaryDirectory() as temp:
            info = z.getinfo("gbbq")
            if info.file_size > cfg["max_unpacked_bytes"]:
                raise ValueError("股本包大小异常")
            file = Path(temp) / "gbbq"
            file.write_bytes(z.read(info))
            table = GbbqReader().get_df(str(file))
        if table.empty or not set(FIELDS).issubset(table.columns):
            raise ValueError("股本字段变化")
        tmp = folder / "gbbq.tmp"
        tmp.write_bytes(buf.getvalue())
        tmp.replace(folder / "gbbq.zip")
        return table

    c.save(client.call("tdx_actions", bulletin), folder / "gbbq.parquet")
    for code in codes:
        f = client.call(
            "sina_factor",
            partial(ak.stock_zh_a_hist_sina, symbol=c.symbol(code), adjust="hfq-factor"),
        )
        c.save(f[["date", "hfq_factor"]], c.raw / "compare" / "sina" / f"{code}_factor.parquet")


def events(c: Settings, raw: pd.DataFrame, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = c.data["actions"]
    mask = pd.Series(False, index=raw.index)
    for m, prefix in c.data["exchange_prefixes"].items():
        mask |= raw.market.eq(cfg["exchanges"][m]) & raw.code.str.startswith(tuple(prefix))
    x = raw[mask].copy()
    x["date"] = pd.to_datetime(x.datetime.astype(str), format="%Y%m%d").dt.strftime("%Y-%m-%d")
    x = x[x.date <= end]
    caps = x.loc[
        x.category.isin(cfg["float_categories"]),
        ["code", "date", "songgu_qianzongguben", "peigu_houzongguben"],
    ].copy()
    caps.columns = ["code", "date", "float_shares", "total"]
    ok = caps.float_shares.gt(0) & caps.total.ge(caps.float_shares) & np.isfinite(caps.total)
    caps["float_shares"] = caps.float_shares.where(ok) * cfg["capital_unit"]
    caps = caps.drop(columns="total").drop_duplicates()
    # A conflicting update invalidates the last known value until a new update arrives.
    caps.loc[caps.duplicated(["code", "date"], keep=False), "float_shares"] = np.nan
    div = (
        x.loc[x.category.eq(cfg["distribution_category"]), ["code", "date", *FIELDS]]
        .rename(columns=FIELDS)
        .drop_duplicates()
    )
    if div.duplicated(["code", "date"]).any():
        raise ValueError("同日分红送配冲突")
    return caps.drop_duplicates(["code", "date"]), div


def with_capital(c: Settings, prices: pd.DataFrame, caps: pd.DataFrame) -> pd.DataFrame:
    left = prices.assign(day=pd.to_datetime(prices.date))
    right = caps.rename(columns={"date": "capital_date"}).assign(day=pd.to_datetime(caps.date))
    # Never backfill dates earlier than the capital update.
    x = pd.merge_asof(
        left.sort_values("day"), right.sort_values("day"), on="day", by="code", direction="backward"
    ).drop(columns="day")
    turn = x.volume * c.data["shares_per_lot"] * 100 / x.float_shares
    x["turnover_est"] = turn.where(turn.gt(0) & turn.le(c.quality["max_turnover_pct"]))
    x["float_mktcap_est"] = (x.close * x.float_shares).where(x.turnover_est.notna())
    return x


def project(c: Settings, bars: pd.DataFrame, div: pd.DataFrame, base: str) -> pd.DataFrame:
    unit = c.data["actions"]["distribution_unit"]
    x = bars.merge(div, on=["code", "date"], how="left", validate="1:1", indicator=True)
    x = x.sort_values(["code", "date"]).reset_index(drop=True)
    x["action"] = x.pop("_merge").eq("both")
    x.loc[~x.action, list(FIELDS.values())] = 0
    g = x.groupby("code")
    prev = g.close.shift()
    ref = (unit * prev - x.cash + x.rights_price * x.rights) / (unit + x.bonus + x.rights)
    ok = (
        g.session.diff().eq(1)
        & ref.gt(0)
        & np.isfinite(ref)
        & x[list(FIELDS.values())].ge(0).all(axis=1)
    )
    x["ref_est"] = ref.where(ok)
    root = x.anchor_factor.notna() & (x.date.eq(base) | x.date.eq(x.listed)) & g.cumcount().eq(0)
    # Missing sessions break the chain. No use of tomorrow's prices or vendor prev_close.
    ratio = (prev / x.ref_est).mask(root, x.anchor_factor)
    x["factor_est"] = ratio.groupby(x.code).cumprod(skipna=False)
    for field in OHLC:
        x[field + "_hfq_est"] = x[field] * x.factor_est
    x["pct_est"] = 100 * (x.close / x.ref_est - 1)
    x["pct_tdx_implied"] = 100 * (x.close / x.prev_close.where(x.prev_close.gt(0)) - 1)
    x["error_pp"] = (x.pct_est - x.pct_tdx_implied).abs()
    # Sensitivity only: round half-up in price ticks; retain unrounded diagnostics.
    ticks = 10 ** c.data["actions"]["price_decimals"]
    x["ref_rounded"] = (
        np.floor(np.round(x.ref_est * ticks, c.data["actions"]["float_noise_decimals"]) + 0.5)
        / ticks
    )
    x["rounded_error_pp"] = (
        100 * (x.close / x.ref_rounded.where(x.ref_rounded.gt(0)) - 1) - x.pct_tdx_implied
    ).abs()
    x["quality_ok"] = False
    x["provisional"] = True
    return x[x.date > base].copy()


def factor_series(frame: pd.DataFrame, end: str) -> pd.Series:
    s = pd.Series(pd.to_numeric(frame.hfq_factor, errors="coerce").values, index=dates(frame.date))
    s = s[s.index <= end].sort_index()
    if s.empty or s.index.has_duplicates or not np.isfinite(s).all() or not s.gt(0).all():
        raise ValueError("缺已生效且唯一的复权因子")
    return s


def supplement(c: Settings, first: pd.DataFrame, base: str, offline: bool) -> pd.DataFrame:
    # Alternate scales apply only in the quarantined series, not to the historical archive.
    first = first.copy()
    first["anchor_source"] = "archive"
    first["usable"] = first.quality_ok
    client = Requests(c)
    for idx, row in first[first.source.eq("baostock_archive_unanchored")].iterrows():
        code = row["code"]
        path = c.raw / "actions" / "anchors" / f"{code}.parquet"
        try:
            if not path.exists() and not offline:
                ak = check_ak(c)
                f = client.call(
                    "sina_factor",
                    partial(ak.stock_zh_a_hist_sina, symbol=c.symbol(code), adjust="hfq-factor"),
                )
                c.save(f[["date", "hfq_factor"]], path)
            first.at[idx, "factor"] = float(factor_series(pd.read_parquet(path), base).iloc[-1])
            first.at[idx, "anchor_source"] = "sina_asof"
            first.at[idx, "usable"] = True
        except Exception as exc:
            first.at[idx, "anchor_source"] = "missing"
            logging.warning("%s 缺基准因子 %s", code, type(exc).__name__)
    return first


def bridge(c: Settings, caps: pd.DataFrame, offline: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    base = c.data["seed"]["end"]
    audit = pd.read_csv(c.reports / "archive_stocks.csv", dtype={"code": str})
    anchor = []
    missing = []
    for row in audit[audit.status.eq("ok")].itertuples(index=False):
        if not row.turnover_missing and row.last != base:
            continue
        df = pd.read_parquet(
            c.clean / "archive" / "daily" / f"{row.code}.parquet",
            columns=[
                "code",
                "date",
                "factor",
                "close",
                "turnover",
                "volume",
                "quality_ok",
                "source",
            ],
        )
        if row.turnover_missing:
            missing.append(
                df[
                    df.turnover.isna()
                    | df.turnover.le(0)
                    | df.turnover.gt(c.quality["max_turnover_pct"])
                ]
            )
        if row.last == base:
            anchor.append(df.iloc[-1].to_dict())
    first = pd.DataFrame(anchor)
    if first.empty or not first.date.eq(base).all():
        raise ValueError("基准日缺失")
    control = with_capital(c, first, caps)
    control["diff_pp"] = (control.turnover - control.turnover_est).abs()
    control.to_csv(c.reports / "capital_control.csv", index=False)
    candidates = with_capital(c, pd.concat(missing) if missing else first.iloc[:0], caps)
    candidates["quality_ok"] = False
    candidates.to_csv(c.reports / "capital_exceptions.csv", index=False)
    first = supplement(c, first, base, offline)
    first[["code", "date", "factor", "anchor_source", "usable"]].to_csv(
        c.reports / "anchors.csv", index=False
    )
    return first, dict(
        supplemental_anchors=int(first.anchor_source.eq("sina_asof").sum()),
        missing_anchors=int(first.anchor_source.eq("missing").sum()),
        capital_control=int(control.diff_pp.count()),
        capital_median_pp=float(control.diff_pp.median()),
        capital_p95_pp=float(control.diff_pp.quantile(c.quality["capital_percentile"])),
        original_turnover_missing=len(candidates),
        recovered_estimates=int(candidates.turnover_est.count()),
    )


def estimates(
    c: Settings, caps: pd.DataFrame, div: pd.DataFrame, last: str, offline: bool
) -> dict[str, Any]:
    base = c.data["seed"]["end"]
    days = pd.read_parquet(c.clean / "calendar.parquet").date
    window = days[days.between(base, last)].tolist()
    if (
        not window
        or window[0] != base
        or window != pd.read_csv(c.reports / "tdx_coverage.csv").date.tolist()
    ):
        raise ValueError("日包覆盖不连续")
    bars = pd.concat(
        [pd.read_parquet(c.clean / "tdx_unverified" / f"{d}.parquet") for d in window],
        ignore_index=True,
    )
    bars["session"] = bars.date.map({d: i for i, d in enumerate(window)})
    lst = pd.read_parquet(c.clean / "listings.parquet")
    bars = bars.merge(
        lst.loc[~lst.ambiguous, ["code", "listed", "valid_from", "valid_until"]],
        how="left",
        on="code",
        validate="m:1",
    )
    valid = (bars.date >= bars.valid_from) & (
        bars.valid_until.isna() | (bars.date < bars.valid_until)
    )
    first, result = bridge(c, caps, offline)
    anchor = first[["code", "date", "close", "factor", "usable", "anchor_source"]].rename(
        columns={"close": "archive_close", "factor": "anchor_factor"}
    )
    bars = bars[valid].merge(anchor, on=["code", "date"], how="left", validate="1:1")
    matched = (bars.close - bars.archive_close).abs().le(
        c.quality["price_tolerance"]
    ) & bars.usable.eq(True)
    bars["anchor_factor"] = bars.anchor_factor.where(matched)
    ipo = (bars.date == bars.listed) & (bars.date > base)
    bars.loc[ipo, "anchor_factor"] = 1.0
    bars.loc[ipo, "anchor_source"] = "listing"
    bars = bars.sort_values(["code", "date"])
    bars["anchor_source"] = bars.groupby("code").anchor_source.ffill()
    x = project(c, with_capital(c, bars.drop(columns="usable"), caps), div, base)
    x["alert"] = x.error_pp.gt(c.quality["ref_warning_pp"])
    c.save(x, c.clean / "diagnostic" / "estimates.parquet")
    daily = x.groupby("date").agg(
        rows=("code", "size"),
        hfq=("factor_est", "count"),
        turnover=("turnover_est", "count"),
        events=("action", "sum"),
        checked=("error_pp", "count"),
        warnings=("alert", "sum"),
    )
    daily.to_csv(c.reports / "estimates_daily.csv")
    x.loc[
        x.alert,
        [
            "code",
            "name",
            "date",
            "prev_close",
            "ref_est",
            "ref_rounded",
            "cash",
            "bonus",
            "error_pp",
            "rounded_error_pp",
        ],
    ].to_csv(c.reports / "tdx_alerts.csv", index=False)
    return dict(
        **result,
        rows=len(x),
        days=len(daily),
        unknown_identity=int((~valid).sum()),
        estimated_hfq=int(x.factor_est.count()),
        estimated_turnover=int(x.turnover_est.count()),
        actions=int(x.action.sum()),
        checked=int(x.error_pp.count()),
        alerts=int(x.alert.sum()),
        rounded_alerts=int(x.rounded_error_pp.gt(c.quality["ref_warning_pp"]).sum()),
        accepted_rows=0,
    )


def factor_diagnostics(c: Settings, codes: list[str]) -> dict[str, Any]:
    base = c.raw / "compare" / "sina"
    tail = pd.read_parquet(
        c.clean / "diagnostic" / "estimates.parquet", columns=["code", "date", "close_hfq_est"]
    )
    rows = []
    for code in codes:
        hist = pd.read_parquet(
            c.clean / "archive" / "daily" / f"{code}.parquet",
            columns=["date", "close", "close_hfq", "factor"],
        )
        f = factor_series(pd.read_parquet(base / f"{code}_factor.parquet"), hist.date.max())
        vendor = normalize(pd.read_parquet(base / f"{code}_hfq.parquet"), "sina", code, True, c)
        source = vendor[["date", "close_hfq"]].rename(columns={"close_hfq": "quoted"})
        x = (
            hist[hist.date >= c.quality["comparison_start"]]
            .merge(source, on="date", how="left", validate="1:1")
            .sort_values("date")
        )
        x["sina_factor"] = f.reindex(x.date, method="ffill").to_numpy()
        # Rebuilding a vendor price from that vendor's factor is not an independent test.
        rebuilt = (x.close * x.sina_factor).round(c.data["actions"]["price_decimals"])
        diff = (rebuilt - x.quoted).abs()
        ratio = x.factor / x.sina_factor
        absolute = (x.close_hfq - x.quoted).abs()
        later = tail[tail.code.eq(code)].merge(source, on="date", how="left", validate="1:1")
        later_diff = (later.close_hfq_est - later.quoted).abs()
        tol = c.quality["price_tolerance"]
        rows.append(
            dict(
                code=code,
                sessions=len(x),
                factor_base_ratio=ratio.iloc[0],
                factor_end_ratio=ratio.iloc[-1],
                max_factor_drift=(ratio / ratio.iloc[0] - 1).abs().max(),
                abs_max=absolute.max(),
                worst_day=x.loc[absolute.idxmax(), "date"],
                vendor_rebuild_max=diff.max(),
                vendor_rebuild_pass=bool(diff.notna().all() and diff.le(tol).all()),
                tail_sessions=len(later),
                tail_est_compared=int(later_diff.count()),
                tail_est_abs_max=later_diff.max(),
                tail_est_abs_pass=bool(
                    len(later) and later_diff.notna().all() and later_diff.le(tol).all()
                ),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(c.reports / "factor_diagnostics.csv", index=False)
    return dict(
        sample=len(df),
        sessions=int(df.sessions.sum()),
        same_vendor_rebuilt=int(df.vendor_rebuild_pass.sum()),
        comparable_tail=int(df.tail_est_compared.sum()),
        tail_abs_within_tolerance=int(df.tail_est_abs_pass.sum()),
    )


def run(c: Settings, offline: bool) -> dict[str, Any]:
    dest = c.reports / "diagnostics.json"
    dest.unlink(missing_ok=True)
    (c.reports / "interruptions.json").unlink(missing_ok=True)
    meta = json.loads((c.reports / "metadata.json").read_text())
    quality = json.loads((c.reports / "archive_quality.json").read_text())
    if quality["through"] != c.data["seed"]["end"] or quality["tail"]["missing"]:
        raise ValueError("快照日期或日包覆盖不匹配")
    if not offline:
        fetch(c, Requests(c), meta["sample"])
    source = c.raw / "actions" / "gbbq.parquet"
    caps, div = events(c, pd.read_parquet(source), meta["end"])
    out = dict(
        as_of=meta["end"],
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        estimates=estimates(c, caps, div, meta["end"], offline),
        factors=factor_diagnostics(c, meta["sample"]),
    )
    json_write(dest, out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    c = settings(args.config)
    log_setup(c)
    logging.info("仅限诊断 %s", run(c, args.offline))
