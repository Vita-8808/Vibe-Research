"""Verified AkShare schema, BaoStock fallback and resumable daily acquisitions."""

from __future__ import annotations

import argparse
import inspect
import logging
import random
import sys
import time
from collections import Counter
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests

from .common import Settings, dates, json_write, log_setup, settings

AUX = {
    "calendar": ("calendar_trade_date_hist_sina", {}),
    "sh": ("stock_info_sh_name_code", {"symbol": "主板A股"}),
    "star": ("stock_info_sh_name_code", {"symbol": "科创板"}),
    "sz": ("stock_info_sz_name_code", {"symbol": "A股列表"}),
    "sh_out": ("stock_info_sh_delist", {"symbol": "全部"}),
    "sz_out": ("stock_info_sz_delist", {"symbol": "终止上市公司"}),
    "renames": ("stock_info_sz_change_name", {"symbol": "简称变更"}),
}
LISTS = {
    "sh": ["证券代码", "证券简称", "上市日期"],
    "star": ["证券代码", "证券简称", "上市日期"],
    "sz": ["A股代码", "A股简称", "A股上市日期"],
    "sh_out": ["公司代码", "公司简称", "上市日期", "暂停上市日期"],
    "sz_out": ["证券代码", "证券简称", "上市日期", "终止上市日期"],
}
EM = {
    "日期": "date",
    "股票代码": "code",
    "开盘": "open",
    "最高": "high",
    "最低": "low",
    "收盘": "close",
    "成交量": "volume",
    "成交额": "amount",
    "涨跌幅": "pct_chg",
    "换手率": "turnover",
}
OHLC = ["open", "high", "low", "close"]


def check_ak(c: Settings) -> Any:
    if version("akshare") != c.fetch["akshare_version"]:
        raise RuntimeError("请安装 requirements.txt 指定的 AkShare 版本并重新核对字段")
    import akshare as ak
    from akshare.utils.context import config

    config.set_timeout(c.fetch["timeout_seconds"])
    for fn in [v[0] for v in AUX.values()] + [
        "stock_zh_a_hist_em",
        "stock_zh_a_hist_tx",
        "stock_zh_a_hist_sina",
        "index_hist_csindex",
    ]:
        logging.debug("%s%s", fn, inspect.signature(getattr(ak, fn)))
    return ak


class Requests:
    def __init__(self, c: Settings):
        self.cfg = c
        self.last = 0.0
        self.disabled: set[str] = set()
        self.failures: Counter[str] = Counter()

    def call(self, key: str, fn: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        import akshare.exceptions as exceptions

        cfg = self.cfg.fetch
        if key in self.disabled:
            raise RuntimeError(f"{key} 已暂停")
        for attempt in range(cfg["retries"] + 1):
            time.sleep(max(0, self.last + cfg["interval_seconds"] - time.monotonic()))
            self.last = time.monotonic()
            try:
                frame = fn()
                if frame.empty:
                    raise ValueError("空响应")
                self.failures[key] = 0
                return frame
            except Exception as exc:
                logging.warning("%s 第%d次请求失败 %s", key, attempt + 1, type(exc).__name__)
                if isinstance(exc, exceptions.RateLimitError):
                    self.disabled.add(key)
                    raise
                if attempt >= cfg["retries"]:
                    if not isinstance(
                        exc,
                        (requests.ConnectionError, requests.Timeout, TimeoutError, ConnectionError),
                    ):
                        self.failures[key] = 0
                        raise
                    self.failures[key] += 1
                    if self.failures[key] >= cfg["max_consecutive_failures"]:
                        self.disabled.add(key)
                    raise
                time.sleep(cfg["backoff_seconds"] * (2**attempt))
        raise RuntimeError("重试配置异常")


def calendar(c: Settings, frame: pd.DataFrame) -> list[str]:
    values = dates(frame.trade_date)
    if values.isna().any() or values.duplicated().any():
        raise ValueError("日历重复或缺日期")
    end = c.cutoff()
    days = sorted(values[values <= end].tolist())
    start = str(c.data["start_date"])
    n = c.data["warmup_sessions"]
    prev = [d for d in days if d < start]
    if (
        len(prev) < n
        or not days
        or days[-1] < start
        or (pd.Timestamp(end) - pd.Timestamp(days[-1])).days > c.fetch["max_calendar_lag_days"]
    ):
        raise ValueError("交易日历缺失、过期或预热不足")
    return (prev[-n:] if n else []) + [d for d in days if d >= start]


def universe(c: Settings, frames: dict[str, pd.DataFrame], days: list[str]) -> pd.DataFrame:
    rows = []
    for k, fields in LISTS.items():
        if k not in frames:
            continue
        x = frames[k][fields].copy()
        x.columns = ["code", "name", "listed", "delisted"][: len(fields)]
        x["code"] = x.code.astype(str).str.zfill(6)
        x["listed"] = dates(x.listed)
        x["delisted"] = dates(x.delisted) if "delisted" in x else None
        x["list_source"] = k
        rows.append(x)
    df = pd.concat(rows, ignore_index=True)
    # Latest identifiers can include back-mapped prices. Use half-open intervals
    # for both legs, keeping the original listing date for listing age.
    df["valid_from"] = df.listed
    df["valid_until"] = df.delisted
    for event in c.data["code_changes"]:
        mask = df.code.eq(event["new"])
        if not mask.any():
            continue
        old = df.loc[mask].copy()
        old["code"], old["name"] = event["old"], event["name"]
        old["valid_until"] = event["effective"]
        old["list_source"] = "code_change"
        df.loc[mask, "valid_from"] = event["effective"]
        df = pd.concat([df, old], ignore_index=True)
    for code, rule in c.data["final_sessions"].items():
        until = (pd.Timestamp(rule["last"]) + pd.Timedelta(days=1)).date().isoformat()
        df.loc[df.code.eq(code) & df.delisted.notna(), "valid_until"] = until
    df["board"] = df.code.map(c.board)
    df = df[
        df.code.str.fullmatch(r"\d{6}")
        & (df.board != "")
        & (df.valid_from.isna() | (df.valid_from <= days[-1]))
        & (df.valid_until.isna() | (df.valid_until > days[0]))
    ].copy()
    df["ambiguous"] = df.code.duplicated(keep=False) | df.listed.isna()
    if df.valid_until.isna().sum() < c.quality["min_active_stocks"]:
        raise ValueError("证券清单明显不全")
    return df.sort_values(["code", "listed"]).reset_index(drop=True)


def sample(c: Settings, stocks: pd.DataFrame) -> list[str]:
    q = c.quality
    randomizer = random.Random(q["sample_seed"])
    picked = []
    for b, n in q["sample_by_board"].items():
        eligible = stocks[
            (stocks.board == b)
            & stocks.get("valid_until", stocks.delisted).isna()
            & ~stocks.ambiguous
            & (stocks.listed <= q["comparison_start"])
        ]
        picked += randomizer.sample(sorted(eligible.code.unique()), n)
    return picked


def sh_delist_detail(c: Settings) -> pd.DataFrame:
    """Keep STOCK_TYPE, which the installed high-level wrapper drops for dual-listed companies."""
    response = requests.get(
        "https://query.sse.com.cn/commonQuery.do",
        params={
            "sqlId": "COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L",
            "isPagination": "true",
            "STOCK_CODE": "",
            "CSRC_CODE": "",
            "REG_PROVINCE": "",
            "STOCK_TYPE": "1,2,8",
            "COMPANY_STATUS": "3",
            "type": "inParams",
            "pageHelp.cacheSize": "1",
            "pageHelp.beginPage": "1",
            "pageHelp.pageSize": str(c.quality["sse_page_size"]),
            "pageHelp.pageNo": "1",
            "pageHelp.endPage": "1",
        },
        headers={"Referer": "https://www.sse.com.cn/"},
        timeout=c.fetch["timeout_seconds"],
    )
    response.raise_for_status()
    rows = response.json()["result"]
    if len(rows) >= c.quality["sse_page_size"]:
        raise ValueError("退市清单可能存在下一页")
    return pd.DataFrame(rows)


def resolve_sh(c: Settings, full: pd.DataFrame, previous: pd.DataFrame) -> pd.DataFrame:
    x = full.loc[full.STOCK_TYPE.astype(str).isin(c.quality["sse_equity_types"])].copy()
    keys = ["A_STOCK_CODE", "COMPANY_ABBR", "LIST_DATE", "DELIST_DATE"]
    x = x[keys]
    x.columns = LISTS["sh_out"]
    if x["公司代码"].duplicated().any() or not set(
        previous.loc[
            previous["公司代码"].str.startswith(tuple(c.data["exchange_prefixes"]["sh"])),
            "公司代码",
        ]
    ).issubset(x["公司代码"]):
        raise ValueError("上交所退市明细不完整")
    for k in ["上市日期", "暂停上市日期"]:
        x[k] = dates(x[k].astype(str))
    return x


def prepare(c: Settings, client: Requests, cached: bool = False) -> tuple[list[str], pd.DataFrame]:
    for name in ("acceptance", "archive_quality", "direct_quality", "diagnostics", "interruptions"):
        (c.reports / f"{name}.json").unlink(missing_ok=True)
    ak = check_ak(c)
    frames = {}
    errors = []
    path = c.raw / "aux"
    for key, (fn, kwargs) in AUX.items():
        file = path / (key + ".parquet")
        try:
            x = (
                pd.read_parquet(file)
                if cached
                else client.call(key, partial(getattr(ak, fn), **kwargs))
            )
            if key in LISTS:
                x[LISTS[key]]
            if not cached:
                c.save(x, file)
            frames[key] = x
        except Exception as exc:
            if key in ("sh", "sz", "star", "calendar"):
                raise
            errors.append(key)
            logging.warning("缺少辅助表 %s %s", key, type(exc).__name__)
    if "sh_out" in frames and frames["sh_out"]["公司代码"].duplicated().any():
        try:
            detail = path / "sh_out_full.parquet"
            full = (
                pd.read_parquet(detail)
                if cached
                else client.call("sh_out_full", lambda: sh_delist_detail(c))
            )
            frames["sh_out"] = resolve_sh(c, full, frames["sh_out"])
            if not cached:
                c.save(full, detail)
        except Exception as exc:
            logging.warning("退市身份待复核 %s", type(exc).__name__)
            errors.append("sh_out_full")
    days = calendar(c, frames["calendar"])
    stocks = universe(c, frames, days)
    c.save(pd.DataFrame({"date": days}), c.clean / "calendar.parquet")
    c.save(stocks, c.clean / "listings.parquet")
    renames = frames.get("renames", pd.DataFrame(columns=["证券代码", "变更日期", "变更后简称"]))
    names = renames[["证券代码", "变更日期", "变更后简称"]].copy()
    names.columns = ["code", "date", "name"]
    names["date"] = dates(names.date)
    names = names[names.date <= days[-1]].drop_duplicates(["code", "date"], keep=False)
    c.save(names, c.clean / "name_changes.parquet")
    for symbol in c.data["index_codes"]:
        try:
            file = path / f"index_{symbol}.parquet"
            x = (
                pd.read_parquet(file)
                if cached
                else client.call(
                    "index" + symbol,
                    partial(
                        ak.index_hist_csindex,
                        symbol=symbol,
                        start_date=days[0].replace("-", ""),
                        end_date=days[-1].replace("-", ""),
                    ),
                )
            )
            if not cached:
                c.save(x, file)
            a = x.rename(columns={**EM, "指数代码": "code"})[["date", "code", *OHLC]].copy()
            a["date"] = dates(a.date)
            a = a[a.date.isin(days)].sort_values("date")
            if a.date.tolist() != days or not a.code.eq(symbol).all() or not a.close.gt(0).all():
                raise ValueError("指数覆盖不全")
            c.save(a, c.clean / "index.parquet")
            break
        except Exception as exc:
            logging.warning("指数 %s %s", symbol, type(exc).__name__)
    else:
        raise RuntimeError("无覆盖整个日历的有效基准")
    json_write(
        c.reports / "metadata.json",
        dict(
            start=days[0],
            end=days[-1],
            sessions=len(days),
            listings=len(stocks),
            issues=errors,
            index=symbol,
            akshare=version("akshare"),
            sample=sample(c, stocks),
        ),
    )
    return days, stocks


def repo_sources(c: Settings) -> Path:
    p = (c.base / c.data["tdx_source_dir"]).resolve()
    if not (p / "sources" / "astock_ported.py").exists():
        raise FileNotFoundError("需要 Vibe-Research 现有的数据脚本目录")
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
    return p


def query(
    c: Settings, source: str, code: str, start: str, end: str, adjusted: bool
) -> pd.DataFrame:
    sym = c.symbol(code)
    if source == "baostock":
        repo_sources(c)
        from sources.baostock_src import baostock_kdata

        fields = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"
        return pd.DataFrame(baostock_kdata(code, start, end, fields, "1" if adjusted else "3"))
    ak = check_ak(c)
    api = {
        "em": ak.stock_zh_a_hist_em,
        "sina": ak.stock_zh_a_hist_sina,
        "tx": ak.stock_zh_a_hist_tx,
    }[source]
    return api(
        symbol=code if source == "em" else sym,
        start_date=start.replace("-", ""),
        end_date=end.replace("-", ""),
        adjust="hfq" if adjusted else "",
    )


def normalize(x: pd.DataFrame, source: str, code: str, adjusted: bool, c: Settings) -> pd.DataFrame:
    x = x.rename(columns={**EM, "turn": "turnover", "pctChg": "pct_chg", "isST": "is_st"}).copy()
    x["date"] = dates(x.date)
    if x.date.isna().any() or (
        "code" in x and not x.code.astype(str).str.split(".").str[-1].eq(code).all()
    ):
        raise ValueError("日期或代码错误")
    if "tradestatus" in x:
        x = x[x.tradestatus.astype(str) == "1"].copy()
    if adjusted:
        return x[["date", *OHLC]].rename(columns={v: v + "_hfq" for v in OHLC})
    if source != "em":
        x["volume"] = pd.to_numeric(x.volume, errors="coerce") / c.data["shares_per_lot"]
    if source in {"sina", "tx"}:
        x["turnover"] = x.turnover * 100
        # These feeds do not expose an independent vendor pct_chg. Never validate against a derived value.
        x["pct_chg"] = float("nan")
    if "is_st" not in x:
        x["is_st"] = pd.NA
    return x[["date", *OHLC, "volume", "amount", "turnover", "pct_chg", "is_st"]]


def pair(
    c: Settings,
    client: Requests,
    source: str,
    code: str,
    sessions: list[str],
    comparison: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = c.raw / ("compare" if comparison else "daily") / source
    outputs = []
    for adjusted in (False, True):
        file = folder / f"{code}_{'hfq' if adjusted else 'raw'}.parquet"
        old = pd.read_parquet(file) if file.exists() else None
        start, end = sessions[0], sessions[-1]
        if old is not None and not old.empty:
            known = dates(old.rename(columns=EM).date)
            if known.min() <= start or known.min() in sessions[: c.fetch["overlap_sessions"]]:
                if known.max() >= end:
                    outputs.append(normalize(old, source, code, adjusted, c))
                    continue
                prior = [d for d in sessions if d <= known.max()]
                if prior:
                    start = prior[-min(len(prior), c.fetch["overlap_sessions"])]
        new = client.call(
            source,
            partial(query, c, source, code, start, end, adjusted),
        )
        norm = normalize(new, source, code, adjusted, c)
        if norm.empty or norm.date.min() < start or norm.date.max() > end:
            raise ValueError("返回日期不在请求范围")
        if old is not None and not old.empty:
            olddates = dates(old.rename(columns=EM).date)
            overlap = normalize(old, source, code, adjusted, c).merge(
                norm, on="date", suffixes=("_old", "")
            )
            fields = (
                [v + "_hfq" for v in OHLC]
                if adjusted
                else [*OHLC, "volume", "amount", "turnover", "pct_chg", "is_st"]
            )
            for field in fields:
                left = pd.to_numeric(overlap[field], errors="coerce")
                right = pd.to_numeric(overlap[field + "_old"], errors="coerce")
                if not (left.eq(right) | (left.isna() & right.isna())).fillna(False).all():
                    raise ValueError(f"增量重叠区间 {field} 发生修订，须全量复核")
            new = pd.concat(
                [old[~olddates.isin(dates(new.rename(columns=EM).date))], new], ignore_index=True
            )
        c.save(new, file)
        outputs.append(normalize(new, source, code, adjusted, c))
    # Never expose cached observations after a truncated research cutoff.
    a, b = outputs
    return (a[a.date.isin(sessions)].copy(), b[b.date.isin(sessions)].copy())


def direct(
    c: Settings, client: Requests, days: list[str], stocks: pd.DataFrame, codes: list[str]
) -> None:
    # An earlier success must never act as the manifest for today's interrupted run.
    json_write(c.reports / "fetch_state.json", {"end": days[-1], "finished": False})
    states = []
    for code in codes:
        row = stocks[(stocks.code == code) & ~stocks.ambiguous]
        if len(row) != 1:
            states.append((code, "", "身份缺失或冲突"))
            continue
        item = row.iloc[0]
        start = item.get("valid_from", item.listed)
        stop = item.get("valid_until", item.delisted)
        ss = [d for d in days if d >= start and (pd.isna(stop) or d < stop)]
        if not ss:
            continue
        for source in c.data["sources"]:
            if source in client.disabled:
                continue
            try:
                x, y = pair(c, client, source, code, ss)
                both = x.merge(y, on="date", how="outer", validate="1:1", indicator=True)
                latest_ok = both.date.max() == ss[-1]
                if not latest_ok and source == "baostock" and not both.empty:
                    orig = pd.read_parquet(c.raw / "daily" / source / f"{code}_raw.parquet")
                    halted = set(orig.loc[orig.tradestatus.astype(str) == "0", "date"])
                    latest_ok = all(d in halted for d in ss if d > both.date.max())
                if both.empty or not both._merge.eq("both").all() or not latest_ok:
                    raise ValueError("不复权与后复权不同步或末日无数据")
                both["source"] = source
                c.save(both.drop(columns="_merge"), c.raw / "pairs" / (code + ".parquet"))
                states.append((code, source, "ok"))
                break
            except Exception as exc:
                logging.warning("%s %s %s", code, source, type(exc).__name__)
        else:
            states.append((code, "", "未完成"))
    pd.DataFrame(states, columns=["code", "source", "status"]).to_csv(
        c.reports / "fetch.csv", index=False
    )
    if len({source for _, source, status in states if status == "ok"}) > 1:
        raise RuntimeError("数据源混用，本次清单不可清洗")
    json_write(
        c.reports / "fetch_state.json", {"start": days[0], "end": days[-1], "finished": True}
    )
    if len(states) != len(codes) or any(r[2] != "ok" for r in states):
        raise RuntimeError("部分股票未完成，详见 fetch.csv")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--cached-meta", action="store_true")
    p.add_argument("--mode", choices=["full", "sample", "metadata", "archive"], default="full")
    args = p.parse_args()
    c = settings(args.config)
    log_setup(c)
    client = Requests(c)
    days, stocks = prepare(c, client, args.cached_meta)
    if args.mode == "archive":
        from .archive import bootstrap

        bootstrap(c, client, days)
    elif args.mode != "metadata":
        codes = sample(c, stocks) if args.mode == "sample" else sorted(stocks.code.unique())
        direct(c, client, days, stocks, codes)


if __name__ == "__main__":
    main()
