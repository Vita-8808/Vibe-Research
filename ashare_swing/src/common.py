"""Paths, cutoffs and the small amount of shared I/O for the data pipeline."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yaml


@dataclass(frozen=True)
class Settings:
    data: dict[str, Any]
    fetch: dict[str, Any]
    quality: dict[str, Any]
    base: Path

    @property
    def raw(self) -> Path:
        return self.base / self.data["root"] / "raw"

    @property
    def clean(self) -> Path:
        return self.base / self.data["root"] / "clean"

    @property
    def reports(self) -> Path:
        return self.base / self.data["reports"]

    def board(self, code: str) -> str:
        return next((k for k, v in self.data["boards"].items() if code[:3] in v), "")

    def symbol(self, code: str) -> str:
        if len(code) != 6 or not code.isdigit() or not self.board(code):
            raise ValueError("代码超出研究范围")
        return next(k for k, v in self.data["exchange_prefixes"].items() if code[:3] in v) + code

    def cutoff(self, now: datetime | None = None) -> str:
        tz = ZoneInfo(self.data["timezone"])
        local = (now or datetime.now(tz)).astimezone(tz)
        last = local.date() - timedelta(
            days=int(local.strftime("%H:%M") < self.data["close_cutoff"])
        )
        arg = str(self.data["end_date"])
        return min(str(last), arg) if arg != "latest" else str(last)

    def save(self, frame: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            frame.to_parquet(tmp, index=False, compression=self.data["compression"])
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def settings(path: str | Path = "config.yaml") -> Settings:
    source = Path(path).resolve()
    doc = yaml.safe_load(source.read_text(encoding="utf-8"))
    c = Settings(**doc, base=source.parent)
    if sum(c.quality["sample_by_board"].values()) != c.quality["sample_size"]:
        raise ValueError("抽样配额不等于样本数")
    c.reports.mkdir(exist_ok=True, parents=True)
    return c


def log_setup(c: Settings) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(c.reports / "run.log", encoding="utf8"),
        ],
    )


def json_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    tmp.replace(path)


def dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.strftime("%Y-%m-%d")
