"""Bounded public-source collection and daily snapshot adapter."""

import json
import re
from datetime import datetime
from pathlib import Path

import leader_cycle
from leader_models import CN, evaluate


def read_cycle(out, day, previous, online):
    root = out / "cycle"
    day, previous = [d.replace("-", "") for d in (day, previous)]
    script = Path(__file__).resolve().parents[1] / ".agents/skills/data-access/scripts/fetch_endpoint.py"
    if online:
        for d in (day, previous):
            leader_cycle.fetch(script, root, d)
    current, refs = leader_cycle.read_day(root, day)
    prior, prev_refs = leader_cycle.read_day(root, previous)
    result = leader_cycle.evaluate(day, current, prior)
    result["refs"] = {day: refs, previous: prev_refs}
    return set(current["zt"]), result


def collect(day, request):
    def page(scope, num):
        packet = request(
            "/api/qt/clist/get",
            params=dict(
                fs=scope,
                pn=str(num),
                pz="100",
                fields="f12,f14,f124",
                po="1",
                np="1",
                fltt="2",
                fid="f3" if scope.startswith("m:") else "f12",
            ),
            timeout=8,
        )
        if packet["rc"] != 0 or not packet["data"]["diff"]:
            raise ValueError("empty response")
        data = packet["data"]
        for row in data["diff"]:
            stamp = datetime.fromtimestamp(int(row["f124"]), CN)
            if stamp.date().isoformat() != day or stamp.hour < 15:
                raise ValueError("stale quote")
        return data["diff"], int(data["total"])

    boards, total = page("m:90+t:3", 1)
    if len(boards) < min(10, total) or len(set(b["f12"] for b in boards)) != len(boards):
        raise ValueError("partial board ranking")
    result, gaps = [], []
    for board in boards[:10]:
        key = board["f12"]
        if not re.fullmatch(r"BK[0-9]+", key):
            gaps.append("题材编码异常")
            continue
        codes = []
        try:
            for n in range(1, 13):
                rows, count = page("b:" + key, n)
                if n == 1:
                    expected = count
                if count != expected:
                    raise ValueError("membership changed")
                codes.extend(r["f12"] for r in rows)
                if len(codes) >= expected:
                    break
            if len(set(codes)) != expected or len(codes) != expected:
                raise ValueError("truncated membership")
            result.append(dict(id=key, name=board["f14"], codes=codes, total=expected))
        except Exception as exc:
            gaps.append(f"{key} 成分待核 {type(exc).__name__}")
    return result, gaps


def snapshot(frames, old, top, index_pct, out, patterns, evidence=None, request=None):
    day = str(top.date.iloc[0])
    gaps = []
    previous = str(frames[-2].date.iloc[0])
    evidence = dict(evidence or {})
    cycle = None
    try:
        limits, cycle = read_cycle(out, day, previous, request is None)
    except Exception as exc:
        gaps.append("两日四池待核 " + type(exc).__name__)
        limits = None
    if cycle:
        if evidence.get("phase", cycle["phase"]) != cycle["phase"]:
            raise ValueError("情绪阶段冲突")
        if not evidence:
            evidence = dict(date=day, previous=previous, source=cycle["source"])
        evidence["phase"] = cycle["phase"]
    try:
        if evidence and "themes" in evidence:
            if evidence.get("date") != day or not evidence.get("source"):
                raise ValueError("membership mismatch")
            themes, missing = evidence["themes"], []
        elif request is None:
            from sources._http import capture
            from sources.eastmoney import _push2_json

            with capture(str(out), "eastmoney", "leader_concepts"):
                themes, missing = collect(day, _push2_json)
        else:
            themes, missing = collect(day, request)
        gaps.extend(missing)
    except Exception as exc:
        themes = []
        gaps.append("题材榜待核 " + type(exc).__name__)
    report = evaluate(frames, old, top, themes, limits, index_pct, evidence or {}, patterns)
    report["cycle"] = cycle
    report["gaps"].extend(gaps)
    report["selection_status"] = (
        "有研究观察" if report["shortlist"] else "筛选未完成" if report["gaps"] else "已查范围无触发"
    )
    report["scope"] = (
        evidence["source"]
        if evidence and "themes" in evidence
        else "东财概念涨幅前10，逐个取全成分；指数为通达信上证指数"
    )
    for filename, value in (
        ("leader_review", report),
        ("leader_members", dict(date=day, themes=themes)),
    ):
        (out / (filename + ".json")).write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8"
        )
    return report
