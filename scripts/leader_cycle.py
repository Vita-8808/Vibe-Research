"""沪深短线情绪研究。只读取行情，不生成交易委托。Python 3.11+。"""

import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

BJ = timezone(timedelta(hours=8))
KEYS = ("zt", "zb", "dt", "yzt")


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def pct(a, b):
    return 100 * a / b if b else None


def num(v):
    return type(v) in (int, float) and math.isfinite(v)


def read_day(path, day, live=False):
    pools = {}
    refs = {}
    stamps = []
    today = datetime.now(BJ)
    for k in KEYS:
        name = "em_" + k + "_pool"
        obj = json.loads((path / day / "fetch" / (name + ".json")).read_text(encoding="utf8"))
        check(
            obj["status"] == "ok" and obj["script"] == name and obj["primary_source"] == "eastmoney",
            name + " 源异常",
        )
        check(str(obj["extra"]["date"]).replace("-", "") == day, name + " 请求日期错位")
        stamp = datetime.fromisoformat(obj["fetched_at"]).astimezone(BJ)
        stamps.append(stamp)
        check(day <= stamp.strftime("%Y%m%d") and stamp <= today + timedelta(seconds=10), "抓取时间异常")
        if live:
            check(
                stamp.strftime("%Y%m%d") == day and (today - stamp).total_seconds() < 240, "快照不新鲜"
            )
        elif day == stamp.strftime("%Y%m%d"):
            check(stamp.strftime("%H%M") >= "1515", "盘后确认时间未到")
        files = obj["extra"]["raw_files"]
        check(len(files) == 1, "原始来源数量异常")
        src = (path / day / files[0]).resolve()
        check(src.is_relative_to((path / day / "raw").resolve()), "路径错误")
        raw = src.read_bytes()
        packet = json.loads(raw)
        check(packet["rc"] == 0, name + " 业务失败")
        data = packet["data"]
        q = str(data["qdate"])
        check(len(q) == 8 and q.isdigit() and day <= q <= stamp.strftime("%Y%m%d"), "行情日期异常")
        # 历史接口 qdate 指最新行情日。请求日由 envelope、交易日历、昨日池交叉核对。
        if day == stamp.strftime("%Y%m%d"):
            check(day == q, "当日行情非当日")
        rows = data["pool"]
        check(
            isinstance(rows, list) and data["tc"] == len(rows) == obj["evidence"][0]["value"],
            name + " 不完整",
        )
        by = {r["c"]: r for r in rows}
        check(len(by) == len(rows) and all(len(c) == 6 and c.isdigit() for c in by), name + " 代码异常")
        pools[k] = by
        refs[k] = dict(
            fetched_at=stamp.isoformat(),
            qdate=q,
            raw_ref=files[0],
            sha256=hashlib.sha256(raw).hexdigest(),
        )
    check((max(stamps) - min(stamps)).total_seconds() <= 180, "采样跨度过大")
    return pools, refs


def indicators(p):
    z, b, d, y = [p[k] for k in KEYS]
    check(not (z.keys() & b.keys() or z.keys() & d.keys()), "涨停池与炸板或跌停池冲突")
    check(len(z) + len(b) > 0 and len(y) > 0, "分母不足")
    check(
        all(
            num(r["zdp"]) and abs(r["zdp"]) <= 35 and type(r["ylbc"]) == int and r["ylbc"] >= 1
            for r in y.values()
        ),
        "昨日池字段异常",
    )
    check(all(type(r["lbc"]) == int and r["lbc"] >= 1 for r in z.values()), "连板字段异常")
    check(all(r["lbc"] == (y[c]["ylbc"] + 1 if c in y else 1) for c, r in z.items()), "连板与昨日池错位")
    ys = {c for c, r in y.items() if r["ylbc"] == 1}
    yv = [r["zdp"] for r in y.values()]
    group = Counter(r.get("hybk") for r in z.values() if r.get("hybk"))
    first = len(z.keys() - y.keys())
    attempted = first + len(b.keys() - y.keys())
    return dict(
        U=len(z),
        B=len(b),
        D=len(d),
        S=pct(len(z), len(z) + len(b)),
        broken=pct(len(b), len(z) + len(b)),
        H=max((r["lbc"] for r in z.values()), default=0),
        Y=statistics.mean(yv),
        red=pct(sum(n > 0 for n in yv), len(y)),
        y_count=len(yv),
        median=statistics.median(yv),
        first=first,
        attempts=attempted,
        F=pct(first, attempted),
        up2=len(ys & z.keys()),
        base1=len(ys),
        promotion=pct(len(ys & z.keys()), len(ys)),
        leaders=group.most_common(3),
        sector_share=pct(max(group.values()), len(z))
        if group and sum(group.values()) == len(z)
        else None,
    )


def phase(m, p):
    u, b, d, s, y, f = (m[n] for n in ["U", "B", "D", "S", "Y", "F"])
    if min(m["y_count"], p["y_count"], m["attempts"], p["attempts"]) < 10 or f is None or p["F"] is None:
        return "待确认", "样本不足"
    if d >= u and y <= -2 and s < 65:
        return "冰点", "跌停不少于涨停，昨日强股均跌至少2%，封板率低于65%"
    if y < 0 and d >= 10 and d > p["D"] and (s < 65 or u < p["U"] * 0.75):
        return "退潮", "昨日强股转弱，跌停扩大且封板或涨停数量偏弱"
    if u >= 90 and s >= 75 and y >= 2 and d <= 10:
        return "高潮", "高涨停数、高封板率、昨日强股延续且跌停有限"
    if (
        y > 0
        and d < p["D"]
        and u > p["U"]
        and (p["Y"] <= 0 or p["D"] >= 20 or p["S"] < 60 or (p["Y"] < 1 and y - p["Y"] >= 1))
    ):
        return "修复", "昨日强股均涨，涨停增加且跌停减少，前一日存在压力"
    if s < 60 or f <= p["F"] - 15 or u <= p["U"] * 0.7 or y <= p["Y"] - 1.5:
        return "分歧", "、".join(
            t
            for flag, t in [
                (s < 60, "封板率低于60%"),
                (f <= p["F"] - 15, "首板封板率下降至少15个百分点"),
                (u <= p["U"] * 0.7, "涨停数下降至少30%"),
                (y <= p["Y"] - 1.5, "昨日涨停均涨幅下降至少1.5个百分点"),
            ]
            if flag
        )
    if y >= 1 and s >= 70 and d <= 10 and u >= 50 and (s > p["S"] or y > p["Y"]):
        return "升温", "强股延续，封板率或昨日强股表现改善"
    return "混合", "信号未达单一阶段的条件"


def evaluate(day, now, prev, live=False):
    a = indicators(now)
    p = indicators(prev)
    check(
        {c: r["lbc"] for c, r in prev["zt"].items()} == {c: r["ylbc"] for c, r in now["yzt"].items()},
        "昨日涨停样本与上一交易日不一致",
    )
    tag, why = ("盘中暂估", "仅报告当前四池，收盘后复核") if live else phase(a, p)
    return dict(
        date=day, phase=tag, reason=why, metrics=a, previous=p, source="东方财富四池", research_only=True
    )


def fetch(script, out, day):
    check(not (out / day).exists(), "运行目录已有同日数据，请使用新目录")
    for k in KEYS:
        ep = "em_" + k + "_pool"
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--endpoint",
                ep,
                "--args",
                json.dumps({"date": day}),
                "--out-dir",
                str(out / day),
            ],
            timeout=55,
            capture_output=True,
        )
        check(res.returncode == 0, ep + " 获取失败或不完整")
        time.sleep(1.2)
