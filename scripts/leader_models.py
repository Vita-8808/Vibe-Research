"""Close-only research. Scores cannot bypass missing evidence or risk vetoes."""

import math
from datetime import datetime, timedelta, timezone
from statistics import mean
from urllib.parse import urlsplit

CN = timezone(timedelta(hours=8))
WEIGHTS = dict(
    cycle=15, theme=20, capacity=20, history=10, pullback=10, news=10, price_volume=10, support=5
)


def level(score):
    return (
        "核心研究"
        if score >= 90
        else "重点观察"
        if score >= 80
        else "普通观察"
        if score >= 70
        else "过滤"
    )


def confirmed_news(item, start, asof):
    try:
        url = urlsplit(item["url"])
        stamp = datetime.fromisoformat(item["published"])
        host = url.hostname or ""
        return (
            url.scheme == "https"
            and any(
                host == d or host.endswith("." + d)
                for d in ("gov.cn", "sse.com.cn", "szse.cn", "cninfo.com.cn", "bse.cn")
            )
            and item.get("material_new") is True
            and bool(item["impact"].strip())
            and start < stamp <= asof
        )
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def score(model, metrics, proof, day, previous, phase):
    # All optional confirmations are positive attestations, never defaults.
    cutoff = datetime.fromisoformat(day + "T15:00:00+08:00")
    since = datetime.fromisoformat(previous + "T15:00:00+08:00")
    news = confirmed_news(proof.get("news"), since, cutoff)
    cycle = {"升温": 15, "修复": 12, "高潮": 8, "混合": 5, "分歧": 3}.get(phase, 0)
    history = proof.get("history_verified") is True and metrics["has_limit"]
    pullback = metrics["setup"] and history
    strong = metrics["theme_ok"]
    position = {1: 20, 2: 16, 3: 12}.get(metrics["rank"], 0)
    support = proof.get("support") is True
    parts = dict(
        cycle=cycle,
        theme=20 if strong else 0,
        capacity=position,
        history=10 if history else 0,
        pullback=10 if pullback else 0,
        news=10 if news else 0,
        price_volume=10 if metrics[model] else 0,
        support=5 if support else 0,
    )
    gates = dict(
        cycle=cycle > 0,
        breadth=metrics["breadth"] >= 0.55,
        theme=strong,
        relative_strength=metrics["leader"],
        capacity=model == "B" or position > 0,
        setup=model == "A" or pullback,
        price_volume=metrics[model],
        news=news,
        support=support,
        tradable=metrics["tradable"],
    )
    industry = proof.get("industry") or {}
    gates["industry"] = (
        industry.get("complete") is True
        and industry.get("size", 0) >= 10
        and 0.6 <= industry.get("breadth", 0) <= 1
        and 0 < industry.get("gain", 0) < 1
    )
    for key in ("identity_age", "risk_clear", "liquidity", "actions_clear"):
        gates[key] = proof.get(key) is True
    if model == "A":
        gates["new_theme"] = proof.get("new_theme") is True
    total = sum(parts.values())
    incomplete = [
        k
        for k in (
            "identity_age",
            "risk_clear",
            "liquidity",
            "actions_clear",
            "support",
            "news",
            "industry",
        )
        if k not in proof
    ]
    if model == "A" and "new_theme" not in proof:
        incomplete.append("new_theme")
    if model == "B" and "history_verified" not in proof:
        incomplete.append("history_verified")
    if total < 70:
        gates["score"] = False
    missing = [key for key, ok in gates.items() if not ok]
    return dict(
        model=model,
        score=total,
        parts=parts,
        tier=level(total),
        blocked=missing,
        unverified=incomplete,
        research_only=not missing and total >= 70,
    )


def theme_stats(tables, theme, limits, index_pct):
    codes = theme["codes"]
    if not codes or len(set(codes)) != len(codes) or len(codes) != theme["total"]:
        raise ValueError("成分缺失或重复")
    rows = [tables[-1][c] for c in codes]
    if any(
        not math.isfinite(r.amount)
        or r.amount <= 0
        or r.prev_close <= 0
        or r.close <= 0
        or r.volume <= 0
        for r in rows
    ):
        raise ValueError("成分行情缺失")
    ordered = sorted(rows, key=lambda r: (-r.amount, r.code))
    if len(rows) > 3 and ordered[2].amount == ordered[3].amount:
        raise ValueError("成交额第三名并列")
    prior = [sum(t[c].amount for c in codes) for t in tables[-6:-1]]
    if any(not math.isfinite(t[c].amount) or t[c].amount <= 0 for t in tables[-6:-1] for c in codes):
        raise ValueError("缺五日成交额")
    ratio = sum(r.amount for r in rows) / mean(prior)
    returns = {r.code: r.close / r.prev_close - 1 for r in rows}
    gain = mean(returns.values())
    n = len(set(codes) & limits) if limits is not None else None
    ok = (
        n is not None
        and n >= 10
        and index_pct is not None
        and index_pct > 0
        and gain > index_pct
        and ratio >= 1.2
    )
    ranks = {r.code: i for i, r in enumerate(ordered, 1)}
    return dict(
        name=theme["name"],
        size=len(codes),
        limits=n,
        gain=gain,
        ratio=ratio,
        theme_ok=ok,
        top3=list(ranks)[:3],
    ), ranks


def prepare(rows, pattern):
    # Freeze the setup at T-1. A breakout on T changes the drawdown and volume.
    prior = pattern(rows[:-1], window=19)
    setup = bool(prior and prior["phase"] == "缩量回调待核")
    r = rows[-1]
    last = rows[-2]
    recovery = bool(
        setup
        and r.low >= prior["base"]
        and r.close > last.high
        and r.volume > mean(x.volume for x in rows[-1 - prior["days_since"] : -1])
    )
    return dict(
        previous_high=last.high,
        close=r.close,
        volume=r.volume,
        correction_volume=mean(x.volume for x in rows[-1 - prior["days_since"] : -1]) if setup else None,
        setup=setup,
        prior=prior if setup else None,
        B=recovery,
        A=r.close > r.prev_close and r.amount > mean(x.amount for x in rows[:-1]),
        has_limit=bool(prior or pattern(rows)),
        tradable=r.low < r.high,
    )


def evaluate(frames, old, top, themes, limits, index_pct, evidence, patterns):
    valid_row, pattern, main = patterns
    tables = [{r.code: r for r in f.itertuples()} for f in frames]
    dates = [str(f.date.iloc[0]) for f in frames]
    day = dates[-1]
    if (
        len(dates) != 20
        or dates != sorted(set(dates))
        or any(len(t) != len(f) or f.date.nunique() != 1 for t, f in zip(tables, frames))
    ):
        raise ValueError("Invalid history")
    if evidence and (
        evidence.get("date") != day
        or not evidence.get("source")
        or evidence.get("previous") != dates[-2]
    ):
        raise ValueError("Evidence date/source mismatch")
    phase = evidence.get("phase", "待核")
    active = [r for r in tables[-1].values() if valid_row(r)]
    breadth = sum(r.close > r.prev_close for r in active) / len(active)
    ranks = {c: i for i, c in enumerate(top.code, 1)}
    prepared, candidates, reviews, gaps = {}, [], [], []
    if phase not in {"升温", "修复", "高潮", "混合", "分歧", "冰点", "退潮"}:
        gaps.append("情绪阶段待确认")
    if limits is None:
        gaps.append("缺同日完整涨停池")
    if not themes:
        gaps.append("缺完整题材成分")
    if index_pct is None:
        gaps.append("缺上证指数")
    if not evidence.get("checks"):
        gaps.append("缺公告、分时和风控复核")
    if limits is not None and not isinstance(limits, set):
        raise ValueError("Invalid limit pool")
    for c in ranks:
        rows = [t.get(c) for t in tables]
        if (
            not c.startswith(main)
            or c not in old
            or any(not r or not valid_row(r) or "ST" in r.name.upper() or "退" in r.name for r in rows)
        ):
            continue
        if any(abs(x.close - y.prev_close) >= 0.005 for x, y in zip(rows, rows[1:])):
            continue
        prepared[c] = prepare(rows, pattern)
    if len({t["id"] for t in themes}) != len(themes):
        raise ValueError("重复题材")
    for theme in themes:
        try:
            stats, positions = theme_stats(tables, theme, limits, index_pct)
        except (ValueError, KeyError, TypeError) as e:
            gaps.append(f"{theme.get('name', '?')} 成分或行情待核 {e}")
            continue
        stats["id"] = theme["id"]
        reviews.append(stats)
        for c in sorted(positions.keys() & prepared.keys()):
            r = tables[-1][c]
            m = dict(
                **prepared[c],
                breadth=breadth,
                rank=positions[c],
                theme_ok=stats["theme_ok"],
                leader=r.close / r.prev_close - 1 > stats["gain"],
            )
            proof = evidence.get("checks", {}).get(theme["id"], {}).get(c, {})
            for model in ("A", "B"):
                if model == "A" and positions[c] > 3 or model == "B" and not m["setup"]:
                    continue
                result = score(model, m, proof, day, dates[-2], phase)
                candidates.append(
                    dict(
                        code=c,
                        name=r.name,
                        theme=theme["name"],
                        theme_id=theme["id"],
                        volume_rank=ranks[c],
                        amount=r.amount,
                        metrics=m,
                        **result,
                    )
                )
    candidates.sort(key=lambda x: (not x["research_only"], -x["score"], x["metrics"]["rank"], x["code"]))
    best = {}
    for row in candidates:
        if row["research_only"]:
            best.setdefault(row["code"], row)
    if any(row["unverified"] for row in candidates):
        gaps.append("候选复核不完整")
    return dict(
        version="2.0",
        weights=WEIGHTS,
        date=day,
        phase=phase,
        index_return=index_pct,
        breadth=breadth,
        eligible=len(prepared),
        themes=reviews,
        gaps=gaps,
        setups={c: m for c, m in prepared.items() if m["setup"]},
        setup_codes=[c for c, m in prepared.items() if m["setup"]],
        candidates=candidates,
        shortlist=list(best.values())[:3],
        coverage="仅已采集题材，非全市场题材穷举",
        mode="盘后研究，禁止下单",
    )
