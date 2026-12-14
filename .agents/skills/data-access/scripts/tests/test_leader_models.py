import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "scripts"))
import volume_watch as w
from leader_models import CN, evaluate, level, prepare, score
from leader_snapshot import collect, snapshot

DAY = "2026-01-20"
PREV = "2026-01-19"
PATTERNS = (w.valid_row, w.pattern, w.MAIN)


def checks():
    return dict(
        history_verified=True,
        support=True,
        identity_age=True,
        risk_clear=True,
        liquidity=True,
        industry=dict(size=10, breadth=0.6, gain=0.01, complete=True),
        actions_clear=True,
        new_theme=True,
        news=dict(
            url="https://www.gov.cn/example",
            material_new=True,
            published=DAY + "T08:30:00+08:00",
            impact="测试关联",
        ),
    )


def market():
    codes = [f"600{i:03}" for i in range(12)]
    frames = []
    for n in range(1, 21):
        frames.append(
            pd.DataFrame(
                [
                    dict(
                        date=f"2026-01-{n:02}",
                        code=c,
                        name="样本",
                        volume=150,
                        amount=(1200 - i) * (2 if n == 20 else 1),
                        prev_close=10,
                        close=(10.9 if i == 0 else 10.3) if n == 20 else 10,
                        high=10.95,
                        low=9.9,
                    )
                    for i, c in enumerate(codes)
                ]
            )
        )
    board = dict(id="BK1", name="样本题材", total=12, codes=codes)
    proof = dict(
        date=DAY, previous=PREV, source="fixture", phase="升温", checks={"BK1": {codes[0]: checks()}}
    )
    return codes, frames, board, proof


def test_top300_separate_from_theme():
    codes, frames, board, proof = market()

    def run(n):
        return evaluate(
            frames,
            set(codes),
            frames[-1].iloc[:1],
            [board],
            set(codes[1 : 1 + n]),
            0.01,
            proof,
            PATTERNS,
        )

    assert not run(9)["shortlist"]
    r = run(10)
    assert r["themes"][0]["top3"] == codes[:3]
    assert r["shortlist"][0]["model"] == "A"
    assert r["shortlist"][0]["score"] == 80
    frames[-1].loc[7, "amount"] = 5000
    assert run(10)["themes"][0]["top3"][0] == codes[7]
    board["total"] = 13
    assert run(10)["gaps"] and not run(10)["shortlist"]
    proof["date"] = PREV
    with pytest.raises(ValueError):
        run(10)


def test_recovery_freezes_setup():
    rows = [
        SimpleNamespace(
            code="600001",
            name="样本",
            date=f"2026-01-{n:02}",
            volume=100,
            amount=1000,
            high=10.1,
            low=9.8,
            close=10,
            prev_close=10,
        )
        for n in range(1, 21)
    ]
    rows[15].high = rows[15].close = 11
    rows[15].volume = 200
    for r in rows[16:19]:
        r.high, r.low, r.close = 10.7, 10.1, 10.3
    rows[-1].volume = 500
    rows[-1].high = rows[-1].close = 10.9
    assert prepare(rows, w.pattern)["B"]
    assert w.pattern(rows)["phase"] != "缩量回调待核"
    rows[-1].low = 9.7
    assert not prepare(rows, w.pattern)["B"]


@pytest.mark.parametrize(
    "case", ["退潮", "冰点", "待核", "future", "rumor", "risk", "industry", "locked", "missing"]
)
def test_veto(case):
    m = dict(
        has_limit=True,
        setup=True,
        theme_ok=True,
        rank=1,
        B=True,
        breadth=0.55,
        leader=True,
        tradable=True,
    )
    proof = checks()

    def run(phase):
        return score("B", m, proof, DAY, PREV, phase)

    assert run("升温")["score"] == 100 and run("升温")["research_only"]
    if case == "future":
        proof["news"]["published"] = DAY + "T15:00:01+08:00"
    elif case == "rumor":
        proof["news"]["url"] = "https://gov.cn.fake.org"
    elif case == "risk":
        proof["risk_clear"] = False
    elif case == "industry":
        proof["industry"]["breadth"] = 0.59
    elif case == "locked":
        m["tradable"] = False
    elif case == "missing":
        proof.clear()
    assert not run(case if case in ("退潮", "冰点", "待核") else "升温")["research_only"]


def test_partial_snapshot(tmp_path):
    codes, frames, _, _ = market()

    def offline(*args, **kwargs):
        raise RuntimeError("offline")

    result = snapshot(frames, set(codes), frames[-1], 0.01, tmp_path, PATTERNS, request=offline)
    assert result["gaps"] and result["shortlist"] == []
    assert (tmp_path / "leader_review.json").exists()
    assert [level(x) for x in (69, 70, 80, 90)] == ["过滤", "普通观察", "重点观察", "核心研究"]


def test_pagination_and_stale_members():
    stamp = datetime(2026, 1, 20, 15, tzinfo=CN).timestamp()

    def request(path, params, timeout):
        key = "BK1" if params["fs"].startswith("m:") else "60000" + params["pn"]
        row = dict(f124=stamp, f12=key, f14="fixture")
        return dict(rc=0, data=dict(diff=[row], total=1 if key == "BK1" else 2))

    themes, gaps = collect(DAY, request)
    assert not gaps and themes[0]["codes"] == ["600001", "600002"]
    with pytest.raises(ValueError):
        collect(PREV, request)


def test_forward_returns_include_unfilled_and_losses():
    from leader_outcomes import audit

    signal = dict(research_only=True, model="A", score=80, code="600001")
    report = dict(date=DAY, candidates=[signal, signal, dict(signal, code="600002")])
    bars = [
        dict(
            date=f"2026-01-{i}",
            bars={"600001": dict(open=10, close=9, high=11, low=9, can_enter=True, can_exit=True)},
        )
        for i in (21, 22, 23)
    ]
    result = audit(report, bars, 10)
    assert result["signals"] == 2 and result["simulated"] == 1
    assert result["rows"][0]["net_day3"] == pytest.approx(-0.101)
    assert result["rows"][1]["status"] == "缺行情"
    with pytest.raises(ValueError):
        audit(report, bars[::-1], 10)
