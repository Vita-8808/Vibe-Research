import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "scripts"))
import copy
import unittest

from leader_cycle import evaluate, indicators, phase


def row(**kwargs):
    return {**dict(U=57, D=6, B=15, S=79.17, Y=2.19, F=77.78, attempts=54, y_count=59), **kwargs}


def market():
    return dict(zt={"000001": {"lbc": 1}}, zb={}, dt={}, yzt={"000002": {"ylbc": 1, "zdp": 1}})


class Sentiment(unittest.TestCase):
    def test_decline(self):
        self.assertEqual(phase(row(D=24, Y=-1, S=60), row())[0], "退潮")

    def test_freeze(self):
        self.assertEqual(phase(row(D=57, U=37, Y=-3.2, S=58), row())[0], "冰点")

    def test_heat(self):
        self.assertEqual(phase(row(), row(S=66))[0], "升温")

    def test_strong(self):
        self.assertEqual(phase(row(U=108, S=81, Y=3.5), row())[0], "高潮")

    def test_split(self):
        self.assertEqual(phase(row(U=50, B=42, S=54.35, F=50, Y=3.41), row())[0], "分歧")

    def test_recovery(self):
        self.assertEqual(phase(row(U=51, D=42, S=69, Y=1.6), row(U=37, D=57, Y=-3.2))[0], "修复")

    def test_tiny(self):
        self.assertEqual(phase(row(attempts=9), row())[0], "待确认")

    def test_undefined(self):
        self.assertIsNone(
            indicators(dict(zt={"a": {"lbc": 2}}, zb={}, dt={}, yzt={"a": {"ylbc": 1, "zdp": 10}}))["F"]
        )

    def test_mismatch(self):
        self.assertRaises(ValueError, evaluate, "20261214", market(), market())

    def test_intraday(self):
        m = market()
        p = copy.deepcopy(m)
        p["zt"] = {"000002": {"lbc": 1}}
        p["yzt"] = {"000003": {"ylbc": 1, "zdp": 1}}
        self.assertEqual(evaluate("20261214", m, p, True)["phase"], "盘中暂估")

    def test_conflict(self):
        self.assertRaises(ValueError, indicators, {**market(), "zb": {"000001": {}}})

    def test_missing(self):
        self.assertRaises(ValueError, indicators, {**market(), "yzt": {}})

    def test_nonfinite(self):
        m = market()
        m["yzt"]["000002"]["zdp"] = float("nan")
        self.assertRaises(ValueError, indicators, m)


if __name__ == "__main__":
    unittest.main()
