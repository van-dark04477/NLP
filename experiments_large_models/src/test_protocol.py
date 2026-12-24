"""Offline regression tests with constructed scores. No model inference or file writes."""
import unittest
from unittest.mock import patch

from verify import OLD, baseline, lines, paired_counts


def scores(stage, misses):
    records = lines(OLD/f"data/{stage}.jsonl")
    for r in records:
        value = r["gold"] if r["gold"] is not None else 1
        if stage in ("gate1", "gate2"):
            key = (r["combo"], r.get("a", 0))
            if misses.get(key, 0) and r.get("orientation", r.get("s")) == -1:
                misses[key] -= 1
                value = 0  # one tie spoils the entire pair
        r.update(logit_a=value, logit_b=0, g=value)
    return records


def evaluate(stage, data):
    args = data, {r["id"]: r for r in data}, "synthetic"
    with patch.object(baseline, "load_verified", return_value=args), \
            patch.object(baseline, "write_json"), patch.object(baseline, "BONFERRONI_FAMILY", 20):
        return getattr(baseline, "analyze_"+stage)("fixture")


class Protocol(unittest.TestCase):
    def test_boundary(self):
        data = scores("gate1", {("NN",0):6, ("PP",0):6})
        view = evaluate("gate1", data)
        self.assertTrue(view["passed"])
        self.assertEqual(view["paired_pass"], 116)
        self.assertEqual(paired_counts(data, "gate1")["NN"], [26,6,0])

    def test_high_total_one_failed_combo(self):
        data = scores("gate1", {("NN",0):7})
        view = evaluate("gate1", data)
        self.assertEqual(view["paired_pass"], 121)
        self.assertFalse(view["passed"])
        self.assertEqual(paired_counts(data, "gate1")["NN"], [25,7,0])

    def test_low_total(self):
        data = scores("gate1", {("NN",0):5, ("PP",0):4, ("PN",0):4})
        view = evaluate("gate1", data)
        self.assertEqual(view["paired_pass"], 115)
        self.assertFalse(view["passed"])

    def test_gate2_independent(self):
        data = scores("gate2", {("NP",-1):7})
        view = evaluate("gate2", data)
        self.assertTrue(view["sides"]["A"]["passed"])
        self.assertFalse(view["sides"]["B"]["passed"])
        self.assertFalse(view["passed"])
        self.assertEqual(paired_counts(data, "gate2", -1)["NP"], [25,7,0])

    def test_perfect_fixture(self):
        result = evaluate("stage3", scores("stage3", {}))
        self.assertEqual(result["bootstrap"]["bonferroni_quantiles"], [.00125, .99875])
        self.assertTrue(result["passed_stable_switching"])
        self.assertEqual(result["primary_tests"]["fixed_last_D_diff"]["point"], 2)


if __name__ == "__main__":
    unittest.main()
