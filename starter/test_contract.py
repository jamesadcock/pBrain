import json
import unittest

import budget
import score


class ContractTests(unittest.TestCase):
    def test_sizes(self):
        rows = budget.table(json.loads(budget.DEFAULT.read_text()))
        self.assertEqual([x["parameters"] for x in rows.values()],
                         [10098944, 10098944, 10164512, 10108160, 10121480])
        for name, multiplier in [("dense", 12), ("mqa", 3)]:
            self.assertEqual(rows[name]["cache_bytes"]["512"], multiplier * 2**20)
        self.assertEqual(set(rows["mamba2"]["cache_bytes"].values()), {869376})

    def setUp(self):
        self.gold = {"id": "x", "target": {"tool": "set_timer", "args": {"minutes": 1}}}
        self.pred = {"id": "x", "text": '{"args":{"minutes":1}, "tool":"set_timer"}', "ended": True}

    def test_strict_matching(self):
        self.assertTrue(score.assess(self.gold, self.pred)["exact"])
        for raw in ['true', '"1"', '1.0', 'null', 'NaN', '0', '1,"minutes":1', '1,"bogus":true']:
            row = dict(self.pred, text=self.pred["text"].replace("1", raw))
            self.assertFalse(score.assess(self.gold, row)["schema_valid"])
        for text in ("[]", "null", "invalid", self.pred["text"] + " thanks"):
            self.assertFalse(score.assess(self.gold, dict(self.pred, text=text))["exact"])
        self.assertFalse(score.assess(self.gold, dict(self.pred, ended=False))["exact"])

    def test_alignment_and_negatives(self):
        for preds in ([], [self.pred, self.pred], [dict(self.pred, id="z")]):
            with self.assertRaises(ValueError):
                score.summarise([self.gold], preds)
        neg = {"id": "y", "target": {"tool": "clarify", "args": {}}}
        result = score.summarise([self.gold, neg], [dict(self.pred, id="y"), self.pred])
        self.assertEqual(result["rates"]["exact"], 0.5)
        self.assertEqual(result["false_call_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
