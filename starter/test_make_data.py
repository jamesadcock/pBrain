"""Run from the repo root with python3 -m unittest discover -s starter."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import make_data as gen


class FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = gen.build()

    def test_determinism_and_integrity(self):
        self.assertEqual(gen.build(), self.files)
        info = json.loads(self.files["manifest.json"])
        self.assertEqual(info["version"], "commands-v1")
        for filename, spec in info["files"].items():
            self.assertEqual(spec["sha256"], gen.digest(self.files[filename]))
            self.assertEqual(spec["rows"], len(self.files[filename].splitlines()))

    def test_splits_targets_and_pairs(self):
        prompts, ids, families = set(), set(), set()
        for split, expected in [("train", 3000), ("val", 125), ("test", 125)]:
            rows = list(map(json.loads, self.files[split + ".jsonl"].splitlines()))
            self.assertEqual(Counter(r["target"]["tool"] for r in rows),
                             {key: expected for key in gen.FIELDS})
            current = {r["family"] for r in rows}
            self.assertTrue(families.isdisjoint(current))
            families.update(current)
            timers = {}
            for r in rows:
                key = gen.normalise(r["prompt"])
                self.assertNotIn(key, prompts)
                prompts.add(key)
                self.assertNotIn(r["id"], ids)
                ids.add(r["id"])
                target = r["target"]
                self.assertEqual(set(target), {"tool", "args"})
                tool, args = target["tool"], target["args"]
                self.assertEqual(r["category"], "call" if args else tool)
                self.assertEqual(set(args), set(gen.FIELDS[tool]))
                for field, value in args.items():
                    self.assertIn(value, gen.VALUES[field])
                    self.assertIs(type(value), type(gen.VALUES[field][0]))
                if tool == "set_timer":
                    timers[r["prompt"]] = args["minutes"]
            self.assertTrue(any(v == 1 and timers.get(k.replace("1", "2").replace(
                "minute", "minutes")) == 2 for k, v in timers.items()))

    def test_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "commands"
            gen.save(dest, self.files)
            gen.save(dest, self.files)
            path = dest / "val.jsonl"
            path.write_bytes(b"custom")
            with self.assertRaises(FileExistsError):
                gen.save(dest, self.files)
            self.assertEqual(path.read_bytes(), b"custom")


if __name__ == "__main__":
    unittest.main()
