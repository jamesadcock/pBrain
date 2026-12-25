"""Small, isolated instruction-tuning checks. No local training artifacts required."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pBrain import instruction_data as mixture
from pBrain import instruction_holdout as holdout
from pBrain import instruction_train as train
from pBrain.common import atomic, encode, sha
from pBrain.data import BOS, EOS, SEP
from make_data import normalise


class InstructionDataTests(unittest.TestCase):
    def test_contrasts_keep_calendar_details_and_positive_action_arguments(self):
        rng = Random(17)
        event = dict(title="book club", day="friday", time="16:45")
        for i in range(45):
            yes, no = mixture.calendar_pair(rng, event, i)
            self.assertNotEqual(normalise(yes), normalise(no))
            for text in (yes, no):
                for value in event.values():
                    self.assertIn(value, text.casefold())

        tools = dict(set_timer=dict(minutes=15), set_alarm=dict(day="sunday", time="07:30"),
                     add_item=dict(item="tea bags", quantity=3), set_light=dict(room="hall", percent=25),
                     set_heat=dict(room="guest room", degrees=21))
        for tool, args in tools.items():
            with self.subTest(tool=tool):
                row = dict(target=dict(tool=tool, args=args))
                yes, no = mixture.contrasts(rng, row)
                self.assertNotEqual(normalise(yes), normalise(no))
                for value in args.values():
                    self.assertIn(str(value), yes.casefold())

    def test_exclude_normalized_requests_from_every_evaluation_source(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            known = {name: root / name for name in ("val", "stress", "intent", "operations")}
            fresh = root / "challenge.jsonl"
            probes = root / "previous" / "preview.json"
            for name, path in dict(**known, fresh=fresh, retired=probes.parent / "challenge.jsonl").items():
                atomic(path, encode(dict(prompt=f"  {name.upper()},  command!")))
            atomic(probes, [dict(prompt="Preview-command.")])
            with patch.multiple(mixture, KNOWN=known, CHALLENGE=fresh, PROBES=probes):
                self.assertEqual(mixture.reserved(), {f"{k} command" for k in
                                                     (*known, "fresh", "retired", "preview")})

    def test_reservation_rejects_collisions_late_creation_and_tampering(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            challenge, receipt = root / "challenge.jsonl", root / "manifest.json"
            gold = [dict(id="a", prompt="Fixture")]
            with patch.multiple(holdout, BASE=root, CHALLENGE=challenge, RESERVATION=receipt), \
                    patch.object(holdout, "audit") as audit:
                audit.return_value = gold, {}, ["a"]
                with self.assertRaisesRegex(ValueError, "collisions"):
                    holdout.reserve()
                self.assertFalse(challenge.exists())
                audit.return_value = gold, {}, []
                with patch.object(holdout, "BASE", root / "late"):
                    atomic(holdout.BASE / "plan.json", {})
                    with self.assertRaisesRegex(ValueError, "reserve first"):
                        holdout.reserve()
                info = holdout.reserve()
                self.assertEqual(info["sha256"], sha(challenge))
                self.assertEqual(holdout.reserve(check=True), info)
                atomic(receipt, dict(info, size=2))
                with self.assertRaisesRegex(ValueError, "manifest"):
                    holdout.reserve(check=True)
                atomic(receipt, info)
                atomic(challenge, encode(dict(gold[0], prompt="Changed")))
                with self.assertRaisesRegex(ValueError, "benchmark inputs"):
                    holdout.reserve(check=True)


class InstructionScheduleTests(unittest.TestCase):
    def test_mask_prompt_and_supervise_native_response_through_eos(self):
        row = dict(prompt="Cancel it", target=dict(tool="unsupported", args={}))
        tokens = {"Cancel it": [901, 902], '{"tool":"unsupported","args":{}}': [4095, 1200, 875]}
        tok = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=tokens[text]))
        inputs, labels = train.runner.record(tok, row)
        self.assertEqual(inputs, [BOS, 901, 902, SEP, 4095, 1200, 875])
        self.assertEqual(labels, [-100, -100, -100, 4095, 1200, 875, EOS])
        records = {str(i): (inputs, labels) for i in range(train.BATCH)}
        self.assertEqual(train.runner.schedule(17, records)["labels"], [4 * train.BATCH])
        self.assertIs(train.runner.tokenizer, mixture.tokenizer)

    def test_seed_order_is_reproducible_complete_and_counts_only_labels(self):
        records, counts = {}, {}
        for i in range(9 * train.BATCH):
            counts[i] = 2 + i % 7
            labels = [-100] * (1 + i % 13) + [4095] * (counts[i] - 1) + [EOS]
            records[i] = ([901] * len(labels), labels)
        orders = set()
        for seed in (17, 29, 43):
            schedule = train.schedule(seed, records)
            self.assertEqual(schedule, train.schedule(seed, dict(reversed(records.items()))))
            flat = tuple(i for batch in schedule["batches"] for i in batch)
            orders.add(flat)
            self.assertCountEqual(flat, records.keys())
            for batch, total in zip(schedule["batches"], schedule["labels"], strict=True):
                self.assertEqual(len(batch), train.BATCH)
                self.assertEqual(total, sum(counts[i] for i in batch))
                lengths = [len(records[i][0]) for i in batch]
                self.assertEqual(lengths, sorted(lengths))
        self.assertEqual(len(orders), 3)
        records.pop(0)
        with self.assertRaisesRegex(ValueError, "incomplete update"):
            train.schedule(17, records)
