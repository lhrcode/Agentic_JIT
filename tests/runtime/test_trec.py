import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.make_fixture import make_fixture
from src.contracts import Example
from src.teacher.recorded import RecordedTeacher
from src.data.trec import Row, load_rows, partition, prepare, read_inputs


class DatasetTests(unittest.TestCase):
    def test_split_keeps_duplicate_groups_together(self):
        rows = [Row(Example(str(i), f"question {i}"), "NUM") for i in range(20)]
        rows.append(Row(Example("again", "  QUESTION   2 "), "NUM"))
        sizes = {"dev": 4, "warmup": 5, "stream": 12}
        result = partition(rows, sizes, 269)
        self.assertEqual(partition(rows, sizes, 269), result)
        self.assertEqual({k: len(v) for k, v in result.items()}, sizes)
        self.assertTrue(any({"2", "again"} <= {r.example.id for r in values} for values in result.values()))

    def test_bad_source_stops_without_altering_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.label"
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "pinned source"):
                load_rows(path)
            self.assertEqual(path.read_bytes(), b"changed")

    def test_order_seed_changes_only_stream_order_and_pilot_is_held_out(self):
        rows = [Row(Example(str(i), f"question {i}"), "NUM") for i in range(4500)]
        with tempfile.TemporaryDirectory() as tmp, patch("src.data.trec.load_rows", return_value=rows):
            root = Path(tmp)
            for folder, profile, seed in [("first", "full", 7), ("second", "full", 19), ("dev", "pilot", 7)]:
                prepare(root / "unused", root / folder, profile, seed)
            def inputs(path):
                return read_inputs(root / path)
            self.assertEqual(inputs("first/warmup.jsonl"), inputs("second/warmup.jsonl"))
            first, second = inputs("first/stream.jsonl"), inputs("second/stream.jsonl")
            self.assertNotEqual(first, second)
            self.assertEqual(set(first), set(second))
            pilot = set(inputs("dev/inputs.jsonl"))
            self.assertTrue(pilot <= set(inputs("first/development.jsonl")))
            self.assertTrue(pilot.isdisjoint(inputs("first/inputs.jsonl")))
            self.assertTrue(pilot.isdisjoint(inputs("first/calibration.jsonl")))

    def test_fixture_preserves_teacher_gold_disagreement_and_checks_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            example = next(x for x in read_inputs(root / "stream.jsonl") if x.id == "toy-11")
            with (root / "mock_teacher.jsonl").open(encoding="utf-8") as source:
                teacher = RecordedTeacher([json.loads(line) for line in source])
            answer, = teacher.query([example])
            gold = dict((r["id"], r["label"]) for r in map(json.loads, (root / "scorer/truth.jsonl").read_text().splitlines()))
            self.assertNotEqual(answer.teacher_label, gold[example.id])
            with self.assertRaisesRegex(ValueError, "invalid annotation"):
                teacher.query([Example(example.id, "changed")])

    def test_recorded_labels_require_text_binding_and_valid_token_counts(self):
        row = {"id": "a", "teacher_label": "LOC"}
        with self.assertRaisesRegex(ValueError, "bind"):
            RecordedTeacher([row])
        for invalid in [{"cost": float("nan")}, {"latency_ms": float("inf")}, {"output_tokens": 1.5}]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                RecordedTeacher([{**row, "text": "Where?", **invalid}])
