import json
import tempfile
import unittest
from pathlib import Path

from examples.make_fixture import make_fixture
from src.contracts import Example
from src.teacher.recorded import RecordedTeacher
from src.data.trec import Row, load_rows, partition, read_inputs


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
