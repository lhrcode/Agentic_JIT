"""Write a small offline runtime fixture with distinct mock-teacher and scoring records."""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from src.contracts import Example, TeacherResult
from src.data.trec import dump_jsonl


def make_fixture(out):
    source = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "trec_toy.json"
    records = json.loads(source.read_text(encoding="utf-8"))
    inputs = [asdict(Example(row[0], row[1])) for row in records]
    scorer = out / "scorer"
    scorer.mkdir(parents=True, exist_ok=True)
    dump_jsonl(out / "warmup.jsonl", inputs[:4])
    dump_jsonl(out / "stream.jsonl", inputs[4:])
    dump_jsonl(out / "inputs.jsonl", inputs)
    dump_jsonl(out / "mock_teacher.jsonl", (
        {**asdict(TeacherResult(i, teacher, 12, 1, 0.00001, 2.0)),
         "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
        for i, text, teacher, _ in records))
    dump_jsonl(scorer / "truth.jsonl", ({"id": i, "label": gold} for i, _, _, gold in records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("artifacts/fixture"))
    make_fixture(p.parse_args().out)
