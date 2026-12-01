"""Release requested answers from a recorded local teacher or a synthetic fixture."""
import hashlib
import math
from src.contracts import TeacherResult


class RecordedTeacher:
    def __init__(self, records):
        self._records = {}
        self.released_ids = set()
        for row in records:
            if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in self._records:
                raise ValueError("teacher annotations require a unique string ID")
            if not isinstance(row.get("teacher_label"), str) or not row["teacher_label"] or row.get("status", "ok") != "ok":
                raise ValueError("teacher records require a released teacher_label and successful status")
            if not any(isinstance(row.get(key), str) and row[key] for key in ("text", "text_sha256")):
                raise ValueError("teacher records must bind the ID to text or its SHA-256 digest")
            if any(type(row.get(key, 0)) is not int or row.get(key, 0) < 0
                   for key in ("input_tokens", "output_tokens")):
                raise ValueError("teacher token counts must be nonnegative integers")
            for key in ("cost", "latency_ms"):
                value = row.get(key, 0.0)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("teacher cost and latency must be finite and nonnegative")
            self._records[row["id"]] = dict(row)

    def query(self, examples):
        results = []
        for example in examples:
            if example.id not in self._records:
                raise ValueError(f"no teacher annotation for {example.id}")
            row = self._records[example.id]
            digest = hashlib.sha256(example.text.encode("utf-8")).hexdigest()
            if row.get("text", example.text) != example.text or row.get("text_sha256", digest) != digest:
                raise ValueError(f"invalid annotation text for {example.id}")
            results.append(TeacherResult(
                example.id, row["teacher_label"], int(row.get("input_tokens", 0)),
                int(row.get("output_tokens", 0)), float(row.get("cost", 0)),
                float(row.get("latency_ms", 0)), row.get("status", "ok")))
        self.released_ids.update(r.id for r in results)
        return results
