"""Release requested answers from a recorded local teacher or a synthetic fixture."""
import hashlib
from src.contracts import TeacherResult


class RecordedTeacher:
    def __init__(self, records):
        self._records = {}
        self.released_ids = set()
        for row in records:
            if "teacher_label" not in row or row["id"] in self._records:
                raise ValueError("teacher annotations require a unique ID and teacher_label")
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
