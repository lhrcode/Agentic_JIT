"""Bounded concurrent annotation with recoverable shards and atomic publication.

Only the explicit --allow-paid CLI path permits the existing DeepSeek transport.
Tests inject a fake transport. Resume with this runner and the same cache, rather
than the single-writer CLI, while unpublished shard records exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable, Sequence

from src.contracts import Example
from src.teacher import AnnotationStore, BudgetExceeded, BudgetLimits, DeepSeekTeacher, TeacherConfig, TeacherError
from src.teacher.__main__ import read_examples
from src.teacher.deepseek import _digest, _examples, _explicit_revision, _json, _price

SHARD_COUNT = 64  # Independent of worker count, input order and process restart.


class ParallelAnnotationError(TeacherError):
    def __init__(self, message: str, report: dict | None = None):
        super().__init__(message)
        self.report = report or {}


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _merge_events(groups: Sequence[Sequence[dict]]) -> list[dict]:
    merged, seen = [], {}
    for group in groups:
        for row in group:
            identity = (row.get("kind"), row.get("attempt_id"))
            if row.get("schema") != 1 or identity[0] not in ("start", "finish") or not isinstance(identity[1], str):
                raise ParallelAnnotationError("Invalid ledger event schema")
            if identity in seen:
                if _json(seen[identity]) != _json(row):
                    raise ParallelAnnotationError("Conflicting copies of the same ledger attempt")
                continue
            seen[identity] = row
            merged.append(row)
    for row in merged:
        if row["kind"] == "finish":
            start = seen.get(("start", row["attempt_id"]))
            if start is None or start["cache_key"] != row["cache_key"]:
                raise ParallelAnnotationError("Finish event has no matching start")
    return merged


def _merged_store(canonical: AnnotationStore, shard_paths: list[Path]) -> AnnotationStore:
    groups = [canonical.events]
    for path in shard_paths:
        groups.append(AnnotationStore(path).events)
    view = AnnotationStore(canonical.path)
    view.events = _merge_events(groups)
    view.annotations = {row["cache_key"]: row["annotation"] for row in view.events
                        if row["kind"] == "finish" and row.get("outcome") == "ok"}
    return view


def _assert_usable(store: AnnotationStore, config: TeacherConfig) -> dict:
    summary = store.summary()
    if summary["unknown_billing_attempts"]:
        raise ParallelAnnotationError("Unknown or unfinished billing in canonical/shard logs; reconcile before resume", summary)
    if summary["unsafe_usage_attempts"]:
        raise ParallelAnnotationError("A recorded request exceeded usage bounds; review before resume", summary)
    if store.campaign_manifest(config)["has_conflicting_explicit_revisions"]:
        raise ParallelAnnotationError("Conflicting explicit model revisions in the campaign", summary)
    return summary


class _Budget:
    """One coordinator reserves retry capacity before a shard logs any request."""

    def __init__(self, limits: BudgetLimits, summary: dict, revisions: list[str]):
        self.limits = limits
        self.calls = summary["paid_request_attempts"]
        self.dollars = summary["budget_charge_usd"]
        self.reserved_calls = 0
        self.reserved_dollars = 0.0
        self.active = 0
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.revisions = set(revisions)
        if self.calls > limits.max_calls or self.dollars > limits.max_dollars:
            raise BudgetExceeded("Existing canonical plus shard spending already exceeds these lifetime caps")

    def stop(self):
        with self.condition:
            self.stopped.set()
            self.condition.notify_all()

    def acquire(self, per_attempt: float, desired_attempts: int) -> tuple[int, float]:
        with self.condition:
            while True:
                if self.stopped.is_set():
                    raise ParallelAnnotationError("Scheduling stopped after another worker failed")
                free_calls = self.limits.max_calls - self.calls - self.reserved_calls
                free_dollars = self.limits.max_dollars - self.dollars - self.reserved_dollars
                attempts = min(desired_attempts, free_calls, max(0, math.floor(free_dollars / per_attempt)))
                if attempts >= 1:
                    reserved = attempts * per_attempt
                    self.reserved_calls += attempts
                    self.reserved_dollars += reserved
                    self.active += 1
                    return attempts, reserved
                if not self.active:
                    raise BudgetExceeded("Global lifetime call/dollar cap cannot reserve another request")
                self.condition.wait(timeout=1.0)

    def settle(self, permit: tuple[int, float], calls: int, dollars: float):
        with self.condition:
            self.reserved_calls -= permit[0]
            self.reserved_dollars -= permit[1]
            self.active -= 1
            self.calls += calls
            self.dollars += dollars
            if self.calls > self.limits.max_calls or self.dollars > self.limits.max_dollars:
                self.stopped.set()
            self.condition.notify_all()

    def observe(self, records: Sequence[dict]):
        with self.condition:
            for record in records:
                if record.get("kind") == "finish" and record.get("outcome") == "ok":
                    revision = _explicit_revision(record.get("returned_model"))
                    if revision:
                        self.revisions.add(revision)
            if len(self.revisions) > 1:
                self.stopped.set()
                self.condition.notify_all()
                raise ParallelAnnotationError("Conflicting explicit model revisions across shards")


class _CoordinatedTeacher(DeepSeekTeacher):
    def __init__(self, *args, coordinator: _Budget, **kwargs):
        super().__init__(*args, **kwargs)
        self.coordinator = coordinator

    def _one(self, example):
        if self.config.key(example.text) in self._store.annotations:
            return super()._one(example)
        payload_bytes = len(_json(self.config.request(example.text)).encode("utf-8"))
        if self.config.repair_on_invalid:
            payload_bytes = max(payload_bytes, len(_json(
                self.config.repair_request(example.text, "X" * 1024)).encode("utf-8")))
        if payload_bytes > self.limits.max_input_bytes:
            raise BudgetExceeded("serialized request exceeds max_input_bytes")
        per_attempt = _price(0, payload_bytes + 1024, self.config.max_output_tokens)
        permit = self.coordinator.acquire(per_attempt, self.limits.max_attempts_per_example)
        previous_limits = self.limits
        before = self._store.summary()
        first_new_event = len(self._store.events)
        # A nearly exhausted global cap may permit one attempt but not a retry.
        self.limits = replace(self.limits, max_attempts_per_example=1)
        try:
            for attempt in range(permit[0]):
                if self.coordinator.stopped.is_set():
                    raise ParallelAnnotationError("Scheduling stopped before the next request")
                attempt_start = len(self._store.events)
                try:
                    result = super()._one(example)
                    break
                except TeacherError:
                    new_events = self._store.events[attempt_start:]
                    retryable = bool(new_events) and new_events[-1].get("outcome") == "invalid_label"
                    if not retryable or attempt + 1 == permit[0]:
                        raise
            self.coordinator.observe(self._store.events[first_new_event:])
            return result
        except BaseException:
            self.coordinator.stop()
            raise
        finally:
            after = self._store.summary()
            self.coordinator.settle(permit, after["paid_request_attempts"] - before["paid_request_attempts"],
                                    after["budget_charge_usd"] - before["budget_charge_usd"])
            self.limits = previous_limits


def run_parallel(examples: Sequence[Example], cache_dir: str | Path, *, limits: BudgetLimits,
                 config: TeacherConfig | None = None, workers: int = 12,
                 api_key: str | None = None, transport: Callable | None = None) -> dict:
    """Resume one frozen set of content keys; never discard partial shard events."""
    if type(workers) is not int or not 1 <= workers <= 24:
        raise ValueError("workers must be an integer from 1 to 24")
    config = config or TeacherConfig()
    items = _examples(examples)
    if not items:
        raise ValueError("at least one input is required")
    unique = {config.key(item.text): item for item in items}
    canonical = AnnotationStore(cache_dir)
    # This is the same lock used by the audited sequential adapter.
    with canonical.writer():
        work = canonical.path / "parallel"
        work.mkdir(exist_ok=True)
        manifest_path = work / "manifest.json"
        identity = {"schema": 1, "canonical_path": str(canonical.path.resolve()),
                    "shard_count": SHARD_COUNT, "request_config_hash": _digest(asdict(config)),
                    "coverage_keys_sha256": _digest(sorted(unique))}
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if any(previous.get(key) != value for key, value in identity.items()):
                raise ParallelAnnotationError("Resume identity changed; use the original inputs/config/cache")
        paths = [work / f"shard-{number:03d}" for number in range(SHARD_COUNT)]
        # Every existing shard counts, including attempts already copied into canonical.
        unexpected = [path for path in work.glob("shard-*") if path not in paths]
        if unexpected:
            raise ParallelAnnotationError("Unexpected shard directories; cannot prove lifetime spending")
        merged = _merged_store(canonical, paths)
        summary = _assert_usable(merged, config)
        coordinator = _Budget(limits, summary, merged.campaign_manifest(config)["explicit_model_revisions"])
        groups: dict[int, list[Example]] = {}
        for key, example in sorted(unique.items()):
            if key not in merged.annotations:
                groups.setdefault(int(key[:16], 16) % SHARD_COUNT, []).append(example)
        manifest = {**identity, "status": "running", "input_rows": len(items), "unique_inputs": len(unique),
                    "limits": asdict(limits), "workers": workers,
                    "canonical_ledger_sha256_before": hashlib.sha256(
                        canonical.ledger_path.read_bytes() if canonical.ledger_path.exists() else b"").hexdigest()}
        _atomic_json(manifest_path, manifest)
        errors = []

        def worker(shard, shard_items):
            try:
                if coordinator.stopped.is_set():
                    return
                teacher = _CoordinatedTeacher(paths[shard], limits=limits, config=config,
                                               api_key=api_key, transport=transport, coordinator=coordinator)
                for example in shard_items:
                    if coordinator.stopped.is_set():
                        break
                    teacher.query([example])
            except BaseException:
                coordinator.stop()
                raise

        pool = ThreadPoolExecutor(max_workers=workers)
        futures = []
        try:
            # At most 64 shard tasks are queued; individual requests are scheduled
            # only after checking the shared stop state and reserving global budget.
            futures = [pool.submit(worker, shard, values) for shard, values in groups.items()]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    coordinator.stop()
                    errors.append({"type": type(exc).__name__, "message": str(exc)})
        except BaseException:
            coordinator.stop()
            for future in futures:
                future.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

        merged = _merged_store(canonical, paths)
        summary = merged.summary()
        missing = sorted(set(unique) - set(merged.annotations))
        report = {"input_rows": len(items), "unique_inputs": len(unique), "missing_annotations": len(missing),
                  "workers": workers, "summary": summary, "campaign": merged.campaign_manifest(config),
                  "errors": errors, "published": False}
        try:
            _assert_usable(merged, config)
            if errors or missing:
                raise ParallelAnnotationError("Partial campaign retained in shards; rerun with this same runner")
            if summary["paid_request_attempts"] > limits.max_calls or summary["budget_charge_usd"] > limits.max_dollars:
                raise BudgetExceeded("Actual usage exceeded a lifetime cap; campaign retained for review")
            # Atomic replacement preserves the original until the full union is
            # verified. Shards remain immutable history for idempotent resume.
            temporary = canonical.path / ("ledger.publish." + uuid.uuid4().hex + ".tmp")
            with temporary.open("x", encoding="utf-8", newline="\n") as handle:
                for row in merged.events:
                    handle.write(_json(row) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            checked = AnnotationStore(canonical.path)
            checked.ledger_path = temporary
            checked.reload()
            _assert_usable(checked, config)
            if set(unique) - set(checked.annotations):
                raise ParallelAnnotationError("Publication coverage verification failed")
            os.replace(temporary, canonical.ledger_path)
            report["published"] = True
            report["canonical_ledger_sha256"] = hashlib.sha256(canonical.ledger_path.read_bytes()).hexdigest()
            _atomic_json(manifest_path, {**manifest, "status": "complete", "report": report})
            return report
        except Exception as exc:
            _atomic_json(manifest_path, {**manifest, "status": "partial", "report": report})
            raise ParallelAnnotationError(str(exc), report) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-calls", type=int, required=True)
    parser.add_argument("--max-dollars", type=float, required=True)
    parser.add_argument("--max-input-bytes", type=int, default=1200)
    parser.add_argument("--max-output-tokens", type=int, default=32)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--annotation-version", default="trec6-v1-2026-11-30")
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.allow_paid:
            raise ValueError("This command requires --allow-paid; use src.teacher plan for a no-call preview")
        config = TeacherConfig(max_output_tokens=args.max_output_tokens, annotation_version=args.annotation_version)
        limits = BudgetLimits(args.max_calls, args.max_dollars, args.max_input_bytes, args.max_attempts)
        result = run_parallel(read_examples(args.input), args.cache, limits=limits, config=config, workers=args.workers)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (TeacherError, ValueError, OSError) as exc:
        print(json.dumps({"error": str(exc), "report": getattr(exc, "report", {})}, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
