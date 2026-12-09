"""Frozen encoders and a content-addressed cache; no teacher/evaluation labels."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from pathlib import Path
from time import perf_counter
from typing import Protocol, Sequence

import numpy as np

from .usage import UsageRecord, usage_record, validate_rate

MINILM_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


class Encoder(Protocol):
    dimension: int
    fingerprint: str
    usage_records: list[UsageRecord]

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def _texts(texts: Sequence[str]) -> list[str]:
    if isinstance(texts, (str, bytes)):
        raise ValueError("encode expects a sequence of text strings")
    values = list(texts)
    if any(not isinstance(text, str) for text in values):
        raise ValueError("every encoder input must be a string")
    return values


def _fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _vectors(value: np.ndarray, count: int, dimension: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (count, dimension) or not np.isfinite(array).all():
        raise ValueError("encoder returned an invalid embedding shape or nonfinite values")
    return array


def _filesystem_path(path: str | Path) -> Path:
    """Use Win32 extended paths for hashed caches under long temp directories."""
    absolute = os.path.abspath(path)
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        absolute = ("\\\\?\\UNC\\" + absolute[2:]) if absolute.startswith("\\\\") else "\\\\?\\" + absolute
    return Path(absolute)


def _atomic_json(path: Path, payload: dict) -> None:
    path = _filesystem_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".tmp-", suffix=".json", delete=False) as stream:
            name = stream.name
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


class HashingEncoder:
    """Deterministic lexical features for offline tests, NOT a sentence model."""

    def __init__(self, dimension: int = 384, *, compute_cost_per_hour: float = 0.0):
        if type(dimension) is not int or dimension < 8:
            raise ValueError("dimension must be an integer of at least 8")
        self.dimension = dimension
        self.compute_cost_per_hour = validate_rate(compute_cost_per_hour)
        self.fingerprint = _fingerprint({"kind": "offline-word-hashing-v1", "dimension": dimension})
        self.usage_records: list[UsageRecord] = []

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        values = _texts(texts)
        if not values:
            return np.empty((0, self.dimension), dtype=np.float32)
        start = perf_counter()
        result = np.zeros((len(values), self.dimension), dtype=np.float32)
        for row, text in enumerate(values):
            words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
            tokens = words + [a + "\x00" + b for a, b in zip(words, words[1:])]
            for token in tokens or ["<empty>"]:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
                bucket = int.from_bytes(digest[:8], "little") % self.dimension
                result[row, bucket] += 1 if digest[8] & 1 else -1
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        result /= np.maximum(norms, np.finfo(np.float32).eps)
        ms = (perf_counter() - start) * 1000
        self.usage_records.append(usage_record("embedding", len(values), ms, ms, ms,
                                              rate=self.compute_cost_per_hour, computed_items=len(values)))
        return result


class MiniLMEncoder:
    """Pinned MiniLM with masked mean pooling and L2 normalization on frozen weights."""

    model_id = MINILM_MODEL_ID
    kind = "minilm-transformers-float32-v1"
    pooling = "attention-mask-mean"
    dimension = 384

    def __init__(self, *, revision: str = MINILM_REVISION, batch_size: int = 32,
                 max_length: int = 256, device: str = "cpu", local_files_only: bool = False,
                 model_cache_dir: str | Path | None = None, compute_cost_per_hour: float = 0.0):
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("revision must be an immutable 40-character Hugging Face commit SHA")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if type(max_length) is not int or not 2 <= max_length <= 256:
            raise ValueError("max_length must be between 2 and the model's 256-token sentence limit")
        if not isinstance(device, str) or not device:
            raise ValueError("device is required")
        self.revision, self.batch_size, self.max_length = revision, batch_size, max_length
        self.device, self.local_files_only = device, local_files_only
        self.model_cache_dir = str(model_cache_dir) if model_cache_dir is not None else None
        self.compute_cost_per_hour = validate_rate(compute_cost_per_hour)
        self.fingerprint = _fingerprint({"kind": self.kind, "model": self.model_id,
                                         "revision": revision, "max_length": max_length,
                                         "pooling": self.pooling, "normalize": True,
                                         "dimension": self.dimension, "device": device})
        self.usage_records: list[UsageRecord] = []
        self._model = self._tokenizer = None
        self.initialization_ms = 0.0

    def _load(self):
        if self._model is not None:
            return
        start = perf_counter()
        import torch
        from transformers import AutoModel, AutoTokenizer

        common = dict(revision=self.revision, local_files_only=self.local_files_only,
                      cache_dir=self.model_cache_dir, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, **common)
        model = AutoModel.from_pretrained(self.model_id, use_safetensors=True, **common)
        model = model.to(device=self.device, dtype=torch.float32)
        model.eval()
        model.requires_grad_(False)
        if model.config.hidden_size != self.dimension:
            raise ValueError("unexpected encoder hidden dimension")
        self._model, self._tokenizer = model, tokenizer
        self.initialization_ms = (perf_counter() - start) * 1000

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        values = _texts(texts)
        if not values:
            return np.empty((0, self.dimension), dtype=np.float32)
        start = perf_counter()
        was_unloaded = self._model is None
        self._load()
        setup_ms = self.initialization_ms if was_unloaded else 0.0
        import torch
        import torch.nn.functional as functional

        output = []
        with torch.inference_mode():
            for offset in range(0, len(values), self.batch_size):
                encoded = self._tokenizer(values[offset:offset + self.batch_size], padding=True,
                                          truncation=True, max_length=self.max_length, return_tensors="pt")
                encoded = {key: tensor.to(self.device) for key, tensor in encoded.items()}
                hidden = self._model(**encoded).last_hidden_state
                if self.pooling == "first-token-cls":
                    pooled = hidden[:, 0]
                else:
                    mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                normalized = functional.normalize(pooled, p=2, dim=1)
                output.append(normalized.cpu().numpy())
        result = _vectors(np.concatenate(output), len(values), self.dimension)
        ms = (perf_counter() - start) * 1000
        compute_ms = max(0.0, ms - setup_ms)
        self.usage_records.append(usage_record("embedding", len(values), ms, compute_ms, compute_ms,
                                              rate=self.compute_cost_per_hour, computed_items=len(values),
                                              setup_ms=setup_ms))
        return result


class BGEEncoder(MiniLMEncoder):
    """Frozen BGE-small [CLS] vectors, matching the fixed held-out ladder."""

    model_id = BGE_MODEL_ID
    kind = "bge-small-transformers-float32-v1"
    pooling = "first-token-cls"

    def __init__(self, *, revision: str = BGE_REVISION, **kwargs):
        super().__init__(revision=revision, **kwargs)


class CachedEncoder:
    """Disk cache keyed by complete encoder identity and exact UTF-8 text.

    A fresh wrapper denotes a fresh deployment ledger. Disk hits retain the
    original measured compute allocation for first use within that deployment.
    """

    def __init__(self, encoder: Encoder, cache_dir: str | Path, *, compute_cost_per_hour: float | None = None):
        self.encoder = encoder
        self.dimension, self.fingerprint = encoder.dimension, encoder.fingerprint
        if type(self.dimension) is not int or self.dimension <= 0 or not self.fingerprint:
            raise ValueError("encoder requires a valid dimension and fingerprint")
        inherited_rate = getattr(encoder, "compute_cost_per_hour", 0.0)
        self.compute_cost_per_hour = validate_rate(inherited_rate if compute_cost_per_hour is None else compute_cost_per_hour)
        self.cache_dir = _filesystem_path(cache_dir)
        self.usage_records: list[UsageRecord] = []
        self._deployment_seen: set[str] = set()
        self._deployment_setup_charged = False
        self._profiles: dict[str, dict] = {}

    @property
    def accounting_state(self) -> dict:
        return {"encoder_fingerprint": self.fingerprint, "seen_keys": sorted(self._deployment_seen),
                "setup_charged": self._deployment_setup_charged}

    def restore_accounting_state(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("encoder_fingerprint") != self.fingerprint:
            raise ValueError("cache accounting state has a different encoder identity")
        keys = state.get("seen_keys")
        if not isinstance(keys, list) or any(not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key) for key in keys):
            raise ValueError("invalid cache accounting keys")
        self._deployment_seen.update(keys)
        setup_charged = state.get("setup_charged", False)
        if type(setup_charged) is not bool:
            raise ValueError("invalid cache setup accounting state")
        self._deployment_setup_charged = self._deployment_setup_charged or setup_charged

    def _key(self, text: str) -> str:
        return hashlib.sha256(self.fingerprint.encode("ascii") + b"\0" + text.encode("utf-8")).hexdigest()

    def _load_entry(self, key: str, text: str) -> dict | None:
        path = self.cache_dir / key[:2] / (key + ".json")
        if not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            # Old entries lack a measured cold-I/O/setup profile and must be
            # recomputed, rather than silently underpricing replay.
            if entry.get("schema_version") == 1:
                return None
            if (entry["schema_version"] != 2 or entry["encoder_fingerprint"] != self.fingerprint or
                    entry["cache_key"] != key or entry["dimension"] != self.dimension or
                    entry["text_sha256"] != hashlib.sha256(text.encode("utf-8")).hexdigest()):
                raise ValueError("cache metadata mismatch")
            _vectors(np.asarray([entry["vector"]]), 1, self.dimension)
            compute_ms = entry["compute_ms"]
            if isinstance(compute_ms, bool) or not isinstance(compute_ms, (int, float)) or not math.isfinite(compute_ms) or compute_ms < 0:
                raise ValueError("invalid cached compute measurement")
            profile_id = entry["cost_profile"]
            if not isinstance(profile_id, str) or not re.fullmatch(r"[0-9a-f]{32}", profile_id):
                raise ValueError("invalid cache cost profile identifier")
            if profile_id not in self._profiles:
                profile_path = self.cache_dir / "_profiles" / (profile_id + ".json")
                if not profile_path.exists():
                    # A process may have stopped between vector and profile
                    # writes. Recompute incomplete entries without trusting them.
                    return None
                profile = json.loads(profile_path.read_text(encoding="utf-8"))
                if profile.get("encoder_fingerprint") != self.fingerprint or profile.get("schema_version") != 1:
                    raise ValueError("cache cost profile identity mismatch")
                for field in ("cold_overhead_ms_per_item", "setup_ms"):
                    value = profile[field]
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                        raise ValueError("invalid cached overhead or setup measurement")
                self._profiles[profile_id] = profile
            entry["_cold_overhead_ms"] = self._profiles[profile_id]["cold_overhead_ms_per_item"]
            entry["_setup_ms"] = self._profiles[profile_id]["setup_ms"]
            return entry
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid embedding cache entry {path}") from exc

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        values = _texts(texts)
        if not values:
            return np.empty((0, self.dimension), dtype=np.float32)
        start = perf_counter()
        keys = [self._key(text) for text in values]
        unique = dict(zip(keys, values))
        entries = {key: self._load_entry(key, text) for key, text in unique.items()}
        missing = [key for key, entry in entries.items() if entry is None]
        compute_ms = 0.0
        setup_ms = 0.0
        if missing:
            profile_id = uuid.uuid4().hex
            compute_start = perf_counter()
            before = len(self.encoder.usage_records)
            vectors = _vectors(self.encoder.encode([unique[key] for key in missing]), len(missing), self.dimension)
            encode_ms = (perf_counter() - compute_start) * 1000
            setup_ms = sum(record.setup_ms for record in self.encoder.usage_records[before:])
            compute_ms = max(0.0, encode_ms - setup_ms)
            # Allocation is batch mean, not an invented per-request latency.
            per_item_ms = compute_ms / len(missing)
            write_start = perf_counter()
            for key, vector in zip(missing, vectors):
                entry = {"schema_version": 2, "encoder_fingerprint": self.fingerprint,
                         "cache_key": key, "text_sha256": hashlib.sha256(unique[key].encode("utf-8")).hexdigest(),
                         "dimension": self.dimension, "vector": vector.tolist(),
                         "compute_ms": per_item_ms, "cost_profile": profile_id,
                         "measurement": "mean measured encode batch wall time excluding setup"}
                _atomic_json(self.cache_dir / key[:2] / (key + ".json"), entry)
                entries[key] = entry
            write_ms = (perf_counter() - write_start) * 1000
            # Record actual cold materialization rather than discounting it to
            # replay's cheaper hit I/O. The cost-profile write itself is physical
            # instrumentation overhead, excluded from this simulated allocation.
            pre_encode_overhead_ms = max(0.0, (compute_start - start) * 1000)
            profile = {"schema_version": 1, "encoder_fingerprint": self.fingerprint,
                       "cold_overhead_ms_per_item": write_ms / len(missing) + pre_encode_overhead_ms / len(unique),
                       "setup_ms": float(getattr(self.encoder, "initialization_ms", setup_ms)),
                       "measurement": "cold lookup plus vector materialization, batch-mean allocation"}
            _atomic_json(self.cache_dir / "_profiles" / (profile_id + ".json"), profile)
            self._profiles[profile_id] = profile
            for key in missing:
                entries[key]["_cold_overhead_ms"] = profile["cold_overhead_ms_per_item"]
                entries[key]["_setup_ms"] = profile["setup_ms"]
        deployment_ms = sum(entries[key]["compute_ms"] for key in unique
                            if key not in self._deployment_seen or key in missing)
        newly_charged = {key for key in unique if key not in self._deployment_seen or key in missing}
        deployment_setup_ms = (max(entry["_setup_ms"] for entry in entries.values())
                               if not self._deployment_setup_charged else 0.0)
        result = _vectors(np.asarray([entries[key]["vector"] for key in keys]), len(values), self.dimension)
        self._deployment_seen.update(unique)
        self._deployment_setup_charged = True
        wall_ms = (perf_counter() - start) * 1000
        overhead_ms = max(0.0, wall_ms - compute_ms - setup_ms)
        deployment_overhead_ms = (sum(entries[key]["_cold_overhead_ms"] for key in newly_charged)
                                  + overhead_ms * (len(unique) - len(newly_charged)) / len(unique))
        self.usage_records.append(usage_record("embedding", len(values), wall_ms, compute_ms, deployment_ms,
                                              rate=self.compute_cost_per_hour, computed_items=len(missing),
                                              cache_hits=len(values) - len(missing),
                                              overhead_ms=overhead_ms, deployment_overhead_ms=deployment_overhead_ms,
                                              setup_ms=setup_ms, deployment_setup_ms=deployment_setup_ms))
        return result
