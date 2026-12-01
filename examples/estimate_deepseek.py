"""Estimate this project's prompt cost from a local official tokenizer ZIP.

This optional command never downloads files or calls an API. Install the optional
tokenizers package in your chosen environment, then pass the vendor archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from src.teacher import TeacherConfig, TREC_LABELS, TREC_TASK_DESCRIPTION
from src.teacher.__main__ import read_examples
from src.teacher.deepseek import PEAK_RATES, PRICE_DATE


def _stats(values: list[int]) -> dict:
    ordered = sorted(values)
    return {"min": min(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "p95_nearest": ordered[int(.95 * (len(ordered) - 1))],
            "max": max(values), "total": sum(values)}


def estimate(tokenizer_zip: str | Path, input_path: str | Path, *,
             config: TeacherConfig | None = None, extra_input_tokens: int = 0) -> dict:
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError("Optional dependency missing: install tokenizers==0.22.1 in the environment used for this command") from exc
    if type(extra_input_tokens) is not int or extra_input_tokens < 0:
        raise ValueError("extra_input_tokens must be a nonnegative integer")
    config = config or TeacherConfig()
    with ZipFile(tokenizer_zip) as archive:
        def read_named(name):
            matches = [item for item in archive.infolist() if item.filename.rsplit("/", 1)[-1] == name]
            if len(matches) != 1 or matches[0].file_size > 50_000_000:
                raise ValueError(f"archive must contain exactly one reasonably sized {name}")
            return archive.read(matches[0])
        tokenizer_bytes = read_named("tokenizer.json")
        tokenizer_config = json.loads(read_named("tokenizer_config.json"))
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    def special(name):
        value = tokenizer_config[name]
        return value["content"] if isinstance(value, dict) else value
    bos, eos = special("bos_token"), special("eos_token")
    user, assistant = "<\uff5cUser\uff5c>", "<\uff5cAssistant\uff5c>"
    if any(tokenizer.token_to_id(value) is None for value in (bos, eos, user, assistant)):
        raise ValueError("archive does not support the expected DeepSeek chat markers")
    def count(value):
        return len(tokenizer.encode(value, add_special_tokens=False).ids)
    rows = read_examples(input_path)
    texts = list(dict.fromkeys(row.text for row in rows))
    system = config.request("")["messages"][0]["content"]
    def chat_count(text):
        return count(bos + system + user + text + assistant) + extra_input_tokens
    all_counts = [chat_count(row.text) for row in rows]
    unique_input_tokens = sum(chat_count(text) for text in texts)
    costs = {}
    for output_per_call in (3, 32):
        output = output_per_call * len(texts)
        peak = (unique_input_tokens * PEAK_RATES[1] + output * PEAK_RATES[2]) / 1_000_000
        costs[str(output_per_call)] = {"output_tokens_per_call": output_per_call,
                                      "total_output_tokens": output,
                                      "offpeak_usd": peak / 2, "peak_usd": peak}
    return {
        "input_file": str(input_path), "model_alias": config.model, "price_date": PRICE_DATE,
        "request_fingerprint_for_empty_text": config.key(""),
        "tokenizer_json_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
        "examples": len(rows), "unique_texts": len(texts), "duplicate_texts": len(rows) - len(texts),
        "system_tokens": count(system), "question_tokens": _stats([count(row.text) for row in rows]),
        "input_tokens_with_chat_wrapper": _stats(all_counts),
        "unique_annotation_input_tokens": unique_input_tokens,
        "extra_input_tokens_per_call": extra_input_tokens,
        "label_tokens": {label: count(label) for label in config.labels},
        "label_plus_eos_tokens": {label: count(label + eos) for label in config.labels},
        "unique_annotation_cost_no_context_cache_discount": costs,
        "assumptions": [
            "Exact project system prompt plus vendor BOS/User/Assistant markers; live server wrapper may differ.",
            "One successful annotation per unique text; no retries, failed responses or context-cache savings.",
            "These are local tokenizer estimates, not measured API usage or invoice amounts.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-zip", required=True, help="local official deepseek_v4_tokenizer.zip")
    parser.add_argument("--input", required=True, help="unlabeled {id,text} JSONL")
    parser.add_argument("--extra-input-tokens", type=int, default=0, help="optional per-call wrapper allowance")
    parser.add_argument("--labels", nargs="+", default=list(TREC_LABELS))
    parser.add_argument("--task-description")
    parser.add_argument("--annotation-version", default="trec6-v1-2026-11-30")
    args = parser.parse_args(argv)
    try:
        labels = tuple(args.labels)
        task = args.task_description or (TREC_TASK_DESCRIPTION if labels == TREC_LABELS
                                         else "Classify the input into one permitted label.")
        config = TeacherConfig(labels=labels, task_description=task, annotation_version=args.annotation_version)
        print(json.dumps(estimate(args.tokenizer_zip, args.input, config=config,
                                  extra_input_tokens=args.extra_input_tokens), indent=2))
        return 0
    except (ValueError, OSError, KeyError, BadZipFile) as exc:
        print(f"Estimate stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
