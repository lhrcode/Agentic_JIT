"""Label a development pilot with local Qwen. Both inputs and the prompt are label-blind."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from src.data.trec import LABELS, dump_jsonl, read_inputs

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PROMPT = ("Classify a question by the type of answer it asks for. Answer with one digit. "
          "0 = abbreviation or expansion; 1 = description, definition, reason or method; "
          "2 = entity, object, animal, event, or substance; 3 = human or organization; "
          "4 = location; 5 = numeric answer, date, or quantity.")


def main():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--local-files-only", action="store_true")
    args = p.parse_args()
    examples = read_inputs(args.inputs)
    config = dict(revision=REVISION, local_files_only=args.local_files_only)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_started = time.perf_counter()
    snapshot = snapshot_download(MODEL, **config)
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, dtype=torch.float16 if device == "cuda" else torch.float32,
        local_files_only=True).to(device).eval()
    if device == "cuda":
        torch.cuda.synchronize()
    load_ms = 1000 * (time.perf_counter() - load_started)
    digits = [tok.encode(str(i), add_special_tokens=False) for i in range(len(LABELS))]
    if any(len(tokens) != 1 for tokens in digits):
        raise ValueError("digit labels must each correspond to exactly one token")
    candidates = [tokens[0] for tokens in digits]
    records = []
    with torch.inference_mode():
        for item in examples:
            started = time.perf_counter()
            prompt = tok.apply_chat_template([{"role": "system", "content": PROMPT},
                                               {"role": "user", "content": item.text}],
                                              tokenize=False, add_generation_prompt=True)
            encoded = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            logits = model(**encoded, logits_to_keep=1).logits[0, -1, candidates]
            choice = int(logits.argmax().item())
            records.append({"id": item.id, "teacher_label": LABELS[choice], "status": "ok",
                            "input_tokens": encoded.input_ids.shape[1], "output_tokens": 1,
                            "cost": 0.0, "latency_ms": 1000 * (time.perf_counter() - started),
                            "text_sha256": hashlib.sha256(item.text.encode("utf-8")).hexdigest()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dump_jsonl(args.out, records)
    manifest = {"model": MODEL, "revision": REVISION, "prompt": PROMPT, "labels": LABELS,
                "decoding": "argmax over six next-token digit logits", "device": device,
                "inputs_sha256": hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
                "output_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
                "input_tokens": sum(r["input_tokens"] for r in records), "output_tokens": len(records),
                "load_ms": load_ms, "latency_ms_sum": sum(r["latency_ms"] for r in records),
                "api_usd": 0.0}
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
