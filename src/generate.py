"""Generate margin notes in your trained voice.

Modes:
  freestanding   standalone notes in your voice
  contextual     a note reacting to a passage (--passage) or a whole manuscript
                 (--book-file: annotates paragraphs spread through the book in
                 reading order, up to --max)

Usage:
    python src/generate.py --mode freestanding --n 10
    python src/generate.py --mode freestanding --type objection --n 5
    python src/generate.py --mode contextual --passage "Call me Ishmael."
    python src/generate.py --mode contextual --book-file new_book.txt --max 40

Write the results to a file for your layout (format from the extension —
.csv / .md / .jsonl):
    python src/generate.py --mode contextual --book-file new_book.txt --max 60 --out notes.csv

Add --base-only to sample from the base model with NO adapter (sanity baseline).
"""
from __future__ import annotations

import argparse
import csv
import json
import random

from build_dataset import (
    freestanding_user,
    sys_contextual,
    sys_freestanding,
)
from common import load_config, quant_config, report_device, resolve


def split_paragraphs(text: str, min_chars: int = 80) -> list[str]:
    paras = [p.strip().replace("\n", " ") for p in text.split("\n\n")]
    return [p for p in paras if len(p) >= min_chars]


def evenly_spaced(items: list, k: int) -> list[tuple[int, str]]:
    """Pick up to k items spread across `items`, preserving original order.
    Returns (original_index, item) pairs so notes land throughout the book."""
    n = len(items)
    if k <= 0 or n <= k:
        return list(enumerate(items))
    step = n / k
    idxs = sorted({int(i * step) for i in range(k)})
    return [(i, items[i]) for i in idxs]


def write_annotations(records: list[dict], path_str: str, mode: str) -> None:
    """Write results to CSV / Markdown / JSONL (chosen by file extension)."""
    path = resolve(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()

    if ext == ".csv":
        cols = ["index", "passage", "note"] if mode == "contextual" else ["index", "note"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            for r in records:
                writer.writerow({c: r.get(c, "") for c in cols})

    elif ext in (".md", ".markdown"):
        blocks = []
        for r in records:
            if mode == "contextual":
                blocks.append(f"### {r['index'] + 1}\n\n> {r['passage']}\n\n"
                              f"**margin note:** {r['note']}")
            else:
                blocks.append(f"{r['index'] + 1}. {r['note']}")
        path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")

    else:  # default: JSONL (also for .jsonl / .json / anything else)
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(records)} annotation(s) to {path}")


def main() -> None:
    cfg = load_config()
    gc = cfg["generate"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["freestanding", "contextual"], required=True)
    ap.add_argument("--n", type=int, default=5, help="how many notes (freestanding)")
    ap.add_argument("--type", default="", help="optional note type tag (freestanding)")
    ap.add_argument("--passage", default="", help="passage to react to (contextual)")
    ap.add_argument("--book-file", default="", help="manuscript .txt to annotate (contextual)")
    ap.add_argument("--max", type=int, default=25, help="max paragraphs to annotate (book-file)")
    ap.add_argument("--temperature", type=float, default=gc["temperature"])
    ap.add_argument("--top-p", type=float, default=gc["top_p"])
    ap.add_argument("--max-new-tokens", type=int, default=gc["max_new_tokens"])
    ap.add_argument("--base-only", action="store_true", help="skip the LoRA adapter")
    ap.add_argument("--base-model", default=cfg["base_model"],
                    help="override the base model (must match what you trained on)")
    ap.add_argument("--out", default="",
                    help="write results to a file (.csv / .md / .jsonl)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)

    report_device()
    voice = cfg.get("voice", "the author's own reading voice")
    model_id = args.base_model
    adapter_dir = resolve(cfg["paths"]["adapter_dir"])

    tok_src = str(adapter_dir) if (adapter_dir.exists() and not args.base_only) else model_id
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config(cfg.get("load_in_4bit", True)),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    if adapter_dir.exists() and not args.base_only:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
        print(f"[adapter] {adapter_dir}")
    else:
        print("[adapter] none — sampling from the base model"
              + (" (--base-only)" if args.base_only else f"; train one first or it won't sound like you)"))
    model.eval()

    def generate(messages: list[dict]) -> str:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=cfg["generate"]["repetition_penalty"],
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        return tokenizer.decode(
            out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True
        ).strip()

    print("=" * 60)
    results: list[dict] = []
    if args.mode == "freestanding":
        sys = sys_freestanding(voice)
        for i in range(args.n):
            note = generate([
                {"role": "system", "content": sys},
                {"role": "user", "content": freestanding_user(args.type)},
            ])
            print(f"{i + 1:2d}. {note}")
            results.append({"index": i, "note": note})

    else:  # contextual
        sys = sys_contextual(voice)
        if args.book_file:
            text = resolve(args.book_file).read_text(encoding="utf-8", errors="ignore")
            # Spread notes through the manuscript IN READING ORDER (not random).
            selected = evenly_spaced(split_paragraphs(text), args.max)
        elif args.passage:
            selected = [(0, args.passage)]
        else:
            ap.error("contextual mode needs --passage or --book-file")

        for idx, p in selected:
            note = generate([
                {"role": "system", "content": sys},
                {"role": "user", "content": f"Passage:\n{p}"},
            ])
            preview = p if len(p) <= 100 else p[:97] + "..."
            print(f"\n[{idx + 1}] PASSAGE: {preview}\n     NOTE: {note}")
            results.append({"index": idx, "passage": p, "note": note})

    if args.out:
        write_annotations(results, args.out, args.mode)


if __name__ == "__main__":
    main()
