"""Turn reviewed `notes.jsonl` into chat-format training data.

Each note yields:
  * a FREESTANDING example  (system + "write a note" prompt -> your note)
  * a CONTEXTUAL example too, when the note has a `passage` (system + passage -> note)

Writes train.jsonl / val.jsonl (each line: {"messages": [...]}) to paths.dataset_dir.

Usage:
    python src/build_dataset.py
"""
from __future__ import annotations

import argparse
import json
import random

from common import load_config, resolve


def sys_freestanding(voice: str) -> str:
    return (
        f"You write margin notes in {voice}. Produce a single, brief margin note — "
        "the kind of spontaneous reaction this reader jots in the margin while reading. "
        "Match their voice, length, and habits. Output only the note."
    )


def sys_contextual(voice: str) -> str:
    return (
        f"You annotate books in {voice}. Given a passage from a book, write the single "
        "brief margin note this reader would jot beside it. Match their voice and habits. "
        "Output only the note."
    )


def freestanding_user(note_type: str) -> str:
    if note_type:
        return f"Write a margin note (type: {note_type})."
    return "Write a margin note."


def looks_like_printed(note: str, passage: str) -> bool:
    """Heuristic: a note that equals (or is a long verbatim chunk of) its own
    passage is almost certainly printed book text that leaked into `note`."""
    if not passage:
        return False
    n = " ".join(note.lower().split())
    p = " ".join(passage.lower().split())
    if not n:
        return False
    return n == p or (len(n) >= 40 and n in p)


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-fraction", type=float, default=cfg["train"]["val_fraction"])
    ap.add_argument("--seed", type=int, default=cfg["train"]["seed"])
    args = ap.parse_args()

    voice = cfg.get("voice", "the author's own reading voice")
    notes_path = resolve(cfg["paths"]["transcribed"])
    out_dir = resolve(cfg["paths"]["dataset_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not notes_path.exists():
        print(f"No notes file at {notes_path}. Run transcribe.py first (or create it).")
        return

    rows = []
    with open(notes_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    examples: list[dict] = []
    n_ctx = 0
    n_skipped = 0
    for r in rows:
        note = (r.get("note") or "").strip()
        if not note:
            continue
        passage = (r.get("passage") or "").strip()
        note_type = (r.get("type") or "").strip()

        # Safety net: drop notes that look like printed book text leaked from OCR,
        # so only genuine marginalia is ever a training target.
        if looks_like_printed(note, passage):
            n_skipped += 1
            print(f"  ! skipped (looks like printed text, not a note): {note[:70]!r}")
            continue

        # Freestanding example (always)
        examples.append({"messages": [
            {"role": "system", "content": sys_freestanding(voice)},
            {"role": "user", "content": freestanding_user(note_type)},
            {"role": "assistant", "content": note},
        ]})

        # Contextual example (only if we have the passage it reacted to)
        if passage:
            n_ctx += 1
            examples.append({"messages": [
                {"role": "system", "content": sys_contextual(voice)},
                {"role": "user", "content": f"Passage:\n{passage}"},
                {"role": "assistant", "content": note},
            ]})

    if not examples:
        print("No usable notes found (every record had an empty `note`).")
        return

    rng = random.Random(args.seed)
    rng.shuffle(examples)
    n_val = max(1, int(len(examples) * args.val_fraction)) if len(examples) > 10 else 0
    val, train = examples[:n_val], examples[n_val:]

    for name, data in (("train", train), ("val", val)):
        path = out_dir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for ex in data:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    skipped_msg = f"  |  skipped {n_skipped} suspected-printed" if n_skipped else ""
    print(f"Notes: {len(rows)}{skipped_msg}  |  examples: {len(examples)} "
          f"({n_ctx} contextual, {len(examples) - n_ctx} freestanding)")
    print(f"  train: {len(train)}   val: {len(val)}")
    print(f"Wrote {out_dir / 'train.jsonl'} and {out_dir / 'val.jsonl'}")
    if n_ctx == 0:
        print("Note: no `passage` fields were filled in, so contextual mode has no "
              "training data. Add passages to notes.jsonl to enable it.")


if __name__ == "__main__":
    main()
