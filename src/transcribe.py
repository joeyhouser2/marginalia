"""Transcribe handwritten margin notes from photos using Qwen2.5-VL (local).

Reads every image in `paths.raw_images` and writes one JSONL record per note it
finds to `paths.transcribed`. You should then REVIEW AND EDIT that file by hand:
fix OCR mistakes, and optionally add a `passage` (the book text the note reacts
to) and a `type` tag.

Usage:
    python src/transcribe.py                 # transcribe all images
    python src/transcribe.py --model Qwen/Qwen2.5-VL-3B-Instruct   # smaller/faster
"""
from __future__ import annotations

import argparse
import json
import re

from common import load_config, quant_config, report_device, resolve

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

PROMPT = (
    "This is a photo of a book page. It contains the book's PRINTED (typeset) text "
    "AND the reader's HANDWRITTEN margin notes (pen or pencil).\n\n"
    "Extract ONLY the handwritten notes. This is critical:\n"
    "- The `note` field must contain ONLY handwriting. NEVER put printed/typeset "
    "book text in `note`.\n"
    "- If a piece of text is part of the printed book (uniform machine type), it is "
    "NOT a note — do not transcribe it as one.\n"
    "- Skip marks with no words (underlines, stars, brackets, dog-ears).\n\n"
    "For each distinct handwritten note return an object:\n"
    '  {"note": "<handwritten text, transcribed exactly>", '
    '"nearby_printed": "<the printed line/sentence the note sits beside, or empty>"}\n\n'
    "Put any printed text in `nearby_printed`, never in `note`.\n"
    "Respond as a JSON array of these objects and nothing else. "
    "If there are no handwritten notes, return []."
)


def parse_records(text: str) -> list[dict]:
    """Pull the model's reply into [{'note':..., 'passage':...}], defensively.

    Accepts the structured object form (note / nearby_printed) and falls back to
    a bare array of strings or plain lines. Printed text is only ever routed to
    `passage`, never to `note`.
    """
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()

    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        pass

    out: list[dict] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                note = str(item.get("note", "")).strip()
                passage = str(item.get("nearby_printed", item.get("passage", ""))).strip()
                if note:
                    out.append({"note": note, "passage": passage})
            elif isinstance(item, str) and item.strip():
                out.append({"note": item.strip(), "passage": ""})
        return out

    # Last-resort fallback: each non-empty line is a note, no passage.
    return [{"note": ln.strip("-* \t"), "passage": ""}
            for ln in text.splitlines() if ln.strip()]


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=cfg["vlm_model"])
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    report_device()

    raw_dir = resolve(cfg["paths"]["raw_images"])
    out_path = resolve(cfg["paths"]["transcribed"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in raw_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"No images found in {raw_dir}. Add photos there and re-run.")
        return
    print(f"Found {len(images)} image(s). Loading {args.model} ...")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        quantization_config=quant_config(cfg.get("load_in_4bit", True)),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",   # flash-attn isn't available on native Windows
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(args.model)

    records: list[dict] = []
    for img in images:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img.as_uri()},
                {"type": "text", "text": PROMPT},
            ],
        }]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[prompt_text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(model.device)

        gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        trimmed = gen[:, inputs.input_ids.shape[1]:]
        reply = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        items = parse_records(reply)
        print(f"  {img.name}: {len(items)} note(s)")
        for it in items:
            records.append({
                "image": img.name,
                "note": it["note"],
                "passage": it.get("passage", ""),
                "type": "",
            })

    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(records)} note(s) to {out_path}")
    print("NEXT: open that file and confirm each `note` is your HANDWRITING ONLY "
          "(printed text belongs in `passage`, not `note`). Fix OCR errors; add `type` if you like.")


if __name__ == "__main__":
    main()
