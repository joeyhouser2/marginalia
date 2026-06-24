# margin_generator

Train a small language model on **your own handwritten book marginalia**, locally
on your GPUs, then generate new margin notes in your voice — either responding to
passages of a new book ("contextual" mode) or standalone ("freestanding" mode).

Nothing leaves your machine. No external APIs.

## The pipeline

```
photos of your margins ──▶ [1 transcribe] ──▶ notes.jsonl  (you review/edit)
                                                   │
                                          [2 build-dataset]
                                                   ▼
                                        train.jsonl / val.jsonl
                                                   │
                                             [3 train]  (QLoRA on Qwen2.5-7B)
                                                   ▼
                                            outputs/adapter
                                                   │
                                            [4 generate]
                                                   ▼
                                   new margin notes in your style
```

## Hardware

Detected on this machine:

- **RTX 4060 Ti — 16 GB** (best for *training*: most VRAM)
- **RTX 4070 SUPER — 12 GB** (more compute; good for OCR / generation)

Both comfortably run 4-bit QLoRA on a 7B model. You can pin a script to a specific
card with `set CUDA_VISIBLE_DEVICES=0` (4060 Ti) or `1` (4070 Super) before running.
Check ordering with `python src/check_env.py`.

## One-time setup (native Windows, PowerShell)

```powershell
# from the project root
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# PyTorch with CUDA 12.4 (matches your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# everything else
pip install -r requirements.txt

# sanity check: should report both GPUs and CUDA available
python src/check_env.py
```

> Models (Qwen2.5-VL-7B for OCR, Qwen2.5-7B-Instruct for training) download from
> Hugging Face on first use — several GB each, cached under `~/.cache/huggingface`.

## Step 1 — Transcribe your handwritten notes

Put photos of your annotated pages in `data/raw_images/` (one or many notes per
photo is fine; clear, well-lit, roughly upright shots work best).

```powershell
python src/transcribe.py
```

This runs the **Qwen2.5-VL** vision model locally and writes
`data/transcribed/notes.jsonl` — one record per note it finds:

```json
{"image": "page_012.jpg", "note": "but is this just survivorship bias?", "passage": ""}
```

**Then review and edit `notes.jsonl` by hand.** Handwriting OCR makes mistakes —
fix them. Optionally fill in:

- `"passage"` — the printed book text the note was reacting to (enables *contextual*
  training). Leave `""` if you don't have it.
- `"type"` — a tag like `question`, `objection`, `connection`, `joke`, `praise`
  (optional; helps you steer generation later).

Small set? You can skip the model entirely and just type your notes straight into
`notes.jsonl` in that format.

## Step 2 — Build the training dataset

```powershell
python src/build_dataset.py
```

Turns each note into training examples (a freestanding example always; a contextual
example too when a `passage` is present) and writes `data/dataset/train.jsonl` +
`val.jsonl`.

## Step 3 — Train (QLoRA)

```powershell
python src/train.py
```

4-bit QLoRA fine-tune of Qwen2.5-7B-Instruct. With 50–500 notes this takes minutes
to a couple of hours and fits in 12 GB. The trained LoRA adapter lands in
`outputs/adapter/` (small — tens of MB). Tweak epochs / LoRA rank / etc. in
`config.yaml`.

> With a small dataset the model can start to *memorize* notes. Keep epochs low
> (default 3), watch the eval loss, and lean on sampling at generation time for
> novelty. See "Avoiding memorization" below.

## Step 4 — Generate

Freestanding notes in your voice:

```powershell
python src/generate.py --mode freestanding --n 10
python src/generate.py --mode freestanding --type objection --n 5
```

Contextual — react to a specific passage:

```powershell
python src/generate.py --mode contextual --passage "All happy families are alike; every unhappy family is unhappy in its own way."
```

Contextual over a whole new manuscript (annotates paragraphs spread through the
book, in reading order):

```powershell
python src/generate.py --mode contextual --book-file my_new_book.txt --max 40
```

Write the results to a file for your book layout — format is chosen by the
extension (`.csv`, `.md`, or `.jsonl`):

```powershell
python src/generate.py --mode contextual --book-file my_new_book.txt --max 60 --out marginalia.csv
```

- **`.csv`** — columns `index, passage, note` (drop into a spreadsheet / InDesign data merge)
- **`.md`** — each passage as a blockquote with its note underneath (easy to read/review)
- **`.jsonl`** — one `{index, passage, note}` object per line (for scripting your layout)

`index` is the paragraph's position in the manuscript, so you know where each
note belongs. `--out` works for freestanding mode too (writes `index, note`).

## Avoiding memorization (important for a small dataset)

- Keep `train.epochs` low (3 is a good start); stop if `val` loss stops improving.
- Generation uses sampling (temperature/top_p) — raise `temperature` for more novelty,
  lower it to stay closer to your voice.
- More raw notes is the single biggest quality lever. 50 works; 200–500 is much better.
- If outputs are near-verbatim copies of training notes, lower epochs and/or LoRA
  rank, or raise temperature.

## Troubleshooting (verified stack)

The whole pipeline was tested end-to-end on this machine (Win 11, Python 3.12,
torch 2.6.0+cu124). The dependency versions in `requirements.txt` are **pinned for
a reason** — newer combinations caused a hard native crash:

- **`Windows fatal exception: access violation` / segfault on import.** Caused by a
  broken **`pyarrow`** (pulled in by `datasets` → pandas). Fix: the project does
  **not** install `datasets`/`pyarrow` (training uses a plain torch dataset). If
  something reinstalls them and crashes return, `pip uninstall -y datasets pyarrow`.
- **`You can't train a model loaded in 4-bit on a different device`.** QLoRA must run
  on a *single* GPU. `train.py` pins to one card automatically (`CUDA_VISIBLE_DEVICES=0`,
  the 4070 Super). To train on the 16 GB 4060 Ti instead: `set CUDA_VISIBLE_DEVICES=1`
  before running.
- **Don't unpin `transformers` / `peft` / `bitsandbytes`** without re-running
  `python src/check_env.py` and a quick `python src/train.py --base-model Qwen/Qwen2.5-0.5B-Instruct --epochs 1`.

Verified versions: `transformers 4.53.3`, `peft 0.14.0`, `bitsandbytes 0.45.5`,
`accelerate 1.5.2`.

## Files

| Path | What |
|---|---|
| `config.yaml` | Models, paths, hyperparameters — edit here |
| `src/check_env.py` | Verify GPUs / CUDA / key libs |
| `src/transcribe.py` | Qwen2.5-VL OCR of margin photos → `notes.jsonl` |
| `src/build_dataset.py` | `notes.jsonl` → `train.jsonl` / `val.jsonl` |
| `src/train.py` | QLoRA fine-tune → `outputs/adapter` |
| `src/generate.py` | Generate notes (freestanding / contextual) |
| `src/common.py` | Shared config + path helpers |
