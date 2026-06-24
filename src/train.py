"""QLoRA fine-tune of the base model on your marginalia.

4-bit NF4 quantization + LoRA adapters. Trains only on the assistant tokens
(the note itself), masking the prompt. Saves the adapter to paths.adapter_dir.

Usage:
    python src/train.py
    python src/train.py --epochs 4 --lora-r 32
    set CUDA_VISIBLE_DEVICES=0 && python src/train.py     # pin to the 16 GB 4060 Ti
"""
from __future__ import annotations

import argparse
import json
import os

from common import load_config, quant_config, report_device, resolve


def load_examples(path, tokenizer, max_len: int):
    """Read a {"messages": [...]} JSONL into tokenized, label-masked rows."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            msgs = json.loads(line)["messages"]
            # Prompt = everything up to (and including) the assistant header.
            prompt = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            full = tokenizer.apply_chat_template(msgs, tokenize=False)
            full_ids = tokenizer(full, add_special_tokens=False,
                                 truncation=True, max_length=max_len)["input_ids"]
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            labels = list(full_ids)
            for i in range(min(len(prompt_ids), len(full_ids))):
                labels[i] = -100  # don't train on the prompt, only the note
            rows.append({
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            })
    return rows


def main() -> None:
    cfg = load_config()
    tc = cfg["train"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=tc["epochs"])
    ap.add_argument("--learning-rate", type=float, default=tc["learning_rate"])
    ap.add_argument("--lora-r", type=int, default=tc["lora_r"])
    ap.add_argument("--lora-alpha", type=int, default=tc["lora_alpha"])
    ap.add_argument("--max-seq-len", type=int, default=tc["max_seq_len"])
    ap.add_argument("--base-model", default=cfg["base_model"],
                    help="override the base model (e.g. a smaller one for testing)")
    args = ap.parse_args()

    # QLoRA trains on a SINGLE GPU. If the user hasn't chosen one, pin to the
    # first card to avoid Trainer's DataParallel path (which breaks 4-bit).
    # Override with `set CUDA_VISIBLE_DEVICES=1` for the 16 GB 4060 Ti.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    import torch
    from torch.utils.data import Dataset as TorchDataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    # Plain in-memory dataset — avoids the `datasets`/pyarrow dependency, which
    # has a native-import crash on this Windows stack. The collator turns these
    # list-of-dict rows into padded tensors.
    class RowsDataset(TorchDataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            return self.rows[idx]

    report_device()
    model_id = args.base_model
    out_dir = resolve(cfg["paths"]["adapter_dir"])
    ds_dir = resolve(cfg["paths"]["dataset_dir"])
    train_path = ds_dir / "train.jsonl"
    val_path = ds_dir / "val.jsonl"
    if not train_path.exists():
        print(f"No training data at {train_path}. Run build_dataset.py first.")
        return

    print(f"Loading tokenizer + base model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config(cfg.get("load_in_4bit", True)),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        # 4-bit training must live on ONE device. Pin to the first VISIBLE GPU.
        # To train on a specific card, set CUDA_VISIBLE_DEVICES before running
        # (e.g. `set CUDA_VISIBLE_DEVICES=1` for the 16 GB 4060 Ti).
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=tc["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_rows = load_examples(train_path, tokenizer, args.max_seq_len)
    train_ds = RowsDataset(train_rows)
    eval_ds = None
    if val_path.exists():
        val_rows = load_examples(val_path, tokenizer, args.max_seq_len)
        if val_rows:
            eval_ds = RowsDataset(val_rows)
    print(f"train examples: {len(train_ds)}"
          + (f" | val examples: {len(eval_ds)}" if eval_ds else ""))

    collator = DataCollatorForSeq2Seq(
        tokenizer, padding=True, label_pad_token_id=-100, return_tensors="pt"
    )

    targs = TrainingArguments(
        output_dir=str(resolve("outputs/checkpoints")),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=tc["batch_size"],
        gradient_accumulation_steps=tc["grad_accum"],
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch" if eval_ds else "no",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=tc["seed"],
        optim="paged_adamw_8bit",   # memory-friendly optimizer (bitsandbytes)
        label_names=["labels"],     # PEFT models need this set explicitly
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )
    trainer.train()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"\nSaved LoRA adapter to {out_dir}")
    print("Generate with:  python src/generate.py --mode freestanding --n 10")


if __name__ == "__main__":
    main()
