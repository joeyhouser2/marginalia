"""Shared helpers: config loading and path resolution."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(PROJECT_ROOT / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path_str: str) -> Path:
    """Resolve a config path (relative to project root) to an absolute Path."""
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def quant_config(load_in_4bit: bool):
    """Return a BitsAndBytesConfig for 4-bit NF4, or None."""
    if not load_in_4bit:
        return None
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def report_device():
    import torch

    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        vram = torch.cuda.get_device_properties(idx).total_memory / 1e9
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "(all)")
        print(f"[device] CUDA {name} | {vram:.0f} GB | CUDA_VISIBLE_DEVICES={visible}")
    else:
        print("[device] WARNING: CUDA not available — this will be very slow on CPU.")
