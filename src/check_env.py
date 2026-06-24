"""Verify the local environment: GPUs, CUDA, and the key libraries."""
from __future__ import annotations


def main() -> None:
    print("=" * 60)
    ok = True

    try:
        import torch

        print(f"torch            {torch.__version__}")
        print(f"CUDA available   {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA runtime     {torch.version.cuda}")
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                print(f"  [{i}] {p.name:24s} {p.total_memory / 1e9:5.1f} GB  bf16={torch.cuda.is_bf16_supported()}")
        else:
            ok = False
            print("  !! No CUDA device. Did you install the cu124 torch build?")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"torch            MISSING ({e})")

    for mod in ("transformers", "peft", "bitsandbytes", "accelerate", "qwen_vl_utils"):
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            print(f"{mod:16s} {ver}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"{mod:16s} MISSING ({e})")

    print("=" * 60)
    print("OK - ready to go." if ok else "Some checks FAILED - see above before continuing.")


if __name__ == "__main__":
    main()
