"""Benchmark VEXOR 62M throughput and peak VRAM across micro-batch sizes on CUDA bf16."""

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vexor.config import VexorConfig
from vexor.model import Vexor

TARGET_TOKENS = 2e9
WARMUP_STEPS = 10
TIMED_STEPS = 20
MICRO_BATCHES = [1, 2, 4, 8]


def _run_case(config: VexorConfig, micro_batch: int, grad_ckpt: bool) -> tuple[float, float] | None:
    model = None
    optimizer = None
    x = None
    y = None
    loss = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = Vexor(config).to("cuda")
        model.gradient_checkpointing = grad_ckpt
        model.train()
        optimizer = model.configure_optimizer(
            weight_decay=0.1,
            lr=3e-4,
            betas=(0.9, 0.95),
            device_type="cuda",
        )

        x = torch.randint(0, config.vocab_size, (micro_batch, config.max_seq_len), device="cuda")
        y = torch.randint(0, config.vocab_size, (micro_batch, config.max_seq_len), device="cuda")

        def step() -> torch.Tensor:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, step_loss = model(x, y)
            assert step_loss is not None
            step_loss.backward()
            optimizer.step()
            return step_loss

        for _ in range(WARMUP_STEPS):
            loss = step()

        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(TIMED_STEPS):
            loss = step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        tokens_per_sec = (TIMED_STEPS * micro_batch * config.max_seq_len) / elapsed
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
        return tokens_per_sec, peak_vram_gb
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" in str(exc).lower():
            return None
        raise
    finally:
        del model, optimizer, x, y, loss
        torch.cuda.empty_cache()


def main() -> None:
    """Run CUDA bf16 speed and VRAM benchmark."""
    if not torch.cuda.is_available():
        print("CUDA is not available. scripts/speedtest.py requires a CUDA GPU.")
        sys.exit(1)

    config = VexorConfig()
    print(f"Device: {torch.cuda.get_device_name(0)} | seq_len={config.max_seq_len} | bf16")
    print(f"{'micro_batch':>11} | {'grad_ckpt':>9} | {'tokens/sec':>12} | {'peak_vram_gb':>12} | {'est_hrs_2B':>10}")
    print("-" * 66)

    for grad_ckpt in (False, True):
        for micro_batch in MICRO_BATCHES:
            result = _run_case(config, micro_batch, grad_ckpt)
            if result is None:
                print(
                    f"{micro_batch:>11} | {str(grad_ckpt):>9} | {'OOM':>12} | {'OOM':>12} | {'OOM':>10}"
                )
            else:
                tok_s, vram_gb = result
                hours_2b = (TARGET_TOKENS / tok_s) / 3600.0
                print(
                    f"{micro_batch:>11} | {str(grad_ckpt):>9} | {tok_s:>12,.1f} | {vram_gb:>12.2f} | {hours_2b:>10.2f}"
                )


if __name__ == "__main__":
    main()
