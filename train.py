"""Pre-training loop for VEXOR on uint16 memmap datasets."""

import argparse
import csv
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from vexor.config import VexorConfig
from vexor.model import Vexor
from vexor.tokenizer import load_tokenizer


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for VEXOR pre-training."""
    parser = argparse.ArgumentParser(description="Train VEXOR language model from scratch.")
    parser.add_argument("--data_dir", type=Path, default=Path("data"), help="Directory containing train.bin and val.bin.")
    parser.add_argument("--out_dir", type=Path, default=Path("out"), help="Directory for checkpoints and logs.")
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/vexor.json"), help="Tokenizer JSON for eval samples.")

    parser.add_argument("--micro_batch_size", type=int, default=4, help="Micro-batch size per forward/backward pass.")
    parser.add_argument("--grad_accum_steps", type=int, default=16, help="Gradient accumulation steps per optimizer step.")
    parser.add_argument("--seq_len", type=int, default=1024, help="Training sequence length.")

    parser.add_argument("--lr", type=float, default=6e-4, help="Peak learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="AdamW weight decay.")
    parser.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1.")
    parser.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2.")
    parser.add_argument("--warmup_steps", type=int, default=200, help="Linear warmup steps.")
    parser.add_argument("--max_tokens", type=float, default=2e9, help="Total training token budget before stopping.")

    parser.add_argument("--eval_interval", type=int, default=250, help="Evaluate validation loss every N steps.")
    parser.add_argument("--eval_iters", type=int, default=20, help="Number of batches for validation loss.")
    parser.add_argument("--save_interval", type=int, default=500, help="Save checkpoint every N steps.")
    parser.add_argument("--log_interval", type=int, default=10, help="Print training metrics every N steps.")
    parser.add_argument("--sample_prompt", type=str, default="Once upon a time", help="Prompt for eval text generation.")
    parser.add_argument("--sample_tokens", type=int, default=64, help="Tokens to generate at each eval.")

    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on the model.")
    parser.add_argument("--grad_ckpt", action="store_true", help="Enable activation gradient checkpointing.")
    parser.add_argument("--resume", action="store_true", help="Resume training from out/ckpt.pt.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Device to train on.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def get_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float) -> float:
    """Linear warmup followed by cosine decay to 10% of peak_lr."""
    min_lr = peak_lr * 0.1
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    decay_steps = max(1, total_steps - warmup_steps)
    progress = (step - warmup_steps) / decay_steps
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (peak_lr - min_lr)


def get_batch(
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    device_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (x, y) windows from a uint16 memmap."""
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Dataset length {len(data)} is too small for seq_len {seq_len}")
    starts = torch.randint(0, max_start, (batch_size,)).tolist()
    x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in starts])
    if device_type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_val_loss(
    model: torch.nn.Module,
    val_data: np.memmap,
    eval_iters: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    device_type: str,
    amp_ctx,
) -> float:
    """Estimate mean validation loss over eval_iters random batches."""
    model.eval()
    losses: list[float] = []
    try:
        for _ in range(eval_iters):
            x, y = get_batch(val_data, batch_size, seq_len, device, device_type)
            with amp_ctx:
                _, loss = model(x, y)
            assert loss is not None
            losses.append(loss.item())
    finally:
        model.train()
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def print_sample(
    raw_model: Vexor,
    tokenizer,
    prompt_text: str,
    max_new_tokens: int,
    device: torch.device,
    amp_ctx,
) -> None:
    """Generate and print a short sample completion."""
    if tokenizer is not None:
        ids = tokenizer.encode(prompt_text).ids
        if not ids:
            ids = [0]
        prompt = torch.tensor([ids], dtype=torch.long, device=device)
    else:
        prompt = torch.zeros((1, 1), dtype=torch.long, device=device)

    with amp_ctx:
        out = raw_model.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.8, top_k=50)
    out_ids = out[0].tolist()
    if tokenizer is not None:
        text = tokenizer.decode(out_ids, skip_special_tokens=False)
        print(f"[sample] {text}")
    else:
        print(f"[sample ids] {out_ids}")


def save_checkpoint(
    ckpt_path: Path,
    raw_model: Vexor,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    config: VexorConfig,
) -> None:
    """Atomically write a training checkpoint to ckpt_path."""
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "tokens_seen": tokens_seen,
            "config": asdict(config),
        },
        tmp_path,
    )
    tmp_path.replace(ckpt_path)


def run_eval_and_log(
    model: torch.nn.Module,
    raw_model: Vexor,
    val_data: np.memmap,
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
    device_type: str,
    amp_ctx,
    val_writer: csv.writer,
    val_log_file,
    step: int,
    train_loss: float,
) -> float:
    """Evaluate validation loss, append to val_log.csv, and print a sample."""
    val_loss = estimate_val_loss(
        model,
        val_data,
        args.eval_iters,
        args.micro_batch_size,
        args.seq_len,
        device,
        device_type,
        amp_ctx,
    )
    val_ppl = math.exp(val_loss) if val_loss < 700.0 else float("inf")
    val_writer.writerow([step, f"{val_loss:.6f}", f"{val_ppl:.6f}", f"{train_loss:.6f}"])
    val_log_file.flush()
    print(f"[eval] step {step} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}")
    print_sample(raw_model, tokenizer, args.sample_prompt, args.sample_tokens, device, amp_ctx)
    return val_loss


def main() -> None:
    """Run VEXOR pre-training."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_type = args.device
    device = torch.device(device_type)

    if device_type == "cuda":
        torch.cuda.manual_seed(args.seed)
        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        amp_ctx = nullcontext()

    train_data = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    tokenizer = load_tokenizer(args.tokenizer) if args.tokenizer.exists() else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "ckpt.pt"
    log_path = args.out_dir / "log.csv"
    val_log_path = args.out_dir / "val_log.csv"
    meta_path = args.out_dir / "run_meta.json"

    start_step = 0
    tokens_seen = 0
    ckpt_data = None
    if args.resume:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found at {ckpt_path}")
        ckpt_data = torch.load(ckpt_path, map_location=device, weights_only=False)
        config = VexorConfig(**ckpt_data["config"])
    else:
        config = VexorConfig()

    if args.seq_len > config.max_seq_len:
        raise ValueError(f"--seq_len ({args.seq_len}) exceeds config.max_seq_len ({config.max_seq_len})")

    raw_model = Vexor(config).to(device)
    raw_model.gradient_checkpointing = args.grad_ckpt
    optimizer = raw_model.configure_optimizer(
        weight_decay=args.weight_decay,
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        device_type=device_type,
    )

    if ckpt_data is not None:
        raw_model.load_state_dict(ckpt_data["model"])
        optimizer.load_state_dict(ckpt_data["optimizer"])
        start_step = int(ckpt_data["step"])
        tokens_seen = int(ckpt_data.get("tokens_seen", 0))
        print(f"Resumed from {ckpt_path} at step {start_step} ({tokens_seen:,} tokens seen)")

    model: torch.nn.Module = torch.compile(raw_model) if args.compile else raw_model

    tokens_per_step = args.micro_batch_size * args.grad_accum_steps * args.seq_len
    total_steps = max(1, int(math.ceil(args.max_tokens / tokens_per_step)))
    meta_path.write_text(
        json.dumps(
            {
                "micro_batch_size": args.micro_batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "seq_len": args.seq_len,
                "tokens_per_step": tokens_per_step,
                "max_tokens": args.max_tokens,
                "total_steps": total_steps,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    log_exists = args.resume and log_path.exists() and log_path.stat().st_size > 0
    val_log_exists = args.resume and val_log_path.exists() and val_log_path.stat().st_size > 0
    with (
        log_path.open("a" if log_exists else "w", newline="", encoding="utf-8") as log_file,
        val_log_path.open("a" if val_log_exists else "w", newline="", encoding="utf-8") as val_log_file,
    ):
        writer = csv.writer(log_file)
        if not log_exists:
            writer.writerow(["step", "loss", "lr", "tokens_sec", "peak_vram_gb"])
            log_file.flush()
        val_writer = csv.writer(val_log_file)
        if not val_log_exists:
            val_writer.writerow(["step", "val_loss", "val_ppl", "train_loss"])
            val_log_file.flush()

        model.train()
        step = start_step
        last_loss = 0.0
        while step < total_steps and tokens_seen < args.max_tokens:
            if device_type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            lr = get_lr(step, total_steps, args.warmup_steps, args.lr)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(args.grad_accum_steps):
                x, y = get_batch(train_data, args.micro_batch_size, args.seq_len, device, device_type)
                with amp_ctx:
                    _, loss = model(x, y)
                assert loss is not None
                scaled_loss = loss / args.grad_accum_steps
                loss_accum += scaled_loss.detach().item()
                scaled_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if device_type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            tokens_sec = tokens_per_step / max(elapsed, 1e-9)
            peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device_type == "cuda" else 0.0

            step += 1
            tokens_seen += tokens_per_step
            last_loss = loss_accum

            writer.writerow([step, f"{loss_accum:.6f}", f"{lr:.8e}", f"{tokens_sec:.2f}", f"{peak_vram_gb:.4f}"])
            log_file.flush()

            if step % args.log_interval == 0 or step == 1:
                print(
                    f"step {step}/{total_steps} | loss {loss_accum:.4f} | lr {lr:.2e} | "
                    f"tok/s {tokens_sec:,.0f} | vram {peak_vram_gb:.2f} GB | tokens {tokens_seen:,}"
                )

            if step % args.eval_interval == 0:
                run_eval_and_log(
                    model,
                    raw_model,
                    val_data,
                    tokenizer,
                    args,
                    device,
                    device_type,
                    amp_ctx,
                    val_writer,
                    val_log_file,
                    step,
                    loss_accum,
                )

            if step % args.save_interval == 0:
                save_checkpoint(ckpt_path, raw_model, optimizer, step, tokens_seen, config)
                print(f"[ckpt] saved {ckpt_path} at step {step}")

        if step > start_step and step % args.eval_interval != 0:
            run_eval_and_log(
                model,
                raw_model,
                val_data,
                tokenizer,
                args,
                device,
                device_type,
                amp_ctx,
                val_writer,
                val_log_file,
                step,
                last_loss,
            )

        save_checkpoint(ckpt_path, raw_model, optimizer, step, tokens_seen, config)
        print(f"Training complete at step {step} ({tokens_seen:,} tokens). Final checkpoint saved to {ckpt_path}.")


if __name__ == "__main__":
    main()
