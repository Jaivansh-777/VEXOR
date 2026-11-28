"""Tests for training validation CSV logging and live dashboard rendering."""

import argparse
import ast
import csv
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

import train
from scripts.live_dashboard import _create_figure, render_dashboard
from train import resolve_amp, run_eval_and_log
from vexor.config import VexorConfig
from vexor.model import Vexor


def test_run_eval_and_log_writes_val_csv(tmp_path: Path) -> None:
    """run_eval_and_log appends step, val_loss, val_ppl, and train_loss to val_log.csv."""
    cfg = VexorConfig.tiny()
    model = Vexor(cfg)
    val_path = tmp_path / "val.bin"
    arr = np.random.randint(0, cfg.vocab_size, size=512, dtype=np.uint16)
    arr.tofile(val_path)
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")

    val_csv = tmp_path / "val_log.csv"
    args = argparse.Namespace(
        eval_iters=2,
        micro_batch_size=2,
        seq_len=16,
        sample_prompt="Hi",
        sample_tokens=4,
    )
    with val_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step", "val_loss", "val_ppl", "train_loss"])
        val_loss = run_eval_and_log(
            model=model,
            raw_model=model,
            val_data=val_data,
            tokenizer=None,
            args=args,
            device=torch.device("cpu"),
            device_type="cpu",
            amp_ctx=nullcontext(),
            val_writer=writer,
            val_log_file=fh,
            step=100,
            train_loss=6.5,
        )

    with val_csv.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    row = rows[0]
    assert int(row["step"]) == 100
    assert math.isclose(float(row["val_loss"]), val_loss, rel_tol=1e-5)
    assert math.isclose(float(row["val_ppl"]), math.exp(val_loss), rel_tol=1e-4)
    assert math.isclose(float(row["train_loss"]), 6.5, rel_tol=1e-5)


def test_live_dashboard_renders_png(tmp_path: Path) -> None:
    """render_dashboard handles empty logs and populated train/val CSVs and writes dashboard.png."""
    plt, fig, axes, _ = _create_figure(headless=True)
    try:
        png_empty = render_dashboard(fig, axes, tmp_path)
        assert png_empty.exists()
        assert png_empty.stat().st_size > 0

        (tmp_path / "run_meta.json").write_text(
            json.dumps({"tokens_per_step": 32768, "max_tokens": 5e7, "total_steps": 1526}),
            encoding="utf-8",
        )
        with (tmp_path / "log.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "loss", "lr", "tokens_sec", "peak_vram_gb"])
            for s in range(1, 21):
                w.writerow([s, f"{9.7 - s * 0.1:.6f}", "6e-4", "8200.0", "1.46"])

        with (tmp_path / "val_log.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "val_loss", "val_ppl", "train_loss"])
            w.writerow([10, "8.5", f"{math.exp(8.5):.6f}", "8.7"])
            w.writerow([20, "7.5", f"{math.exp(7.5):.6f}", "7.7"])

        png_full = render_dashboard(fig, axes, tmp_path)
        assert png_full == tmp_path / "dashboard.png"
        assert png_full.exists()
        assert png_full.stat().st_size > 0
    finally:
        plt.close(fig)


def test_resolve_amp_paths(monkeypatch) -> None:
    """resolve_amp picks fp32 on CPU, bf16 when supported on CUDA, and fp16+GradScaler otherwise."""
    ctx_cpu, scaler_cpu, dtype_cpu = resolve_amp("cpu", "bf16")
    assert isinstance(ctx_cpu, nullcontext)
    assert scaler_cpu is None
    assert dtype_cpu == "fp32"

    monkeypatch.setattr(train, "cuda_supports_bf16", lambda: True)
    _, scaler_bf16, dtype_bf16 = resolve_amp("cuda", "bf16")
    assert scaler_bf16 is None
    assert dtype_bf16 == "bf16"

    monkeypatch.setattr(train, "cuda_supports_bf16", lambda: False)
    _, scaler_fp16, dtype_fp16 = resolve_amp("cuda", "bf16")
    assert scaler_fp16 is not None
    assert dtype_fp16 == "fp16"


def test_train_time_limit_save_interval_minutes_and_resume(tmp_path: Path, monkeypatch) -> None:
    """train.py respects --time_limit_hours, --save_interval_minutes, and --resume."""
    cfg = VexorConfig.tiny()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir()
    np.random.randint(0, cfg.vocab_size, size=512, dtype=np.uint16).tofile(data_dir / "train.bin")
    np.random.randint(0, cfg.vocab_size, size=256, dtype=np.uint16).tofile(data_dir / "val.bin")

    monkeypatch.setattr(train, "VexorConfig", lambda **kw: VexorConfig(**kw) if kw else VexorConfig.tiny())

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--device",
            "cpu",
            "--data_dir",
            str(data_dir),
            "--out_dir",
            str(out_dir),
            "--tokenizer",
            str(tmp_path / "missing_tok.json"),
            "--micro_batch_size",
            "2",
            "--grad_accum_steps",
            "1",
            "--seq_len",
            "16",
            "--max_tokens",
            "100000",
            "--eval_interval",
            "1000",
            "--save_interval",
            "0",
            "--save_interval_minutes",
            "0.000001",
            "--time_limit_hours",
            "0.00005",
        ],
    )
    train.main()

    ckpt_path = out_dir / "ckpt.pt"
    assert ckpt_path.exists()
    ckpt1 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    step1 = int(ckpt1["step"])
    assert step1 >= 1
    assert step1 * 32 == int(ckpt1["tokens_seen"])

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--device",
            "cpu",
            "--data_dir",
            str(data_dir),
            "--out_dir",
            str(out_dir),
            "--tokenizer",
            str(tmp_path / "missing_tok.json"),
            "--micro_batch_size",
            "2",
            "--grad_accum_steps",
            "1",
            "--seq_len",
            "16",
            "--max_tokens",
            str((step1 + 2) * 32),
            "--eval_interval",
            "1000",
            "--save_interval",
            "0",
            "--save_interval_minutes",
            "10",
            "--resume",
        ],
    )
    train.main()
    ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert int(ckpt2["step"]) == step1 + 2


def test_kaggle_notebook_valid_json_and_python() -> None:
    """kaggle/vexor_pretrain.ipynb is valid nbformat 4 JSON and every code cell parses cleanly."""
    nb_path = Path("kaggle/vexor_pretrain.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    for cell in code_cells:
        ast.parse("".join(cell["source"]))

