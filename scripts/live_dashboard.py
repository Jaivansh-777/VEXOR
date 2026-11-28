"""Live matplotlib dashboard for VEXOR training and validation metrics."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import matplotlib


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live training dashboard for VEXOR.")
    parser.add_argument("--out_dir", type=Path, default=Path("out"), help="Directory containing log.csv and val_log.csv.")
    parser.add_argument("--interval", type=float, default=5.0, help="Refresh interval in seconds.")
    parser.add_argument("--tokens_per_step", type=int, default=None, help="Tokens processed per optimizer step.")
    parser.add_argument("--max_tokens", type=float, default=None, help="Target total training tokens for ETA.")
    parser.add_argument("--ema_alpha", type=float, default=0.1, help="Smoothing factor for train loss EMA.")
    parser.add_argument("--headless", action="store_true", help="Render PNG without opening a GUI window.")
    parser.add_argument("--once", action="store_true", help="Render once and exit.")
    return parser.parse_args()


def _read_train_log(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        return []
    rows_by_step: dict[int, dict[str, float]] = {}
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                step = int(row["step"])
                rows_by_step[step] = {
                    "step": float(step),
                    "loss": float(row["loss"]),
                    "lr": float(row["lr"]),
                    "tokens_sec": float(row["tokens_sec"]),
                    "peak_vram_gb": float(row["peak_vram_gb"]),
                }
            except (KeyError, TypeError, ValueError):
                continue
    return [rows_by_step[k] for k in sorted(rows_by_step)]


def _read_val_log(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        return []
    rows_by_step: dict[int, dict[str, float]] = {}
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                step = int(row["step"])
                val_loss = float(row["val_loss"])
                val_ppl_raw = row.get("val_ppl")
                val_ppl = float(val_ppl_raw) if val_ppl_raw else (
                    math.exp(val_loss) if val_loss < 700.0 else float("inf")
                )
                train_loss_raw = row.get("train_loss")
                train_loss = float(train_loss_raw) if train_loss_raw else float("nan")
                rows_by_step[step] = {
                    "step": float(step),
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "train_loss": train_loss,
                }
            except (KeyError, TypeError, ValueError):
                continue
    return [rows_by_step[k] for k in sorted(rows_by_step)]


def _read_run_meta(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}
    except (OSError, ValueError, TypeError):
        return {}
    return {}


def _ema(values: list[float], alpha: float) -> list[float]:
    if not values:
        return []
    smoothed = [values[0]]
    for val in values[1:]:
        smoothed.append(alpha * val + (1.0 - alpha) * smoothed[-1])
    return smoothed


def _format_tokens(tokens: float) -> str:
    if tokens >= 1e9:
        return f"{tokens / 1e9:.2f}B"
    if tokens >= 1e6:
        return f"{tokens / 1e6:.2f}M"
    if tokens >= 1e3:
        return f"{tokens / 1e3:.1f}K"
    return f"{int(tokens)}"


def _format_duration(seconds: float | None) -> str:
    if seconds is None or math.isnan(seconds) or math.isinf(seconds):
        return "N/A"
    secs = max(0, int(round(seconds)))
    hours, rem = divmod(secs, 3600)
    minutes, sec = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {sec:02d}s"
    return f"{sec}s"


def render_dashboard(
    fig,
    axes: tuple,
    out_dir: Path,
    ema_alpha: float = 0.1,
    tokens_per_step_override: int | None = None,
    max_tokens_override: float | None = None,
) -> Path:
    """Refresh all 4 subplots from CSV logs and atomically write out/dashboard.png."""
    ax_train, ax_val, ax_ppl, ax_perf, ax_vram = axes
    for ax in (ax_train, ax_val, ax_ppl, ax_perf, ax_vram):
        ax.cla()

    ax_vram.yaxis.set_label_position("right")
    ax_vram.yaxis.tick_right()

    train_rows = _read_train_log(out_dir / "log.csv")
    val_rows = _read_val_log(out_dir / "val_log.csv")
    meta = _read_run_meta(out_dir / "run_meta.json")

    tokens_per_step = tokens_per_step_override or int(meta.get("tokens_per_step", 32768))
    max_tokens = max_tokens_override if max_tokens_override is not None else meta.get("max_tokens", 5e7)
    total_steps = int(math.ceil(max_tokens / max(1, tokens_per_step))) if max_tokens > 0 else 0

    if train_rows:
        steps = [r["step"] for r in train_rows]
        losses = [r["loss"] for r in train_rows]
        smoothed = _ema(losses, ema_alpha)
        tok_s = [r["tokens_sec"] for r in train_rows]
        vram = [r["peak_vram_gb"] for r in train_rows]

        ax_train.plot(steps, losses, color="#1f77b4", alpha=0.32, linewidth=1.0, label="Raw")
        ax_train.plot(steps, smoothed, color="#1f77b4", linewidth=2.0, label=f"EMA (a={ema_alpha:g})")
        ax_train.set_title(f"Train Loss (latest: {losses[-1]:.4f}, smoothed: {smoothed[-1]:.4f})")
        ax_train.set_xlabel("Step")
        ax_train.set_ylabel("Loss")
        ax_train.grid(True, alpha=0.3)
        ax_train.legend(loc="upper right")

        line_tok = ax_perf.plot(steps, tok_s, color="#2ca02c", linewidth=1.5, label="tokens/sec")
        line_vram = ax_vram.plot(steps, vram, color="#d62728", linewidth=1.5, linestyle="--", label="peak VRAM (GB)")
        ax_perf.set_title(f"Throughput & Peak VRAM ({tok_s[-1]:,.0f} tok/s | {vram[-1]:.2f} GB)")
        ax_perf.set_xlabel("Step")
        ax_perf.set_ylabel("Tokens / sec", color="#2ca02c")
        ax_vram.set_ylabel("Peak VRAM (GB)", color="#d62728")
        ax_perf.grid(True, alpha=0.3)
        lines = line_tok + line_vram
        ax_perf.legend(lines, [line.get_label() for line in lines], loc="lower right")

        current_step = int(steps[-1])
        tokens_seen = current_step * tokens_per_step
        recent_tok_s = sum(tok_s[-20:]) / len(tok_s[-20:])
        remaining_tokens = max(0.0, max_tokens - tokens_seen)
        eta_sec = remaining_tokens / recent_tok_s if recent_tok_s > 0 else None
        pct = min(100.0, 100.0 * tokens_seen / max_tokens) if max_tokens > 0 else 0.0
        title = (
            f"VEXOR Training | Step {current_step:,}/{total_steps:,} | "
            f"Tokens: {_format_tokens(tokens_seen)} / {_format_tokens(max_tokens)} ({pct:.1f}%) | "
            f"ETA: {_format_duration(eta_sec)}"
        )
    else:
        for ax, label in (
            (ax_train, "Train Loss"),
            (ax_perf, "Throughput & Peak VRAM"),
        ):
            ax.set_title(label)
            ax.text(0.5, 0.5, "Waiting for out/log.csv...", ha="center", va="center", transform=ax.transAxes)
        ax_vram.set_yticks([])
        title = "VEXOR Training | Waiting for logs..."

    if val_rows:
        v_steps = [r["step"] for r in val_rows]
        v_losses = [r["val_loss"] for r in val_rows]
        v_ppls = [r["val_ppl"] for r in val_rows]
        v_train = [r["train_loss"] for r in val_rows]

        ax_val.plot(v_steps, v_losses, color="#ff7f0e", marker="o", linewidth=2.0, label="Val loss")
        if any(not math.isnan(v) for v in v_train):
            ax_val.plot(v_steps, v_train, color="#1f77b4", marker="x", linestyle="--", alpha=0.7, label="Train @ eval")
        ax_val.set_title(f"Validation Loss (latest: {v_losses[-1]:.4f})")
        ax_val.set_xlabel("Step")
        ax_val.set_ylabel("Loss")
        ax_val.grid(True, alpha=0.3)
        ax_val.legend(loc="upper right")

        ax_ppl.plot(v_steps, v_ppls, color="#9467bd", marker="o", linewidth=2.0, label="Val perplexity")
        ax_ppl.set_title(f"Validation Perplexity (latest: {v_ppls[-1]:,.2f})")
        ax_ppl.set_xlabel("Step")
        ax_ppl.set_ylabel("Perplexity (exp(val_loss))")
        ax_ppl.grid(True, alpha=0.3)
        ax_ppl.legend(loc="upper right")
    else:
        ax_val.set_title("Validation Loss")
        ax_val.text(0.5, 0.5, "Waiting for first eval...", ha="center", va="center", transform=ax_val.transAxes)
        ax_ppl.set_title("Validation Perplexity")
        ax_ppl.text(0.5, 0.5, "Waiting for first eval...", ha="center", va="center", transform=ax_ppl.transAxes)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "dashboard.png"
    tmp_path = out_dir / "dashboard.tmp.png"
    fig.savefig(tmp_path, dpi=120, format="png")
    tmp_path.replace(png_path)
    return png_path


def _create_figure(headless: bool):
    if headless:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    try:
        if not headless:
            plt.ion()
        fig, grid = plt.subplots(2, 2, figsize=(13, 8))
    except Exception:
        matplotlib.use("Agg", force=True)
        import importlib

        importlib.reload(plt)
        fig, grid = plt.subplots(2, 2, figsize=(13, 8))
        headless = True

    ax_train, ax_val = grid[0]
    ax_ppl, ax_perf = grid[1]
    ax_vram = ax_perf.twinx()
    return plt, fig, (ax_train, ax_val, ax_ppl, ax_perf, ax_vram), headless or matplotlib.get_backend().lower() == "agg"


def main() -> None:
    """Run the live dashboard loop."""
    args = _parse_args()
    plt, fig, axes, is_headless = _create_figure(args.headless)
    if not is_headless:
        try:
            fig.canvas.manager.set_window_title("VEXOR Live Training Dashboard")
        except Exception:
            pass
        plt.show(block=False)

    try:
        while True:
            render_dashboard(
                fig=fig,
                axes=axes,
                out_dir=args.out_dir,
                ema_alpha=args.ema_alpha,
                tokens_per_step_override=args.tokens_per_step,
                max_tokens_override=args.max_tokens,
            )
            if not is_headless:
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                if not plt.fignum_exists(fig.number):
                    break

            if args.once:
                break

            deadline = time.monotonic() + max(0.2, args.interval)
            while time.monotonic() < deadline:
                if not is_headless:
                    if not plt.fignum_exists(fig.number):
                        return
                    plt.pause(0.1)
                else:
                    time.sleep(min(0.5, max(0.05, deadline - time.monotonic())))
    except KeyboardInterrupt:
        pass
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
