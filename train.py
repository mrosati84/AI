"""Script di training su GPU Apple Silicon (MLX) per Mini-GPT.

Legge `train.bin` e `val.bin` tramite `np.memmap`, quindi può allenare su file
da diversi GB senza caricarli in RAM.

Esempio:
    uv run train.py --data-dir dataset --out-dir ckpt --size tiny --steps 500
    uv run train.py --data-dir dataset --out-dir ckpt --size medium --steps 50000 --batch-size 32
"""

import argparse
import math
import shutil
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from tokenizers import Tokenizer

from model import GPTConfig, MiniGPT, PRESETS


def sample_batch(
    data: np.memmap,
    block_size: int,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[mx.array, mx.array]:
    """Campiona (X, Y) direttamente da disco via memmap (RAM quasi zero)."""
    max_start = len(data) - block_size - 1
    starts = rng.integers(0, max_start, size=batch_size)
    offsets = np.arange(block_size)
    x = data[starts[:, None] + offsets].astype(np.int32)
    y = data[starts[:, None] + offsets + 1].astype(np.int32)
    return mx.array(x), mx.array(y)


def cosine_lr(step: int, total_steps: int, max_lr: float, warmup_steps: int) -> float:
    """Learning rate con warmup lineare + decadimento coseno fino al 10% di max_lr."""
    min_lr = max_lr * 0.1
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def estimate_val_loss(
    model: MiniGPT,
    val_data: np.memmap,
    block_size: int,
    batch_size: int,
    rng: np.random.Generator,
    eval_batches: int = 10,
) -> float:
    losses = []
    for _ in range(eval_batches):
        xb, yb = sample_batch(val_data, block_size, batch_size, rng)
        logits, _ = model(xb)
        loss = nn.losses.cross_entropy(logits, yb, reduction="mean")
        mx.eval(loss)
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Allena Mini-GPT su GPU M4 con MLX.")
    parser.add_argument("--data-dir", default="dataset", help="Cartella con train.bin, val.bin, tokenizer.json")
    parser.add_argument("--out-dir", default="ckpt", help="Cartella dove salvare il checkpoint")
    parser.add_argument("--size", choices=list(PRESETS.keys()), default="small", help="Taglia del modello")
    parser.add_argument("--block-size", type=int, default=None, help="Override lunghezza contesto")
    parser.add_argument("--steps", type=int, default=2000, help="Passi di training")
    parser.add_argument("--batch-size", type=int, default=16, help="Dimensione del mini-batch")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate massimo (AdamW)")
    parser.add_argument("--save-every", type=int, default=1000, help="Salva checkpoint ogni N step")
    parser.add_argument("--resume", action="store_true", help="Riprende il training da --out-dir")
    parser.add_argument("--fp32", action="store_true", help="Usa float32 invece di bfloat16")
    parser.add_argument("--seed", type=int, default=42, help="Seed casuale")
    args = parser.parse_args()

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Carica tokenizer e apri i file binari in modalità memory-mapped
    tok_src = data_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_src))
    vocab_size = tokenizer.get_vocab_size()

    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_path = data_dir / "val.bin"
    if val_path.exists() and val_path.stat().st_size > 0:
        val_data = np.memmap(val_path, dtype=np.uint16, mode="r")
    else:
        val_data = np.empty(0, dtype=np.uint16)

    # 2. Costruisce o ricarica il modello
    if args.resume and (out_dir / "model.safetensors").exists():
        model = MiniGPT.load_checkpoint(out_dir)
        config = model.config
        print(f"Riprendo il training dal checkpoint in '{out_dir}'")
    else:
        preset = PRESETS[args.size].copy()
        if args.block_size is not None:
            preset["block_size"] = args.block_size
        # Se il dataset di test è minuscolo, riduce block_size automaticamente
        if len(train_data) <= preset["block_size"] + 1:
            preset["block_size"] = max(8, len(train_data) // 2)
            print(f"Dataset molto piccolo: riduco block_size a {preset['block_size']}")
        config = GPTConfig(vocab_size=vocab_size, **preset)
        model = MiniGPT(config)

    if not args.fp32:
        model.set_dtype(mx.bfloat16)

    mx.eval(model.parameters())
    shutil.copyfile(tok_src, out_dir / "tokenizer.json")

    has_val = len(val_data) > config.block_size + 1
    tokens_per_step = args.batch_size * config.block_size

    print(f"Device:      {mx.default_device()} | dtype: {'float32' if args.fp32 else 'bfloat16'}")
    print(f"Dataset:     train={len(train_data):,} tok | val={len(val_data):,} tok (memmap)")
    print(
        f"Modello:     {args.size} ({model.num_parameters():,} parametri) | "
        f"L={config.n_layer}, H={config.n_head}, D={config.n_embd}, ctx={config.block_size}"
    )
    print(f"Training:    {args.steps:,} step × {tokens_per_step:,} tok/step = {args.steps * tokens_per_step:,} tok")
    print("-" * 78)

    # 3. Ottimizzatore AdamW + step compilato su Metal GPU
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.1)

    def loss_fn(model: MiniGPT, x: mx.array, y: mx.array) -> mx.array:
        logits, _ = model(x)
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x: mx.array, y: mx.array) -> mx.array:
        loss, grads = loss_and_grad_fn(model, x, y)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        return loss

    # 4. Loop di training
    warmup_steps = min(200, max(10, args.steps // 10))
    log_every = max(1, min(100, args.steps // 10))
    t_start = time.perf_counter()
    t_log = t_start
    running_loss = 0.0
    steps_since_log = 0

    for step in range(1, args.steps + 1):
        lr = cosine_lr(step - 1, args.steps, args.lr, warmup_steps)
        optimizer.learning_rate = lr

        xb, yb = sample_batch(train_data, config.block_size, args.batch_size, rng)
        loss = train_step(xb, yb)
        mx.eval(state, loss)

        running_loss += float(loss.item())
        steps_since_log += 1

        if step % log_every == 0 or step == 1 or step == args.steps:
            now = time.perf_counter()
            dt = max(1e-6, now - t_log)
            tok_per_sec = (steps_since_log * tokens_per_step) / dt
            avg_loss = running_loss / steps_since_log
            running_loss = 0.0
            steps_since_log = 0
            t_log = now

            val_str = ""
            if has_val:
                vloss = estimate_val_loss(model, val_data, config.block_size, args.batch_size, rng)
                val_str = f" | val: {vloss:.4f}"

            print(
                f"step {step:6d}/{args.steps} | train: {avg_loss:.4f}{val_str} | "
                f"lr: {lr:.2e} | {tok_per_sec:8,.0f} tok/s | {now - t_start:5.1f}s"
            )

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            model.save_checkpoint(out_dir)

    # 5. Salvataggio finale
    model.save_checkpoint(out_dir)
    print("-" * 78)
    print(f"Checkpoint salvato in '{out_dir}' in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
