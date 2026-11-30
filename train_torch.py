"""Script di training in PyTorch (CUDA / A100 / MPS) per Mini-GPT.

Compatibile al 100% con i file `train.bin`, `val.bin` e `tokenizer.json`
creati da `prepare.py`.

Esempio su Google Colab (A100):
    python train_torch.py --data-dir dataset_enwiki --out-dir ckpt_enwiki --size medium --steps 30000 --batch-size 64
"""

import argparse
import math
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model_torch import GPTConfig, MiniGPT, PRESETS


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_batch(
    data: np.memmap,
    block_size: int,
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Campiona (X, Y) direttamente da disco via memmap (RAM quasi zero)."""
    max_start = len(data) - block_size - 1
    starts = rng.integers(0, max_start, size=batch_size)
    offsets = np.arange(block_size)
    x = torch.from_numpy(data[starts[:, None] + offsets].astype(np.int64))
    y = torch.from_numpy(data[starts[:, None] + offsets + 1].astype(np.int64))
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def cosine_lr(step: int, total_steps: int, max_lr: float, warmup_steps: int) -> float:
    min_lr = max_lr * 0.1
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_val_loss(
    model: MiniGPT,
    val_data: np.memmap,
    block_size: int,
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
    amp_ctx,
    eval_batches: int = 10,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_batches):
        xb, yb = sample_batch(val_data, block_size, batch_size, rng, device)
        with amp_ctx:
            logits, _ = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Allena Mini-GPT su GPU CUDA/A100 con PyTorch.")
    parser.add_argument("--data-dir", default="dataset_enwiki", help="Cartella con train.bin, val.bin, tokenizer.json")
    parser.add_argument("--out-dir", default="ckpt_enwiki", help="Cartella dove salvare il checkpoint")
    parser.add_argument("--size", choices=list(PRESETS.keys()), default="medium", help="Taglia del modello")
    parser.add_argument("--block-size", type=int, default=None, help="Override lunghezza contesto")
    parser.add_argument("--steps", type=int, default=30000, help="Passi di training")
    parser.add_argument("--batch-size", type=int, default=64, help="Dimensione del mini-batch")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate massimo (AdamW)")
    parser.add_argument("--save-every", type=int, default=1000, help="Salva checkpoint ogni N step")
    parser.add_argument("--resume", action="store_true", help="Riprende il training da --out-dir")
    parser.add_argument("--no-compile", action="store_true", help="Disabilita torch.compile")
    parser.add_argument("--fp32", action="store_true", help="Usa float32 invece di bfloat16")
    parser.add_argument("--seed", type=int, default=42, help="Seed casuale")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = select_device()

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")  # Abilita TF32 su A100

    use_bf16 = (not args.fp32) and (
        (device.type == "cuda" and torch.cuda.is_bf16_supported()) or device.type == "mps"
    )
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if use_bf16 else nullcontext()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tokenizer e memmap
    tok_src = data_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_src))
    vocab_size = tokenizer.get_vocab_size()

    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_path = data_dir / "val.bin"
    if val_path.exists() and val_path.stat().st_size > 0:
        val_data = np.memmap(val_path, dtype=np.uint16, mode="r")
    else:
        val_data = np.empty(0, dtype=np.uint16)

    # 2. Modello
    if args.resume and (out_dir / "model.pt").exists():
        raw_model = MiniGPT.load_checkpoint(out_dir, device)
        config = raw_model.config
        print(f"Riprendo il training dal checkpoint in '{out_dir}'")
    else:
        preset = PRESETS[args.size].copy()
        if args.block_size is not None:
            preset["block_size"] = args.block_size
        if len(train_data) <= preset["block_size"] + 1:
            preset["block_size"] = max(8, len(train_data) // 2)
        config = GPTConfig(vocab_size=vocab_size, **preset)
        raw_model = MiniGPT(config).to(device)

    shutil.copyfile(tok_src, out_dir / "tokenizer.json")
    has_val = len(val_data) > config.block_size + 1
    tokens_per_step = args.batch_size * config.block_size

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(f"Device:      {gpu_name} | dtype: {'bfloat16' if use_bf16 else 'float32'}")
    print(f"Dataset:     train={len(train_data):,} tok | val={len(val_data):,} tok (memmap)")
    print(
        f"Modello:     {args.size} ({raw_model.num_parameters():,} parametri) | "
        f"L={config.n_layer}, H={config.n_head}, D={config.n_embd}, ctx={config.block_size}"
    )
    print(f"Training:    {args.steps:,} step × {tokens_per_step:,} tok/step = {args.steps * tokens_per_step:,} tok")
    print("-" * 78)

    model = torch.compile(raw_model) if (device.type == "cuda" and not args.no_compile) else raw_model

    # 3. Ottimizzatore AdamW (fused su CUDA per massima velocità)
    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=(device.type == "cuda"),
    )

    # 4. Loop di training
    warmup_steps = min(500, max(10, args.steps // 20))
    log_every = max(1, min(100, args.steps // 10))
    t_start = time.perf_counter()
    t_log = t_start
    running_loss = 0.0
    steps_since_log = 0

    model.train()
    for step in range(1, args.steps + 1):
        lr = cosine_lr(step - 1, args.steps, args.lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        xb, yb = sample_batch(train_data, config.block_size, args.batch_size, rng, device)
        optimizer.zero_grad(set_to_none=True)

        with amp_ctx:
            logits, _ = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()

        running_loss += float(loss.item())
        steps_since_log += 1

        if step % log_every == 0 or step == 1 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            dt = max(1e-6, now - t_log)
            tok_per_sec = (steps_since_log * tokens_per_step) / dt
            avg_loss = running_loss / steps_since_log
            running_loss = 0.0
            steps_since_log = 0
            t_log = now

            val_str = ""
            if has_val:
                vloss = estimate_val_loss(
                    model, val_data, config.block_size, args.batch_size, rng, device, amp_ctx
                )
                val_str = f" | val: {vloss:.4f}"

            print(
                f"step {step:6d}/{args.steps} | train: {avg_loss:.4f}{val_str} | "
                f"lr: {lr:.2e} | {tok_per_sec:9,.0f} tok/s | {now - t_start:5.1f}s"
            )

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            raw_model.save_checkpoint(out_dir)

    raw_model.save_checkpoint(out_dir)
    print("-" * 78)
    print(f"Checkpoint salvato in '{out_dir}' in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
