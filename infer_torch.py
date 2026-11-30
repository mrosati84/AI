"""Motore di inferenza in PyTorch (CUDA / MPS / CPU) con KV-Cache e streaming live.

Esempio:
    python infer_torch.py --ckpt ckpt_enwiki --prompt "Albert Einstein was " --max-tokens 150
    python infer_torch.py --ckpt ckpt_enwiki --interactive --temperature 0.7 --top-k 40
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model_torch import MiniGPT


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    rng: np.random.Generator,
) -> int:
    logits_np = logits.float().cpu().numpy()

    if temperature <= 0.0:
        return int(np.argmax(logits_np))

    scaled = logits_np / temperature
    if 0 < top_k < len(scaled):
        top_idx = np.argpartition(scaled, -top_k)[-top_k:]
        masked = np.full_like(scaled, -np.inf)
        masked[top_idx] = scaled[top_idx]
        scaled = masked

    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    return int(rng.choice(len(probs), p=probs))


@torch.no_grad()
def generate_stream(
    model: MiniGPT,
    tokenizer: Tokenizer,
    device: torch.device,
    prompt: str,
    max_tokens: int = 150,
    temperature: float = 0.7,
    top_k: int = 40,
    seed: int | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    eot_id = tokenizer.token_to_id("<|endoftext|>")

    prompt_ids = tokenizer.encode(prompt).ids
    if not prompt_ids:
        prompt_ids = [eot_id if eot_id is not None else 0]

    print(prompt, end="", flush=True)
    t0 = time.perf_counter()

    # 1. PREFILL
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, caches = model(x, caches=None)

    generated = 0
    for _ in range(max_tokens):
        next_id = sample_next_token(logits[0, -1], temperature, top_k, rng)
        if eot_id is not None and next_id == eot_id:
            break

        print(tokenizer.decode([next_id]), end="", flush=True)
        generated += 1

        # 2. DECODE (1 token alla volta con KV-Cache)
        x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, caches = model(x, caches=caches)

    elapsed = max(1e-6, time.perf_counter() - t0)
    print(f"\n\n[{generated} token generati in {elapsed:.2f}s — {generated / elapsed:.1f} tok/s]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Motore di inferenza Mini-GPT (PyTorch + KV-Cache).")
    parser.add_argument("--ckpt", default="ckpt_enwiki", help="Cartella del checkpoint salvato")
    parser.add_argument("--prompt", default="The history of ", help="Prompt iniziale")
    parser.add_argument("--max-tokens", type=int, default=150, help="Numero massimo di token")
    parser.add_argument("--temperature", type=float, default=0.7, help="Creatività (0 = greedy)")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling (0 = off)")
    parser.add_argument("--seed", type=int, default=None, help="Seed opzionale")
    parser.add_argument("--interactive", action="store_true", help="Modalità interattiva da terminale")
    args = parser.parse_args()

    device = select_device()
    ckpt_dir = Path(args.ckpt)
    model = MiniGPT.load_checkpoint(ckpt_dir, device)
    model.eval()
    tokenizer = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))

    if args.interactive:
        print(f"Mini-GPT pronto su {device} ({model.num_parameters():,} parametri). Ctrl+C per uscire.\n")
        try:
            while True:
                prompt = input(">>> ")
                generate_stream(model, tokenizer, device, prompt, args.max_tokens, args.temperature, args.top_k, args.seed)
                print()
        except (KeyboardInterrupt, EOFError):
            print("\nCiao!")
            sys.exit(0)
    else:
        generate_stream(model, tokenizer, device, args.prompt, args.max_tokens, args.temperature, args.top_k, args.seed)


if __name__ == "__main__":
    main()
