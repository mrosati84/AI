"""Motore di inferenza in Apple MLX con KV-Cache e streaming live.

Esempio:
    uv run infer.py --ckpt ckpt --prompt "chi " --max-tokens 100 --temperature 0.7
    uv run infer.py --ckpt ckpt --interactive
"""

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from model import MiniGPT


def sample_next_token(
    logits: mx.array,
    temperature: float,
    top_k: int,
    rng: np.random.Generator,
) -> int:
    """Campiona il prossimo token ID dai logits."""
    logits_np = np.array(logits.astype(mx.float32))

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


def generate_stream(
    model: MiniGPT,
    tokenizer: Tokenizer,
    prompt: str,
    max_tokens: int = 150,
    temperature: float = 0.7,
    top_k: int = 40,
    seed: int | None = None,
) -> None:
    """Genera token in streaming usando la KV-Cache (prefill + decode 1 token alla volta)."""
    rng = np.random.default_rng(seed)
    eot_id = tokenizer.token_to_id("<|endoftext|>")

    prompt_ids = tokenizer.encode(prompt).ids
    if not prompt_ids:
        prompt_ids = [eot_id if eot_id is not None else 0]

    print(prompt, end="", flush=True)
    t0 = time.perf_counter()

    # 1. PREFILL: processa l'intero prompt in un colpo solo e popola la KV-Cache
    x = mx.array([prompt_ids], dtype=mx.int32)
    logits, caches = model(x, caches=None)
    mx.eval(logits, caches)

    generated = 0
    for _ in range(max_tokens):
        next_id = sample_next_token(logits[0, -1], temperature, top_k, rng)
        if eot_id is not None and next_id == eot_id:
            break

        piece = tokenizer.decode([next_id])
        print(piece, end="", flush=True)
        generated += 1

        # 2. DECODE: passa SOLO il nuovo token riutilizzando la KV-Cache
        x = mx.array([[next_id]], dtype=mx.int32)
        logits, caches = model(x, caches=caches)
        mx.eval(logits, caches)

    elapsed = max(1e-6, time.perf_counter() - t0)
    print(f"\n\n[{generated} token generati in {elapsed:.2f}s — {generated / elapsed:.1f} tok/s]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Motore di inferenza Mini-GPT (MLX + KV-Cache).")
    parser.add_argument("--ckpt", default="ckpt", help="Cartella del checkpoint salvato")
    parser.add_argument("--prompt", default="chi ", help="Prompt iniziale")
    parser.add_argument("--max-tokens", type=int, default=120, help="Numero massimo di token")
    parser.add_argument("--temperature", type=float, default=0.7, help="Creatività (0 = greedy)")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling (0 = off)")
    parser.add_argument("--seed", type=int, default=None, help="Seed opzionale")
    parser.add_argument("--interactive", action="store_true", help="Modalità interattiva da terminale")
    args = parser.parse_args()

    ckpt_dir = Path(args.ckpt)
    model = MiniGPT.load_checkpoint(ckpt_dir)
    tokenizer = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))

    if args.interactive:
        print(f"Mini-GPT pronto ({model.num_parameters():,} parametri). Scrivi un prompt (Ctrl+C per uscire).\n")
        try:
            while True:
                prompt = input(">>> ")
                generate_stream(model, tokenizer, prompt, args.max_tokens, args.temperature, args.top_k, args.seed)
                print()
        except (KeyboardInterrupt, EOFError):
            print("\nCiao!")
            sys.exit(0)
    else:
        generate_stream(model, tokenizer, args.prompt, args.max_tokens, args.temperature, args.top_k, args.seed)


if __name__ == "__main__":
    main()
