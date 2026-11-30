"""Mini-GPT in Apple MLX (architettura Transformer moderna).

Componenti chiave:
- Token Embedding
- RoPE (Rotary Positional Embeddings, stile Llama/Mistral)
- Pre-RMSNorm + Causal Multi-Head Self-Attention (accelerata su Metal)
- Feed-Forward MLP con GELU + connessioni residuali
- KV-Cache opzionale per inferenza veloce
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384


# Preset pronti all'uso per scalare facilmente su diversi dataset
PRESETS: dict[str, dict] = {
    "tiny": {"n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128},    # ~1M parametri (test rapidi)
    "small": {"n_layer": 6, "n_head": 6, "n_embd": 384, "block_size": 256},   # ~12M parametri (100 MB - 1 GB)
    "medium": {"n_layer": 8, "n_head": 8, "n_embd": 512, "block_size": 512},  # ~28M parametri (1 GB - 5 GB)
}


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Una sola proiezione lineare per Query, Key e Value
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.rope = nn.RoPE(self.head_dim)

    def __call__(
        self,
        x: mx.array,
        cache: tuple[mx.array, mx.array] | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        B, T, C = x.shape

        # Proietta e separa Q, K, V -> ciascuno di forma (B, n_head, T, head_dim)
        qkv = self.qkv(x)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        # Applica RoPE (con offset se stiamo continuando da una KV-Cache)
        offset = cache[0].shape[2] if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        # Aggiorna la KV-Cache se presente (inferenza autoregressiva)
        if cache is not None:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)
        new_cache = (k, v)

        # Scaled Dot-Product Attention fusa su Metal GPU
        # Con T > 1 usiamo la maschera causale (nessun token guarda al futuro)
        mask = "causal" if T > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)

        # Ricompone le teste: (B, T, C)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.proj(out), new_cache


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden = 4 * config.n_embd
        self.fc1 = nn.Linear(config.n_embd, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, config.n_embd, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu_approx(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.norm2 = nn.RMSNorm(config.n_embd)
        self.mlp = FeedForward(config)

    def __call__(
        self,
        x: mx.array,
        cache: tuple[mx.array, mx.array] | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        attn_out, new_cache = self.attn(self.norm1(x), cache=cache)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class MiniGPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = [TransformerBlock(config) for _ in range(config.n_layer)]
        self.norm_f = nn.RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def __call__(
        self,
        idx: mx.array,
        caches: list[tuple[mx.array, mx.array] | None] | None = None,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
        """Forward pass.

        Args:
            idx: token ID di forma (B, T)
            caches: lista opzionale di KV-Cache (una per layer) per l'inferenza
        """
        x = self.wte(idx)
        new_caches: list[tuple[mx.array, mx.array]] = []

        for i, block in enumerate(self.blocks):
            layer_cache = caches[i] if caches is not None else None
            x, new_cache = block(x, cache=layer_cache)
            new_caches.append(new_cache)

        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, new_caches

    def num_parameters(self) -> int:
        return sum(v.size for _, v in tree_flatten(self.parameters()))

    def save_checkpoint(self, out_dir: str | Path) -> None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(self.config), f, indent=2)
        self.save_weights(str(out_path / "model.safetensors"))

    @classmethod
    def load_checkpoint(cls, ckpt_dir: str | Path) -> "MiniGPT":
        ckpt_path = Path(ckpt_dir)
        with open(ckpt_path / "config.json", "r", encoding="utf-8") as f:
            config = GPTConfig(**json.load(f))
        model = cls(config)
        model.load_weights(str(ckpt_path / "model.safetensors"))
        mx.eval(model.parameters())
        return model
