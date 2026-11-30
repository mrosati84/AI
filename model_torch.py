"""Mini-GPT in PyTorch (ottimizzato per GPU NVIDIA CUDA / A100 e Apple MPS).

Stessa architettura di `model.py`:
- Token Embedding
- RoPE (Rotary Positional Embeddings)
- Pre-RMSNorm + Causal Multi-Head Self-Attention (FlashAttention via SDPA)
- Feed-Forward MLP con GELU + connessioni residuali
- KV-Cache per inferenza veloce
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 16384
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512


PRESETS: dict[str, dict] = {
    "tiny": {"n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128},      # ~1-3M parametri
    "small": {"n_layer": 6, "n_head": 6, "n_embd": 384, "block_size": 256},     # ~15-22M parametri
    "medium": {"n_layer": 8, "n_head": 8, "n_embd": 512, "block_size": 512},    # ~35-42M parametri
    "large": {"n_layer": 12, "n_head": 12, "n_embd": 768, "block_size": 512},   # ~110M parametri (GPT-2 small)
}


def build_rope_cache(
    seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precalcola cos e sin per Rotary Positional Embeddings (RoPE)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (seq_len, head_dim // 2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applica RoPE a Q o K di forma (B, n_head, T, head_dim)."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)  # (1, 1, T, head_dim // 2)
    sin = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)

        # FlashAttention nativa su A100 / CUDA tramite scaled_dot_product_attention
        out = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1 and cache is None))
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out), new_cache


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden = 4 * config.n_embd
        self.fc1 = nn.Linear(config.n_embd, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.n_embd)
        self.mlp = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_cache = self.attn(self.norm1(x), cos, sin, cache=cache)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class MiniGPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.norm_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Cache RoPE precalcolata (estesa automaticamente se serve in inferenza)
        cos, sin = build_rope_cache(config.block_size * 2, config.n_embd // config.n_head, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        caches: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        _, T = idx.shape
        offset = caches[0][0].shape[2] if (caches is not None and caches[0] is not None) else 0

        if offset + T > self.rope_cos.shape[0]:
            cos, sin = build_rope_cache(offset + T + 256, self.config.n_embd // self.config.n_head, idx.device)
            self.rope_cos = cos
            self.rope_sin = sin

        cos = self.rope_cos[offset : offset + T]
        sin = self.rope_sin[offset : offset + T]

        x = self.wte(idx)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            layer_cache = caches[i] if caches is not None else None
            x, new_cache = block(x, cos, sin, cache=layer_cache)
            new_caches.append(new_cache)

        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, new_caches

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_checkpoint(self, out_dir: str | Path) -> None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(self.config), f, indent=2)
        # Gestisce sia modelli normali che compilati con torch.compile (_orig_mod)
        state = self._orig_mod.state_dict() if hasattr(self, "_orig_mod") else self.state_dict()
        torch.save(state, out_path / "model.pt")

    @classmethod
    def load_checkpoint(cls, ckpt_dir: str | Path, device: torch.device) -> "MiniGPT":
        ckpt_path = Path(ckpt_dir)
        with open(ckpt_path / "config.json", "r", encoding="utf-8") as f:
            config = GPTConfig(**json.load(f))
        model = cls(config).to(device)
        state = torch.load(ckpt_path / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model
