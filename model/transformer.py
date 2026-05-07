"""
MiniGPT — Transformer Language Model
Built from scratch in PyTorch.
Architecture: GPT-2 style decoder-only transformer with Pre-LayerNorm.
Author: Atharva Patel | IZIIT Pune
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple
import json


# ──────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────

@dataclass
class GPTConfig:
    # Architecture
    vocab_size:   int   = 100_277   # tiktoken cl100k
    context_len:  int   = 512       # max sequence length
    n_layers:     int   = 6         # transformer blocks
    n_heads:      int   = 6         # attention heads
    d_model:      int   = 384       # embedding dim
    d_ff:         int   = 1536      # feedforward dim (4×d_model)
    dropout:      float = 0.1
    bias:         bool  = False     # no bias = cleaner, faster

    # Training
    batch_size:       int   = 32
    learning_rate:    float = 3e-4
    min_lr:           float = 3e-5
    max_steps:        int   = 10_000
    warmup_steps:     int   = 500
    grad_clip:        float = 1.0
    weight_decay:     float = 0.1
    beta1:            float = 0.9
    beta2:            float = 0.95
    eval_interval:    int   = 200
    eval_batches:     int   = 50
    save_interval:    int   = 500

    # Paths
    train_data:     str = "data/processed/train.bin"
    val_data:       str = "data/processed/val.bin"
    checkpoint_dir: str = "checkpoints"
    wandb_project:  str = "minigpt-codeparrot"
    run_name:       str = "minigpt-22M-v1"

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "GPTConfig":
        with open(path) as f:
            return cls(**json.load(f))

    @property
    def model_name(self) -> str:
        params = self.n_layers * (
            4 * self.d_model * self.d_model +   # QKV + out proj
            2 * self.d_model * self.d_ff         # FFN
        )
        params += self.vocab_size * self.d_model  # embeddings
        m = params // 1_000_000
        return f"MiniGPT-{m}M"


# ──────────────────────────────────────────────────────────────
# ATTENTION
# ──────────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.
    Key ideas:
      - Single QKV projection for efficiency (3× d_model in one matmul)
      - Pre-computed causal mask (upper triangle = -inf)
      - Optional Flash Attention (PyTorch 2.0+) for 2-4× speedup
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0, \
            f"d_model ({config.d_model}) must be divisible by n_heads ({config.n_heads})"

        self.n_heads = config.n_heads
        self.d_head  = config.d_model // config.n_heads
        self.d_model = config.d_model
        self.dropout = config.dropout

        # Fused QKV projection — more efficient than 3 separate linears
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model,     bias=config.bias)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)

        # Causal mask: token i cannot attend to token j > i
        mask = torch.triu(
            torch.full((config.context_len, config.context_len), float('-inf')),
            diagonal=1
        )
        self.register_buffer("mask", mask)

        # Check for Flash Attention support
        self.use_flash = hasattr(F, "scaled_dot_product_attention")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape   # batch, seq_len, d_model

        # Project to Q, K, V
        qkv = self.qkv_proj(x)                             # (B, T, 3C)
        Q, K, V = qkv.split(self.d_model, dim=-1)          # each (B, T, C)

        # Reshape to multi-head: (B, n_heads, T, d_head)
        def to_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        Q, K, V = to_heads(Q), to_heads(K), to_heads(V)

        if self.use_flash:
            # Flash Attention: O(T) memory vs O(T²) — massive speedup for long sequences
            out = F.scaled_dot_product_attention(
                Q, K, V,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True
            )
        else:
            # Standard attention
            scale  = math.sqrt(self.d_head)
            scores = (Q @ K.transpose(-2, -1)) / scale    # (B, H, T, T)
            scores = scores + self.mask[:T, :T]            # causal mask
            attn   = F.softmax(scores, dim=-1)
            attn   = self.attn_drop(attn)
            out    = attn @ V                              # (B, H, T, d_head)

        # Merge heads → (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out_proj(out))


# ──────────────────────────────────────────────────────────────
# FEEDFORWARD
# ──────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    Position-wise FFN with GELU activation.
    Expands d_model → 4×d_model → d_model.
    GELU outperforms ReLU for language models (smoother gradient flow).
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff,  bias=config.bias),
            nn.GELU(),
            nn.Linear(config.d_ff,  config.d_model, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ──────────────────────────────────────────────────────────────
# TRANSFORMER BLOCK
# ──────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    Pre-LayerNorm transformer block.
    Pre-LN (normalize before sublayer) is more stable than original Post-LN,
    allowing deeper models and higher learning rates.

    x → LN → Attention → + x → LN → FFN → + x
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2  = nn.LayerNorm(config.d_model)
        self.ffn  = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # attention + residual
        x = x + self.ffn(self.ln2(x))    # feedforward + residual
        return x


# ──────────────────────────────────────────────────────────────
# MINIGPT
# ──────────────────────────────────────────────────────────────

class MiniGPT(nn.Module):
    """
    GPT-style decoder-only transformer for causal language modelling.

    Innovations vs vanilla GPT-2:
      - Pre-LayerNorm (more stable training)
      - Flash Attention (2-4× faster, auto-detected)
      - Weight tying (embedding ↔ LM head, saves ~38M params)
      - Proper weight initialization (std=0.02 as per GPT-2 paper)
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.tok_emb  = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb  = nn.Embedding(config.context_len, config.d_model)
        self.drop     = nn.Dropout(config.dropout)
        self.blocks   = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_final = nn.LayerNorm(config.d_model)
        self.lm_head  = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share token embedding and lm_head weights
        # Rationale: Both map the same semantic space; tying reduces params
        # and empirically improves performance (Press & Wolf, 2017)
        self.lm_head.weight = self.tok_emb.weight

        # Initialize all weights
        self.apply(self._init_weights)

        # Scale residual projections by 1/√(2N) as per GPT-2 paper
        # This prevents activation variance from growing with depth
        for name, p in self.named_parameters():
            if name.endswith(("out_proj.weight", "net.2.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        assert T <= self.config.context_len, \
            f"Sequence length {T} exceeds max context {self.config.context_len}"

        pos = torch.arange(T, device=idx.device)

        # Token + positional embeddings
        tok = self.tok_emb(idx)    # (B, T, d_model)
        pos = self.pos_emb(pos)    # (T, d_model)  — broadcast over batch
        h   = self.drop(tok + pos)

        # Transformer blocks
        for block in self.blocks:
            h = block(h)

        # Final layer norm + project to vocab
        h      = self.ln_final(h)
        logits = self.lm_head(h)      # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Flatten for cross-entropy: (B*T, vocab_size) vs (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1
            )

        return logits, loss

    # ── Generation ────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
    ):
        """
        Autoregressive text generation with:
          - Temperature scaling
          - Top-k filtering
          - Nucleus (top-p) sampling
          - Repetition penalty
        """
        self.eval()
        generated = []

        for _ in range(max_new_tokens):
            # Crop to context window
            ctx = idx[:, -self.config.context_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :].float()    # (B, vocab_size)

            # Repetition penalty: reduce probability of already-seen tokens
            if repetition_penalty != 1.0:
                for token_id in set(idx[0].tolist()):
                    if logits[0, token_id] > 0:
                        logits[0, token_id] /= repetition_penalty
                    else:
                        logits[0, token_id] *= repetition_penalty

            # Temperature
            logits = logits / temperature

            # Top-k filtering
            if top_k > 0:
                topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < topk_vals[:, [-1]]] = float('-inf')

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_idx_to_remove = cumprobs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[sorted_idx_to_remove] = float('-inf')
                logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)

            # Sample
            probs    = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_tok], dim=1)
            generated.append(next_tok.item())

            # Stop at end-of-text token (100257 in cl100k)
            if next_tok.item() == 100257:
                break

        return idx, generated

    # ── Utilities ────────────────────────────────────────────

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_parameters_by_layer(self) -> dict:
        counts = {}
        for name, p in self.named_parameters():
            layer = name.split('.')[0]
            counts[layer] = counts.get(layer, 0) + p.numel()
        return counts

    def get_model_summary(self) -> dict:
        return {
            "model_name":    self.config.model_name,
            "total_params":  self.count_parameters(),
            "n_layers":      self.config.n_layers,
            "n_heads":       self.config.n_heads,
            "d_model":       self.config.d_model,
            "context_len":   self.config.context_len,
            "vocab_size":    self.config.vocab_size,
            "flash_attn":    hasattr(F, "scaled_dot_product_attention"),
        }

    def configure_optimizers(self, config: GPTConfig) -> torch.optim.Optimizer:
        """
        Separate weight decay: apply only to weight matrices, not biases/LN.
        This is the correct way to do AdamW for transformers.
        """
        decay_params  = [p for n, p in self.named_parameters() if p.dim() >= 2]
        nodecay_params = [p for n, p in self.named_parameters() if p.dim() < 2]

        return torch.optim.AdamW([
            {"params": decay_params,   "weight_decay": config.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ], lr=config.learning_rate, betas=(config.beta1, config.beta2))


# ── Quick sanity check ────────────────────────────────────────
if __name__ == "__main__":
    cfg   = GPTConfig()
    model = MiniGPT(cfg)
    summary = model.get_model_summary()

    print("=" * 50)
    print(f"  {summary['model_name']}")
    print("=" * 50)
    for k, v in summary.items():
        print(f"  {k:<20}: {v:,}" if isinstance(v, int) else f"  {k:<20}: {v}")
    print("=" * 50)

    # Test forward pass
    x = torch.randint(0, cfg.vocab_size, (2, 128))
    y = torch.randint(0, cfg.vocab_size, (2, 128))
    logits, loss = model(x, y)
    print(f"\n  Forward pass:  ✅  loss={loss.item():.4f}")
    print(f"  Output shape:  {logits.shape}")

    # Test generation
    prompt = torch.zeros((1, 1), dtype=torch.long)
    out, tokens = model.generate(prompt, max_new_tokens=20)
    print(f"  Generation:    ✅  {len(tokens)} new tokens")
    print("=" * 50)
