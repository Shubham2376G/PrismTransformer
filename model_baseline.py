import math

import torch
from torch import nn
import torch.nn.functional as F

from dataclasses import dataclass
from typing import Tuple

import torch._dynamo
torch._dynamo.config.cache_size_limit = 64


class Rotary(torch.nn.Module):

    def __init__(self, dim, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            freqs = torch.outer(t, self.inv_freq).to(x.device)
            self.cos_cached = freqs.cos()
            self.sin_cached = freqs.sin()
        return self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class CasualSelfAttention(nn.Module):
    def __init__(self, config, n_head: int, rotary: Rotary):  # <-- accept shared rotary
        super().__init__()

        assert config.n_embd % n_head == 0

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

        self.n_head = n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // n_head
        self.rotary = rotary

    def forward(self, x):
        B, T, C = x.size()

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, self.head_dim)
        q = q.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)

        cos, sin = self.rotary(q)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y





class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()

        # Set inner dim ~ 8/3 * d so that parameter count matches 4d-GELU
        inner_dim = int(4 * config.n_embd * 2 / 3)
        # inner_dim = 2048

        # Round up to multiple of 256 for efficiency
        # inner_dim = ((inner_dim + 255) // 256) * 256
        self.inner_dim = inner_dim
        # value and gate
        self.c_fc = nn.Linear(config.n_embd, 2 * inner_dim)
        self.c_proj = nn.Linear(inner_dim, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x_in = self.c_fc(x)
        x_gate, x_up = x_in.chunk(2, dim=-1)
        x = F.silu(x_gate) * x_up
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx, rotary_cache: nn.ModuleDict):
        super().__init__()
        n_head = config.n_heads_per_layer[layer_idx]
        head_dim = config.n_embd // n_head

        self.ln_1 = nn.RMSNorm(config.n_embd, eps=1e-6)
        self.attn = CasualSelfAttention(
            config,
            n_head=n_head,
            rotary=rotary_cache[str(head_dim)],  # pick from shared cache
        )
        self.ln_2 = nn.RMSNorm(config.n_embd, eps=1e-6)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 24
    n_head: int = 16
    n_embd: int = 1536
    dropout: float = 0.0
    bias: bool = False
    n_heads_per_layer: Tuple[int, ...] = (
        16, 16,              # layers 1-2
        16, 16,             # layers 3-4
        16, 16,            # layers 5-6
        16, 16, 16, 16,    # layers 7-24
        16, 16, 16, 16,
        16, 16, 16, 16,
        16, 16, 16, 16,
        16, 16,
    )


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # Build ONE rotary per unique head_dim, shared across all layers
        unique_head_dims = set(
            config.n_embd // n_head
            for n_head in config.n_heads_per_layer
        )
        self.rotary_cache = nn.ModuleDict({
            str(head_dim): Rotary(head_dim)
            for head_dim in unique_head_dims
        })

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                h=nn.ModuleList(
                    [Block(config, i, self.rotary_cache)
                     for i in range(config.n_layer)]
                ),
                ln_f=nn.RMSNorm(config.n_embd, eps=1e-6),
            )
        )

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = 0.02
        if isinstance(module, nn.Linear):
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(self, idx, targets=None):
        b, t = idx.size()
        assert t <= self.config.block_size

        x = self.transformer.wte(idx)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        decay = set()
        no_decay = set()

        for module_name, module in self.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                full_name = f"{module_name}.{param_name}" if module_name else param_name

                if param_name.endswith("bias"):
                    no_decay.add(full_name)
                elif param_name.endswith("weight") and isinstance(module, nn.Linear):
                    decay.add(full_name)
                else:
                    no_decay.add(full_name)

        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}

        decay = {pn for pn in decay if pn in param_dict}
        no_decay = {pn for pn in no_decay if pn in param_dict}

        optim_groups = [
            {
                "params": [param_dict[pn] for pn in sorted(decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [param_dict[pn] for pn in sorted(no_decay)],
                "weight_decay": 0.0,
            },
        ]

        use_fused = (
            device_type == "cuda"
        ) and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas, fused=use_fused
        )

        return optimizer