"""
analyze_attn_distance.py — Seed-averaged attention distance (Prism vs Baseline)
================================================================================
Single mechanism figure for the paper: per-layer head-averaged attention
distance, averaged over training seeds with mean +/- std bands, plus a
delta(prism - baseline) panel showing the local->global crossover at the
layers where the head schedule ramps.

Effective rank, CKA, and per-head plots have been removed by design.

How to use
----------
1. Fill BASELINE_CKPTS and PRISM_CKPTS below — one checkpoint path per
   training seed (same architecture, different seed). All seeds for a model
   share the same --baseline_module / --prism_module.
2. Run:
     python analyze_attn_distance.py \\
       --baseline_module model_baseline --prism_module model_prism \\
       --data_dir fineweb100bt --out_dir figures/ --model_size 350M \\
       --batch_size 32 --n_batches 16 --fp32 --attn_query_frac 0.5
   Then rerun with --attn_query_frac 0.5 as the causal-position-bias robustness
   check; the crossover should survive.

Metric
------
Per-layer attention distance = mean over heads of each head's attention-weighted
mean token distance. Because distance is linear in the attention weights, this
equals the distance of the head-averaged attention map, so the metric is
independent of head count and head dimension (Vig & Belinkov, 2019).
"""

# =============================================================================
#  FILL THESE — one checkpoint path per training seed
# =============================================================================
BASELINE_CKPTS = [
    # "out/baseline_seed1/ckpt_iter_35000.pt",
    # "out/baseline_seed2/ckpt_iter_35000.pt",
    # "out/baseline_seed3/ckpt_iter_35000.pt",
]
PRISM_CKPTS = [
    # "out/prism_seed1/ckpt_iter_35000.pt",
    # "out/prism_seed2/ckpt_iter_35000.pt",
    # "out/prism_seed3/ckpt_iter_35000.pt",
]

import argparse
import contextlib
import glob
import importlib
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "text.usetex": False, "font.family": "serif",
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12,
    "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6,
})

C_BASE   = "#4878CF"
C_PRISM = "#D65F5F"
C_DELTA  = "#7A5BA8"
LW, MS   = 2.0, 5


# =============================================================================
# 1.  METRIC
# =============================================================================

def attn_distance(attn: torch.Tensor, query_frac: float = 0.0) -> float:
    """
    Head-averaged mean attention distance (scalar). attn: (B, H, T, T).

    distance(query i) = sum_j A[i,j]*|i-j|, averaged over batch, heads, and
    query positions in [int(T*query_frac), T). query_frac=0 -> all positions;
    0.5 -> only the last 50% of queries (mitigates causal position-floor bias).
    """
    attn = attn.float()
    B, H, T, _ = attn.shape
    pos  = torch.arange(T, dtype=torch.float32, device=attn.device)
    dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs()        # (T, T)
    per_q = (attn * dist).sum(-1)                              # (B, H, T)
    q0 = int(T * query_frac)
    if q0 > 0:
        per_q = per_q[:, :, q0:]
    return per_q.mean().item()                                # over B, H, query


# =============================================================================
# 2.  MODEL  LOADING
# =============================================================================

def _strip_compiled(state_dict: dict) -> dict:
    cleaned = {k.replace("._orig_mod", ""): v for k, v in state_dict.items()}
    n_fixed = sum(1 for k in state_dict if "._orig_mod" in k)
    if n_fixed:
        print(f"  stripped ._orig_mod prefix from {n_fixed} state-dict keys")
    return cleaned


def _build_config(GPTConfig, cfg_dict: dict):
    import inspect
    valid   = set(inspect.signature(GPTConfig).parameters.keys()) - {"self"}
    kept    = {k: v for k, v in cfg_dict.items() if k in valid}
    dropped = set(cfg_dict) - valid
    if dropped:
        preview = ", ".join(sorted(dropped)[:5])
        print(f"  config : ignored {len(dropped)} training-only keys "
              f"({preview}{'...' if len(dropped) > 5 else ''})")
    return GPTConfig(**kept)


def load_model(ckpt_path: str, device: torch.device, module_name: str | None):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mod_name = module_name or ckpt.get("module_name")
    if mod_name is None:
        sys.exit("[ERROR] No module name. Pass --baseline_module / --prism_module.")
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError:
        sys.exit(f"[ERROR] Cannot import module '{mod_name}'.")

    GPT, GPTConfig = mod.GPT, mod.GPTConfig
    config = _build_config(GPTConfig, ckpt["config"])
    model = GPT(config)
    model.load_state_dict(_strip_compiled(ckpt["model"]), strict=True)
    model.to(device).eval()

    val_loss = ckpt.get("best_val_loss", float("nan"))
    iter_num = ckpt.get("iter_num", -1)
    print(f"  ckpt   : {os.path.basename(ckpt_path)}  ({mod_name})  "
          f"|  iter={iter_num}  val_loss={val_loss:.4f}")
    return model


def disable_flash(model) -> None:
    for block in model.transformer.h:
        attn = block.attn
        for attr in ("flash", "use_flash", "use_sdpa", "_use_flash"):
            if hasattr(attn, attr):
                setattr(attn, attr, False)


def _has_attn_dropout(model) -> bool:
    return any(hasattr(b.attn, "attn_dropout") for b in model.transformer.h)


def heads_per_layer(cfg, n_layers):
    return (list(cfg.n_heads_per_layer)
            if hasattr(cfg, "n_heads_per_layer")
            else [cfg.n_head] * n_layers)


# ── Eager attention: recompute softmax weights for SDPA models ──────────────

def _make_eager_forward(attn, apply_rotary_emb):
    def fwd(x):
        B, T, C = x.size()
        q, k, v = attn.c_attn(x).split(attn.n_embd, dim=2)
        k = k.view(B, T, attn.n_head, attn.head_dim)
        q = q.view(B, T, attn.n_head, attn.head_dim)
        v = v.view(B, T, attn.n_head, attn.head_dim)
        cos, sin = attn.rotary(q)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)
        scale = 1.0 / math.sqrt(attn.head_dim)
        att = torch.matmul(q, k.transpose(-2, -1)) * scale
        causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        att = att.masked_fill(causal, float("-inf"))
        att = att.softmax(dim=-1)
        attn._last_attn = att.detach()
        y = torch.matmul(att, v)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = attn.c_proj(y)
        return y
    return fwd


@contextlib.contextmanager
def eager_attention(model):
    patched = []
    for block in model.transformer.h:
        attn = block.attn
        if not hasattr(attn, "c_attn"):
            continue
        try:
            mod = importlib.import_module(type(attn).__module__)
            apply_rotary_emb = getattr(mod, "apply_rotary_emb")
        except (ImportError, AttributeError):
            continue
        attn._orig_forward = attn.forward
        attn.forward = _make_eager_forward(attn, apply_rotary_emb)
        patched.append(attn)
    try:
        yield len(patched)
    finally:
        for attn in patched:
            attn.forward = attn._orig_forward
            del attn._orig_forward


# =============================================================================
# 3.  CAPTURE
# =============================================================================

class AttnDistanceCapture:
    """Stores head-averaged attention distance scalars per layer per batch."""

    def __init__(self, query_frac: float = 0.0):
        self.query_frac = query_frac
        self._data: dict[int, list] = {}
        self._handles: list = []

    def _hook_fn(self, idx: int):
        self._data.setdefault(idx, [])

        def hook(module, inp, out):
            att = getattr(module, "_last_attn", None)
            if att is None and inp and inp[0] is not None and inp[0].dim() == 4:
                att = inp[0]
            if att is not None and att.dim() == 4:
                self._data[idx].append(attn_distance(att, self.query_frac))
                if hasattr(module, "_last_attn"):
                    module._last_attn = None
        return hook

    def register(self, module, idx):
        self._handles.append(module.register_forward_hook(self._hook_fn(idx)))

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def keys(self):
        return sorted(self._data.keys())

    @classmethod
    def from_model(cls, model, mode, query_frac=0.0):
        cap = cls(query_frac)
        found = 0
        for i, block in enumerate(model.transformer.h):
            attn = block.attn
            if mode == "eager":
                cap.register(attn, i); found += 1
            elif hasattr(attn, "attn_dropout"):
                cap.register(attn.attn_dropout, i); found += 1
        if found == 0:
            print("  [WARN] no attention weights capturable — distance unavailable.")
        return cap


# =============================================================================
# 4.  DATA  LOADING
# =============================================================================

FINEWEB_MAGIC, FINEWEB_VERSION, HEADER_INTS = 20240520, 1, 256


def _load_shard(path: str) -> torch.Tensor:
    header = torch.from_file(str(path), shared=False, size=HEADER_INTS, dtype=torch.int32)
    assert header[0].item() == FINEWEB_MAGIC,   f"Bad magic in {path}"
    assert header[1].item() == FINEWEB_VERSION, f"Bad version in {path}"
    n   = int(header[2].item())
    buf = np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_INTS * 4, shape=(n,))
    return torch.from_numpy(buf.astype(np.int64))


def get_batches(data_dir, n_batches, batch_size, seq_len, device):
    shards = sorted(glob.glob(os.path.join(data_dir, "fineweb_val_*.bin")))
    assert shards, f"No val shards found in '{data_dir}'"
    data = _load_shard(shards[0])
    batches, pos = [], 0
    for _ in range(n_batches):
        if pos + batch_size * seq_len + 1 > len(data):
            pos = 0
        x = data[pos: pos + batch_size * seq_len].view(batch_size, seq_len)
        y = data[pos + 1: pos + batch_size * seq_len + 1].view(batch_size, seq_len)
        batches.append((x.to(device), y.to(device)))
        pos += batch_size * seq_len
    return batches


# =============================================================================
# 5.  ANALYSIS  (one checkpoint)
# =============================================================================

@torch.no_grad()
def run_attn_distance(model, batches, query_frac=0.0, fp32=False, attn_impl="auto"):
    dev = next(model.parameters()).device

    patch_ctx = contextlib.nullcontext()
    use_eager = False
    attn_cap  = None
    if attn_impl == "eager" or (attn_impl == "auto" and not _has_attn_dropout(model)):
        use_eager = True
        patch_ctx = eager_attention(model)
    else:
        disable_flash(model)
        attn_cap = AttnDistanceCapture.from_model(model, "dropout", query_frac)

    autocast_enabled = (dev.type == "cuda") and (not fp32)
    with patch_ctx:
        if use_eager:
            attn_cap = AttnDistanceCapture.from_model(model, "eager", query_frac)
        for x, _ in batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=autocast_enabled):
                model(x)
    attn_cap.remove()

    n = len(model.transformer.h)
    return [float(np.mean(attn_cap._data[i])) if attn_cap._data.get(i) else float("nan")
            for i in range(n)]


# =============================================================================
# 6.  AGGREGATION  +  PLOT
# =============================================================================

def aggregate(seeds: list[list[float]]):
    """seeds: list (n_seeds) of per-layer lists -> (mean, std, n_seeds)."""
    arr  = np.array(seeds, dtype=float)              # (n_seeds, n_layers)
    mean = arr.mean(0)
    std  = arr.std(0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1])
    return mean, std, arr.shape[0]


def _schedule_span(ax, nh_b, nh_t):
    """Shade the layer range where the two head schedules differ."""
    diff = [i for i, (b, t) in enumerate(zip(nh_b, nh_t)) if b != t]
    if diff:
        ax.axvspan(min(diff) - 0.5, max(diff) + 0.5, color=C_PRISM,
                   alpha=0.06, lw=0, label="head-schedule region")


def fig_attn_distance(layers, mb, sb, nb, mt, st, nt, nh_b, nh_t,
                      path, size="", query_frac=0.0):
    x = np.array(layers)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4))

    # ── Panel (a): absolute distances with seed bands ──────────────────────
    _schedule_span(ax1, nh_b, nh_t)
    ax1.plot(x, mb, c=C_BASE,   lw=LW, marker="o", ms=MS,
             label=f"Baseline (n={nb})")
    ax1.fill_between(x, mb - sb, mb + sb, color=C_BASE, alpha=0.18, lw=0)
    ax1.plot(x, mt, c=C_PRISM, lw=LW, marker="s", ms=MS,
             label=f"Prism (n={nt})")
    ax1.fill_between(x, mt - st, mt + st, color=C_PRISM, alpha=0.18, lw=0)
    ax1.set_xlabel("Layer index"); ax1.set_ylabel("Mean attention distance (tokens)")
    ax1.set_xlim(-0.3, len(layers) - 0.7); ax1.set_xticks(range(len(layers)))
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.set_title("(a) Attention distance per layer")
    ax1.legend(frameon=False)

    # ── Panel (b): delta (prism - baseline) with propagated band ──────────
    d  = mt - mb
    sd = np.sqrt(sb ** 2 + st ** 2)
    _schedule_span(ax2, nh_b, nh_t)
    ax2.axhline(0, c="gray", lw=0.8, ls="--", alpha=0.7)
    ax2.plot(x, d, c=C_DELTA, lw=LW, marker="D", ms=MS - 1)
    ax2.fill_between(x, d - sd, d + sd, color=C_DELTA, alpha=0.18, lw=0)
    ax2.set_xlabel("Layer index")
    ax2.set_ylabel(r"$\Delta$ attention distance (Prism $-$ Baseline)")
    ax2.set_xlim(-0.3, len(layers) - 0.7); ax2.set_xticks(range(len(layers)))
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title("(b) Local (early) $\\rightarrow$ global (mid) shift")
    ax2.legend(frameon=False)

    wnote = "" if query_frac == 0 else f"  ·  queries: last {int((1 - query_frac) * 100)}%"
    sup = "Attention distance — Prism Transformer vs Baseline"
    if size:  sup += f"  ({size})"
    sup += wnote
    fig.suptitle(sup, fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(path); plt.close(fig)
    print(f"  Saved  {path}")


def print_table(layers, mb, sb, mt, st):
    print(f"\n{'L':>3} | {'AD_base':>14} | {'AD_prism':>14} | {'dAD':>8}")
    print("-" * 50)
    for i in layers:
        print(f"{i:>3} | {mb[i]:>7.1f} ± {sb[i]:>4.1f} | "
              f"{mt[i]:>7.1f} ± {st[i]:>4.1f} | {mt[i] - mb[i]:>+8.1f}")
    print()


# =============================================================================
# 7.  MAIN
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Seed-averaged attention distance (Prism vs Baseline)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--baseline_module", default=None)
    p.add_argument("--prism_module", default=None)
    p.add_argument("--data_dir", default="fineweb100bt")
    p.add_argument("--out_dir", default="figures")
    p.add_argument("--model_size", default="")
    p.add_argument("--n_batches", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--attn_query_frac", type=float, default=0.5,
                   help="Average over query positions in the last (1-frac) of the "
                        "sequence (0=all). Run 0.0 and 0.5 to show robustness.")
    p.add_argument("--fp32", action="store_true",
                   help="Disable bf16 autocast (cleaner attention weights).")
    p.add_argument("--attn_impl", default="auto", choices=["auto", "eager", "dropout"])
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    if not BASELINE_CKPTS or not PRISM_CKPTS:
        sys.exit("[ERROR] Fill BASELINE_CKPTS and PRISM_CKPTS at the top of the file "
                 "(one checkpoint path per seed).")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"_{args.model_size}" if args.model_size else ""
    qf  = f"_q{int((1 - args.attn_query_frac) * 100)}" if args.attn_query_frac else ""

    print("\n── Loading analysis batches ────────────────────────────────────")
    batches = get_batches(args.data_dir, args.n_batches,
                          args.batch_size, args.seq_len, device)
    print(f"  {args.n_batches} batches × batch={args.batch_size} seq={args.seq_len}"
          f"  |  query_frac={args.attn_query_frac}  fp32={args.fp32}")

    n_layers = nh_b = nh_t = None

    def analyse(ckpts, module, label):
        nonlocal n_layers
        seeds, nh = [], None
        for j, ckpt in enumerate(ckpts):
            print(f"\n── {label} seed {j + 1}/{len(ckpts)} ──")
            model = load_model(ckpt, device, module)
            if n_layers is None:
                n_layers = len(model.transformer.h)
            if nh is None:
                nh = heads_per_layer(model.config, len(model.transformer.h))
            seeds.append(run_attn_distance(model, batches, args.attn_query_frac,
                                           args.fp32, args.attn_impl))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return seeds, nh

    base_seeds, nh_b = analyse(BASELINE_CKPTS, args.baseline_module, "Baseline")
    Pri_seeds,  nh_t = analyse(PRISM_CKPTS,   args.prism_module,   "Prism")

    mb, sb, nb = aggregate(base_seeds)
    mt, st, nt = aggregate(Pri_seeds)
    layers = list(range(n_layers))

    print_table(layers, mb, sb, mt, st)

    print("── Generating figure ───────────────────────────────────────────")
    fig_attn_distance(layers, mb, sb, nb, mt, st, nt, nh_b, nh_t,
                      os.path.join(args.out_dir, f"attn_distance{tag}{qf}.pdf"),
                      args.model_size, args.attn_query_frac)
    print(f"\n✓  Done. baseline seeds={nb}, prism seeds={nt}.")
    if nb < 3 or nt < 3:
        print("   NOTE: <3 seeds — bands are wide/zero; add seeds for the paper.")


if __name__ == "__main__":
    main()
