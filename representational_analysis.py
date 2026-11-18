"""

Baseline vs Prism, 3 seeds each:
  (a) plain LogitLens KL(p_final || p_layer)   -- FineWeb val text
  (b) CKA heatmap + soft alignment     -- Few-NERD entity-final tokens, raw AND z-scored
  (c) per-layer entity-type linear probe       -- sentence-level train/test split

Controls (null) = same-architecture, different-seed pairs.
"""
import itertools, gc, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoTokenizer

# ============================ EDIT THESE =========================================
from model_prism import GPT as PrismGPT, GPTConfig as PrismCfg
from model_baseline import GPT as BaseGPT, GPTConfig as BaseCfg       

BASE_CKPTS  = ["out/baseline_s1337/ckpt_iter.pt",
               "out/baseline_s1234/ckpt_iter.pt",
               "out/baseline_s1120/ckpt_iter.pt"]
PRISM_CKPTS = ["out/prism_s1337/ckpt_iter.pt",       
               "out/prism_s1234/ckpt_iter.pt",
               "out/prism_s1120/ckpt_iter.pt"]
FINEWEB_DIR  = "fineweb100bt"
MAX_ENTITIES = 20000     # entity-final tokens from Few-NERD
CKA_BS       = 512       # minibatch for unbiased HSIC (>3)
LL_SEQS, LL_CHUNK, LL_POS = 256, 16, 4096     # LogitLens: sequences, chunk size, positions per chunk
TOPK, SEED = 5, 0
# =================================================================================

assert len(BASE_CKPTS) == len(PRISM_CKPTS)
NS = len(BASE_CKPTS)
device = "cuda"
tok = AutoTokenizer.from_pretrained("gpt2", add_prefix_space=True); tok.pad_token = tok.eos_token
ds = load_dataset("DFKI-SLT/few-nerd", "supervised", split="test")   # add trust_remote_code=True if needed

# ---------------------------------- model utils ------------------------------------
def load_model(cls, cfg_cls, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = cls(cfg_cls(**ck["config"]))
    m.load_state_dict({k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["model"].items()})
    return m.to(device).eval(), ck["config"]

def get_head(m):   # plain lens = final norm + LM head. Edit names if yours differ.
    assert hasattr(m.transformer, "ln_f") and hasattr(m, "lm_head"), "edit get_head()"
    return m.transformer.ln_f, m.lm_head

def run(m, ids):
    try: return m(ids)
    except TypeError: return m(ids, ids)       # in case forward() requires targets

class Capture:
    def __init__(self, m):
        self.out = [None] * len(m.transformer.h)
        self.hs = [b.register_forward_hook(self._mk(i)) for i, b in enumerate(m.transformer.h)]
    def _mk(self, i):
        def hook(_, __, o):
            o = o[0] if isinstance(o, tuple) else o
            assert o.ndim == 3, f"block {i} output {tuple(o.shape)}; expected [B,T,D]"
            self.out[i] = o.detach()
        return hook
    def remove(self): [h.remove() for h in self.hs]

# ---------------------------------- data -------------------------------------------
def entity_ends(tags):
    return [i for i, t in enumerate(tags) if t != 0 and (i + 1 == len(tags) or tags[i + 1] != t)]

def build_nerd(maxlen, bs=64):
    """Tokenize ONCE; all 6 models see exactly the same entity tokens."""
    out, buf, n = [], [], 0
    def enc_batch(buf):
        exs = [e for _, e in buf]
        enc = tok([e["tokens"] for e in exs], is_split_into_words=True, return_tensors="pt",
                  padding=True, truncation=True, max_length=maxlen)
        rows, cols, lab, sent = [], [], [], []
        for b, (si, e) in enumerate(buf):
            last = {}
            for t, w in enumerate(enc.word_ids(b)):
                if w is not None: last[w] = t
            for w in entity_ends(e["ner_tags"]):
                if w in last: rows.append(b); cols.append(last[w]); lab.append(e["ner_tags"][w]); sent.append(si)
        return dict(ids=enc["input_ids"], rows=torch.tensor(rows), cols=torch.tensor(cols),
                    y=np.array(lab), sent=np.array(sent))
    for si, ex in enumerate(ds):
        if entity_ends(ex["ner_tags"]): buf.append((si, ex))
        if len(buf) == bs:
            b = enc_batch(buf); buf = []
            if len(b["y"]): out.append(b); n += len(b["y"])
            if n >= MAX_ENTITIES: break
    return out

def load_fineweb_val_ids(T):
    path = sorted(glob.glob(os.path.join(FINEWEB_DIR, "fineweb_val_*.bin")))[0]
    h = np.fromfile(path, dtype=np.int32, count=256); assert h[0] == 20240520 and h[1] == 1
    toks = np.fromfile(path, dtype=np.uint16, count=int(h[2]), offset=256 * 4).astype(np.int64)
    return torch.from_numpy(toks[:LL_SEQS * T]).view(LL_SEQS, T)

# ---------------------------------- extraction -------------------------------------
@torch.no_grad()
def extract_nerd(m, batches):
    cap = Capture(m); feats = []
    for b in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16): run(m, b["ids"].to(device))
        r, c = b["rows"].to(device), b["cols"].to(device)
        feats.append(torch.stack([h[r, c] for h in cap.out]).to(torch.bfloat16))
    cap.remove()
    return torch.cat(feats, 1)                          # [L, N, D] on GPU

@torch.no_grad()
def logitlens_kl(m, ll_ids):
    """Plain logit lens: KL(p_final || p_layer_l), layer l = output of block l -> ln_f -> lm_head."""
    cap = Capture(m); ln_f, head = get_head(m)
    g = torch.Generator().manual_seed(SEED)             # same positions for every model
    tot, nb = 0, 0
    for s in range(0, len(ll_ids), LL_CHUNK):
        ids = ll_ids[s:s + LL_CHUNK].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16): run(m, ids)
        B, T = ids.shape
        flat = torch.randperm(B * (T - 1), generator=g)[:LL_POS].to(device)
        bi, ti = flat // (T - 1), flat % (T - 1) + 1
        H = [h[bi, ti].float() for h in cap.out]
        lp_f = head(ln_f(H[-1])).float().log_softmax(-1); p_f = lp_f.exp()     # fp32 head, outside autocast
        kl = torch.stack([(p_f * (lp_f - head(ln_f(h)).float().log_softmax(-1))).sum(-1).mean() for h in H])
        tot = tot + kl; nb += 1
    cap.remove()
    return (tot / nb).cpu().numpy()                     # [L]

# ---------------------------------- run all models ---------------------------------
_, cfg0 = load_model(BaseGPT, BaseCfg, BASE_CKPTS[0]); torch.cuda.empty_cache()
block = cfg0["block_size"]
nerd = build_nerd(min(256, block)); ll_ids = load_fineweb_val_ids(min(1024, block))
y = np.concatenate([b["y"] for b in nerd]); sent = np.concatenate([b["sent"] for b in nerd]); N = len(y)
print(f"{N} entity tokens, {len(nerd)} batches, LogitLens seq len {ll_ids.shape[1]}")

Fs, KL = {}, {}
for tag, cls, cfgc, paths in [("B", BaseGPT, BaseCfg, BASE_CKPTS), ("P", PrismGPT, PrismCfg, PRISM_CKPTS)]:
    for i, p in enumerate(paths):
        m, c = load_model(cls, cfgc, p); assert c["block_size"] == block
        Fs[f"{tag}{i}"] = extract_nerd(m, nerd); KL[f"{tag}{i}"] = logitlens_kl(m, ll_ids)
        print(f"{tag}{i}: {p} feats {tuple(Fs[f'{tag}{i}'].shape)}"); del m; gc.collect(); torch.cuda.empty_cache()
L = Fs["B0"].shape[0]; assert all(f.shape[0] == L for f in Fs.values()), "layer counts differ"

# ---------------------------------- CKA (unbiased minibatch HSIC, linear kernel) ----
perm = torch.randperm(N, generator=torch.Generator().manual_seed(SEED))
BATCHES = [perm[s:s + CKA_BS].to(device) for s in range(0, N - CKA_BS + 1, CKA_BS)]   # shared by all pairs

def gram(X):
    K = X @ X.transpose(1, 2); return K - torch.diag_embed(torch.diagonal(K, dim1=1, dim2=2))
def hsic_cross(K, M):
    n = K.shape[-1]
    tr = K.flatten(1) @ M.flatten(1).T
    cross = K.sum(2) @ M.sum(2).T
    return (tr + K.sum((1, 2))[:, None] * M.sum((1, 2))[None] / ((n-1)*(n-2)) - 2*cross/(n-2)) / (n*(n-3))
def hsic_self(K):
    n = K.shape[-1]; r = K.sum(2); s = K.sum((1, 2))
    return ((K*K).sum((1, 2)) + s*s/((n-1)*(n-2)) - 2*(r*r).sum(1)/(n-2)) / (n*(n-3))

def soft_align(S, k=TOPK):                              # Eq. 9: top-k over ROWS (reference model) per COLUMN j
    a = []
    for j in range(S.shape[1]):
        idx = np.argsort(S[:, j], kind="stable")[-k:]
        a.append((S[idx, j] * idx).sum() / S[idx, j].sum())
    return np.array(a)

def cka_suite(standardize):
    st = {}
    if standardize:                                     # z-score each feature dim ONCE over all N tokens
        for k, f in Fs.items():
            ff = f.float(); st[k] = (ff.mean(1, keepdim=True), ff.std(1, keepdim=True) + 1e-6); del ff
    def P(k, idx):
        X = Fs[k][:, idx].float()
        if standardize: X = (X - st[k][0]) / st[k][1]
        return X.double()
    selfh = {k: np.stack([hsic_self(gram(P(k, i))).cpu().numpy() for i in BATCHES]) for k in Fs}
    cache = {}
    def pair(a, b):
        if (a, b) not in cache:
            hab = np.stack([hsic_cross(gram(P(a, i)), gram(P(b, i))).cpu().numpy() for i in BATCHES])
            S = hab.mean(0) / np.sqrt(np.maximum(selfh[a].mean(0)[:, None] * selfh[b].mean(0)[None], 1e-30))
            cache[(a, b)] = np.clip(S, 0, 1)            # unbiased estimator can dip slightly <0
        return cache[(a, b)]
    R = dict(
        matched=[pair(f"B{i}", f"P{i}") for i in range(NS)],
        cross_all=[pair(f"B{i}", f"P{j}") for i in range(NS) for j in range(NS)],
        base_ctrl=[pair(f"B{i}", f"B{j}") for i, j in itertools.combinations(range(NS), 2)],
        prism_ctrl=[pair(f"P{i}", f"P{j}") for i, j in itertools.combinations(range(NS), 2)])
    R["shift"] = {k: np.stack([soft_align(S) - np.arange(L) for S in v]) for k, v in R.items()}
    return R

# ---------------------------------- probe (sentence-level split) --------------------
rng = np.random.default_rng(0); us = np.unique(sent); te_s = rng.choice(us, int(.2 * len(us)), replace=False)
is_te = np.isin(sent, te_s)
tr_i = torch.tensor(np.where(~is_te)[0], device=device); te_i = torch.tensor(np.where(is_te)[0], device=device)
yt = torch.tensor(np.unique(y, return_inverse=True)[1], device=device); ncls = int(yt.max()) + 1
print(f"probe: {len(tr_i)} train / {len(te_i)} test tokens; majority-class acc "
      f"{np.bincount(yt[te_i].cpu().numpy()).max() / len(te_i):.3f}")

def probe_acc(X, steps=300, lr=1e-2, wd=1e-2):
    X = X.float(); mu, sd = X[tr_i].mean(0), X[tr_i].std(0) + 1e-6; X = (X - mu) / sd
    torch.manual_seed(0); lin = nn.Linear(X.shape[1], ncls).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad(); F.cross_entropy(lin(X[tr_i]), yt[tr_i]).backward(); opt.step()
    with torch.no_grad(): return (lin(X[te_i]).argmax(-1) == yt[te_i]).float().mean().item()

acc = {k: np.array([probe_acc(f[l]) for l in range(L)]) for k, f in Fs.items()}

# ---------------------------------- plotting ---------------------------------------
def lines(ax, arr, color, label, marker="o"):            # arr [n_seeds, L]: thin = each seed, thick = mean
    for r in arr: ax.plot(r, color=color, alpha=.3, lw=.8)
    ax.plot(arr.mean(0), color=color, marker=marker, ms=3, label=label)

KL_B = np.stack([KL[f"B{i}"] for i in range(NS)]); KL_P = np.stack([KL[f"P{i}"] for i in range(NS)])
A_B = np.stack([acc[f"B{i}"] for i in range(NS)]);  A_P = np.stack([acc[f"P{i}"] for i in range(NS)])

fig, ax = plt.subplots(2, 2, figsize=(12, 9))
lines(ax[0, 0], KL_B, "C0", "Baseline"); lines(ax[0, 0], KL_P, "C1", "Prism", "s")
ax[0, 0].set(xlabel="layer", ylabel="KL(final || layer l)", title="(a) Plain LogitLens KL (FineWeb val)"); ax[0, 0].legend()
ax[0, 1].axhline(0, c="gray", lw=.8); lines(ax[0, 1], KL_P - KL_B, "C4", "Prism − Baseline (matched seeds)")
ax[0, 1].set(xlabel="layer", ylabel="ΔKL (<0 = Prism converges earlier)", title="LogitLens gap"); ax[0, 1].legend()
lines(ax[1, 0], A_B, "C0", "Baseline"); lines(ax[1, 0], A_P, "C1", "Prism", "s")
ax[1, 0].set(xlabel="layer", ylabel="probe acc (entity type @ last token)", title="(c) Entity-type probe, sentence-level split"); ax[1, 0].legend()
ax[1, 1].axhline(0, c="gray", lw=.8); lines(ax[1, 1], A_P - A_B, "C4", "Prism − Baseline (matched seeds)")
ax[1, 1].set(xlabel="layer", ylabel="Δ probe acc", title="Probe gap"); ax[1, 1].legend()
plt.tight_layout(); plt.savefig("fig_logitlens_probe.png", dpi=200); plt.close()

def heat(ax, Ss, xl, yl, title):
    S = np.mean(Ss, 0); a = np.mean([soft_align(s) for s in Ss], 0)
    im = ax.imshow(S, origin="lower", cmap="viridis", vmin=0, vmax=1)
    ax.plot(np.arange(L), a, "w--", lw=1.5, label=r"soft alignment $a_j$"); ax.plot([0, L-1], [0, L-1], "k:", lw=.8, label="diagonal")
    ax.set(xlim=(-.5, L-.5), ylim=(-.5, L-.5), xlabel=xl, ylabel=yl, title=title); ax.legend(fontsize=7, loc="upper left")
    plt.colorbar(im, ax=ax, fraction=.046)

results = {}
for name, std in [("raw", False), ("zscored", True)]:
    R = cka_suite(std); results[name] = R
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))
    heat(ax[0, 0], R["matched"], "Prism layer", "Baseline layer", f"CKA Prism vs Baseline (mean of {NS} matched seeds)")
    heat(ax[0, 1], R["base_ctrl"], "Baseline layer (seed B)", "Baseline layer (seed A)", "Control: Baseline vs Baseline")
    heat(ax[1, 0], R["prism_ctrl"], "Prism layer (seed B)", "Prism layer (seed A)", "Control: Prism vs Prism")
    ax[1, 1].axhline(0, c="gray", lw=.8)
    lines(ax[1, 1], R["shift"]["matched"], "C0", "Prism vs Base (matched)")
    lines(ax[1, 1], R["shift"]["base_ctrl"], "C3", "Base vs Base (ctrl)", "s")
    lines(ax[1, 1], R["shift"]["prism_ctrl"], "C2", "Prism vs Prism (ctrl)", "^")
    ax[1, 1].set(xlabel="layer j", ylabel=r"$a_j - j$", title="Alignment shift (thin = individual pairs)"); ax[1, 1].legend(fontsize=7)
    fig.suptitle(f"CKA features: {name}"); plt.tight_layout(); plt.savefig(f"fig_cka_{name}.png", dpi=200); plt.close()

np.savez("analysis_results.npz", KL_B=KL_B, KL_P=KL_P, A_B=A_B, A_P=A_P,
         **{f"{n}_{k}": np.array(v) for n, R in results.items() for k, v in R.items() if k != "shift"},
         **{f"{n}_shift_{k}": v for n, R in results.items() for k, v in R["shift"].items()})
print("KL gap (P-B, mean over matched seeds):", np.round((KL_P - KL_B).mean(0), 2))
print("probe gap (P-B, mean):", np.round((A_P - A_B).mean(0), 3))
print("#seeds with Prism > Baseline per layer:", (A_P > A_B).sum(0))
for n, R in results.items():
    print(f"[{n}] mean shift  matched {R['shift']['matched'].mean():.2f} | base ctrl {R['shift']['base_ctrl'].mean():.2f} | prism ctrl {R['shift']['prism_ctrl'].mean():.2f}")