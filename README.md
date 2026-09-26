# Prism Transformer: Progressive Head Schedules for Hierarchical Attention Processing

Anonymous code release accompanying the ICLR 2027 submission. Anonymous mirror: https://anonymous.4open.science/r/PrismTransformer-593A/

The Prism Transformer replaces the uniform multi-head attention configuration (same head count in every layer) with a **progressive head schedule**: early layers use fewer, wider heads and the head count increases with depth until it reaches the baseline value. All projection matrices keep their `d_model × d_model` shapes, so the parameter count and attention matmul FLOPs are identical to the uniform baseline. The only thing that changes between layers is how the fused QKV output is reshaped into heads.

---

## Repository structure

```text
.
├── model_prism.py            # Prism model: per-layer head count from `n_heads_per_layer`
├── model_baseline.py         # Uniform baseline (uniform default schedule)
├── model_GQA.py              # Prism / uniform schedule combined with Grouped-Query Attention (Appendix E)
├── training.py               # DDP training loop (nanoGPT-style)
├── configurator.py           # nanoGPT-style config / CLI override loader
├── analyze_attn_distance.py  # Per-layer attention-distance analysis (Section 4.1, Figure 5)
├── config/
│   ├── config_s.py           # Small  : 124M, 12 layers, d_model 768
│   ├── config_m.py           # Medium : 354M, 24 layers, d_model 1024
│   └── config_l.py           # Large  : 757M, 24 layers, d_model 1536
├── fineweb100bt/
│   └── data.py               # Downloads pre-tokenized FineWeb GPT-2 shards
└── eval/
    └── eval.py               # Checkpoint conversion + lm-evaluation-harness call (Section 3.3)
```


---

## Installation

Tested with Python 3.10+ and PyTorch 2.x with CUDA (fused SDPA / FlashAttention backend).

```bash
pip install torch numpy huggingface_hub matplotlib
pip install wandb          # optional, only needed with wandb_log=True
pip install lm_eval        # optional, only needed for downstream evaluation
```

## Data

We use the pre-tokenized GPT-2 BPE version of FineWeb from the Hugging Face dataset `kjj0/fineweb100B-gpt2`. Each shard holds about 100M tokens. Shard `fineweb_val_000000.bin` is the validation set.

```bash
# argument = number of training shards to download
python fineweb100bt/data.py 250   
```

---

## Training

All paper results use 8× H100 80GB with `torchrun`. Pass `--wandb_log=False` to train without Weights & Biases.

### Prism (main results, Table 2)

```bash
torchrun --standalone --nproc_per_node=8 training.py config/config_s.py --wandb_run_name=prism_s_1337

```

### Uniform baseline

Change the model file in the training.py file

```bash

torchrun --standalone --nproc_per_node=8 training.py config/config_s.py --wandb_run_name=base_s_1337

```

### Seeds

Every configuration in the paper was trained with three seeds: `1337`, `1234`, and `1120`.


### Outputs and logging

Checkpoints are written to `out/<wandb_run_name>/ckpt_iter_<N>.pt` whenever the validation loss improves.

### Expected results (Table 2, mean ± std over 3 seeds)

| Params | Baseline val loss | Prism val loss | Throughput (8× H100) |
|---|---|---|---|
| 124M | 3.3748 ± 0.0027 | 3.3604 ± 0.0010 | 2875K tok/s |
| 354M | 2.9944 ± 0.0015 | 2.9873 ± 0.0020 | 1025K tok/s  |
| 757M | 2.8106 ± 0.0002 | 2.8022 ± 0.0013 | 656K tok/s  |

---

## Ablations

### Schedule sensitivity (Appendix D, Table 5)

All ablations run at the Small scale by overriding the schedule. Examples:

```bash
# Config-0: regressive (inverse Prism)
torchrun --standalone --nproc_per_node=8 training.py config/config_s.py --n_heads_per_layer="(12,12,12,12,12,12,8,8,6,6,3,3)"
# Config-1: uniform wide
torchrun --standalone --nproc_per_node=8 training.py config/config_s.py --n_heads_per_layer="(3,3,3,3,3,3,3,3,3,3,3,3)"
# Config-8: smooth ramp starting at d_h = 384 (exceeds the fused-kernel limit, slower)
torchrun --standalone --nproc_per_node=8 training.py config/config_s.py --n_heads_per_layer="(2,2,4,4,8,8,12,12,12,12,12,12)"
```

The remaining schedules are listed in Table 5 of the paper. Every entry must divide `d_model`.

### Grouped-Query Attention (Appendix E, Table 6)

`model_GQA.py` takes a second schedule, `n_kv_heads_per_layer`, giving the number of KV heads per layer. The query-to-KV ratio is 2 in every layer.

```bash
# GQA + Prism (4-8-12)
torchrun --standalone --nproc_per_node=8 training.py config/config_s.py --model_module=model_GQA \
  --n_heads_per_layer="(4,4,8,8,12,12,12,12,12,12,12,12)" \
  --n_kv_heads_per_layer="(2,2,4,4,6,6,6,6,6,6,6,6)"

# Uniform GQA (12 query heads, 6 KV heads)
torchrun --standalone --nproc_per_node=8 training.py config/config_s.py --model_module=model_GQA \
  --n_heads_per_layer="(12,12,12,12,12,12,12,12,12,12,12,12)" \
  --n_kv_heads_per_layer="(6,6,6,6,6,6,6,6,6,6,6,6)"

```

---

## Attention-distance analysis (Section 4.1, Figure 5)

1. Fill `BASELINE_CKPTS` and `PRISM_CKPTS` at the top of `analyze_attn_distance.py` with the final checkpoint of each of the three seeds.
2. Run, with `--attn_query_frac 0.5` to match Eq. 1 (queries restricted to positions 513–1024):

```bash
python analyze_attn_distance.py \
  --baseline_module model_baseline --prism_module model_prism \
  --data_dir fineweb100bt --out_dir figures/ --model_size 124M \
  --batch_size 16 --n_batches 16 --fp32 --attn_query_frac 0.5
```

The script rebuilds each model from the config stored in its checkpoint, recomputes the softmax attention weights explicitly, and averages the attention-weighted token distance. It prints a per-layer table and writes `figures/attn_distance_<size>_q50.pdf`, containing both panels of Figure 5 with ±1 std seed bands.

---

## Downstream evaluation (Section 3.3, Table 3)

We evaluate the model using the [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) with a locally stored Hugging Face-compatible checkpoint.

Set `MODEL_PATH` to the local directory containing the model checkpoint:

```bash
lm_eval --model hf \
  --model_args pretrained=MODEL_PATH \
  --tasks hellaswag,piqa,winogrande,arc_easy,blimp,wikitext \
  --device cuda:0 \
  --batch_size auto \
  --output_path results/
  ```

---


## License

Released for anonymous academic review. An open-source license will be added after the review period.