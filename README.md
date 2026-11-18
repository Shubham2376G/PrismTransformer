# Prism Transformer: Progressive Head Schedules for Hierarchical Attention Processing

Anonymous code release accompanying the ICLR 2027 submission. Anonymous mirror: https://anonymous.4open.science/r/PrismTransformer-593A/

The Prism Transformer replaces the uniform multi-head attention configuration (same head count in every layer) with a **progressive head schedule**: early layers use fewer, wider heads and the head count increases with depth until it reaches the baseline value. All projection matrices keep their `d_model × d_model` shapes, so the parameter count and attention matmul FLOPs are identical to the uniform baseline. The only thing that changes between layers is how the fused QKV output is reshaped into heads.

---

## Repository structure
 
```text
.
├── model_prism.py            # Prism model: per-layer head count from `n_heads_per_layer`
├── model_baseline.py         # Uniform baseline (same code as model_prism.py)
├── model_GQA.py              # Head schedules combined with Grouped-Query Attention (Appendix E)
├── training_prism.py         # Training script for Prism         (imports model_prism)
├── training_baseline.py      # Training script for the baseline  (imports model_baseline)
├── training_GQA.py           # Training script for GQA runs      (imports model_GQA)
├── configurator.py           # Executes the config file given on the command line
├── analyze_attn_distance.py  # Per-layer attention-distance analysis (Section 4.1, Figure 4)
├── representational_analysis.py  # representational analysis (Section 4.3, Figure 5)
├── config/
│   ├── base_config_s.py      # Uniform baseline, Small  : 124M, 12 layers, d_model 768
│   ├── prism_config_s.py     # Prism,            Small
│   ├── base_config_m.py      # Uniform baseline, Medium : 354M, 24 layers, d_model 1024
│   ├── prism_config_m.py     # Prism,            Medium
│   ├── base_config_l.py      # Uniform baseline, Large  : 757M, 24 layers, d_model 1536
│   ├── prism_config_l.py     # Prism,            Large
│   ├── gqa_base_config_s.py  # Uniform GQA,      Small (Table 6)
│   └── gqa_prism_config_s.py # GQA + Prism,      Small (Table 6)
├── fineweb100bt/
│   └── data.py               # Downloads pre-tokenized FineWeb GPT-2 shards
└── eval/
    └── eval.py               # Checkpoint conversion + lm-evaluation-harness call (Section 3.3)
```
 
---
 
## Installation
 
Tested with Python 3.10+ and PyTorch 2.x
 
```bash
pip install torch numpy huggingface_hub matplotlib
pip install wandb          # optional, only needed with wandb_log = True
pip install lm_eval        # optional, only needed for downstream evaluation
```
 
## Data
 
We use the pre-tokenized GPT-2 BPE version of FineWeb from the Hugging Face dataset `kjj0/fineweb100B-gpt2`. Shard `fineweb_val_000000.bin` is the validation set.
 
```bash
# argument = number of training shards to download
python fineweb100bt/data.py 250
```
 
 
---
 
## Training
 
All paper results use 8× H100 80GB with `torchrun`, launched from the repository root (config and data paths are relative).
 
### One training script and one config per run
 
Each run is a training script plus one config file:
 
| Run | Command |
|---|---|
| Small, Prism | `torchrun --standalone --nproc_per_node=8 training_prism.py config/prism_config_s.py` |
| Small, baseline | `torchrun --standalone --nproc_per_node=8 training_baseline.py config/base_config_s.py` |
| Medium, Prism | `torchrun --standalone --nproc_per_node=8 training_prism.py config/prism_config_m.py` |
| Medium, baseline | `torchrun --standalone --nproc_per_node=8 training_baseline.py config/base_config_m.py` |
| Large, Prism | `torchrun --standalone --nproc_per_node=8 training_prism.py config/prism_config_l.py` |
| Large, baseline | `torchrun --standalone --nproc_per_node=8 training_baseline.py config/base_config_l.py` |
 
The three training scripts are identical except for the model import on line 24. `training_GQA.py` additionally passes `n_kv_heads_per_layer`. Each script checks that `n_heads_per_layer` has exactly `n_layer` entries and stops with an error otherwise.
 
Each config file is self-contained. The run settings are at the top:
 
```python
seed = 1337                        # paper: one run each with 1337, 1234, 1120
out_dir = f"out/seed{seed}"        # checkpoints -> out/seed<seed>/<wandb_run_name>/
wandb_run_name = "prism_s"
wandb_log = False                  # set True to log to Weights & Biases
 
n_heads_per_layer = (3, 3, 6, 6, 8, 8,12,12,12,12,12,12)
```
 
The architecture and optimization hyperparameters follow below.
 
### Seeds
 
The paper trains every configuration with three seeds: `1337`, `1234` and `1120`. To run the other seeds, change `seed` in the config and rerun the same command.
 
 
### Outputs
 
Checkpoints are written to `out/seed<seed>/<wandb_run_name>/ckpt_iter_<N>.pt` (for example `out/seed1337/prism_s/`).
 
### Expected results (Table 2, mean ± std over 3 seeds)
 
| Params | Baseline val loss | Prism val loss | Throughput (8× H100) |
|---|---|---|---|
| 124M | 3.3748 ± 0.0027 | 3.3604 ± 0.0010 | 2875K tok/s  |
| 354M | 2.9944 ± 0.0015 | 2.9873 ± 0.0020 | 1025K tok/s  |
| 757M | 2.8106 ± 0.0002 | 2.8022 ± 0.0013 | 656K tok/s  |
 
---
 
## Ablations
 
### Schedule sensitivity (Appendix D, Table 5)
 
All ablations run at the Small scale with `training_prism.py` and `config/prism_config_s.py`. To run one, replace `n_heads_per_layer` in the config with the schedule below.
 
| Table 5 row | `n_heads_per_layer` | Description |
|---|---|---|
| Config-0 | `(12, 12, 12, 12, 12, 12, 8, 8, 6, 6, 3, 3)` | Regressive (inverse Prism) |
| Config-1 | `(3,) * 12` | Uniform wide |
| Config-2 | `(3, 6, 8) + (12,) * 9` | Linear-like ramp |
| Config-3 | `(6, 6, 8, 8) + (12,) * 8` | Higher h_start |
| Config-4 | `(4, 4, 8, 8) + (12,) * 8` | Higher h_start  |
| Config-5 | `(6, 6, 6, 6) + (12,) * 8` | 2-phase |
| Config-6 | `(2, 4, 6, 8) + (12,) * 8` | Linear-like ramp; d_h = 384 in layer 1 |
| Config-7 | `(3, 3, 6, 6) + (12,) * 8` | 3-phase |
| Prism | `(3, 3, 6, 6, 8, 8) + (12,) * 6` | 4-phase smooth  |
| Config-8 | `(2, 2, 4, 4, 8, 8) + (12,) * 6` | Smooth ramp; d_h = 384 in layers 1–2 |
 
 
### Grouped-Query Attention (Appendix E, Table 6)
 
All four rows run at the Small scale. The two GQA rows have their own configs, which set both the query-head schedule `n_heads_per_layer` and the KV-head schedule `n_kv_heads_per_layer`. Their hyperparameters are identical to the Small MHA configs. The query-to-KV ratio is 2 in every GQA layer, so Prism and uniform GQA have the same KV-cache size.
 
| Table 6 row | Command | `n_heads_per_layer` | `n_kv_heads_per_layer` |
|---|---|---|---|
| MHA, uniform | `training_baseline.py config/base_config_s.py` | `(12,) * 12` | – |
| MHA, Prism (4-8-12) | `training_prism.py config/prism_config_s.py` with the Config-4 schedule (see Table 5 above) | `(4, 4, 8, 8) + (12,) * 8` | – |
| GQA, uniform | `training_GQA.py config/gqa_base_config_s.py` | `(12,) * 12` | `(6,) * 12` |
| GQA + Prism (4-8-12) | `training_GQA.py config/gqa_prism_config_s.py` | `(4, 4, 8, 8) + (12,) * 8` | `(2, 2, 4, 4) + (6,) * 8` |
 
```bash
torchrun --standalone --nproc_per_node=8 training_GQA.py config/gqa_base_config_s.py
torchrun --standalone --nproc_per_node=8 training_GQA.py config/gqa_prism_config_s.py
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