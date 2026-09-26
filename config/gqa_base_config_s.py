
seed = 1337                        # paper: one run each with 1337, 1234, 1120
out_dir = f"out/seed{seed}"        # checkpoints -> out/seed<seed>/<wandb_run_name>/
wandb_run_name = "gqa_base_s"
wandb_log = False                  # set True to log to Weights & Biases
 
# head schedule (one entry per layer)
n_heads_per_layer = (12,12,12,12,12,12,12,12,12,12,12,12)
n_kv_heads_per_layer = (6,6,6,6,6,6,6,6,6,6,6,6)    

wandb_project = "nanogpt"

dataset = "fineweb100B"

# model
block_size = 1024
n_layer = 12 # 12
n_head = 12
n_embd = 768
# n_kv_head = 6
dropout = 0.0
bias = False

# training
batch_size = 32
gradient_accumulation_steps = 8
max_iters = 11000
eval_interval = 1000
log_interval = 50
eval_iters = 100

# optimizer
learning_rate = 6e-4
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# lr schedule
warmup_iters = 200
lr_decay_iters = 11000
min_lr = 6e-5

# dtype
dtype = "bfloat16"

