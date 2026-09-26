
wandb_project = "mhc-nanogpt-48"

dataset = "fineweb100B"

# model
block_size = 1024
n_layer = 24 # 24
n_head = 16
n_embd = 1024
# n_kv_head = 8
dropout = 0.0
bias = False

# training
batch_size = 32
gradient_accumulation_steps = 8
# batch_size = 16
# gradient_accumulation_steps = 16
max_iters = 40000
eval_interval = 1000
log_interval = 50
eval_iters = 100

# optimizer
learning_rate = 3e-4
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# lr schedule
warmup_iters = 1500
lr_decay_iters = 40000
min_lr = 3e-5

# dtype
dtype = "bfloat16"

