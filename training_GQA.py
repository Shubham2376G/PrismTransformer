"""
Train nanoGPT.

Usage:
    python train.py config/train_shakespeare_char.py
    python train.py config/train_fineweb10B.py
    torchrun --standalone --nproc_per_node=4 train.py config/train_fineweb10B.py
"""

import glob
import json
import math
import os
import time
from contextlib import nullcontext
from typing import Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from model_GQA import GPT, GPTConfig
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64
# -----------------------------------------------------------------------------
# default config values (can be overridden by config file)

wandb_run_name = "GQA"


out_dir = "out"
eval_interval = 200
log_interval = 10
eval_iters = 200
max_iters = 2000

batch_size = 64
block_size = 1024

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2
bias = False

learning_rate = 3e-4
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

warmup_iters = 4000
lr_decay_iters = 2000
min_lr = 3e-5

gradient_accumulation_steps = 1

# seed = 1337
# seed = 1234
seed = 1120

# dataset: "shakespeare_char" or "fineweb10B"
dataset = "fineweb100B"

# dtype: "float32", "bfloat16", "float16"
dtype = "bfloat16"

# torch.compile (requires PyTorch 2.0+)
compile_model = True

# wandb logging
wandb_log = True
wandb_project = "mhc-nanogpt"

wandb_log_layer_cosine = True

# DDP backend: "nccl", "gloo", etc.
# If NCCL fails, set NCCL_IB_DISABLE=1 or use backend="gloo"
backend = "nccl"

# head schedule, set by the config file (one entry per layer)
n_heads_per_layer = None
n_kv_heads_per_layer = None   # KV heads per layer (GQA)

# -----------------------------------------------------------------------------
# load config file if provided
exec(open(os.path.join(os.path.dirname(__file__), "configurator.py")).read())

assert n_heads_per_layer is not None, "config must set n_heads_per_layer"
assert len(n_heads_per_layer) == n_layer, (
    f"n_heads_per_layer has {len(n_heads_per_layer)} entries, n_layer={n_layer}")
assert n_kv_heads_per_layer is not None, "config must set n_kv_heads_per_layer (use config/gqa_*_config_s.py)"
assert len(n_kv_heads_per_layer) == n_layer, (
    f"n_kv_heads_per_layer has {len(n_kv_heads_per_layer)} entries, n_layer={n_layer}")

out_dir = os.path.join(out_dir, wandb_run_name)

wandb_variant = wandb_run_name
wandb_group = f"{dataset}-L{n_layer}-D{n_embd}-H{n_head}"
wandb_run_name = f"{dataset}-{wandb_variant}-L{n_layer}-D{n_embd}-H{n_head}-s{seed}"
wandb_job_type = wandb_variant
wandb_tags = [
    dataset,
    wandb_variant,
    f"L{n_layer}",
    f"D{n_embd}",
    f"H{n_head}",
    f"block={block_size}",
    f"dtype={dtype}",
    f"lr={learning_rate:g}",
    f"wd={weight_decay:g}",
    f"seed={seed}",
]


# -----------------------------------------------------------------------------
# DDP setup

ddp = int(os.environ.get("RANK", -1)) != -1

if ddp:
    ddp_rank = int(os.environ["RANK"])
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", ddp_local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend=backend, device_id=device)
    dist.barrier()
    master_process = ddp_rank == 0
    seed_offset = ddp_rank
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
    ddp_rank = 0
    device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(seed + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = (
    device.type
    if isinstance(device, torch.device)
    else ("cuda" if "cuda" in device else "cpu")
)

# -----------------------------------------------------------------------------
# AMP setup

ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]

if device_type == "cpu":
    ctx = nullcontext()
    scaler = None
else:
    ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    # GradScaler only needed for float16 (not bf16)
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == "float16"))

# -----------------------------------------------------------------------------
# Data loading

data_dir = "fineweb100bt"

if dataset == "fineweb100B":
    # FineWeb10B: pretokenized GPT-2 shards
    # Format: 256 x int32 header, then uint16 tokens
    # Header: [0]=magic(20240520), [1]=version(1), [2]=num_tokens

    FINEWEB_MAGIC = 20240520
    FINEWEB_VERSION = 1
    HEADER_SIZE = 256  # int32 count

    def load_fineweb_shard(path):
        """Load a FineWeb shard, validate header, return tokens as int64 tensor."""
        header = torch.from_file(
            str(path), shared=False, size=HEADER_SIZE, dtype=torch.int32
        )
        assert header[0].item() == FINEWEB_MAGIC, f"bad magic in {path}"
        assert header[1].item() == FINEWEB_VERSION, f"bad version in {path}"
        num_tokens = int(header[2].item())

        # read tokens (uint16 -> convert to int64 for embedding lookup)

        buf = np.memmap(
            path,
            dtype=np.uint16,
            mode="r",
            offset=HEADER_SIZE * 4,
            shape=(num_tokens,),
        )
        tokens = torch.from_numpy(buf.astype(np.int64))

        return tokens

    # find shards
    train_shards = sorted(glob.glob(os.path.join(data_dir, "fineweb_train_*.bin")))
    val_shards = sorted(glob.glob(os.path.join(data_dir, "fineweb_val_*.bin")))

    assert len(train_shards) > 0, f"no train shards found in {data_dir}"
    assert len(val_shards) > 0, f"no val shards found in {data_dir}"

    if master_process:
        print(f"Found {len(train_shards)} train shards, {len(val_shards)} val shards")

    # load all shards into memory (for simplicity; ~200MB per shard)
    # for large-scale, would stream shards instead

    def distribute_shards(shards, rank, world_size):
        """Distribute shards across GPUs in round-robin fashion."""
        return [shards[i] for i in range(len(shards)) if i % world_size == rank]

    # Get this process's shard assignment
    if ddp:
        train_shards_local = distribute_shards(train_shards, ddp_rank, ddp_world_size)
        val_shards_local = distribute_shards(val_shards, ddp_rank, ddp_world_size)
    else:
        train_shards_local = train_shards
        val_shards_local = val_shards

    if master_process:
        print(f"Rank {ddp_rank}: {len(train_shards_local)} train shards, {len(val_shards_local)} val shards")

    # Shard streaming state
    current_train_shard_idx = 0
    current_val_shard_idx = 0
    train_data = None
    val_data = None
    train_data_pos = 0
    val_data_pos = 0

    def load_next_shard(shard_list, current_idx, split_name):
        """Load the next shard in rotation."""
        if len(shard_list) == 0:
            return None, current_idx
        idx = current_idx % len(shard_list)
        data = load_fineweb_shard(shard_list[idx])
        if master_process:
            print(f"Loaded {split_name} shard {idx+1}/{len(shard_list)}: {len(data):,} tokens")
        return data, (current_idx + 1) % len(shard_list)

    # Load initial shards
    train_data, current_train_shard_idx = load_next_shard(
        train_shards_local, current_train_shard_idx, "train"
    )
    val_data, current_val_shard_idx = load_next_shard(
        val_shards_local, current_val_shard_idx, "val"
    )

    vocab_size = 50304  # GPT-2 vocab size rounded up for efficiency

    # train_data = torch.cat([load_fineweb_shard(s) for s in train_shards])
    # val_data = torch.cat([load_fineweb_shard(s) for s in val_shards])

    # if master_process:
    #     print(f"Train tokens: {len(train_data):,}, Val tokens: {len(val_data):,}")

    # vocab_size = 50304  # GPT-2 vocab size rounded up for efficiency


# -----------------------------------------------------------------------------
# Batch sampling (simple random contiguous windows)


def get_batch(split):
    global train_data, val_data, train_data_pos, val_data_pos
    global current_train_shard_idx, current_val_shard_idx

    if split == "train":
        data = train_data
        pos = train_data_pos
    else:
        data = val_data
        pos = val_data_pos

    sequence_length = 1024
    # Check if we need to load next shard
    required = batch_size * sequence_length + 1
    if len(data) < required:
        raise RuntimeError("Shard too small for one batch")

    if pos + batch_size * sequence_length + 1 > len(data):
        if split == "train":
            train_data, current_train_shard_idx = load_next_shard(
                train_shards_local, current_train_shard_idx, "train"
            )
            train_data_pos = 0
            data = train_data
            pos = 0
        else:
            val_data, current_val_shard_idx = load_next_shard(
                val_shards_local, current_val_shard_idx, "val"
            )
            val_data_pos = 0
            data = val_data
            pos = 0

    # Get batch
    x = data[pos:pos + batch_size * sequence_length].view(batch_size, sequence_length)
    y = data[pos + 1:pos + batch_size * sequence_length + 1].view(batch_size, sequence_length)

    # Update position
    if split == "train":
        train_data_pos = pos + batch_size * sequence_length
    else:
        val_data_pos = pos + batch_size * sequence_length

    return x.to(device), y.to(device)


# -----------------------------------------------------------------------------
# Model setup

model_config = GPTConfig(
    block_size=block_size,
    vocab_size=vocab_size,
    n_layer=n_layer,
    n_head=n_head,
    n_embd=n_embd,
    dropout=dropout,
    bias=bias,
    n_heads_per_layer=tuple(n_heads_per_layer),
    n_kv_heads_per_layer=tuple(n_kv_heads_per_layer),
)

model = GPT(model_config)
model.to(device)

if compile_model:
    print("Compiling model...")
    for i, block in enumerate(model.transformer.h):
        model.transformer.h[i] = torch.compile(
            block,
            dynamic=False,
            fullgraph=True
        )
    print("Compiled all blocks.")

if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

raw_model = model.module if ddp else model  # now wraps already-compiled blocks

optimizer = raw_model.configure_optimizers(
    weight_decay=weight_decay,
    learning_rate=learning_rate,
    betas=(beta1, beta2),
    device_type=device_type,
)

# -----------------------------------------------------------------------------
# Learning rate schedule


def get_lr(it):
    # linear warmup
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # cosine decay
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def forward_with_layer_cosine(x, y):
    sims = []
    prev = [None]
    handles = []

    def hook(_, __, output):
        out = output.detach()
        if prev[0] is not None:
            prev_flat = prev[0].reshape(-1, prev[0].shape[-1])
            out_flat = out.reshape(-1, out.shape[-1])
            sim = F.cosine_similarity(prev_flat, out_flat, dim=-1).mean()
            sims.append(sim)
        prev[0] = out

    for block in raw_model.transformer.h:
        handles.append(block.register_forward_hook(hook))

    with ctx:
        _, loss = model(x, y)

    for handle in handles:
        handle.remove()

    sims = [s.item() for s in sims]
    return loss, sims


# -----------------------------------------------------------------------------
# Evaluation


@torch.no_grad()
def estimate_loss():
    out = {}
    layer_cosine = None
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            if (
                layer_cosine is None
                and wandb_log
                and wandb_log_layer_cosine
                and split == "train"
                and k == 0
            ):
                loss, layer_cosine = forward_with_layer_cosine(x, y)
            else:
                with ctx:
                    _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out, layer_cosine


# -----------------------------------------------------------------------------
# Training loop

iter_num = 0
best_val_loss = 1e9

tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
if master_process:
    print(f"Training on {device}, dtype={dtype}, DDP={ddp}")
    print(f"  tokens per iteration: {tokens_per_iter:,}")
    if ddp:
        print(
            f"  world_size={ddp_world_size}, grad_accum_steps={gradient_accumulation_steps}"
        )
    print(f"  model params: {sum(p.numel() for p in raw_model.parameters()):,}")
    print()
    total_params = sum(p.numel() for p in raw_model.parameters())
    trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)


if wandb_log and master_process:
    import wandb

    wandb.init(
        project=wandb_project,
        name=wandb_run_name,
        group=wandb_group,
        job_type=wandb_job_type,
        tags=wandb_tags,
        config={
            "dataset": dataset,
            "n_layer": n_layer,
            "n_head": n_head,
            "n_embd": n_embd,
            "batch_size": batch_size,
            "block_size": block_size,
            "learning_rate": learning_rate,
            "max_iters": max_iters,
            "dtype": dtype,
            "world_size": ddp_world_size,
            "tokens_per_iter": tokens_per_iter,
            "wandb_log_layer_cosine": wandb_log_layer_cosine,
            "total_params": total_params,
            "trainable_params": trainable_params,
        },
    )


start_time = time.time()

while iter_num <= max_iters:
    lr = get_lr(iter_num)
    for param_group in optimizer.param_groups:
        lr_scale = param_group.get("lr_scale", 1.0)
        param_group["lr"] = lr * lr_scale

    # evaluation
    if iter_num % eval_interval == 0 and master_process:
        losses, layer_cosine = estimate_loss()
        print(
            f"iter {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
        )
        if wandb_log:
            eval_log = {
                "val/loss": losses["val"],
                "train/loss_eval": losses["train"],
                "perf/elapsed_s": time.time() - start_time,
                "tokens/seen": iter_num * tokens_per_iter,
            }
            wandb.log(eval_log, step=iter_num)
            if wandb_log_layer_cosine and layer_cosine is not None:
                layer_table = wandb.Table(columns=["layer", "cosine"])
                for idx, value in enumerate(layer_cosine):
                    layer_table.add_data(idx, value)
                wandb.log({"layers/cosine": layer_table}, step=iter_num)
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            os.makedirs(out_dir, exist_ok=True)
            checkpoint = {
                "model": raw_model.state_dict(),
                "config": model_config.__dict__,
                "iter_num": iter_num,
                "best_val_loss": best_val_loss,
            }
            torch.save(checkpoint, os.path.join(out_dir, f"ckpt_iter_{iter_num}.pt"))


    # ------------------ Training step with timing ------------------
    if device_type == "cuda":
        torch.cuda.synchronize()  # sync before timing
    t0 = time.time()

    # zero gradients
    optimizer.zero_grad(set_to_none=True)

    # gradient accumulation
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            # only sync gradients on last micro step
            model.require_backward_grad_sync = (
                micro_step == gradient_accumulation_steps - 1
            )

        x, y = get_batch("train")
        with ctx:
            _, loss = model(x, y)
            loss = loss / gradient_accumulation_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

    # gradient clipping
    grad_norm = None
    if grad_clip != 0.0:
        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)

    # optimizer step
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    if device_type == "cuda":
        torch.cuda.synchronize()  # sync after all GPU work
    dt = time.time() - t0

    # compute throughput
    tokens_this_iter = tokens_per_iter
    tokens_per_sec = tokens_this_iter / dt

    # logging
    if iter_num % log_interval == 0 and master_process:
        loss_item = loss.item() * gradient_accumulation_steps
        print(
            f"iter {iter_num}: loss {loss_item:.4f}, lr {lr:.2e}, "
            f"time {dt*1000:.0f}ms, tok/s {tokens_per_sec:.0f}"
        )
        if wandb_log:
            log_dict = {
                "train/loss": loss_item,
                "train/lr": lr,
                "perf/tok_per_sec": tokens_per_sec,
                "perf/iter_time_ms": dt*1000,
                "perf/elapsed_s": time.time() - start_time,
                "tokens/seen": iter_num * tokens_per_iter,
            }
            if grad_norm is not None:
                log_dict["train/grad_norm"] = grad_norm.item()
            if device_type == "cuda":
                log_dict["perf/max_mem_allocated_mb"] = torch.cuda.max_memory_allocated() / 1e6
                log_dict["perf/max_mem_reserved_mb"] = torch.cuda.max_memory_reserved() / 1e6
            wandb.log(log_dict, step=iter_num)
            if device_type == "cuda":
                torch.cuda.reset_peak_memory_stats()


    iter_num += 1

# -----------------------------------------------------------------------------
# Cleanup

if wandb_log and master_process:
    wandb.finish()

if ddp:
    dist.destroy_process_group()