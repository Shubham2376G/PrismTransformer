"""
Download FineWeb10B GPT-2 shards from HuggingFace.

Usage:
    python download.py
    python download.py 103
    python download.py 3

Dataset: https://huggingface.co/datasets/kjj0/fineweb100B-gpt2
"""

import os
import sys

from huggingface_hub import hf_hub_download

REPO_ID = "kjj0/fineweb100B-gpt2"
LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))


def download_shard(fname):
    local_path = os.path.join(LOCAL_DIR, fname)
    if os.path.exists(local_path):
        print(f"  {fname} already exists, skipping")
        return local_path

    print(f"  downloading {fname}...")
    hf_hub_download(
        repo_id=REPO_ID,
        filename=fname,
        repo_type="dataset",
        local_dir=LOCAL_DIR,
    )
    return local_path


def main():
    num_train_shards = 2000  # default: small smoke run
    if len(sys.argv) > 1:
        num_train_shards = int(sys.argv[1])

    print(f"Downloading FineWeb10B shards to {LOCAL_DIR}")
    print(f"  - 1 validation shard")
    print(f"  - {num_train_shards} training shards")
    print()

    # validation shard (always shard 0)
    download_shard("fineweb_val_000000.bin")

    # training shards (1-indexed)
    for i in range(1, num_train_shards + 1):
        download_shard(f"fineweb_train_{i:06d}.bin")

    print()
    print("Done!")


if __name__ == "__main__":
    main()

# import torch
# import numpy as np
# FINEWEB_MAGIC = 20240520
# FINEWEB_VERSION = 1
# HEADER_SIZE = 256  # int32 count

# def load_fineweb_shard(path):
#     """Load a FineWeb shard, validate header, return tokens as int64 tensor."""
#     header = torch.from_file(
#         str(path), shared=False, size=HEADER_SIZE, dtype=torch.int32
#     )
#     assert header[0].item() == FINEWEB_MAGIC, f"bad magic in {path}"
#     assert header[1].item() == FINEWEB_VERSION, f"bad version in {path}"
#     num_tokens = int(header[2].item())

#     # read tokens (uint16 -> convert to int64 for embedding lookup)

#     buf = np.memmap(
#         path,
#         dtype=np.uint16,
#         mode="r",
#         offset=HEADER_SIZE * 4,
#         shape=(num_tokens,),
#     )
#     tokens = torch.from_numpy(buf.astype(np.int64))

#     return tokens

# tokens = load_fineweb_shard("fineweb_train_000001.bin")

# print("First 50 tokens:")
# print(tokens[:50])

# print("Max token id:", tokens.max().item())
# print("Min token id:", tokens.min().item())
