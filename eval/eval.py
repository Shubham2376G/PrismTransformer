import subprocess

import torch


def convert_ckpt_to_pytorch_bin(ckpt_path: str, output_path: str) -> None:
    """
    Convert a training checkpoint to a Hugging Face-compatible pytorch_model.bin.

    Args:
        ckpt_path: Path to the checkpoint file (.pt).
        output_path: Path where pytorch_model.bin should be saved.  
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # HF expects the model state_dict
    state_dict = ckpt["model"]

    fixed_state_dict = {
        k.replace("._orig_mod.", "."): v
        for k, v in state_dict.items()
    }

    torch.save(fixed_state_dict, output_path)

    print(f"Saved converted model to: {output_path}")





convert_ckpt_to_pytorch_bin(
    "../out/ckpt_iter.pt",
    "../custom_model/pytorch_model.bin"
)



base_command = [
    "lm_eval",
    "--model", "hf",
    "--model_args", "pretrained=../custom_model,trust_remote_code=True",
    "--tasks", "hellaswag",
    "--device", "cuda:3",
    "--batch_size", "auto:2",
    "--output_path", "prism"
]


subprocess.run(base_command, check=True)