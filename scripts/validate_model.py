"""Validate a trained UncertaintyModel checkpoint and dump per-chunk arrays.

Usage:
    python scripts/validate_model.py \
        --config configs/uncal_flight.yaml \
        --weights path/to/checkpoint_dir/   # contains model_val.pt
        --out path/to/dump_dir/             # optional, defaults to checkpoint_dir
"""

import argparse
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from muse.trainers.uncertainty_trainer import UncertaintyTrainer, set_seed


def save_per_chunk(data_dict, output_dir):
    dumped_dir = os.path.join(output_dir, "dumped_output")
    os.makedirs(dumped_dir, exist_ok=True)
    for i in range(len(data_dict["seq_name"])):
        seq_name = data_dict["seq_name"][i]
        chunk_idx = str(data_dict["chunk_idx"][i])
        chunk_dir = os.path.join(dumped_dir, seq_name, chunk_idx)
        os.makedirs(chunk_dir, exist_ok=True)
        for key, value in data_dict.items():
            if key in ("seq_name", "chunk_idx"):
                continue
            np.save(os.path.join(chunk_dir, f"{key}.npy"), value[i])


def main():
    parser = argparse.ArgumentParser(
        description="Validate a model and save per-chunk outputs."
    )
    parser.add_argument(
        "--config", required=True, help="Path to YAML config."
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="Directory containing model_val.pt OR direct path to a .pt file.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory for dumped arrays. Defaults to the weights directory.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this validation script.")

    weights_path = (
        args.weights
        if args.weights.endswith(".pt")
        else os.path.join(args.weights, "model_val.pt")
    )
    output_dir = args.out if args.out is not None else os.path.dirname(weights_path)
    os.makedirs(output_dir, exist_ok=True)

    cfg = OmegaConf.load(args.config)
    cfg["train"]["pretrained_path"] = weights_path
    cfg["train"]["test_only"] = False
    cfg["wandb"]["enable"] = False

    trainer = UncertaintyTrainer(cfg)
    val_loss, data_dict = trainer.validate(epoch_id=0)
    save_per_chunk(data_dict, output_dir)
    print(f"Val loss: {val_loss:.6f}")
    print(f"#chunks dumped: {len(data_dict['seq_name'])}")
    print(f"Wrote per-chunk arrays under: {os.path.join(output_dir, 'dumped_output')}")


if __name__ == "__main__":
    main()
