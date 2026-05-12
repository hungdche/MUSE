"""Run a PoseUQ checkpoint on a sample chunk and render the teaser GIF.

The bundled chunk under
``sample_data/dumped_output/<seq>/<chunk>/`` contains only the **inputs**
the model needs (``image_feat.npy``, ``imu_feat.npy``, ``vio_poses.npy``)
plus the reference (``gt_poses.npy``) and the auxiliary streams used for
animation (``cam/*.jpg`` + ``images.json``, ``imu.npy``). This script
loads the requested checkpoint, runs a forward pass, and renders the
teaser-style 2D trajectory animation with predicted-uncertainty ellipses
overlaid.

Examples
--------
# Default: render every bundled chunk into a tmp dir as gif.
python scripts/test_ckpt.py --sample_chunk \\
    --ckpt checkpoints/uncal_flight_zed_yaw_forward_error

# Single chunk, no IMU/camera overlay, mp4 output.
python scripts/test_ckpt.py --sample_chunk \\
    --ckpt checkpoints/uncal_flight_zed_yaw_forward_error \\
    --chunk 2700 --format mp4 --no-show_camera --no-show_imu
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

PROJECT_DIR = Path(__file__).parents[1].absolute()


def _bool_flag(parser, name, default, help):
    parser.add_argument(f"--{name}", dest=name, action="store_true", help=help)
    parser.add_argument(f"--no-{name}", dest=name, action="store_false")
    parser.set_defaults(**{name: default})


def _load_chunk_inputs(chunk_dir: Path):
    """Load model inputs + plot references for a single chunk."""
    image_feat = np.load(chunk_dir / "image_feat.npy")  # (T, 256)
    imu_feat = np.load(chunk_dir / "imu_feat.npy")      # (T, 128)
    vio_poses = np.load(chunk_dir / "vio_poses.npy")    # (T, 4, 4)
    gt_poses = np.load(chunk_dir / "gt_poses.npy")      # (T, 4, 4)
    return image_feat, imu_feat, vio_poses, gt_poses


def _build_batch(image_feat, imu_feat, vio_poses, device):
    """Reproduce the keys UncertaintyDataset.__getitem__ passes to the model."""
    from muse.utils.transformation import trans_4x4_to_xyz_euler
    from muse.losses.lie_algebra import se3_log

    est_t = torch.from_numpy(vio_poses).float().to(device).unsqueeze(0)  # (1, T, 4, 4)
    pcp = trans_4x4_to_xyz_euler(est_t.squeeze(0)).float().unsqueeze(0)  # (1, T, 6)
    est_log = se3_log(est_t.squeeze(0)).float().unsqueeze(0)             # (1, T, 6)

    return {
        "image_feat": torch.from_numpy(image_feat).float().to(device).unsqueeze(0),
        "imu_feat": torch.from_numpy(imu_feat).float().to(device).unsqueeze(0),
        "pcp": pcp,
        "est_log": est_log,
        "est_poses": est_t,
    }


def _decompose_output(output_t, predict: str, output_dim: int = 6):
    """Split the model's raw output into predicted_mean (T, 6) and predicted_cov (T, 6, 6)."""
    from muse.losses.losses import compute_LDL_from_alpha

    if predict == "zero_mean":
        alpha = output_t                              # (1, T, 21)
        pred_mean = np.zeros((output_t.shape[1], 6), dtype=np.float32)
    elif predict in ("mean_only_error", "mean_only_gt"):
        alpha = None
        pred_mean = output_t.squeeze(0)[:, :6].detach().cpu().numpy()
    else:
        # error / gt: output is [mean(6) | LDL(21)]
        pred_mean = output_t.squeeze(0)[:, :6].detach().cpu().numpy()
        alpha = output_t[:, :, 6:]

    if alpha is None:
        pred_cov = np.tile(np.eye(output_dim, dtype=np.float32), (output_t.shape[1], 1, 1))
    else:
        L, D = compute_LDL_from_alpha(alpha, output_dim)
        cov = L @ D @ L.mT  # (1, T, 6, 6)
        pred_cov = cov.squeeze(0).detach().cpu().numpy().astype(np.float32)

    return pred_mean, pred_cov


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sample_chunk",
        action="store_true",
        help="Use the bundled sample chunks under sample_data/dumped_output.",
    )
    parser.add_argument(
        "--dump_dir",
        type=str,
        default=None,
        help="Directory containing dumped_output/<seq>/<chunk>/ with the per-chunk model inputs.",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to a checkpoint dir that holds model_val.pt + config.yaml.",
    )
    parser.add_argument(
        "--chunk",
        type=str,
        default=None,
        help="Render only this chunk index (e.g. 1000). Default: all chunks.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Persist animations here. Default: write to a tmp dir and auto-open.",
    )
    parser.add_argument("--format", choices=["png", "mp4", "gif"], default="gif")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument(
        "--device",
        default=None,
        help="cuda | cpu (default: cuda if available).",
    )
    _bool_flag(parser, "show_camera", True, "Overlay camera frames on the right.")
    _bool_flag(parser, "show_imu", True, "Overlay IMU traces on the right.")
    _bool_flag(parser, "plot_2d", True, "Render the 2D xy animation.")
    _bool_flag(parser, "plot_3d", False, "Render the 3D xyz animation.")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.dump_dir is not None:
        dump_root = Path(args.dump_dir).absolute()
    elif args.sample_chunk:
        dump_root = PROJECT_DIR / "sample_data"
    else:
        parser.error("provide either --sample_chunk or --dump_dir")

    dumped_output = dump_root / "dumped_output"
    if not dumped_output.is_dir():
        raise FileNotFoundError(f"Expected dumped_output/ inside {dump_root}")

    # Population-level empirical covariance (shared across all chunks).
    emp_cov_path = dump_root / "empirical_cov.npy"
    empirical_cov = np.load(emp_cov_path) if emp_cov_path.exists() else None

    # Build the model and load weights.
    ckpt_dir = Path(args.ckpt).absolute()
    model_cfg = OmegaConf.load(ckpt_dir / "config.yaml")
    predict = model_cfg["decoder"]["predict"]
    output_dim = model_cfg["decoder"]["output_dim"]

    # Modalities are not stored in the saved config; infer from ckpt-dir name.
    name = ckpt_dir.name.lower()
    modalities = ["cam", "pcp"] if "dpvo" in name else ["cam", "imu", "pcp"]

    from muse.models.uncertainty.model import UncertaintyModel

    model = UncertaintyModel(model_cfg, modalities).to(device).eval()
    model.load_state_dict(torch.load(ckpt_dir / "model_val.pt", map_location=device))
    print(f"Loaded {ckpt_dir.name} ({predict}, modalities={modalities}) on {device}")

    if args.out_dir is None:
        import tempfile
        out_dir = Path(tempfile.mkdtemp(prefix="poseuq_teaser_"))
        auto_open = True
    else:
        out_dir = Path(args.out_dir)
        auto_open = False
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Reading chunks from: {dumped_output}")
    print(f"Writing animations to: {out_dir}")

    from muse.visualization import video_generator as vg

    sequences = sorted(d for d in dumped_output.iterdir() if d.is_dir())
    rendered = 0
    for seq_dir in sequences:
        chunks = sorted(d for d in seq_dir.iterdir() if d.is_dir() and d.name.isdigit())
        if args.chunk is not None:
            chunks = [c for c in chunks if c.name == args.chunk]
        for chunk_dir in chunks:
            print(f"  {seq_dir.name}/{chunk_dir.name}", end=" ", flush=True)

            # 1. Load inputs and run the model.
            image_feat, imu_feat, vio_poses, gt_poses = _load_chunk_inputs(chunk_dir)
            batch = _build_batch(image_feat, imu_feat, vio_poses, device)
            with torch.no_grad():
                out = model(batch)
            pred_mean, pred_cov = _decompose_output(out, predict, output_dim)

            # 2. Optional overlay streams.
            cam_image_paths = None
            if args.show_camera and (chunk_dir / "images.json").exists():
                with open(chunk_dir / "images.json") as f:
                    rel_paths = json.load(f)
                cam_image_paths = [str(chunk_dir / p) for p in rel_paths]

            imu_data = None
            if args.show_imu and (chunk_dir / "imu.npy").exists():
                arr = np.load(chunk_dir / "imu.npy").reshape(-1, 6)
                imu_data = arr[~(arr == 0).all(axis=-1)]

            # 3. Render directly using the freshly computed predictions.
            res = vg.process_chunk(
                str(chunk_dir),
                output_format=args.format,
                fps=args.fps,
                plot_3d=args.plot_3d,
                plot_2d=args.plot_2d,
                cam_image_paths=cam_image_paths,
                show_camera=args.show_camera and cam_image_paths is not None,
                imu_data=imu_data,
                show_imu=args.show_imu and imu_data is not None,
                out_dir=str(out_dir),
                predicted_mean=pred_mean,
                predicted_cov=pred_cov,
                empirical_cov=empirical_cov,
            )
            rendered += 1
            print("ok" if res else "no output")

    print(f"\nDone. {rendered} chunk(s) rendered into {out_dir}/")

    if auto_open:
        import subprocess
        for p in sorted(out_dir.iterdir()):
            subprocess.Popen(
                ["xdg-open", str(p)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )


if __name__ == "__main__":
    main()
