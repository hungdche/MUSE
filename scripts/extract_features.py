"""Extract per-frame SuperPoint image features.

Modes
-----
* ``--cam0 <dir> [--cam1 <dir>]`` — generic. PNGs in each dir must be named
  ``<timestamp_ns>.png`` (sorted lexically == sorted by time when stems share
  the same digit count). Add ``--cam1`` for stereo, omit for mono. Output is
  written to ``--out``.

* ``--seq <seq_dir>`` — uncal_flight per-sequence shorthand: cam0 =
  ``<seq_dir>/rogx_zed_left``, cam1 = ``<seq_dir>/rogx_zed_right``, output =
  ``<seq_dir>/features/``.

* ``--root <dataset_root>`` — walk every uncal_flight sequence and run as if
  ``--seq`` was given for each. Handles the optional ``<regime>`` layer
  (yaw_constant / yaw_forward).

Each call writes::

    <out>/img_feature.npy   # (T, 256) float32
    <out>/timestamps.npy    # (T,)     int64 ns

Pass ``--save_preview`` to also write ``preview_cam0.png`` (and
``preview_cam1.png`` for stereo) — the grayscale tensor that was actually fed
to the encoder, denormalised back to uint8. Use it to sanity-check the
BGR→grayscale conversion.

Preprocessing
-------------
``cv2.imread`` returns BGR uint8 (or BGRA for some PNGs); we convert to
single-channel grayscale via the standard BT.601 luminance
(``cv2.cvtColor(..., COLOR_BGR2GRAY) = 0.114·B + 0.587·G + 0.299·R``), divide
by 255, and feed the resulting (B, 1, H, W) tensor to SuperPoint. This
matches the preprocessing the bundled SuperPoint v1 checkpoint was trained
with.

Reproducibility
---------------
SuperPoint is loaded with frozen weights and has no inference-time randomness.
The stereo path's 512→256 projection is initialised with an isolated seed
(``proj_seed=0`` in ``ImageEncoderSuperPoint``) so features are byte-identical
across machines as long as the encoder is constructed with the same seed.

Examples
--------
    # uncal_flight: every sequence under a dataset root
    python scripts/extract_features.py --root PATH/TO/uncal_flight

    # uncal_flight: a single sequence
    python scripts/extract_features.py --seq PATH/TO/seq_dir

    # Generic stereo (e.g. EuRoC mav0/cam0,cam1)
    python scripts/extract_features.py \\
        --cam0 PATH/TO/cam0/data --cam1 PATH/TO/cam1/data \\
        --out  PATH/TO/features --save_preview

    # Generic mono
    python scripts/extract_features.py \\
        --cam0 PATH/TO/cam0/data --out PATH/TO/features
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from muse.models.encoders.superpoint import (
    ImageEncoderSuperPoint,
    DEFAULT_SUPERPOINT_CKPT_PATH,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_gray(path: Path) -> np.ndarray:
    """Read a PNG as standard-luminance grayscale uint8 (H, W)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    # BT.601 luminance: 0.114·B + 0.587·G + 0.299·R (cv2 input is BGR).
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _read_batch(paths0, paths1, device):
    """Return (img0, img1, ts) tensors of shape (B, 1, H, W) in [0, 1].

    `paths1` may be None → mono mode; img1 is then returned as None.
    """
    g0_list, g1_list, ts = [], [], []
    for i, p0 in enumerate(paths0):
        g0 = _load_gray(p0)
        if g0 is None:
            print(f"  skip (unreadable cam0): {p0.name}")
            continue
        if paths1 is not None:
            g1 = _load_gray(paths1[i])
            if g1 is None:
                print(f"  skip (unreadable cam1): {paths1[i].name}")
                continue
            g1_list.append(g1)
        g0_list.append(g0)
        ts.append(int(p0.stem))
    if not g0_list:
        return None, None, None
    img0 = (torch.from_numpy(np.stack(g0_list)).float().unsqueeze(1) / 255.0).to(device)
    img1 = None
    if paths1 is not None:
        img1 = (torch.from_numpy(np.stack(g1_list)).float().unsqueeze(1) / 255.0).to(device)
    return img0, img1, np.asarray(ts, dtype=np.int64)


def _save_preview(out_dir: Path, paths0, paths1):
    """Dump the grayscale tensor of the first frame to disk for visual check."""
    g0 = _load_gray(paths0[0])
    if g0 is not None:
        cv2.imwrite(str(out_dir / "preview_cam0.png"), g0)
    if paths1 is not None:
        g1 = _load_gray(paths1[0])
        if g1 is not None:
            cv2.imwrite(str(out_dir / "preview_cam1.png"), g1)


def _process(cam0_dir: Path, cam1_dir: Path | None, out_dir: Path,
             encoder, device, batch_size: int, save_preview: bool) -> bool:
    """Run feature extraction for a single (cam0[, cam1]) pair."""
    paths0 = sorted(cam0_dir.glob("*.png"))
    if not paths0:
        print(f"  skip (no PNGs in {cam0_dir})")
        return False
    paths1 = None
    if cam1_dir is not None:
        paths1 = sorted(cam1_dir.glob("*.png"))
        if not paths1:
            print(f"  skip (no PNGs in {cam1_dir})")
            return False
        # Simple length-based pairing — assumes the two streams are aligned
        # frame-for-frame (true for uncal_flight bags). For datasets where
        # frames may drop independently, switch to timestamp-based pairing.
        n = min(len(paths0), len(paths1))
        paths0, paths1 = paths0[:n], paths1[:n]

    out_dir.mkdir(parents=True, exist_ok=True)
    if save_preview:
        _save_preview(out_dir, paths0, paths1)

    feats, all_ts = [], []
    desc = f"  {cam0_dir.parent.name if cam0_dir.parent != cam0_dir else cam0_dir.name}"
    for i in tqdm(range(0, len(paths0), batch_size), desc=desc):
        img0, img1, ts = _read_batch(
            paths0[i:i + batch_size],
            paths1[i:i + batch_size] if paths1 is not None else None,
            device,
        )
        if img0 is None:
            continue
        with torch.no_grad():
            f = encoder(img0, img1)
        feats.append(f.cpu().numpy())
        all_ts.append(ts)

    if not feats:
        print(f"  no features extracted for {cam0_dir}")
        return False

    feats = np.concatenate(feats, axis=0).astype(np.float32)
    all_ts = np.concatenate(all_ts, axis=0)
    np.save(out_dir / "img_feature.npy", feats)
    np.save(out_dir / "timestamps.npy", all_ts)
    print(f"  -> {out_dir}/img_feature.npy  shape={feats.shape}")
    return True


# ---------- uncal_flight layout helpers ----------

def _list_sequences(root: Path):
    """uncal_flight layout: ``<root>[/<regime>]/{train,validation}/<group>/<seq>/``.

    The optional ``<regime>`` layer (yaw_constant / yaw_forward) is auto-detected
    so the same --root works for single- and multi-regime exports.
    """
    candidates = [root] + sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else [root]
    seqs = []
    for base in candidates:
        for split in ("train", "validation"):
            split_dir = base / split
            if not split_dir.is_dir():
                continue
            seqs.extend(sorted(p for p in split_dir.glob("*/*") if p.is_dir()))
    return seqs


def _seq_paths(seq: Path):
    """uncal_flight per-sequence convention: cam0/cam1 dirs and output dir."""
    return seq / "rogx_zed_left", seq / "rogx_zed_right", seq / "features"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--root", type=str, help="uncal_flight dataset root.")
    g.add_argument("--seq",  type=str, help="uncal_flight single-sequence dir.")
    g.add_argument("--cam0", type=str, help="Generic mode: cam0 PNG dir.")
    parser.add_argument("--cam1", type=str, default=None,
                        help="Generic mode (optional): cam1 PNG dir for stereo.")
    parser.add_argument("--out",  type=str, default=None,
                        help="Output dir for img_feature.npy / timestamps.npy "
                             "(required with --cam0; ignored with --seq/--root).")

    parser.add_argument("--superpoint_ckpt", type=str, default=DEFAULT_SUPERPOINT_CKPT_PATH)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default=None, help="cuda | cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_preview", action="store_true",
                        help="Write preview_cam0.png (and preview_cam1.png) of the "
                             "first frame's grayscale to the output dir.")
    args = parser.parse_args()

    if args.cam0 is not None and args.out is None:
        parser.error("--out is required when using --cam0.")
    if args.cam1 is not None and args.cam0 is None:
        parser.error("--cam1 only makes sense with --cam0.")

    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    encoder = ImageEncoderSuperPoint(args.superpoint_ckpt).to(device).eval()

    if args.cam0 is not None:
        jobs = [(Path(args.cam0).absolute(),
                 Path(args.cam1).absolute() if args.cam1 else None,
                 Path(args.out).absolute())]
    elif args.seq is not None:
        cam0, cam1, out = _seq_paths(Path(args.seq).absolute())
        jobs = [(cam0, cam1, out)]
    else:
        seqs = _list_sequences(Path(args.root).absolute())
        if not seqs:
            print("No sequences found.")
            return
        jobs = [_seq_paths(s) for s in seqs]

    print(f"Processing {len(jobs)} job(s) on {device}")
    ok = 0
    for cam0, cam1, out in jobs:
        ok += int(_process(cam0, cam1, out, encoder, device, args.batch_size, args.save_preview))
    print(f"\nDone. {ok}/{len(jobs)} job(s) written.")


if __name__ == "__main__":
    main()
