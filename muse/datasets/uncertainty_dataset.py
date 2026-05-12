import os
from glob import glob

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.stats import multivariate_normal
from tqdm import tqdm

from .dataset_utils import (
    ListDict,
    get_poses,
    get_imus,
    get_imus_timestamps,
    get_closest_camera_idx_to_timestamp,
    interpolate_pose,
)
from muse.utils.transformation import trans_4x4_to_xyz_euler
from muse.losses.lie_algebra import se3_log
from muse.models.encoders.ronin_lstm import RoninLSTM, DEFAULT_RONIN_LSTM_CKPT_PATH

PREFIXES = ["train", "validation"]
MODALITIES = ["cam", "imu", "pcp"]
DATASETS = ["uncal_flight"]
STATIC_THRESHOLD = 0.5


def process_folder(
    dataset_path,
    chunk_size=10,
    chunk_step=10,
    modalities=MODALITIES,
    pose_type="zed",
    dataset="uncal_flight",
    use_features=False,
    cam0_dir=None,
    cam1_dir=None,
    imu_encoder=None,
    device="cuda",
):
    import muse.datasets.uncal_flight_headers as headers

    # Get estimated and ground truth poses
    est_poses, est_times_np, est_cov = get_poses(
        dataset_path, headers.POSE_OPTION_DICT[pose_type], True
    )
    gt_poses, gt_times_np, _ = get_poses(
        dataset_path, headers.POSE_OPTION_DICT["gt"], True, lab_data=True
    )

    ref_timestamps = est_times_np
    output_data = ListDict()

    camera_times_np = np.load(os.path.join(dataset_path, "imgs", "timestamps.npy"))

    if "imu" in modalities:
        imu_times_np, imu_data_np = get_imus(dataset_path, headers.IMU_HEADERS)

    def is_static(chunk):
        return (
            np.abs(np.linalg.norm(chunk[:, :3, 3], axis=1)).mean() < STATIC_THRESHOLD
        )

    for i in range(0, len(ref_timestamps) - chunk_size, chunk_step):
        ref_times_chunk = ref_timestamps[i : i + chunk_size]

        # Skip chunks that start before GT recording begins
        if ref_times_chunk[0] <= gt_times_np[0]:
            continue

        gt_pose_chunk = interpolate_pose(ref_times_chunk, gt_times_np, gt_poses, False)
        est_pose_chunk = interpolate_pose(
            ref_times_chunk, est_times_np, est_poses, False
        )
        if gt_pose_chunk is None or est_pose_chunk is None:
            continue

        # Express both gt and est relative to their respective chunk-start
        # poses; after this, gt_pose_chunk[0] = est_pose_chunk[0] = I.
        # The downstream chunk-relative residual gt @ inv(est) is then
        # invariant to the world-frame mismatch between mocap and VIO
        # (relative pose error style, cf. Zhang & Scaramuzza 2018 §IV-B).
        gt_pose_chunk  = np.linalg.inv(gt_pose_chunk[0])  @ gt_pose_chunk
        est_pose_chunk = np.linalg.inv(est_pose_chunk[0]) @ est_pose_chunk

        # Skip near-static chunks
        if is_static(gt_pose_chunk) and is_static(est_pose_chunk):
            continue

        # Skip chunks that diverge wildly from GT
        if np.linalg.norm(gt_pose_chunk[-1, :3, 3] - est_pose_chunk[-1, :3, 3]) > 3:
            continue

        feature_path = os.path.join(dataset_path, "features")

        if "imu" in modalities:
            imu_mask = imu_times_np <= ref_times_chunk[-1]
            masked_imu_data = imu_data_np[imu_mask]
            masked_imu_times = imu_times_np[imu_mask]
            imu_chunks = get_imus_timestamps(
                masked_imu_data,
                masked_imu_times,
                ref_times_chunk,
            )
            if use_features:
                assert imu_encoder is not None, (
                    "use_features=True with 'imu' modality requires an imu_encoder; "
                    "UncertaintyDataset constructs one — call this via the dataset, not directly."
                )
                with torch.no_grad():
                    imu_feature = (
                        imu_encoder(torch.from_numpy(imu_chunks).float().to(device))
                        .detach()
                        .cpu()
                        .numpy()
                    )
                output_data.add_data("imu_feat", imu_feature)
            else:
                output_data.add_data("imu", imu_chunks)

        im_mask = get_closest_camera_idx_to_timestamp(ref_times_chunk, camera_times_np)
        output_data.add_data("im_mask", im_mask)

        if "cam" in modalities:
            if use_features:
                output_data.add_data(
                    "image_feat",
                    np.load(os.path.join(feature_path, "img_feature.npy"))[im_mask],
                )
            else:
                # Resolve PNG file paths once per chunk; __getitem__ will
                # decode only the chunk_size frames it actually needs.
                d0 = cam0_dir or headers.CAMERA_HEADERS["left"]
                cam0_paths = np.array(
                    [os.path.join(dataset_path, d0, f"{int(camera_times_np[i])}.png")
                     for i in im_mask]
                )
                output_data.add_data("cam0_paths", cam0_paths)
                if cam1_dir is not None:
                    cam1_paths = np.array(
                        [os.path.join(dataset_path, cam1_dir, f"{int(camera_times_np[i])}.png")
                         for i in im_mask]
                    )
                    output_data.add_data("cam1_paths", cam1_paths)

        if est_cov is not None:
            output_data.add_data("cov", est_cov[i : i + chunk_size].copy())

        output_data.add_data("gt_poses", gt_pose_chunk)
        output_data.add_data("est_poses", est_pose_chunk)

        # uncal_flight layout: <root>/<train|validation>/<group>/<sequence>/...
        # so seq_name = path component 2 levels after train/validation.
        parts = dataset_path.split("/")
        split_idx = next(
            i for i, p in enumerate(parts) if p in ("train", "validation")
        )
        output_data.add_data("seq_name", parts[split_idx + 2])
        output_data.add_data("chunk_idx", i)

    if len(output_data.data["gt_poses"]) == 0:
        return None

    return output_data


class UncertaintyDataset(Dataset):
    def __init__(
        self,
        dataset_path: str,
        chunk_size: int = 10,
        split: str = "train",
        chunk_step: int = 10,
        device: str = "cuda",
        dataset: str = "uncal_flight",
        pose_type: str = "zed",
        modalities=MODALITIES,
        use_features: bool = False,
        seq_name: str = None,
        ronin_ckpt_path: str = None,
        cam0_dir: str = None,
        cam1_dir: str = None,
        cam_grayscale: bool = False,
    ) -> None:
        super().__init__()
        if split not in PREFIXES:
            raise KeyError(f"Invalid split type {split}. Options are {PREFIXES}")
        if dataset not in DATASETS:
            raise KeyError(f"Invalid dataset type {dataset}. Options are {DATASETS}")

        self.device = torch.device(device)
        self.modalities = modalities
        self.camera_path = os.path.join(dataset_path, "imgs")
        self.pose_type = pose_type
        self.dataset = dataset
        self.use_features = use_features
        self.seq_name = seq_name
        self.cam0_dir = cam0_dir
        self.cam1_dir = cam1_dir
        self.cam_grayscale = cam_grayscale

        # Build the IMU feature encoder once (and only when actually needed):
        # process_folder consumes precomputed features at load time via this
        # encoder, so re-creating it per folder would re-load the checkpoint
        # for every sequence. ``ronin_ckpt_path=None`` falls back to the
        # bundled checkpoint shipped with the repo.
        self._imu_encoder = None
        if "imu" in modalities and use_features:
            self._imu_encoder = (
                RoninLSTM(ronin_ckpt_path or DEFAULT_RONIN_LSTM_CKPT_PATH)
                .to(self.device)
                .eval()
            )

        self.load_data(
            dataset_path, split, chunk_size, chunk_step, modalities, dataset, use_features
        )

    def load_data(
        self, dataset_path, split, chunk_size, chunk_step, modalities, dataset, use_features
    ):
        self.data = ListDict()

        if self.seq_name is not None:
            folders = sorted(glob(os.path.join(dataset_path, split, self.seq_name)))
        else:
            # uncal_flight layout: <root>/<split>/<group>/<sequence>/
            folders = sorted(glob(os.path.join(dataset_path, split, "*", "*")))

        for folder in tqdm(folders, desc=f"Getting {split} data"):
            data = process_folder(
                folder,
                chunk_size,
                chunk_step,
                modalities=modalities,
                pose_type=self.pose_type,
                dataset=dataset,
                use_features=use_features,
                cam0_dir=self.cam0_dir,
                cam1_dir=self.cam1_dir,
                imu_encoder=self._imu_encoder,
                device=self.device,
            )
            if data is not None:
                self.data.merge(data)

        # Empirical covariance over the dataset's residuals
        gt_poses = self.data.get("gt_poses")
        est_poses = self.data.get("est_poses")
        # NOTE: chunks intentionally overlap (chunk_step << chunk_size) so the
        # empirical covariance is averaged over diverse initial poses, not
        # tied to chunk boundaries. The resulting per-sample correlation has
        # negligible effect on the variance estimate at dataset scale.
        error = torch.stack(
            [
                se3_log(
                    torch.from_numpy(gt).double()
                    @ torch.from_numpy(est).double().inverse()
                )
                for gt, est in zip(gt_poses, est_poses)
            ]
        )  # (N, chunk_size, 6)

        # Regularize: at t=0 every chunk has gt = est = I (per-chunk first-pose
        # alignment), so the per-step error sample is identically 0 and the
        # fitted cov is singular. Adding eps*I keeps later log-det / inv stable.
        zero_cov, nonzero_mean, nonzero_cov = [], [], []
        eps_I = 1e-8 * np.eye(6)
        for t in range(error.shape[1]):
            _, c0 = multivariate_normal.fit(error[:, t, :], fix_mean=[0] * 6)
            zero_cov.append(c0 + eps_I)
            mu, c = multivariate_normal.fit(error[:, t, :])
            nonzero_mean.append(mu)
            nonzero_cov.append(c + eps_I)

        self.data.add_data("emp_zero_mean_cov", np.array(zero_cov))      # (T, 6, 6)
        self.data.add_data("emp_mean", np.array(nonzero_mean))           # (T, 6)
        self.data.add_data("emp_non_zero_mean_cov", np.array(nonzero_cov))  # (T, 6, 6)

    def __len__(self):
        return len(self.data.get("gt_poses"))

    def _decode_pngs(self, paths):
        """Read PNGs to (T, H, W) gray or (T, H, W, 3) BGR uint8 array."""
        if self.cam_grayscale:
            return np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths])
        return np.stack([cv2.imread(str(p)) for p in paths])

    def _load_cam_chunk(self, idx):
        """Decode the chunk's PNGs and return (T, C, H, W) float32 on device.

        C = (1 if grayscale else 3) × (2 if stereo else 1).
        """
        a = self._decode_pngs(self.data.get("cam0_paths")[idx])
        if self.cam_grayscale:
            a = a[:, None, :, :]              # (T, 1, H, W)
        else:
            a = np.transpose(a, (0, 3, 1, 2)) # (T, 3, H, W)

        if self.cam1_dir is not None:
            b = self._decode_pngs(self.data.get("cam1_paths")[idx])
            if self.cam_grayscale:
                b = b[:, None, :, :]
            else:
                b = np.transpose(b, (0, 3, 1, 2))
            a = np.concatenate([a, b], axis=1)  # channel-stack

        return torch.from_numpy(a).float().to(self.device)

    def __getitem__(self, idx):
        out = {}
        out["im_mask"] = self.data.get("im_mask")[idx]

        if self.use_features:
            if "cam" in self.modalities:
                out["image_feat"] = torch.from_numpy(
                    self.data.get("image_feat")[idx]
                ).to(self.device)
            if "imu" in self.modalities:
                out["imu_feat"] = torch.from_numpy(
                    self.data.get("imu_feat")[idx]
                ).to(self.device)
        else:
            if "cam" in self.modalities:
                # Decode only the chunk's frames from disk.
                # Output shape is (T, C, H, W) where C ∈ {1, 2, 3, 6} depending
                # on (mono/stereo) × (gray/color).
                out["cam"] = self._load_cam_chunk(idx)
            if "imu" in self.modalities:
                out["imu"] = (
                    torch.from_numpy(self.data.get("imu")[idx])
                    .float()
                    .to(self.device)
                )

        if "pcp" in self.modalities:
            est_poses_t = torch.from_numpy(self.data.get("est_poses")[idx]).to(
                self.device
            )
            out["pcp"] = trans_4x4_to_xyz_euler(est_poses_t).float().to(self.device)

        if len(self.data.get("cov")) > 0:
            out["cov"] = torch.from_numpy(self.data.get("cov")[idx]).to(self.device)

        out["gt_poses"] = (
            torch.from_numpy(self.data.get("gt_poses")[idx]).float().to(self.device)
        )
        out["est_poses"] = (
            torch.from_numpy(self.data.get("est_poses")[idx]).float().to(self.device)
        )
        out["est_log"] = se3_log(out["est_poses"])
        out["seq_name"] = self.data.get("seq_name")[idx]
        out["chunk_idx"] = self.data.get("chunk_idx")[idx]
        out["time_idx"] = idx
        return out
