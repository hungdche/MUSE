"""Dataset utilities: pose/IMU loading, timestamp alignment, and a small
list-dict helper used by the dataset class.
"""

import ast
import collections
import os
import re
from collections import namedtuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp


PoseHeaders = namedtuple("PoseHeaders", "filename trans rot cov time")


# ---------- quaternion smoothing helpers (used for mocap GT) ----------

def _lowpass_filtfilt(x, cutoff_hz, fs_hz, order=2, axis=0):
    nyq = 0.5 * fs_hz
    b, a = butter(order, cutoff_hz / nyq, btype="low")
    return filtfilt(b, a, x, axis=axis, method="gust")


def smooth_xyz_quat(t, xyz, quat, cutoff_hz=3.0, order=2, quat_format="xyzw"):
    """Low-pass filter pose translations and quaternions.

    t:    (N,) timestamps in seconds
    xyz:  (N, 3)
    quat: (N, 4) in `quat_format` ("xyzw" or "wxyz")
    Returns smoothed (xyz, quat_xyzw).
    """
    t = np.asarray(t)
    xyz = np.asarray(xyz)
    quat = np.asarray(quat)
    fs = 1.0 / np.median(np.diff(t))

    xyz_s = _lowpass_filtfilt(xyz, cutoff_hz, fs, order=order, axis=0)

    if quat_format.lower() == "wxyz":
        q_xyzw = np.column_stack([quat[:, 1:4], quat[:, 0]])
    else:
        q_xyzw = quat

    quat_s = _lowpass_filtfilt(q_xyzw, cutoff_hz, fs, order=order, axis=0)
    quat_s = quat_s / np.linalg.norm(quat_s, axis=1, keepdims=True)
    return xyz_s, quat_s


def clean_quat_xyzw(quats, glitch_deg=30):
    """Drop angle glitches in a quaternion sequence (xyzw)."""
    q = np.asarray(quats, dtype=float).copy()
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0:
            q[i] = -q[i]
        dot = np.clip(np.dot(q[i - 1], q[i]), -1.0, 1.0)
        ang = 2 * np.arccos(abs(dot))
        if ang > np.deg2rad(glitch_deg):
            q[i] = q[i - 1]
    return q


# ---------- pose / IMU loading ----------

def get_poses(dataset_path, ph: PoseHeaders, get_cov=False, lab_data=False):
    """Load a pose CSV described by `ph` into (Nx4x4, times_np, optional Nx6 cov).

    `lab_data=True` triggers quaternion glitch-cleanup + low-pass smoothing for
    mocap-style GT data.
    """
    pose_pd = pd.read_csv(os.path.join(dataset_path, ph.filename))
    positions = pose_pd[ph.trans].values
    quaternions = pose_pd[ph.rot].values
    times_np = pose_pd[ph.time].values

    if lab_data:
        quaternions = clean_quat_xyzw(quaternions, glitch_deg=10)
        positions, quaternions = smooth_xyz_quat(
            times_np * 1e-9, positions, quaternions
        )

    poses = np.tile(np.eye(4), (len(positions), 1, 1))
    poses[:, :3, 3] = positions
    poses[:, :3, :3] = R.from_quat(quaternions).as_matrix()

    if ph.cov is not None and get_cov:
        # `cov` rows are stringified arrays of length 36 (6x6 row-major).
        def _parse(s):
            if isinstance(s, np.ndarray):
                return s.tolist()
            if not isinstance(s, str):
                return s
            s = re.sub(r"^\s*array\(\s*", "", s).rstrip(")").strip()
            return ast.literal_eval(s)

        cov = np.array(
            [list(_parse(pose_pd[ph.cov].values[i])) for i in range(len(pose_pd))]
        )
        cov = cov.reshape(-1, 6, 6)
        return poses, times_np, cov

    return poses, times_np, None


def project_first_frame(poses):
    """Return poses expressed relative to the first pose."""
    return np.linalg.inv(poses[0]) @ poses


def interpolate_pose(target_time_np, pose_time_np, poses, project=False):
    """Interpolate (4x4) poses to target timestamps with quaternion SLERP."""
    interp = []
    for current_time in target_time_np:
        idx = int(np.searchsorted(pose_time_np, current_time))
        if idx >= len(pose_time_np):
            return None
        if pose_time_np[idx] == current_time:
            interp.append(poses[idx])
            continue
        if idx == 0:
            interp.append(poses[0])
            continue

        prev_pose = poses[idx - 1]
        post_pose = poses[idx]
        prev_t = pose_time_np[idx - 1]
        post_t = pose_time_np[idx]

        key_rots = R.from_matrix([prev_pose[:3, :3], post_pose[:3, :3]])
        slerp = Slerp([prev_t, post_t], key_rots)
        rot = slerp(current_time).as_matrix()

        alpha = 0
        if prev_t != post_t:
            alpha = (current_time - prev_t) / (post_t - prev_t)

        out = np.eye(4)
        out[:3, :3] = rot
        out[:3, 3] = (1.0 - alpha) * prev_pose[:3, 3] + alpha * post_pose[:3, 3]
        interp.append(out)

    if len(interp) != len(target_time_np):
        return None

    return project_first_frame(np.array(interp)) if project else np.array(interp)


def get_closest_camera_idx_to_timestamp(timestamp, img_time_np):
    return np.searchsorted(img_time_np, timestamp, side="right") - 1


def get_imus(dataset_path, imu_headers):
    """Read an IMU CSV. Returns (times, data) where data is Nx6
    (linear-acc xyz, angular-vel xyz). Each axis is gaussian-smoothed.
    """
    try:
        df = pd.read_csv(os.path.join(dataset_path, imu_headers["filename"]))
    except FileNotFoundError:
        return None
    data = df[imu_headers["la"] + imu_headers["av"]].values
    times = df[imu_headers["time"]].values
    for i in range(6):
        data[:, i] = gaussian_filter1d(data[:, i], 2)
    return times, data


def get_imus_timestamps(imu_data, imu_timestamps, ref_timestamps, num_imus_per_pose=15):
    """Sliding-window IMU sampler.

    For each ref timestamp, returns the ``num_imus_per_pose`` most-recent IMU
    samples ending at (or before) that timestamp. Output shape
    ``(T, num_imus_per_pose, 6)``.

    Padding: at the very start of a sequence fewer than K samples may be
    available; in that case the slot is **front-padded** with zeros so the
    real samples occupy the tail and the newest sample is always at index
    ``num_imus_per_pose - 1``.

    Assumes both ``imu_timestamps`` and ``ref_timestamps`` are sorted ascending.
    """
    T = len(ref_timestamps)
    K = num_imus_per_pose
    chunks = np.zeros((T, K, 6), dtype=imu_data.dtype)
    end_idx = np.searchsorted(imu_timestamps, ref_timestamps, side="right")
    for t in range(T):
        e = int(end_idx[t])
        s = max(0, e - K)
        n = e - s
        chunks[t, K - n:, :] = imu_data[s:e]
    return chunks


# ---------- helper container ----------

class ListDict:
    def __init__(self):
        self.data = collections.defaultdict(list)

    def items(self):
        return self.data.items()

    def add_data(self, key, value):
        if isinstance(value, list):
            self.data[key] = self.data[key] + value
        else:
            self.data[key].append(value)

    def merge(self, other):
        for k, v in dict(other.data).items():
            self.data[k] = self.data[k] + v

    def get(self, key):
        return self.data[key]
