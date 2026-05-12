"""Convert one ROS1 .bag from the UnCal-Flight dataset into the per-sequence
layout consumed by ``muse.datasets.uncertainty_dataset.UncertaintyDataset`` and
``scripts/extract_features.py``.

Output layout::

    <out>[/<regime>]/<split>/<group>/<seq>/
    ├── rogx_zed_imu.csv
    ├── rogx_zed_vo_pose.csv
    ├── rogx_mocap_pose.csv
    ├── rogx_zed_left/<ts_ns>.png
    ├── rogx_zed_right/<ts_ns>.png
    └── imgs/timestamps.npy

``<group>`` defaults to the trajectory token from the bag stem
(``2dComplex_2_dark_clear`` -> ``2dComplex``); ``<seq>`` to the full stem.
``<regime>`` (yaw_constant / yaw_forward) is inserted only if you pass
``--regime``. CSV column names match ``muse/datasets/uncal_flight_headers.py``.
``%time`` is integer nanoseconds from ``header.stamp`` so PNG filenames and CSV
times share one clock.

Topic names below are wired for UnCal-Flight bags; for other datasets
(EuRoC, KITTI, ...) edit the five ``*_TOPIC`` constants and ``decode_image``
as needed.

After conversion run ``scripts/extract_features.py --seq <seq_path>`` to
produce ``features/img_feature.npy``.

Example
-------
    pip install rosbags
    python scripts/bag_to_dataset.py \\
        --bag /path/to/UnCal-Flight-Dataset/bags/yaw_constant/2dComplex/2dComplex_2_dark_clear.bag \\
        --out /tmp/uncal_flight --split validation --regime yaw_constant
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation as Rs
from tqdm import tqdm

BODY_GT_YAML = (
    Path(__file__).resolve().parents[1]
    / "UnCal-Flight-Dataset/config/body-gt.yaml"
)

IMU_TOPIC = "/rogx2/zed2i/zed_node/imu/data_raw"
VIO_TOPIC = "/rogx2/zed2i/zed_node/pose_with_covariance"
MOCAP_TOPIC = "/rogx2/mavros/mocap/pose"
LEFT_TOPIC = "/rogx2/zed2i/zed_node/left/image_rect_color"
RIGHT_TOPIC = "/rogx2/zed2i/zed_node/right/image_rect_color"

IMU_COLS = [
    "%time",
    "field.linear_acceleration.x", "field.linear_acceleration.y", "field.linear_acceleration.z",
    "field.angular_velocity.x",    "field.angular_velocity.y",    "field.angular_velocity.z",
]
VIO_COLS = (
    ["%time"]
    + [f"field.pose.pose.position.{a}" for a in "xyz"]
    + [f"field.pose.pose.orientation.{a}" for a in "xyzw"]
    + [f"field.pose.covariance{i}" for i in range(36)]
)
MOCAP_COLS = (
    ["%time"]
    + [f"field.pose.position.{a}" for a in "xyz"]
    + [f"field.pose.orientation.{a}" for a in "xyzw"]
)

REGIMES = ("yaw_constant", "yaw_forward")


def stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def decode_image(msg) -> np.ndarray:
    """Return an HxWx3 BGR uint8 frame from a sensor_msgs/Image."""
    h, w = int(msg.height), int(msg.width)
    enc = msg.encoding
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc == "bgra8":
        return buf.reshape(h, w, 4)[:, :, :3]
    if enc == "rgba8":
        return buf.reshape(h, w, 4)[:, :, [2, 1, 0]]
    if enc == "bgr8":
        return buf.reshape(h, w, 3)
    if enc == "rgb8":
        return buf.reshape(h, w, 3)[:, :, ::-1]
    if enc == "mono8":
        return cv2.cvtColor(buf.reshape(h, w), cv2.COLOR_GRAY2BGR)
    raise ValueError(f"unsupported image encoding: {enc!r}")


def derive_names(bag_path: Path) -> tuple[str, str]:
    stem = bag_path.stem
    group = stem.split("_", 1)[0]
    return group, stem


def align_vio_rows(vio_rows: list, T_body_gt: np.ndarray) -> list:
    """Right-multiply each VIO pose by T_body_gt so the published frame is the
    mocap-marker frame in the same vio-world (z-up). Covariance kept as-is."""
    rows = np.asarray(vio_rows, dtype=float)
    times = rows[:, 0:1]
    pos = rows[:, 1:4]
    quat = rows[:, 4:8]
    cov = rows[:, 8:]

    R_pose = Rs.from_quat(quat).as_matrix()                     # (N,3,3)
    T_pose = np.tile(np.eye(4), (len(rows), 1, 1))
    T_pose[:, :3, :3] = R_pose
    T_pose[:, :3, 3] = pos
    T_aligned = T_pose @ T_body_gt[None]                        # (N,4,4)

    pos_a = T_aligned[:, :3, 3]
    quat_a = Rs.from_matrix(T_aligned[:, :3, :3]).as_quat()
    return np.concatenate([times, pos_a, quat_a, cov], axis=1).tolist()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--bag", type=Path, required=True)
    p.add_argument(
        "--out", type=Path, required=True,
        help="Dataset root; final path = <out>[/<regime>]/<split>/<group>/<seq>/",
    )
    p.add_argument("--split", choices=["train", "validation"], default="train")
    p.add_argument(
        "--regime", choices=REGIMES, default=None,
        help="Optional yaw regime layer inserted as <out>/<regime>/<split>/...",
    )
    p.add_argument("--group", default=None)
    p.add_argument("--seq", default=None)
    p.add_argument("--jobs", type=int, default=4, help="PNG-write workers")
    args = p.parse_args()

    group, seq = derive_names(args.bag)
    if args.group: group = args.group
    if args.seq:   seq = args.seq

    parts = [args.out]
    if args.regime is not None:
        parts.append(args.regime)
    parts.extend([args.split, group, seq])
    seq_dir = Path(*parts)

    left_dir = seq_dir / "rogx_zed_left"
    right_dir = seq_dir / "rogx_zed_right"
    imgs_dir = seq_dir / "imgs"
    for d in (left_dir, right_dir, imgs_dir):
        d.mkdir(parents=True, exist_ok=True)
    print(f"writing to {seq_dir}")

    typestore = get_typestore(Stores.ROS1_NOETIC)

    imu_rows: list[list[float]] = []
    vio_rows: list[list[float]] = []
    mocap_rows: list[list[float]] = []
    left_times: list[int] = []
    png_jobs: list[tuple[Path, np.ndarray]] = []

    with Reader(args.bag) as reader:
        wanted = {IMU_TOPIC, VIO_TOPIC, MOCAP_TOPIC, LEFT_TOPIC, RIGHT_TOPIC}
        connections = [c for c in reader.connections if c.topic in wanted]
        total = sum(c.msgcount for c in connections)
        for conn, _, raw in tqdm(reader.messages(connections=connections), total=total, desc="reading"):
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            t_ns = stamp_ns(msg.header.stamp)

            if conn.topic == IMU_TOPIC:
                la, av = msg.linear_acceleration, msg.angular_velocity
                imu_rows.append([t_ns, la.x, la.y, la.z, av.x, av.y, av.z])
            elif conn.topic == VIO_TOPIC:
                pos = msg.pose.pose.position
                ori = msg.pose.pose.orientation
                vio_rows.append(
                    [t_ns, pos.x, pos.y, pos.z, ori.x, ori.y, ori.z, ori.w]
                    + list(map(float, msg.pose.covariance))
                )
            elif conn.topic == MOCAP_TOPIC:
                pos, ori = msg.pose.position, msg.pose.orientation
                mocap_rows.append([t_ns, pos.x, pos.y, pos.z, ori.x, ori.y, ori.z, ori.w])
            elif conn.topic in (LEFT_TOPIC, RIGHT_TOPIC):
                img = decode_image(msg)
                out_dir = left_dir if conn.topic == LEFT_TOPIC else right_dir
                png_jobs.append((out_dir / f"{t_ns}.png", img))
                if conn.topic == LEFT_TOPIC:
                    left_times.append(t_ns)

    pd.DataFrame(imu_rows, columns=IMU_COLS).to_csv(seq_dir / "rogx_zed_imu.csv", index=False)
    pd.DataFrame(vio_rows, columns=VIO_COLS).to_csv(seq_dir / "rogx_zed_vo_pose.csv", index=False)
    pd.DataFrame(mocap_rows, columns=MOCAP_COLS).to_csv(seq_dir / "rogx_mocap_pose.csv", index=False)

    if vio_rows:
        T_body_gt = np.asarray(yaml.safe_load(BODY_GT_YAML.read_text())["T_body_gt"], float)
        aligned_rows = align_vio_rows(vio_rows, T_body_gt)
        pd.DataFrame(aligned_rows, columns=VIO_COLS).to_csv(
            seq_dir / "rogx_zed_vo_pose_aligned.csv", index=False
        )
    np.save(imgs_dir / "timestamps.npy", np.asarray(left_times, dtype=np.int64))

    def _write(job):
        path, img = job
        cv2.imwrite(str(path), img)

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        list(tqdm(ex.map(_write, png_jobs), total=len(png_jobs), desc="writing PNGs"))

    print(
        f"done.\n  imu rows  = {len(imu_rows)}\n  vio rows  = {len(vio_rows)}\n"
        f"  mocap rows= {len(mocap_rows)}\n  left PNGs = {len(left_times)}\n"
        f"  right PNGs= {len(png_jobs) - len(left_times)}\n"
        f"next: python scripts/extract_features.py --seq {seq_dir}"
    )


if __name__ == "__main__":
    main()
