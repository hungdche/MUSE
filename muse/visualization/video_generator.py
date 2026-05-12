import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.animation as animation
import cv2
import json


# Ensure project imports work


from muse.losses.lie_algebra import se3_exp
from muse.metrics.metrics import (
    compute_batch_rmse,
    compute_batch_geodesic_loss,
    compute_nll,
)
from muse.losses.losses import compute_LDL_from_alpha

CHI2_1SIGMA_2D = 2.2957489289
TOTAL_NUM = 0

# IMU plotting configuration
IMU_FS_HZ = 200.0
IMU_X_MAX_SEC = 100 / 30


def load_npy(path):
    if not os.path.exists(path):
        return None
    return np.load(path, allow_pickle=True)


def ellipsoid_points(mean, cov, n_theta=20, n_phi=10):
    """Return points on an ellipsoid defined by mean + covariance."""
    # Eigen-decomposition
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, a_min=0.0, a_max=None)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    radii = np.sqrt(vals) * 0.25

    # Sphere grid
    theta = np.linspace(0, 2 * np.pi, n_theta)
    phi = np.linspace(0, np.pi, n_phi)
    x = np.outer(np.cos(theta), np.sin(phi))
    y = np.outer(np.sin(theta), np.sin(phi))
    z = np.outer(np.ones_like(theta), np.cos(phi))
    sphere = np.stack((x, y, z), axis=-1)  # (n_theta, n_phi, 3)

    # Transform to ellipsoid
    ellipsoid = sphere @ (vecs * radii) + mean
    return ellipsoid


def plot_uncertainty_tube(ax, means, covs, n_theta=30, alpha=0.2, color="cyan"):
    """Draw continuous translucent tube from means+covariances."""
    N = len(means)
    rings = []

    # Build rings around each mean
    for i in range(N):
        ell = ellipsoid_points(means[i], covs[i], n_theta=n_theta, n_phi=10)
        ring = ell[:, ell.shape[1] // 2, :]  # equator slice
        rings.append(ring)

    # Connect consecutive rings into quads
    verts = []
    for i in range(N - 1):
        for j in range(n_theta - 1):
            quad = [rings[i][j], rings[i][j + 1], rings[i + 1][j + 1], rings[i + 1][j]]
            verts.append(quad)

    poly = Poly3DCollection(verts, alpha=alpha, facecolor=color, edgecolor="none")
    ax.add_collection3d(poly)


def ensure_4x4(poses):
    poses = np.asarray(poses)
    if poses.ndim == 3 and poses.shape[-2:] == (4, 4):
        return poses
    raise ValueError(f"Expected poses shape (T, 4, 4), got {poses.shape}")


def to_torch_tensor(x):
    return torch.from_numpy(np.asarray(x)).float()


def compute_corrected_poses(vio_poses_np, mean_twist_np):
    # vio_poses_np: (T, 4, 4), mean_twist_np: (T, 6)
    B = 1
    T = vio_poses_np.shape[0]
    mean_twist = to_torch_tensor(mean_twist_np).view(-1, 6)  # (T,6)
    corr = se3_exp(mean_twist).view(B, T, 4, 4)  # (1,T,4,4)
    vio_poses = to_torch_tensor(vio_poses_np).view(B, T, 4, 4)
    poses_after = corr @ vio_poses
    return poses_after.squeeze(0).cpu().numpy()  # (T,4,4)


def alpha_to_cov_matrices(alpha_np, output_dim=6):
    # alpha_np: (T, P) where P parametrizes LDL
    alpha = to_torch_tensor(alpha_np).unsqueeze(0)  # (1,T,P)
    L, D = compute_LDL_from_alpha(alpha, output_dim)
    covs = (L @ D @ L.mT).squeeze(0)  # (T,6,6)
    return covs.cpu().numpy()


def plot_trajectory_xyz(
    gt,
    vio,
    corr,
    covs_xy_after=None,
    covs_xy_empirical=None,
    save_path=None,
    title=None,
):

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=85, azim=80)  # change azim to rotate horizontally

    covs_xy_after = covs_xy_after[:, :3, :3]
    corr_xy = corr[:, :3, 3]

    # Tube of uncertainty
    plot_uncertainty_tube(
        ax, corr_xy, covs_xy_after, n_theta=40, alpha=0.1, color="cyan"
    )

    if gt is not None:
        gt_xy = gt[:, :3, 3]
        plt.plot(
            gt_xy[:, 0],
            gt_xy[:, 1],
            gt_xy[:, 2],
            label="Ground Truth",
            marker="x",
            markersize=0.5,
            linewidth=2,
        )
    if vio is not None:
        vio_xy = vio[:, :2, 3]
        plt.plot(
            vio_xy[:, 0],
            vio_xy[:, 1],
            label="Estimated",
            marker="^",
            markersize=0.5,
            linewidth=2,
        )
    if corr is not None:
        plt.plot(
            corr_xy[:, 0],
            corr_xy[:, 1],
            corr_xy[:, 2],
            label="Corrected",
            marker="o",
            markersize=0.5,
            linewidth=2,
        )

    ax.grid(False)
    ax.axis("off")  # This removes both axes and ticks

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def animate_trajectory_xyz(
    gt,
    vio,
    corr,
    covs_xy_after=None,
    covs_xy_empirical=None,
    save_path=None,
    title=None,
    fps=30,
    duration=None,
    cam_image_paths=None,
    show_camera=False,
    imu_data=None,
    show_imu=False,
):
    """Create animated 3D trajectory plot with optional camera/IMU overlays"""
    if (
        (show_camera and cam_image_paths is not None and len(cam_image_paths) > 0)
        and show_imu
        and (imu_data is not None)
    ):
        fig = plt.figure(figsize=(16, 9))
        gs = fig.add_gridspec(
            4,
            2,
            width_ratios=[2.0, 1.5],
            height_ratios=[1.2, 0.25, 0.25, 0.4],
            hspace=1,
        )
        ax = fig.add_subplot(gs[:, 0], projection="3d")
        ax_cam = fig.add_subplot(gs[0, 1])
        ax_cam.set_title("Camera")
        ax_cam.axis("off")
        ax_imu_la = fig.add_subplot(gs[1, 1])
        ax_imu_av = fig.add_subplot(gs[2, 1])
        ax_cov_trace = fig.add_subplot(gs[3, 1], sharex=ax_imu_la)
        cam_artist = None
    elif show_camera and cam_image_paths is not None and len(cam_image_paths) > 0:
        fig = plt.figure(figsize=((16, 9)))
        gs = fig.add_gridspec(
            3, 2, width_ratios=[2.0, 1.5], height_ratios=[1.2, 0.3, 0.3]
        )
        ax = fig.add_subplot(gs[:, 0], projection="3d")
        ax_cam = fig.add_subplot(gs[0, 1])
        ax_cam.set_title("Camera")
        ax_cam.axis("off")
        ax_imu_la = None
        ax_imu_av = None
        ax_cov_trace = None
        cam_artist = None
    elif show_imu and (imu_data is not None):
        fig = plt.figure(figsize=((16, 9)))
        gs = fig.add_gridspec(
            4, 2, width_ratios=[2.0, 1.5], height_ratios=[1.2, 0.25, 0.25, 0.25]
        )
        ax = fig.add_subplot(gs[:, 0], projection="3d")
        ax_cam = None
        ax_imu_la = fig.add_subplot(gs[1, 1])
        ax_imu_av = fig.add_subplot(gs[2, 1])
        ax_cov_trace = fig.add_subplot(gs[3, 1], sharex=ax_imu_la)
        cam_artist = None
    else:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax_cam = None
        ax_imu_la = None
        ax_imu_av = None
        ax_cov_trace = None
        cam_artist = None

    # Prepare data
    if covs_xy_after is not None:
        covs_xy_after = covs_xy_after[:, :3, :3]

    if corr is not None:
        corr_xy = corr[:, :3, 3]

    # Determine animation length
    max_length = 0
    if gt is not None:
        gt_xy = gt[:, :3, 3]
        max_length = max(max_length, len(gt_xy))
    if vio is not None:
        vio_xy = vio[:, :3, 3]
        max_length = max(max_length, len(vio_xy))
    if corr is not None:
        max_length = max(max_length, len(corr_xy))
    if show_camera and cam_image_paths is not None:
        max_length = max(max_length, len(cam_image_paths))
    if show_imu and (imu_data is not None):
        if np.asarray(imu_data).ndim == 3:
            max_length = max(max_length, np.asarray(imu_data).shape[0])
        else:
            max_length = max(max_length, np.asarray(imu_data).shape[0])

    # Initialize empty lines
    lines = {}
    if gt is not None:
        (lines["gt"],) = ax.plot(
            [],
            [],
            [],
            label="Ground Truth",
            marker="x",
            markersize=0.5,
            linewidth=2,
            color="blue",
        )
    if vio is not None:
        (lines["vio"],) = ax.plot(
            [],
            [],
            [],
            label="Estimated",
            marker="^",
            markersize=0.5,
            linewidth=2,
            color="black",
        )
    if corr is not None:
        (lines["corr"],) = ax.plot(
            [],
            [],
            [],
            label="Corrected",
            marker="o",
            markersize=0.5,
            linewidth=2,
            color="red",
        )
    # Initialize uncertainty tube collection
    uncertainty_tube = None

    # Initialize IMU lines
    imu_lines_la = []
    imu_lines_av = []
    imu_x_la = None
    imu_x_av = None
    if (
        show_imu
        and (imu_data is not None)
        and (ax_imu_la is not None)
        and (ax_imu_av is not None)
    ):
        imu_arr = np.asarray(imu_data)
        if imu_arr.ndim == 3:
            # [T, M, D] expected, use first 3 for la and next 3 for av
            M = imu_arr.shape[1]
            imu_x_la = np.linspace(0, IMU_X_MAX_SEC, M)
            imu_x_av = np.linspace(0, IMU_X_MAX_SEC, M)
            for c in range(min(3, imu_arr.shape[2])):
                (line_la,) = ax_imu_la.plot([], [], label=f"la{c}")
                imu_lines_la.append(line_la)
            for c in range(min(3, imu_arr.shape[2] - 3)):
                (line_av,) = ax_imu_av.plot([], [], label=f"av{c}")
                imu_lines_av.append(line_av)
            # Set limits based on global stats
            try:
                la_all = imu_arr[:, :, :3].reshape(-1, 3)
                av_all = imu_arr[:, :, 3:6].reshape(-1, 3)
                la_min, la_max = np.percentile(la_all, 1), np.percentile(la_all, 99)
                av_min, av_max = np.percentile(av_all, 1), np.percentile(av_all, 99)
            except Exception:
                la_min, la_max = -5.0, 5.0
                av_min, av_max = -5.0, 5.0
            ax_imu_la.set_title("IMU Linear Acceleration")
            ax_imu_la.set_xlim(0, IMU_X_MAX_SEC)
            ax_imu_la.set_ylim(-2.5, 12.5)
            ax_imu_la.set_xlabel("Time step [s]", fontsize=10)
            ax_imu_la.set_ylabel("Acc data [m/s^2]", fontsize=10)
            ax_imu_la.grid(True, linestyle=":", color="gray")
            ax_imu_av.set_title("IMU Angular Velocity")
            ax_imu_av.set_xlim(0, IMU_X_MAX_SEC)
            ax_imu_av.set_ylim(-0.5, 0.5)
            ax_imu_av.set_xlabel("Time step [s]", fontsize=10)
            ax_imu_av.set_ylabel("Gyro data [rad/s]", fontsize=10)
            ax_imu_av.grid(True, linestyle=":", color="gray")
            ax_imu_la.legend(loc="upper right", fontsize=8)
            ax_imu_av.legend(loc="upper right", fontsize=8)
        elif imu_arr.ndim == 2:
            # [T, D] time history; show up-to-frame history on fixed 0–IMU_X_MAX_SEC axis
            N = imu_arr.shape[0]
            imu_x_la = np.linspace(0, IMU_X_MAX_SEC, N)
            imu_x_av = np.linspace(0, IMU_X_MAX_SEC, N)
            for c in range(min(3, imu_arr.shape[1])):
                (line_la,) = ax_imu_la.plot([], [], label=f"la{c}")
                imu_lines_la.append(line_la)
            for c in range(min(3, max(0, imu_arr.shape[1] - 3))):
                (line_av,) = ax_imu_av.plot([], [], label=f"av{c}")
                imu_lines_av.append(line_av)
            try:
                la_all = imu_arr[:, :3]
                av_all = imu_arr[:, 3:6]
                la_min, la_max = np.percentile(la_all, 1), np.percentile(la_all, 99)
                av_min, av_max = np.percentile(av_all, 1), np.percentile(av_all, 99)
            except Exception:
                la_min, la_max = -5.0, 5.0
                av_min, av_max = -5.0, 5.0
            ax_imu_la.set_title("IMU Linear Accel")
            ax_imu_la.set_xlim(0, IMU_X_MAX_SEC)
            ax_imu_la.set_ylim(-2.5, 12.5)
            ax_imu_la.set_xlabel("Time step [s]", fontsize=10)
            ax_imu_la.set_ylabel("Acc data [m/s^2]", fontsize=10)
            ax_imu_la.grid(True, linestyle=":", color="gray")
            ax_imu_av.set_title("IMU Angular Vel")
            ax_imu_av.set_xlim(0, IMU_X_MAX_SEC)
            ax_imu_av.set_ylim(-0.5, 0.5)
            ax_imu_av.set_xlabel("Time step [s]", fontsize=10)
            ax_imu_av.set_ylabel("Gyro data [rad/s]", fontsize=10)
            ax_imu_av.grid(True, linestyle=":", color="gray")
            ax_imu_la.legend(loc="upper right", fontsize=8)
            ax_imu_av.legend(loc="upper right", fontsize=8)

    # Initialize covariance trace subplot and lines (3D: use 3x3 position cov)
    cov_trace_lines = {}
    cov_trace_x = None
    cov_traces_after_full = None
    cov_traces_emp_full = None
    if show_imu and (imu_data is not None) and (ax_cov_trace is not None):
        try:
            if covs_xy_after is not None:
                cov_after = np.asarray(covs_xy_after)
                cov_traces_after_full = np.trace(cov_after, axis1=1, axis2=2)
            if covs_xy_empirical is not None:
                cov_emp = np.asarray(covs_xy_empirical)
                if cov_emp.ndim == 3 and cov_emp.shape[-2] >= 3:
                    cov_emp_pos = cov_emp[:, :3, :3]
                else:
                    cov_emp_pos = cov_emp
                cov_traces_emp_full = np.trace(cov_emp_pos, axis1=1, axis2=2)
            trace_len = max(
                len(cov_traces_after_full) if cov_traces_after_full is not None else 0,
                len(cov_traces_emp_full) if cov_traces_emp_full is not None else 0,
            )
            cov_trace_x = (
                np.linspace(0, IMU_X_MAX_SEC, trace_len) if trace_len > 0 else None
            )
            if cov_trace_x is not None:
                all_traces = []
                if cov_traces_after_full is not None:
                    all_traces.append(cov_traces_after_full)
                if cov_traces_emp_full is not None:
                    all_traces.append(cov_traces_emp_full)
                all_traces = np.concatenate(all_traces) if all_traces else None
                if all_traces is not None and all_traces.size > 0:
                    ymin = np.percentile(all_traces, 1)
                    ymax = np.percentile(all_traces, 99)
                else:
                    ymin, ymax = 0.0, 1.0
                ax_cov_trace.set_title("Trace of covariance")
                ax_cov_trace.set_xlim(0, IMU_X_MAX_SEC)
                ax_cov_trace.set_ylim(0, 0.22)
                ax_cov_trace.set_xlabel("Time step [s]", fontsize=10)
                ax_cov_trace.set_ylabel("Trace", fontsize=10)
                ax_cov_trace.grid(True, linestyle=":", color="gray")
                if cov_traces_after_full is not None:
                    (cov_trace_lines["after"],) = ax_cov_trace.plot(
                        [], [], label="MUSE (Ours)", color="red"
                    )
                if cov_traces_emp_full is not None:
                    (cov_trace_lines["empirical"],) = ax_cov_trace.plot(
                        [], [], label="Empirical", color="black"
                    )
                if cov_trace_lines:
                    ax_cov_trace.legend(loc="upper right", fontsize=8)
        except Exception:
            ax_cov_trace = None

    # Set axis limits based on all data
    all_x, all_y, all_z = [], [], []
    if gt is not None:
        all_x.extend(gt[:, 0, 3])
        all_y.extend(gt[:, 1, 3])
        all_z.extend(gt[:, 2, 3])
    if vio is not None:
        all_x.extend(vio[:, 0, 3])
        all_y.extend(vio[:, 1, 3])
        all_z.extend(vio[:, 2, 3])
    if corr is not None:
        all_x.extend(corr[:, 0, 3])
        all_y.extend(corr[:, 1, 3])
        all_z.extend(corr[:, 2, 3])

    if all_x:
        ax.set_xlim(min(all_x), max(all_x))
        ax.set_ylim(min(all_y), max(all_y))
        ax.set_zlim(min(all_z), max(all_z))

    def animate(frame):
        # Update each trajectory up to current frame
        if gt is not None and frame < len(gt_xy):
            lines["gt"].set_data_3d(
                gt_xy[: frame + 1, 0], gt_xy[: frame + 1, 1], gt_xy[: frame + 1, 2]
            )

        if vio is not None and frame < len(vio_xy):
            lines["vio"].set_data_3d(
                vio_xy[: frame + 1, 0], vio_xy[: frame + 1, 1], vio_xy[: frame + 1, 2]
            )

        if corr is not None and frame < len(corr_xy):
            lines["corr"].set_data_3d(
                corr_xy[: frame + 1, 0],
                corr_xy[: frame + 1, 1],
                corr_xy[: frame + 1, 2],
            )

            # Update uncertainty tube up to current frame
            if covs_xy_after is not None and frame > 0:
                nonlocal uncertainty_tube
                if uncertainty_tube is not None:
                    uncertainty_tube.remove()

                if frame < len(corr_xy) and frame < len(covs_xy_after):
                    plot_uncertainty_tube(
                        ax,
                        corr_xy[: frame + 1],
                        covs_xy_after[: frame + 1],
                        n_theta=20,
                        alpha=0.2,
                        color="cyan",
                    )
                    if ax.collections:
                        uncertainty_tube = ax.collections[-1]

        # Update IMU plots
        if (
            show_imu
            and (imu_data is not None)
            and (ax_imu_la is not None)
            and (ax_imu_av is not None)
        ):
            imu_arr = np.asarray(imu_data)
            if imu_arr.ndim == 3 and frame < imu_arr.shape[0]:
                upto = frame + 1
                M = imu_arr.shape[1]
                la = (
                    imu_arr[:upto, :, :3].reshape(upto * M, 3)
                    if imu_arr.shape[2] >= 3
                    else None
                )
                av = (
                    imu_arr[:upto, :, 3:6].reshape(upto * M, 3)
                    if imu_arr.shape[2] >= 6
                    else None
                )
                time_max = IMU_X_MAX_SEC * (upto / imu_arr.shape[0])
                t_concat = np.linspace(0, time_max, upto * M)
                if la is not None:
                    for c, line in enumerate(imu_lines_la):
                        if c < la.shape[1]:
                            line.set_data(t_concat, la[:, c])
                if av is not None:
                    for c, line in enumerate(imu_lines_av):
                        if c < av.shape[1]:
                            line.set_data(t_concat, av[:, c])
            elif imu_arr.ndim == 2:
                upto = min(int((frame + 1) * (200 / 30)), imu_arr.shape[0])
                la = imu_arr[:upto, :3]
                av = imu_arr[:upto, 3:6]
                time_max = IMU_X_MAX_SEC * (upto / imu_arr.shape[0])
                t_upto = np.linspace(0, time_max, upto)
                for c, line in enumerate(imu_lines_la):
                    line.set_data(t_upto, la[:, c])
                for c, line in enumerate(imu_lines_av):
                    line.set_data(t_upto, av[:, c])

        # Update covariance trace plot
        if ax_cov_trace is not None and cov_trace_x is not None:
            upto = frame + 1
            if "after" in cov_trace_lines and cov_traces_after_full is not None:
                n = min(upto, len(cov_traces_after_full))
                y = np.full(len(cov_trace_x), np.nan, dtype=float)
                y[:n] = cov_traces_after_full[:n]
                cov_trace_lines["after"].set_data(cov_trace_x, y)
            if "empirical" in cov_trace_lines and cov_traces_emp_full is not None:
                n = min(upto, len(cov_traces_emp_full))
                y = np.full(len(cov_trace_x), np.nan, dtype=float)
                y[:n] = cov_traces_emp_full[:n]
                cov_trace_lines["empirical"].set_data(cov_trace_x, y)

        # Update camera frame
        if show_camera and ax_cam is not None and cam_image_paths is not None:
            if frame < len(cam_image_paths):
                img_path = cam_image_paths[frame]
                img_bgr = cv2.imread(img_path)
                if img_bgr is not None:
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    nonlocal cam_artist
                    if cam_artist is None:
                        cam_artist = ax_cam.imshow(img_rgb)
                        ax_cam.axis("off")
                    else:
                        cam_artist.set_data(img_rgb)

        artists = list(lines.values())
        if cam_artist is not None:
            artists.append(cam_artist)
        artists.extend(imu_lines_la)
        artists.extend(imu_lines_av)
        artists.extend(list(cov_trace_lines.values()))
        return artists

    # Create animation
    anim = FuncAnimation(
        fig, animate, frames=max_length, interval=1000 // fps, blit=False, repeat=True
    )

    # Add legend
    if covs_xy_after is not None:
        from matplotlib.patches import Patch

        handles, labels = ax.get_legend_handles_labels()
        proxy_handles = [Patch(facecolor="cyan", alpha=0.2, edgecolor="none")]
        proxy_labels = ["Uncertainty Tube (1σ)"]
        ax.legend(handles + proxy_handles, labels + proxy_labels)
    else:
        ax.legend()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if save_path.endswith(".gif"):
            anim.save(save_path, writer=PillowWriter(fps=fps))
        else:
            anim.save(save_path, writer="ffmpeg", fps=fps)

    plt.close()
    return anim


def plot_trajectory_xy(
    gt,
    vio,
    corr,
    covs_xy_after=None,
    covs_xy_empirical=None,
    save_path=None,
    title=None,
    ddice_poses=None,
    ddice_cov=None,
    dpc_poses=None,
    dice_cov=None,
):
    plt.figure(figsize=(8, 8))

    # Draw predicted (after-correction) covariance on corrected trajectory
    vio_xy = vio[:, :2, 3]
    if covs_xy_after is not None:
        stride = max(1, len(corr) // 50)
        # 2-sigma
        corr_xy = corr[:, :2, 3]
        ax = plt.gca()
        for t in range(0, len(vio_xy), stride):
            cov_2x2 = covs_xy_after[t]
            try:
                eigvals, eigvecs = np.linalg.eigh(cov_2x2)
            except np.linalg.LinAlgError:
                continue
            eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
            idx = np.argsort(eigvals)[::-1]
            eigvals = eigvals[idx]
            eigvecs = eigvecs[:, idx]
            width = 2 * np.sqrt(CHI2_1SIGMA_2D * eigvals[0])
            height = 2 * np.sqrt(CHI2_1SIGMA_2D * eigvals[1])
            angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
            e = Ellipse(
                xy=(vio_xy[t, 0], vio_xy[t, 1]),
                width=width,
                height=height,
                angle=angle,
                edgecolor="red",
                facecolor="none",
                alpha=0.25,
                linewidth=1.0,
            )
            ax.add_patch(e)

    # vio_xy = vio[:, :2, 3]
    # Draw empirical (before-correction) covariance on estimated trajectory
    if vio is not None and covs_xy_empirical is not None:
        stride = max(1, len(vio) // 50)

        vio_xy = vio[:, :2, 3]
        ax = plt.gca()
        for t in range(0, len(vio_xy), stride):
            cov_2x2 = covs_xy_empirical[t]
            try:
                eigvals, eigvecs = np.linalg.eigh(cov_2x2)
            except np.linalg.LinAlgError:
                continue
            eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
            idx = np.argsort(eigvals)[::-1]
            eigvals = eigvals[idx]
            eigvecs = eigvecs[:, idx]
            width = 2 * np.sqrt(CHI2_1SIGMA_2D * eigvals[0])
            height = 2 * np.sqrt(CHI2_1SIGMA_2D * eigvals[1])
            angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
            e = Ellipse(
                xy=(vio_xy[t, 0], vio_xy[t, 1]),
                width=width,
                height=height,
                angle=angle,
                edgecolor="black",
                facecolor="none",
                alpha=0.4,
                linewidth=1.0,
            )
            ax.add_patch(e)

    if ddice_cov is not None:
        # stride = max(1, len(vio) // 50)
        # scale = 2.0
        # ddice_xy = ddice_poses[:, :2, 3]
        ax = plt.gca()
        for t in range(0, len(vio_xy), stride):
            cov_2x2 = ddice_cov[t]
            try:
                eigvals, eigvecs = np.linalg.eigh(cov_2x2)
            except np.linalg.LinAlgError:
                continue
            eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
            idx = np.argsort(eigvals)[::-1]
            eigvals = eigvals[idx]
            eigvecs = eigvecs[:, idx]
            width = 2 * np.sqrt(CHI2_1SIGMA_2D * eigvals[0])
            height = 2 * np.sqrt(CHI2_1SIGMA_2D * eigvals[1])
            angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
            e = Ellipse(
                xy=(vio_xy[t, 0], vio_xy[t, 1]),
                width=width,
                height=height,
                angle=angle,
                edgecolor="green",
                facecolor="none",
                alpha=0.25,
                linewidth=1.0,
            )
            ax.add_patch(e)

    if dice_cov is not None:
        # stride = max(1, len(ddice_poses) // 50)
        # scale = 2.0
        # ddice_xy = ddice_poses[:, :2, 3]
        ax = plt.gca()
        for t in range(0, len(vio_xy), stride):
            cov_2x2 = dice_cov[t]
            try:
                eigvals, eigvecs = np.linalg.eigh(cov_2x2)
            except np.linalg.LinAlgError:
                continue
            eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
            idx = np.argsort(eigvals)[::-1]
            eigvals = eigvals[idx]
            eigvecs = eigvecs[:, idx]
            width = scale * np.sqrt(eigvals[0])
            height = scale * np.sqrt(eigvals[1])
            angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
            e = Ellipse(
                xy=(vio_xy[t, 0], vio_xy[t, 1]),
                width=width,
                height=height,
                angle=angle,
                edgecolor="magenta",
                facecolor="none",
                alpha=0.25,
                linewidth=1.0,
            )
            ax.add_patch(e)

    if gt is not None:
        gt_xy = gt[:, :2, 3]
        plt.plot(
            gt_xy[:, 0],
            gt_xy[:, 1],
            label="Ground Truth",
            marker="*",
            markersize=0.5,
            color="blue",
        )
    if vio is not None:
        vio_xy = vio[:, :2, 3]
        plt.plot(
            vio_xy[:, 0],
            vio_xy[:, 1],
            label="VIO Output",
            marker="*",
            markersize=0.5,
            color="black",
            linestyle="--",
        )
    # if ddice_poses is not None:
    #     ddice_xy = ddice_poses[:, :2, 3]
    #     plt.plot(
    #         ddice_xy[:, 0], ddice_xy[:, 1], label="D-DICE Corrected Poses", marker="*", markersize=0.5, color="green"
    #     )
    # if dpc_poses is not None:
    #     dpc_xy = dpc_poses[:, :2, 3]
    #     plt.plot(
    #         dpc_xy[:, 0], dpc_xy[:, 1], label="DPC-Net", marker="*", markersize=0.5
    #     )
    # if corr is not None:
    #     corr_xy = corr[:, :2, 3]
    #     plt.plot(
    #         corr_xy[:, 0], corr_xy[:, 1], label="Ours Corrected Poses", marker="*", markersize=0.5, color="red"
    #     )

    plt.xlabel("X")
    plt.ylabel("Y")
    # Legend with proxy patches for covariance types
    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()
    proxy_handles = []
    proxy_labels = []
    if covs_xy_after is not None:
        proxy_handles.append(
            Patch(facecolor="none", edgecolor="red", linewidth=1.0, alpha=0.5)
        )
        proxy_labels.append("Ours covariance (1σ)")
    if covs_xy_empirical is not None:
        proxy_handles.append(
            Patch(facecolor="none", edgecolor="blue", linewidth=1.0, alpha=0.4)
        )
        proxy_labels.append("Empirical covariance (1σ)")
    if ddice_cov is not None:
        proxy_handles.append(
            Patch(facecolor="none", edgecolor="green", linewidth=1.0, alpha=0.4)
        )
        proxy_labels.append("D-DICE covariance (1σ)")
    if dice_cov is not None:
        proxy_handles.append(
            Patch(facecolor="none", edgecolor="magenta", linewidth=1.0, alpha=0.4)
        )
        proxy_labels.append("DICE covariance (1σ)")
    plt.legend(handles + proxy_handles, labels + proxy_labels)
    plt.axis("equal")
    plt.grid(True, linestyle=":", color="gray")  # dotted grid
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def animate_trajectory_xy(
    gt,
    vio,
    corr,
    covs_xy_after=None,
    covs_xy_empirical=None,
    save_path=None,
    title=None,
    fps=15,
    ddice_poses=None,
    ddice_cov=None,
    dpc_poses=None,
    dice_cov=None,
    cam_image_paths=None,
    show_camera=False,
    imu_data=None,
    show_imu=False,
):
    """Create animated 2D trajectory plot with uncertainty ellipses, optional camera/IMU overlays, and covariance trace."""
    if (
        (show_camera and cam_image_paths is not None and len(cam_image_paths) > 0)
        and show_imu
        and (imu_data is not None)
    ):
        fig = plt.figure(figsize=((16, 9)))
        gs = fig.add_gridspec(
            4,
            2,
            width_ratios=[2.0, 1.5],
            height_ratios=[1.2, 0.25, 0.25, 0.4],
            hspace=0.5,
        )
        ax = fig.add_subplot(gs[:, 0])
        ax_cam = fig.add_subplot(gs[0, 1])
        ax_cam.set_title("Camera")
        ax_cam.axis("off")
        ax_imu_la = fig.add_subplot(gs[1, 1])
        ax_imu_av = fig.add_subplot(gs[2, 1], sharex=ax_imu_la)
        ax_cov_trace = fig.add_subplot(gs[3, 1], sharex=ax_imu_la)
        cam_artist = None
    elif show_camera and cam_image_paths is not None and len(cam_image_paths) > 0:
        fig = plt.figure(figsize=((16, 9)))
        gs = fig.add_gridspec(
            3, 2, width_ratios=[2.0, 1.5], height_ratios=[1.2, 0.3, 0.3]
        )
        ax = fig.add_subplot(gs[:, 0])
        ax_cam = fig.add_subplot(gs[0, 1])
        ax_cam.set_title("Camera")
        ax_cam.axis("off")
        cam_artist = None
        ax_imu_la = None
        ax_imu_av = None
        ax_cov_trace = None
    elif show_imu and (imu_data is not None):
        fig = plt.figure(figsize=((16, 9)))
        gs = fig.add_gridspec(
            4, 2, width_ratios=[2.0, 1.5], height_ratios=[1.2, 0.3, 0.3, 0.2]
        )
        ax = fig.add_subplot(gs[:, 0])
        ax_cam = None
        ax_imu_la = fig.add_subplot(gs[1, 1])
        ax_imu_av = fig.add_subplot(gs[2, 1])
        ax_cov_trace = fig.add_subplot(gs[3, 1], sharex=ax_imu_la)
        cam_artist = None
    else:
        fig, ax = plt.subplots(figsize=((16, 9)))
        ax_cam = None
        cam_artist = None
        ax_imu_la = None
        ax_imu_av = None
        ax_cov_trace = None

    # Determine animation length
    max_length = 0
    if gt is not None:
        max_length = max(max_length, len(gt))
    if vio is not None:
        max_length = max(max_length, len(vio))
    if corr is not None:
        max_length = max(max_length, len(corr))
    if show_camera and cam_image_paths is not None:
        max_length = max(max_length, len(cam_image_paths))
    # if show_imu and (imu_data is not None):
    #     if np.asarray(imu_data).ndim == 3:
    #         max_length = max(max_length, np.asarray(imu_data).shape[0])
    #     else:
    #         max_length = max(max_length, np.asarray(imu_data).shape[0])
    # Initialize empty lines
    lines = {}
    if gt is not None:
        (lines["gt"],) = ax.plot(
            [], [], label="Ground Truth", marker="*", markersize=0.5, color="blue"
        )
    if vio is not None:
        (lines["vio"],) = ax.plot(
            [],
            [],
            label="VIO Output",
            marker="*",
            markersize=0.5,
            color="black",
            linestyle="--",
        )
    if corr is not None:
        (lines["corr"],) = ax.plot(
            [], [], label="Corrected", marker="*", markersize=0.5, color="red"
        )

    # Initialize ellipse collections for uncertainty visualization
    ellipses = {"after": [], "empirical": [], "ddice": [], "dice": []}

    # Initialize IMU lines
    imu_lines_la = []
    imu_lines_av = []
    imu_x_la = None
    imu_x_av = None
    if (
        show_imu
        and (imu_data is not None)
        and (ax_imu_la is not None)
        and (ax_imu_av is not None)
    ):
        imu_arr = np.asarray(imu_data)
        if imu_arr.ndim == 3:
            M = imu_arr.shape[1]
            imu_x_la = np.linspace(0, IMU_X_MAX_SEC, M)
            imu_x_av = np.linspace(0, IMU_X_MAX_SEC, M)
            for c in range(min(3, imu_arr.shape[2])):
                (line_la,) = ax_imu_la.plot([], [], label=f"la{c}")
                imu_lines_la.append(line_la)
            for c in range(min(3, imu_arr.shape[2] - 3)):
                (line_av,) = ax_imu_av.plot([], [], label=f"av{c}")
                imu_lines_av.append(line_av)
            try:
                la_all = imu_arr[:, :, :3].reshape(-1, 3)
                av_all = imu_arr[:, :, 3:6].reshape(-1, 3)
                la_min, la_max = np.percentile(la_all, 1), np.percentile(la_all, 99)
                av_min, av_max = np.percentile(av_all, 1), np.percentile(av_all, 99)
            except Exception:
                la_min, la_max = -5.0, 5.0
                av_min, av_max = -5.0, 5.0
            ax_imu_la.set_title("IMU Linear Acceleration")
            ax_imu_la.set_xlim(0, IMU_X_MAX_SEC)
            ax_imu_la.set_ylim(-2.5, 12.5)
            ax_imu_la.set_xlabel("Time step [s]", fontsize=10)
            ax_imu_la.set_ylabel("Acc data [m/s^2]", fontsize=10)
            ax_imu_la.grid(True, linestyle=":", color="gray")
            ax_imu_av.set_title("IMU Angular Velocity")
            ax_imu_av.set_xlim(0, IMU_X_MAX_SEC)
            ax_imu_av.set_ylim(-0.5, 0.5)
            ax_imu_av.set_xlabel("Time step [s]", fontsize=10)
            ax_imu_av.set_ylabel("Gyro data [rad/s]", fontsize=10)
            ax_imu_av.grid(True, linestyle=":", color="gray")
            ax_imu_la.legend(loc="upper right", fontsize=8)
            ax_imu_av.legend(loc="upper right", fontsize=8)
        elif imu_arr.ndim == 2:
            N = imu_arr.shape[0]
            imu_x_la = np.linspace(0, IMU_X_MAX_SEC, N)
            imu_x_av = np.linspace(0, IMU_X_MAX_SEC, N)
            for c in range(min(3, imu_arr.shape[1])):
                (line_la,) = ax_imu_la.plot([], [], label=f"la{c}")
                imu_lines_la.append(line_la)
            for c in range(min(3, max(0, imu_arr.shape[1] - 3))):
                (line_av,) = ax_imu_av.plot([], [], label=f"av{c}")
                imu_lines_av.append(line_av)
            try:
                la_all = imu_arr[:, :3]
                av_all = imu_arr[:, 3:6]
                la_min, la_max = np.percentile(la_all, 1), np.percentile(la_all, 99)
                av_min, av_max = np.percentile(av_all, 1), np.percentile(av_all, 99)
            except Exception:
                la_min, la_max = -5.0, 5.0
                av_min, av_max = -5.0, 5.0
            ax_imu_la.set_title("IMU Linear Accel")
            ax_imu_la.set_xlim(0, IMU_X_MAX_SEC)
            ax_imu_la.set_ylim(-2.5, 12.5)
            ax_imu_la.set_xlabel("Time step [s]", fontsize=10)
            ax_imu_la.set_ylabel("Acc data [m/s^2]", fontsize=10)
            ax_imu_la.grid(True, linestyle=":", color="gray")
            ax_imu_av.set_title("IMU Angular Vel")
            ax_imu_av.set_xlim(0, IMU_X_MAX_SEC)
            ax_imu_av.set_ylim(-0.5, 0.5)
            ax_imu_av.set_xlabel("Time step [s]", fontsize=10)
            ax_imu_av.set_ylabel("Gyro data [rad/s]", fontsize=10)
            ax_imu_av.grid(True, linestyle=":", color="gray")
            ax_imu_la.legend(loc="upper right", fontsize=8)
            ax_imu_av.legend(loc="upper right", fontsize=8)

    # Initialize covariance trace subplot and lines (2D: use 2x2 position cov)
    cov_trace_lines = {}
    cov_trace_x = None
    cov_traces_after_full = None
    cov_traces_emp_full = None
    if show_imu and (imu_data is not None) and (ax_cov_trace is not None):
        try:
            if covs_xy_after is not None:
                cov_after = np.asarray(covs_xy_after)
                if cov_after.ndim == 3 and cov_after.shape[-2] >= 2:
                    cov_after_pos = cov_after[:, :2, :2]
                else:
                    cov_after_pos = cov_after
                cov_traces_after_full = np.trace(cov_after_pos, axis1=1, axis2=2)
            if covs_xy_empirical is not None:
                cov_emp = np.asarray(covs_xy_empirical)
                if cov_emp.ndim == 3 and cov_emp.shape[-2] >= 2:
                    cov_emp_pos = cov_emp[:, :2, :2]
                else:
                    cov_emp_pos = cov_emp
                cov_traces_emp_full = np.trace(cov_emp_pos, axis1=1, axis2=2)
            trace_len = max(
                len(cov_traces_after_full) if cov_traces_after_full is not None else 0,
                len(cov_traces_emp_full) if cov_traces_emp_full is not None else 0,
            )
            cov_trace_x = (
                np.linspace(0, IMU_X_MAX_SEC, trace_len) if trace_len > 0 else None
            )
            if cov_trace_x is not None:
                all_traces = []
                if cov_traces_after_full is not None:
                    all_traces.append(cov_traces_after_full)
                if cov_traces_emp_full is not None:
                    all_traces.append(cov_traces_emp_full)
                all_traces = np.concatenate(all_traces) if all_traces else None
                if all_traces is not None and all_traces.size > 0:
                    ymin = np.percentile(all_traces, 1)
                    ymax = np.percentile(all_traces, 99)
                else:
                    ymin, ymax = 0.0, 1.0
                ax_cov_trace.set_title("Trace of covariance")
                ax_cov_trace.set_xlim(0, IMU_X_MAX_SEC)
                ax_cov_trace.set_ylim(0, 0.22)
                ax_cov_trace.set_xlabel("Time step [s]", fontsize=10)
                ax_cov_trace.set_ylabel("Trace", fontsize=10)
                ax_cov_trace.grid(True, linestyle=":", color="gray")
                if cov_traces_after_full is not None:
                    (cov_trace_lines["after"],) = ax_cov_trace.plot(
                        [], [], label="MUSE (Ours)", color="red"
                    )
                if cov_traces_emp_full is not None:
                    (cov_trace_lines["empirical"],) = ax_cov_trace.plot(
                        [], [], label="Empirical", color="black"
                    )
                if cov_trace_lines:
                    ax_cov_trace.legend(loc="upper right", fontsize=8)
        except Exception:
            ax_cov_trace = None

    # Set axis properties
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")

    x_all = []
    y_all = []
    if gt is not None:
        x_all.extend(gt[:, 0, 3])
        y_all.extend(gt[:, 1, 3])
    if vio is not None:
        x_all.extend(vio[:, 0, 3])
        y_all.extend(vio[:, 1, 3])
    if corr is not None:
        x_all.extend(corr[:, 0, 3])
        y_all.extend(corr[:, 1, 3])
    ax.set_xlim(-1, 2)
    ax.set_ylim(-2, 1)

    # ax.axis("equal")
    ax.grid(True, linestyle=":", color="gray")

    # # Set axis limits based on all data
    # all_x, all_y = [], []
    # if gt is not None:
    #     all_x.extend(gt[:, 0, 3])
    #     all_y.extend(gt[:, 1, 3])
    # if vio is not None:
    #     all_x.extend(vio[:, 0, 3])
    #     all_y.extend(vio[:, 1, 3])
    # if corr is not None:
    #     all_x.extend(corr[:, 0, 3])
    #     all_y.extend(corr[:, 1, 3])
    # if all_x:
    #     # ax.set_xlim(min(all_x), max(all_x))
    #     # ax.set_ylim(min(all_y), max(all_y))

    def animate(frame):
        # Clear previous ellipses
        for ellipse_list in ellipses.values():
            for ellipse in ellipse_list:
                ellipse.remove()
            ellipse_list.clear()

        # Update trajectories up to current frame
        if gt is not None and frame < len(gt):
            gt_xy = gt[:, :2, 3]
            lines["gt"].set_data(gt_xy[: frame + 1, 0], gt_xy[: frame + 1, 1])

        if vio is not None and frame < len(vio):
            vio_xy = vio[:, :2, 3]
            lines["vio"].set_data(vio_xy[: frame + 1, 0], vio_xy[: frame + 1, 1])

        if corr is not None and frame < len(corr):
            corr_xy = corr[:, :2, 3]
            lines["corr"].set_data(corr_xy[: frame + 1, 0], corr_xy[: frame + 1, 1])

        # for zero-mean
        # if vio is not None and frame < len(vio):
        #     corr_xy = vio_xy

        if corr is not None and frame < len(corr):
            corr_xy = corr[:, :2, 3]
            # lines["corr"].set_data(corr_xy[: frame + 1, 0], corr_xy[: frame + 1, 1])
            # Add uncertainty ellipses for current frame
            if covs_xy_after is not None and frame < len(covs_xy_after):
                cov_2x2 = covs_xy_after[frame]
                try:
                    eigvals, eigvecs = np.linalg.eigh(cov_2x2)
                    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
                    idx = np.argsort(eigvals)[::-1]
                    eigvals = eigvals[idx]
                    eigvecs = eigvecs[:, idx]
                    width = 2.0 * np.sqrt(CHI2_1SIGMA_2D * eigvals[0])
                    height = 2.0 * np.sqrt(CHI2_1SIGMA_2D * eigvals[1])
                    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
                    e = Ellipse(
                        xy=(corr_xy[frame, 0], corr_xy[frame, 1]),
                        width=width,
                        height=height,
                        angle=angle,
                        edgecolor="red",
                        facecolor="none",
                        alpha=0.25,
                        linewidth=1.0,
                    )
                    ax.add_patch(e)
                    ellipses["after"].append(e)
                except np.linalg.LinAlgError:
                    pass

            if covs_xy_empirical is not None and frame < len(covs_xy_empirical):
                cov_2x2 = covs_xy_empirical[frame]
                try:
                    eigvals, eigvecs = np.linalg.eigh(cov_2x2)
                    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
                    idx = np.argsort(eigvals)[::-1]
                    eigvals = eigvals[idx]
                    eigvecs = eigvecs[:, idx]
                    width = 2.0 * np.sqrt(CHI2_1SIGMA_2D * eigvals[0])
                    height = 2.0 * np.sqrt(CHI2_1SIGMA_2D * eigvals[1])
                    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
                    e = Ellipse(
                        xy=(vio_xy[frame, 0], vio_xy[frame, 1]),
                        width=width,
                        height=height,
                        angle=angle,
                        edgecolor="black",
                        facecolor="none",
                        alpha=0.4,
                        linewidth=1.0,
                    )
                    ax.add_patch(e)
                    ellipses["empirical"].append(e)
                except np.linalg.LinAlgError:
                    pass

        # Update IMU plots
        if (
            show_imu
            and (imu_data is not None)
            and (ax_imu_la is not None)
            and (ax_imu_av is not None)
        ):
            imu_arr = np.asarray(imu_data)
            if imu_arr.ndim == 3 and frame < imu_arr.shape[0]:
                upto = frame + 1
                M = imu_arr.shape[1]
                la = (
                    imu_arr[:upto, :, :3].reshape(upto * M, 3)
                    if imu_arr.shape[2] >= 3
                    else None
                )
                av = (
                    imu_arr[:upto, :, 3:6].reshape(upto * M, 3)
                    if imu_arr.shape[2] >= 6
                    else None
                )
                time_max = IMU_X_MAX_SEC * (upto / imu_arr.shape[0])
                t_concat = np.linspace(0, time_max, upto * M)
                if la is not None:
                    for c, line in enumerate(imu_lines_la):
                        if c < la.shape[1]:
                            line.set_data(t_concat, la[:, c])
                if av is not None:
                    for c, line in enumerate(imu_lines_av):
                        if c < av.shape[1]:
                            line.set_data(t_concat, av[:, c])
            elif imu_arr.ndim == 2:
                upto = min(int((frame + 1) * (200 / 30)), imu_arr.shape[0])
                la = imu_arr[:upto, :3]
                av = imu_arr[:upto, 3:6]
                time_max = IMU_X_MAX_SEC * (upto / imu_arr.shape[0])
                t_upto = np.linspace(0, time_max, upto)
                for c, line in enumerate(imu_lines_la):
                    line.set_data(t_upto, la[:, c])
                for c, line in enumerate(imu_lines_av):
                    line.set_data(t_upto, av[:, c])

        # Update covariance trace plot
        if ax_cov_trace is not None and cov_trace_x is not None:
            upto = frame + 1
            if "after" in cov_trace_lines and cov_traces_after_full is not None:
                n = min(upto, len(cov_traces_after_full))
                y = np.full(len(cov_trace_x), np.nan, dtype=float)
                y[:n] = cov_traces_after_full[:n]
                cov_trace_lines["after"].set_data(cov_trace_x, y)
            if "empirical" in cov_trace_lines and cov_traces_emp_full is not None:
                n = min(upto, len(cov_traces_emp_full))
                y = np.full(len(cov_trace_x), np.nan, dtype=float)
                y[:n] = cov_traces_emp_full[:n]
                cov_trace_lines["empirical"].set_data(cov_trace_x, y)

        # Update camera frame
        if show_camera and ax_cam is not None and cam_image_paths is not None:
            if frame < len(cam_image_paths):
                img_path = cam_image_paths[frame]
                img_bgr = cv2.imread(img_path)
                if img_bgr is not None:
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    nonlocal cam_artist
                    if cam_artist is None:
                        cam_artist = ax_cam.imshow(img_rgb)
                        ax_cam.axis("off")
                    else:
                        cam_artist.set_data(img_rgb)

        artists = list(lines.values()) + [
            item for sublist in ellipses.values() for item in sublist
        ]
        if cam_artist is not None:
            artists.append(cam_artist)
        artists.extend(imu_lines_la)
        artists.extend(imu_lines_av)
        artists.extend(list(cov_trace_lines.values()))
        return artists

    # Create animation
    anim = FuncAnimation(
        fig, animate, frames=max_length, interval=1000 // fps, blit=False, repeat=True
    )

    # Add legend
    handles, labels = ax.get_legend_handles_labels()
    proxy_handles = []
    proxy_labels = []
    if covs_xy_after is not None:
        proxy_handles.append(
            Patch(facecolor="none", edgecolor="red", linewidth=1.0, alpha=0.5)
        )
        proxy_labels.append("Ours covariance (1σ)")
    if covs_xy_empirical is not None:
        proxy_handles.append(
            Patch(facecolor="none", edgecolor="blue", linewidth=1.0, alpha=0.4)
        )
        proxy_labels.append("Empirical covariance (1σ)")
    ax.legend(handles + proxy_handles, labels + proxy_labels)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if save_path.endswith(".gif"):
            anim.save(save_path, writer=PillowWriter(fps=fps))
        else:
            anim.save(save_path, writer="ffmpeg", fps=fps)
    plt.close()
    return anim


def process_chunk(
    chunk_dir,
    output_dim=6,
    output_format="mp4",
    fps=15,
    plot_3d=True,
    plot_2d=True,
    cam_image_paths=None,
    show_camera=False,
    imu_data=None,
    show_imu=False,
    out_dir="./fig_teaser",
    predicted_mean=None,
    predicted_cov=None,
    empirical_cov=None,
):
    # Always read vio + gt poses from disk; predictions can be passed in
    # directly (e.g. from a fresh inference run) or loaded from a previous
    # `evaluate.py` dump.
    vio_poses = load_npy(os.path.join(chunk_dir, "vio_poses.npy"))
    gt_poses = load_npy(os.path.join(chunk_dir, "gt_poses.npy"))
    if vio_poses is None or gt_poses is None:
        return None

    pred_mean = (
        predicted_mean if predicted_mean is not None
        else load_npy(os.path.join(chunk_dir, "predicted_mean.npy"))
    )
    pred_cov = (
        predicted_cov if predicted_cov is not None
        else load_npy(os.path.join(chunk_dir, "predicted_cov.npy"))
    )
    if empirical_cov is None:
        empirical_cov = load_npy(os.path.join(chunk_dir, "empirical_cov.npy"))

    vio_poses = ensure_4x4(vio_poses)
    gt_poses = ensure_4x4(gt_poses)

    if "zero_mean" in chunk_dir:
        mean_twist = None
    else:
        mean_twist = pred_mean
    cov_mats_after = pred_cov
    cov_mats_before = None
    # if msckf_cov is not None:
    #     cov_mats_before = msckf_cov  # (T,6,6)
    # elif empirical_cov is not None:
    cov_mats_before = empirical_cov  # (T,6,6)

    # Compute metrics
    rmse_before = compute_batch_rmse(
        to_torch_tensor(vio_poses).unsqueeze(0), to_torch_tensor(gt_poses).unsqueeze(0)
    ).item()
    geo_before = (
        compute_batch_geodesic_loss(
            to_torch_tensor(vio_poses).unsqueeze(0),
            to_torch_tensor(gt_poses).unsqueeze(0),
        )
        .mean()
        .item()
    )
    poses_corr = None
    rmse_after = None
    geo_after = None
    nll_before = None
    nll_after = None
    if mean_twist is not None:
        poses_corr = compute_corrected_poses(vio_poses, mean_twist)

        rmse_after = compute_batch_rmse(
            to_torch_tensor(poses_corr).unsqueeze(0),
            to_torch_tensor(gt_poses).unsqueeze(0),
        ).item()
        geo_after = (
            compute_batch_geodesic_loss(
                to_torch_tensor(poses_corr).unsqueeze(0),
                to_torch_tensor(gt_poses).unsqueeze(0),
            )
            .mean()
            .item()
        )
    # NLL before
    if cov_mats_before is not None:
        nll_before, _, _ = compute_nll(
            to_torch_tensor(vio_poses).unsqueeze(0),
            to_torch_tensor(cov_mats_before).unsqueeze(0),
            to_torch_tensor(gt_poses).unsqueeze(0),
        )
        nll_before = float(nll_before)

    # NLL after (only if we have corrected poses and covariances for after)
    if poses_corr is not None and cov_mats_after is not None:
        nll_after, _, _ = compute_nll(
            to_torch_tensor(poses_corr).unsqueeze(0),
            to_torch_tensor(cov_mats_after).unsqueeze(0),
            to_torch_tensor(gt_poses).unsqueeze(0),
        )
        nll_after = float(nll_after)
    # Plot trajectories with covariance ellipses (use after-cov if available, else before-cov)
    covs_xy_after = None
    if cov_mats_after is not None:
        covs_xy_after = cov_mats_after  # [:, :2, :2]
    covs_xy_empirical = None
    if empirical_cov is not None:
        covs_xy_empirical = empirical_cov  # [:, :2, :2]

    global TOTAL_NUM

    # Determine file extension based on format
    ext = output_format if output_format != "png" else "png"

    if output_format == "png":
        # Generate static plots
        if plot_3d:
            plot_trajectory_xyz(
                gt=gt_poses,
                vio=vio_poses,
                corr=poses_corr,
                covs_xy_after=covs_xy_after,
                covs_xy_empirical=covs_xy_empirical,
                save_path=os.path.join(
                    out_dir,
                    f"{TOTAL_NUM}_3d.png",
                ),
                title="3D Trajectory",
            )

        if plot_2d:
            plot_trajectory_xy(
                gt=gt_poses,
                vio=vio_poses,
                corr=poses_corr,
                covs_xy_after=covs_xy_after,
                covs_xy_empirical=covs_xy_empirical,
                save_path=os.path.join(
                    out_dir,
                    f"{TOTAL_NUM}_2d.png",
                ),
                title="2D Trajectory",
            )
    else:
        # Generate animated plots
        if plot_3d:
            animate_trajectory_xyz(
                gt=gt_poses,
                vio=vio_poses,
                corr=poses_corr,
                covs_xy_after=covs_xy_after,
                covs_xy_empirical=covs_xy_empirical,
                save_path=os.path.join(
                    out_dir,
                    f"{TOTAL_NUM}_3d.{ext}",
                ),
                title="3D Trajectory Animation",
                fps=fps,
                cam_image_paths=cam_image_paths,
                show_camera=show_camera,
                imu_data=imu_data,
                show_imu=show_imu,
            )

        if plot_2d:
            animate_trajectory_xy(
                gt=gt_poses,
                vio=vio_poses,
                corr=poses_corr,
                covs_xy_after=covs_xy_after,
                covs_xy_empirical=covs_xy_empirical,
                save_path=os.path.join(
                    out_dir,
                    f"{TOTAL_NUM}_2d.{ext}",
                ),
                title="2D Trajectory Animation",
                fps=fps,
                cam_image_paths=cam_image_paths,
                show_camera=show_camera,
                imu_data=imu_data,
                show_imu=show_imu,
            )

    TOTAL_NUM += 1

    return {
        "rmse_before": rmse_before,
        "rmse_after": rmse_after,
        "geo_before": geo_before,
        "geo_after": geo_after,
        "nll_before": nll_before,
        "nll_after": nll_after,
    }


def walk_dumped_output(
    dump_dir,
    output_format="mp4",
    fps=30,
    plot_3d=True,
    plot_2d=True,
    cam_image_paths=None,
    show_camera=False,
    imu_data=None,
    show_imu=False,
    out_dir="./fig_teaser",
):
    results = []
    for seq_name in sorted(os.listdir(dump_dir)):
        seq_dir = os.path.join(dump_dir, seq_name)
        if not os.path.isdir(seq_dir):
            continue
        for chunk_idx in sorted(os.listdir(seq_dir)):
            chunk_dir = os.path.join(seq_dir, chunk_idx)
            if not os.path.isdir(chunk_dir):
                continue
            try:
                res = process_chunk(
                    chunk_dir,
                    output_format=output_format,
                    fps=fps,
                    plot_3d=plot_3d,
                    plot_2d=plot_2d,
                    cam_image_paths=cam_image_paths,
                    show_camera=show_camera,
                    imu_data=imu_data,
                    show_imu=show_imu,
                    out_dir=out_dir,
                )
                if res is not None:
                    res["seq_name"] = seq_name
                    res["chunk_idx"] = chunk_idx
                    results.append(res)
            except Exception as e:
                print(f"Failed to process {chunk_dir}: {e}")
    return results


def save_summary(results, out_dir):
    if not results:
        print("No results to summarize.")
        return
    os.makedirs(out_dir, exist_ok=True)

    # Aggregate metrics (ignore None)
    def safe_mean(values):
        vals = [v for v in values if v is not None]
        return float(np.mean(vals)) if vals else None

    rmse_before_avg = safe_mean([r["rmse_before"] for r in results])
    rmse_after_avg = safe_mean([r["rmse_after"] for r in results])
    geo_before_avg = safe_mean([r["geo_before"] for r in results])
    geo_after_avg = safe_mean([r["geo_after"] for r in results])
    nll_before_avg = safe_mean([r["nll_before"] for r in results])
    nll_after_avg = safe_mean([r["nll_after"] for r in results])

    # Save text summary
    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("Dumped Output Summary\n")
        f.write("====================\n\n")
        f.write(f"Total chunks: {len(results)}\n\n")
        f.write(f"RMSE (before): {rmse_before_avg}\n")
        f.write(f"RMSE (after): {rmse_after_avg}\n")
        f.write(f"Geodesic (before): {geo_before_avg}\n")
        f.write(f"Geodesic (after): {geo_after_avg}\n")
        f.write(f"NLL (before): {nll_before_avg}\n")
        f.write(f"NLL (after): {nll_after_avg}\n")

    # Save CSV per-chunk
    csv_path = os.path.join(out_dir, "per_chunk_metrics.csv")
    import csv

    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "seq_name",
                "chunk_idx",
                "rmse_before",
                "rmse_after",
                "geo_before",
                "geo_after",
                "nll_before",
                "nll_after",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.get("seq_name"),
                    r.get("chunk_idx"),
                    r.get("rmse_before"),
                    r.get("rmse_after"),
                    r.get("geo_before"),
                    r.get("geo_after"),
                    r.get("nll_before"),
                    r.get("nll_after"),
                ]
            )


def main():
    parser = argparse.ArgumentParser(
        description="Plot and summarize dumped_output results"
    )
    parser.add_argument(
        "--dump_dir", type=str, required=True, help="Path to dumped_output directory"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=out_dir,
        help="Directory to save summaries (default: <dump_dir>/plots)",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["png", "mp4", "gif"],
        default="mp4",
        help="Output format for visualizations (default: mp4)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Frames per second for video/GIF output (default: 30)",
    )
    parser.add_argument(
        "--plot_3d",
        action="store_true",
        help="Generate 3D trajectory animations",
    )
    parser.add_argument(
        "--plot_2d",
        action="store_true",
        help="Generate 2D trajectory animations",
    )
    parser.add_argument(
        "--cam_json",
        type=str,
        default=None,
        help="Path to images.json containing list of camera image paths",
    )
    parser.add_argument(
        "--show_camera",
        action="store_true",
        help="Overlay camera stream next to trajectories (requires --cam_json)",
    )
    parser.add_argument(
        "--imu_npy",
        type=str,
        default=None,
        help="Path to IMU npy saved per-chunk",
    )
    parser.add_argument(
        "--show_imu",
        action="store_true",
        help="Overlay IMU stream next to trajectories (requires --imu_npy)",
    )
    args = parser.parse_args()

    dump_dir = os.path.join(args.dump_dir, "dumped_output")
    if not os.path.isdir(dump_dir):
        raise FileNotFoundError(f"dump_dir not found: {dump_dir}")

    # Set default plot types if none specified
    # plot_3d = args.plot_3d
    # plot_2d = args.plot_2d
    # if not plot_3d and not plot_2d:
    plot_3d = False
    plot_2d = True

    # Load camera image paths if provided
    cam_image_paths = None
    if args.cam_json is not None and os.path.isfile(args.cam_json):
        try:
            with open(args.cam_json, "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                cam_image_paths = data
            elif isinstance(data, dict):
                for key in ["images", "frames", "paths"]:
                    if key in data and isinstance(data[key], list):
                        cam_image_paths = data[key]
                        break
        except Exception as e:
            print(f"Failed to load camera JSON {args.cam_json}: {e}")

    show_camera = args.show_camera or (cam_image_paths is not None)

    # Load IMU npy if provided
    imu_data = None
    if args.imu_npy is not None and os.path.isfile(args.imu_npy):
        try:
            imu_data = np.load(args.imu_npy, allow_pickle=True).reshape(-1, 6)
            mask = ~(imu_data == 0).all(axis=-1)
            imu_data = imu_data[mask]
        except Exception as e:
            print(f"Failed to load IMU npy {args.imu_npy}: {e}")
    show_imu = args.show_imu or (imu_data is not None)

    out_dir = (
        args.out_dir if args.out_dir is not None else os.path.join(dump_dir, "plots")
    )
    os.makedirs(out_dir, exist_ok=True)

    results = walk_dumped_output(
        dump_dir,
        output_format=args.format,
        fps=args.fps,
        plot_3d=plot_3d,
        plot_2d=plot_2d,
        cam_image_paths=cam_image_paths,
        show_camera=show_camera,
        imu_data=imu_data,
        show_imu=show_imu,
        out_dir=out_dir,
    )

    save_summary(results, out_dir)

    print(f"Processed {len(results)} chunks. Summaries at: {out_dir}")
    print(f"Generated {args.format} files with {args.fps} FPS")
    if plot_3d:
        print("- 3D trajectory animations")
    if plot_2d:
        print("- 2D trajectory animations")
    if show_camera:
        print("- Camera stream overlay")
    if show_imu:
        print("- IMU stream overlay")


if __name__ == "__main__":
    main()
