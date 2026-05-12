import numpy as np
import torch
import matplotlib.pyplot as plt

from muse.utils.transformation import trans_4x4_to_xyz_euler
from muse.losses.losses import *
from muse.losses.lie_algebra import se3_exp


class Trainer_Visualizer:
    def __init__(
        self,
        predict,
        output_dim,
        chunk_size=100,
    ):
        self.predict = predict
        self.output_dim = output_dim
        self.plot = self.plot_mean if "mean_only" in predict else self.plot_cov
        self.chunk_size = chunk_size

    def plot_mean(
        self,
        batch,
        output,
        dataset=None,
        non_zero_cov=None,
        zero_mean_cov=None,
        emp_mean=None,
    ):
        random_idx = np.random.randint(0, len(batch["gt_poses"]))
        _, mean = compute_mean_alpha_from_output(output, self.predict)
        mean = mean[random_idx]
        gt_traj = batch["gt_poses"][random_idx]
        est_traj = batch["est_poses"][random_idx]
        if "error" in self.predict:
            e = gt_traj @ torch.linalg.inv_ex(est_traj, check_errors=True)[0]
            corrected_est_traj = mean @ est_traj
            e = trans_4x4_to_xyz_euler(e).detach().cpu().numpy()
        else:
            corrected_est_traj = mean
        gt_traj = trans_4x4_to_xyz_euler(gt_traj).detach().cpu().numpy()
        est_traj = trans_4x4_to_xyz_euler(est_traj).detach().cpu().numpy()
        corrected_est_traj = (
            trans_4x4_to_xyz_euler(corrected_est_traj).detach().cpu().numpy().squeeze()
        )

        fig = plt.figure(figsize=(25, 10))
        titles = ["Trans X", "Trans Y", "Trans Z", "Rot X", "Rot Y", "Rot Z"]
        for i in range(6):
            ax = fig.add_subplot(2, 3, i + 1)
            ax.plot(
                np.arange(self.chunk_size),
                gt_traj[:, i],
                label="gt",
                color="red",
                linewidth=3.0,
            )
            ax.plot(
                np.arange(self.chunk_size),
                est_traj[:, i],
                label="vio",
                color="green",
                linewidth=3.0,
            )

            # plot mean
            if self.predict == "gt":
                ax.plot(
                    np.arange(self.chunk_size),
                    mean[:, i],
                    label="predicted",
                    color="blue",
                    linewidth=3.0,
                )
            else:
                ax.plot(
                    np.arange(self.chunk_size),
                    corrected_est_traj[:, i],
                    label="predicted",
                    color="blue",
                    linewidth=3.0,
                )

            ax.set_xlabel("Time Step")
            ax.set_ylabel("Pose")
            ax.set_title(f"{titles[i]} mean")
            ax.legend()
            ax.grid()

        # Caller is responsible for wrapping in wandb.Image and closing the
        # figure (so the call site can also savefig for offline inspection).
        return fig

    def plot_cov(
        self,
        batch,
        output,
        dataset=None,
        non_zero_cov=None,
        zero_mean_cov=None,
        emp_mean=None,
    ):
        random_idx = np.random.randint(0, len(batch["gt_poses"]))
        alpha, mean = compute_mean_alpha_from_output(output, self.predict)

        if not "zero_mean" in self.predict:
            mean = mean[random_idx]
            xi = output[0, :, :6].view(-1, 6)
            adj_xi = adjoint_se3_torch(mean)

        L, D = compute_LDL_from_alpha(alpha, self.output_dim)
        cov_matrix = (L @ D @ L.mT)[random_idx].detach().cpu().numpy()
        gt_traj = batch["gt_poses"][random_idx]
        est_traj = batch["est_poses"][random_idx]

        if "error" in self.predict:
            e = gt_traj @ torch.linalg.inv_ex(est_traj, check_errors=True)[0]
            corrected_est_traj = se3_exp(xi).detach() @ est_traj
            e = trans_4x4_to_xyz_euler(e).detach().cpu().numpy()
        else:
            corrected_est_traj = est_traj
        corrected_est_traj = corrected_est_traj
        gt_traj = trans_4x4_to_xyz_euler(gt_traj).detach().cpu().numpy()
        est_traj = trans_4x4_to_xyz_euler(est_traj).detach().cpu().numpy()

        if self.predict == "zero_mean":
            sigmas_star = np.sqrt(np.diagonal(cov_matrix, axis1=-2, axis2=-1))
        else:
            cov_matrix_new = (
                adj_xi.detach().cpu().numpy()
                @ cov_matrix
                @ adj_xi.detach().mT.cpu().numpy()
            )

            num_samples = 100
            mean_np = xi.detach().cpu().numpy()
            cov_np = cov_matrix_new + 1e-6 * np.eye(6)

            try:
                jitter_samples = np.stack(
                    [
                        np.random.multivariate_normal(
                            mean=se3_log(corrected_est_traj).detach().cpu().numpy()[t],
                            cov=cov_np[t],
                            size=num_samples,
                        )
                        for t in range(mean_np.shape[0])
                    ],
                    axis=1,
                )
            except np.linalg.LinAlgError:
                jitter_samples = np.stack(
                    [
                        np.random.multivariate_normal(
                            mean=se3_log(corrected_est_traj).detach().cpu().numpy()[t],
                            cov=1e-6 * np.eye(6),
                            size=num_samples,
                        )
                        for t in range(mean_np.shape[0])
                    ],
                    axis=1,
                )

            samples_torch = se3_exp(
                torch.from_numpy(jitter_samples).float().to(xi.device).view(-1, 6)
            )

            euler_samples = trans_4x4_to_xyz_euler(samples_torch).view(
                num_samples, 100, 6
            )
            sigmas_star = euler_samples.std(dim=0).cpu().numpy()

        corrected_est_traj = (
            trans_4x4_to_xyz_euler(corrected_est_traj).detach().cpu().numpy().squeeze()
        )
        # Plot
        fig = plt.figure(figsize=(25, 10))
        titles = ["Trans X", "Trans Y", "Trans Z", "Rot X", "Rot Y", "Rot Z"]

        for i in range(6):
            ax = fig.add_subplot(2, 3, i + 1)

            ax.plot(
                np.arange(self.chunk_size),
                gt_traj[:, i],
                label="gt",
                color="red",
                linewidth=3.0,
            )
            ax.plot(
                np.arange(self.chunk_size),
                est_traj[:, i],
                label="vio",
                color="green",
                linewidth=3.0,
            )

            # Empirical covariance
            zero_mean_std = np.sqrt(zero_mean_cov)
            ax.fill_between(
                range(self.chunk_size),
                est_traj[:, i] - zero_mean_std[:, i],
                est_traj[:, i] + zero_mean_std[:, i],
                alpha=0.2,
                label="empirical 1 sigma",
                color="green",
            )

            # Predicted covariance
            sigma = sigmas_star[:, i]
            if self.predict == "gt":
                ax.fill_between(
                    range(self.chunk_size),
                    mean[:, i] - sigma,
                    mean[:, i] + sigma,
                    alpha=0.1,
                    label="predicted 1 sigma",
                    color="blue",
                )
                ax.plot(
                    np.arange(self.chunk_size),
                    mean[:, i],
                    label="predicted",
                    color="blue",
                    linewidth=3.0,
                )
            elif self.predict == "error":
                ax.fill_between(
                    range(self.chunk_size),
                    corrected_est_traj[:, i] - sigma,
                    corrected_est_traj[:, i] + sigma,
                    alpha=0.2,
                    label="predicted 1 sigma",
                    color="blue",
                )
                ax.plot(
                    np.arange(self.chunk_size),
                    corrected_est_traj[:, i],
                    label="predicted",
                    color="blue",
                    linewidth=3.0,
                )
            else:
                ax.fill_between(
                    range(self.chunk_size),
                    est_traj[:, i] - sigma,
                    est_traj[:, i] + sigma,
                    alpha=0.1,
                    label="predicted 1 sigma",
                    color="blue",
                )

            ax.set_xlabel("time step")
            ax.set_ylabel("pose")
            ax.set_title(f"{titles[i]} gaussian")
            ax.legend()
            ax.grid()

        # Caller is responsible for wrapping in wandb.Image and closing.
        return fig

    def plot_reliability(self, error, pred_unc, n_bins=20, return_bins=False):
        """
        Regression reliability (Levi et al., ICLR'20).
        error    : (N,) per-sample residuals (signed or abs OK)
        pred_unc : (N,) predicted *variance-like* scalar (e.g., trace of covariance)
                  -> we bin on predicted STD = sqrt(pred_unc)  [paper's σ]
        Returns: ence, img, (optional) extras
        """

        e = np.asarray(error, float).ravel()
        s = np.asarray(pred_unc, float).ravel()
        s = s[s > 0]
        mask = np.isfinite(e) & np.isfinite(s)
        e, s = e[mask], s[mask]
        if e.size == 0:
            raise ValueError("No valid data.")

        # --- (1) Quantile-based bin edges (equal-frequency binning) ---
        # This matches "order by σ then split into N equal-size bins" in the paper.
        q = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(s, q)
        # Deduplicate edges in case many s's are identical
        edges = np.unique(edges)
        if edges.size < 2:
            print("All predicted STDs are identical; cannot form bins.")
            return None, None
            # raise ValueError("All predicted STDs are identical; cannot form bins.")

        # Prepare accumulators
        nb = edges.size - 1
        mvar = np.full(nb, np.nan)  # sqrt(mean(s^2)) per bin  [paper's mVAR]
        rmse = np.full(nb, np.nan)  # sqrt(mean(e^2)) per bin
        counts = np.zeros(nb, dtype=int)

        # --- (2) Per-bin stats (exactly as in the paper) ---
        # mVAR(j) = sqrt(mean(σ_t^2)), RMSE(j) = sqrt(mean(error_t^2))
        for j in range(nb):
            L, R = edges[j], edges[j + 1]
            # include right edge in the last bin
            m = (s >= L) & (s < R if j < nb - 1 else s <= R)
            if not np.any(m):
                continue
            counts[j] = int(np.sum(m))
            mvar[j] = np.sqrt(np.mean(s[m] ** 2))
            rmse[j] = np.sqrt(np.mean(e[m] ** 2))

        valid = counts > 0
        if not np.any(valid):
            raise ValueError("All bins are empty after binning; check inputs.")

        # --- (3) ENCE (paper: average normalized gap over bins) ---
        ence = float(np.mean(np.abs(rmse[valid] - mvar[valid]) / (mvar[valid])))

        # --- (4) CV of predicted STDs (diagnostic; higher is more informative) ---
        cv = float(np.std(s) / (np.mean(s)))

        # --- (5) Plot ---
        x, y = mvar[valid], rmse[valid]
        x_min, x_max = np.nanmin(x), np.nanmax(x)
        rng = max(x_max - x_min, 1e-12)
        width = 0.03 * rng  # ~3% of span

        # set axis limits to cover both x and y fairly
        lim_max = 1.05 * max(np.nanmax(x), np.nanmax(y))
        lim_min = 0.0

        plt.figure(figsize=(6, 5))
        plt.plot(x, y, marker="o", linewidth=2, alpha=0.9, label="RMSE per bin")
        plt.plot([lim_min, lim_max], [lim_min, lim_max], "r--", label="Ideal (y=x)")
        plt.xlim(lim_min, lim_max)
        plt.ylim(lim_min, lim_max)
        plt.xlabel("mVAR per bin (predicted STD)")
        plt.ylabel("RMSE per bin (observed)")
        plt.title(f"Regression Reliability  ENCE={ence:.4f},  CV={cv:.3f}")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        # Return the current figure; caller wraps in wandb.Image and closes.
        fig = plt.gcf()

        if return_bins:
            extras = {
                "edges": edges,
                "bin_counts": counts.tolist(),
                "mvar": mvar.tolist(),
                "rmse": rmse.tolist(),
                "cv": cv,
            }
            return ence, fig, extras
        return ence, fig
