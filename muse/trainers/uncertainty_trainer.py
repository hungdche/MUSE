import random
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from .average_meter import AverageMeter
from .trainer import Trainer
from muse.losses.losses import *  # SE3GeodesicLoss, DICELoss, compute_*, ...
from muse.losses.lie_algebra import se3_log, se3_exp
from muse.metrics.metrics import (
    compute_batch_rmse,
    compute_batch_geodesic_loss,
    compute_nll,
)
from muse.models.uncertainty.model import UncertaintyModel
from muse.visualization.trainer_visualizer import Trainer_Visualizer

PREDICT_MODES = ["error", "gt", "zero_mean", "mean_only_gt", "mean_only_error"]


def set_seed(seed: int = 0):
    """Seed Python/NumPy/Torch RNGs deterministically. Call from main()."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class UncertaintyTrainer(Trainer):
    def __init__(self, cfg):
        self.cfg = cfg
        self.predict = cfg["model"]["decoder"]["predict"]
        if self.predict not in PREDICT_MODES:
            raise ValueError(
                f"Invalid predict mode {self.predict}. Available modes: {PREDICT_MODES}"
            )

        if "mean_only" in self.predict and self.cfg["train"]["freeze_mean"]:
            raise ValueError("Cannot freeze mean for mean_only predict modes")

        self.output_dim = cfg["model"]["decoder"]["output_dim"]

        # Early stopping parameters
        self.early_stopping_patience = cfg["train"].get("early_stopping_patience", 10)
        self.early_stopping_min_percent = cfg["train"].get(
            "early_stopping_min_percent", 0.01
        )  # 1% minimum improvement
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.should_stop = False

        # model
        self.model = UncertaintyModel(
            self.cfg["model"], self.cfg["dataset"]["modalities"]
        ).cuda()
        if self.cfg["train"]["pretrained_path"] is not None:
            ckpt = torch.load(
                self.cfg["train"]["pretrained_path"], map_location="cpu"
            )
            # strict=False so that pretraining done in a different `predict`
            # mode (e.g. mean_only_error -> error) doesn't fail on extra/missing
            # decoder heads. Untrained heads keep their fresh random init.
            missing, unexpected = self.model.load_state_dict(ckpt, strict=False)
            if missing:
                print(f"[load_state_dict] missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
            if unexpected:
                print(f"[load_state_dict] unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
        if self.cfg["train"]["freeze_mean"]:
            self.model.requires_grad_(False)
            self.model.decoder_cov_layer.requires_grad_(True)
        self.freeze_mean = self.cfg["train"]["freeze_mean"]

        self.chunk_size = self.cfg["dataset"]["chunk_size"]
        self.visualizer = Trainer_Visualizer(
            self.predict, self.output_dim, self.chunk_size
        )
        self.plot = self.visualizer.plot
        super().__init__(cfg, self.model)

        # Empirical statistics fitted on the training set.
        self.emp_mean = self.train_loader.dataset.data.get("emp_mean")
        self.emp_non_zero_cov = self.train_loader.dataset.data.get(
            "emp_non_zero_mean_cov"
        )
        self.emp_zero_mean_cov = self.train_loader.dataset.data.get("emp_zero_mean_cov")
        if "gt" in self.predict:
            corr = torch.from_numpy(
                np.array(self.train_loader.dataset.data.get("gt_poses")).reshape(
                    -1, 4, 4
                )
            )
            corr = se3_log(corr)
            self.se3_precision = torch.linalg.inv(torch.cov(corr.T)).float().cuda()

        elif "error" in self.predict or self.predict == "zero_mean":
            gt = torch.from_numpy(
                np.array(self.train_loader.dataset.data.get("gt_poses")).reshape(
                    -1, 4, 4
                )
            )
            vio = torch.from_numpy(
                np.array(self.train_loader.dataset.data.get("est_poses")).reshape(
                    -1, 4, 4
                )
            )

            corr = (gt @ torch.linalg.inv_ex(vio, check_errors=True)[0]).view(-1, 4, 4)
            corr = se3_log(corr).reshape(-1, self.chunk_size, 6)
            corr = corr.detach().cpu().numpy()
            inv_precision = np.linalg.inv(np.cov(corr.reshape(-1, 6).T))
            self.se3_precision = torch.from_numpy(inv_precision).float().cuda()

        # loss
        self.mean_criterion = partial(
            SE3GeodesicLoss().forward, precision=self.se3_precision
        )
        self.cov_criterion = DICELoss
        if torch.cuda.device_count() > 1:
            self.model = nn.DataParallel(self.model)

    def train_epoch(self, epoch_id):
        losses = AverageMeter()

        torch.cuda.empty_cache()
        self.model.train()

        for i, batch in tqdm(
            enumerate(self.train_loader), desc="Training", total=len(self.train_loader)
        ):

            # zero the parameter gradients
            self.optimizer.zero_grad()

            output = self.model(batch)

            loss = 0
            reg = 0

            if (not self.freeze_mean) and (not self.predict == "zero_mean"):
                reg, mean_error = self.mean_criterion(
                    output,
                    batch["est_poses"],
                    batch["gt_poses"],
                    output_dim=self.output_dim,
                    predict=self.predict,
                )
                loss = mean_error
                pred_vs_gt_smoothness_loss = SmoothLoss(
                    output, batch["gt_poses"], predict=self.predict
                )
                pred_vs_vio_smoothness_loss = SmoothLoss(
                    output, batch["est_poses"], predict=self.predict
                )
                loss = (
                    loss
                    + self.cfg["train"]["weights"]["pred_vs_gt"]
                    * pred_vs_gt_smoothness_loss
                )
                loss = (
                    loss
                    + self.cfg["train"]["weights"]["pred_vs_vio"]
                    * pred_vs_vio_smoothness_loss
                )

            if "mean_only" not in self.predict:
                reg, cov_error, acc_measure, conf_measure = self.cov_criterion(
                    output,
                    batch["est_poses"],
                    batch["gt_poses"],
                    output_dim=self.output_dim,
                    predict=self.predict,
                )
                loss = cov_error if loss is None else loss + cov_error

                if reg is not None:
                    loss = loss + self.cfg["train"]["weights"]["reg"] * reg

            # backward pass
            loss.backward()

            # clip gradients
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg["train"]["max_grad_norm"]
            )

            # update weights
            self.optimizer.step()

            # update losses for logging
            losses.update(loss.item(), output.size(0))

            if self.use_wandb:
                if i % self.cfg["train"]["report_batch_plot"] == 0:
                    with torch.no_grad():

                        # Convert the array from (T, C, H, W) to (T, H, W, C)
                        # video_frames_hwc = np.transpose(batch['cam'][0,:,:3].cpu(), (0, 2, 3, 1))
                        fig = self.plot(
                            batch,
                            output,
                            self.cfg["dataset"]["dataset"],
                            non_zero_cov=self.emp_non_zero_cov[0].diagonal(
                                axis1=1, axis2=2
                            ),
                            zero_mean_cov=self.emp_zero_mean_cov[0].diagonal(
                                axis1=1, axis2=2
                            ),
                            emp_mean=self.emp_mean,
                        )
                        wandb.log(
                            {"train_plot": wandb.Image(fig)},
                            commit=False,
                        )
                        plt.close(fig)
                if self.cfg["train"]["report_batch_video"] == 0:
                    with torch.no_grad():
                        if not self.cfg["model"]["use_features"] and not self.cfg[
                            "dataset"
                        ]["modalities"] == ["pcp"]:

                            wandb.log(
                                {
                                    "video": wandb.Video(
                                        batch["cam"][0, :, 0, :, :]
                                        .unsqueeze(1)
                                        .repeat(1, 3, 1, 1)
                                        .cpu(),
                                        fps=15,
                                        format="mp4",
                                    ),
                                }
                            )

                if i % self.cfg["train"]["report_batch"] == 0:
                    with torch.no_grad():
                        rmse_after_correct = 0
                        geodesic_loss_after_correct = 0
                        acc_measure_before = None
                        conf_measure_before = None
                        acc_measure_after = None
                        conf_measure_after = None
                        nll_loss_after_correct = None
                        nll_loss_before_correct = None

                        rmse_before_correct = compute_batch_rmse(
                            batch["est_poses"], batch["gt_poses"]
                        ).item()
                        geodesic_loss_before_correct = compute_batch_geodesic_loss(
                            batch["est_poses"], batch["gt_poses"]
                        ).item()
                        if "gt" in self.predict:
                            poses = se3_exp(output[:, :, :6].view(-1, 6)).view(
                                -1, self.chunk_size, 4, 4
                            )
                            rmse_after_correct = compute_batch_rmse(
                                poses, batch["gt_poses"]
                            ).item()
                            geodesic_loss_after_correct = compute_batch_geodesic_loss(
                                poses, batch["gt_poses"]
                            ).item()
                        elif "error" in self.predict:
                            poses = (
                                se3_exp(output[:, :, :6].view(-1, 6)).view(
                                    -1, self.chunk_size, 4, 4
                                )
                                @ batch["est_poses"]
                            )
                            rmse_after_correct = compute_batch_rmse(
                                poses, batch["gt_poses"]
                            ).item()
                            geodesic_loss_after_correct = compute_batch_geodesic_loss(
                                poses, batch["gt_poses"]
                            ).item()
                        else:
                            rmse_after_correct = None
                            geodesic_loss_after_correct = None

                        if "mean_only" not in self.predict:
                            alpha, _ = compute_mean_alpha_from_output(
                                output, self.predict
                            )
                            L, D = compute_LDL_from_alpha(alpha, self.output_dim)
                            covs = L @ D @ L.mT
                            if "zero_mean" in self.predict:
                                # For zero mean, we use the empirical covariance
                                (
                                    nll_loss_after_correct,
                                    acc_measure_after,
                                    conf_measure_after,
                                ) = compute_nll(
                                    batch["est_poses"], covs, batch["gt_poses"]
                                )
                            else:
                                (
                                    nll_loss_after_correct,
                                    acc_measure_after,
                                    conf_measure_after,
                                ) = compute_nll(poses, covs, batch["gt_poses"])

                            if "msckf" in self.cfg["dataset"]["pose_type"]:
                                (
                                    nll_loss_before_correct,
                                    acc_measure_before,
                                    conf_measure_before,
                                ) = compute_nll(
                                    batch["est_poses"],
                                    batch["cov"].float(),
                                    batch["gt_poses"],
                                )
                            else:
                                B = batch["est_poses"].shape[0]
                                (
                                    nll_loss_before_correct,
                                    acc_measure_before,
                                    conf_measure_before,
                                ) = compute_nll(
                                    batch["est_poses"],
                                    torch.from_numpy(self.emp_zero_mean_cov[0])[
                                        None, ...
                                    ]
                                    .repeat(B, 1, 1, 1)
                                    .cuda()
                                    .float(),
                                    batch["gt_poses"],
                                )
                        else:
                            nll_loss_after_correct = 0
                            nll_loss_before_correct = 0

                        wandb.log(
                            {
                                "epoch": epoch_id,
                                "lr": self.optimizer.param_groups[0]["lr"],
                                "batches": i,
                                "train_loss": losses.val,
                                "train_reg_loss": reg.item() if reg is not None else 0,
                                "train_mean_loss": (
                                    mean_error.item()
                                    if (not self.freeze_mean)
                                    and (not self.predict == "zero_mean")
                                    else 0
                                ),
                                "train_pred_vs_gt_smoothness_loss": (
                                    pred_vs_gt_smoothness_loss.item()
                                    if (not self.freeze_mean)
                                    and (not self.predict == "zero_mean")
                                    else 0
                                ),
                                "train_pred_vs_vio_smoothness_loss": (
                                    pred_vs_vio_smoothness_loss.item()
                                    if (not self.freeze_mean)
                                    and (not self.predict == "zero_mean")
                                    else 0
                                ),
                                "RMSE (after correction)": rmse_after_correct,
                                "Geodesic Loss (after correction)": geodesic_loss_after_correct,
                                "RMSE (before correction)": rmse_before_correct,
                                "Geodesic Loss (before correction)": geodesic_loss_before_correct,
                                "NLL Loss (before correction)": nll_loss_before_correct,
                                "NLL Loss (after correction)": nll_loss_after_correct,
                            }
                        )

        self.scheduler.step()
        print(f"[epoch {epoch_id}] train_loss avg = {losses.avg:.6f}")
        return losses.avg

    def validate(self, epoch_id):
        losses = AverageMeter()
        acc_measures_after = AverageMeter()
        conf_measures_after = AverageMeter()
        acc_measures_before = AverageMeter()
        conf_measures_before = AverageMeter()

        # Dictionary to store results for each sequence/chunk
        data_dict = {}

        # Initialize data_dict with sequence names
        data_dict = {
            "seq_name": [],
            "chunk_idx": [],
            "vio_poses": [],
            "gt_poses": [],
            "predicted_mean": [],
            "predicted_cov": [],
            "empirical_cov": [],
            "output": [],
        }

        self.model.eval()
        torch.cuda.empty_cache()

        with torch.no_grad():
            if not self.test_only:
                # Accumulators for additional metrics
                rmse_before_total = 0.0
                rmse_after_total = 0.0
                geo_before_total = 0.0
                geo_after_total = 0.0
                nll_before_total = 0.0
                nll_after_total = 0.0

                sample_cnt = 0
                error_lists = []
                confidence_lists = []
                empirical_confidence_lists = []

                for i, batch in enumerate(self.val_loader):

                    # forward pass
                    output = self.model(batch)

                    # compute loss
                    loss = None
                    if not self.freeze_mean and self.predict != "zero_mean":
                        reg, mean_error = self.mean_criterion(
                            output,
                            batch["est_poses"],
                            batch["gt_poses"],
                            output_dim=self.output_dim,
                            predict=self.predict,
                        )
                        loss = mean_error
                    if "mean_only" not in self.predict:
                        reg, cov_error, acc_measure, conf_measure = self.cov_criterion(
                            output,
                            batch["est_poses"],
                            batch["gt_poses"],
                            output_dim=self.output_dim,
                            predict=self.predict,
                            validation=True,
                        )
                        loss = cov_error
                        acc_measures_after.update(acc_measure.item(), output.size(0))
                        conf_measures_after.update(conf_measure.item(), output.size(0))
                    losses.update(loss.item(), output.size(0))

                    if self.use_wandb:
                        if i % self.cfg["val"]["report_batch_plot"] == 0:
                            fig = self.plot(
                                batch,
                                output,
                                self.cfg["dataset"]["dataset"],
                                non_zero_cov=self.emp_non_zero_cov[0].diagonal(
                                    axis1=1, axis2=2
                                ),
                                zero_mean_cov=self.emp_zero_mean_cov[0].diagonal(
                                    axis1=1, axis2=2
                                ),
                                emp_mean=self.emp_mean,
                            )
                            wandb.log(
                                {"val_plot": wandb.Image(fig)},
                                commit=False,
                            )
                            plt.close(fig)

                    # ---------------- Additional metrics -----------------
                    batch_size = batch["gt_poses"].shape[0]
                    sample_cnt += batch_size

                    rmse_before = compute_batch_rmse(
                        batch["est_poses"], batch["gt_poses"]
                    ).item()
                    geo_before = (
                        compute_batch_geodesic_loss(
                            batch["est_poses"], batch["gt_poses"]
                        )
                        .mean()
                        .item()
                    )

                    rmse_after = None
                    geo_after = None
                    nll_after = 0

                    if "gt" in self.predict:
                        poses_corr = se3_exp(output[:, :, :6].view(-1, 6)).view(
                            -1, self.chunk_size, 4, 4
                        )
                        rmse_after = compute_batch_rmse(
                            poses_corr, batch["gt_poses"]
                        ).item()
                        geo_after = (
                            compute_batch_geodesic_loss(poses_corr, batch["gt_poses"])
                            .mean()
                            .item()
                        )
                    elif "zero_mean" not in self.predict:
                        poses_corr = (
                            se3_exp(output[:, :, :6].view(-1, 6)).view(
                                -1, self.chunk_size, 4, 4
                            )
                            @ batch["est_poses"]
                        )
                        rmse_after = compute_batch_rmse(
                            poses_corr, batch["gt_poses"]
                        ).item()
                        geo_after = (
                            compute_batch_geodesic_loss(poses_corr, batch["gt_poses"])
                            .mean()
                            .item()
                        )
                    if rmse_after is None:
                        rmse_after = 0.0
                        geo_after = 0.0

                    # NLL
                    if "mean_only" not in self.predict:
                        alpha, _ = compute_mean_alpha_from_output(output, self.predict)
                        L, D = compute_LDL_from_alpha(alpha, self.output_dim)
                        covs_mat = L @ D @ L.mT
                        covs = np.sqrt(
                            np.sum(
                                np.diagonal(covs_mat.cpu().numpy(), axis1=2, axis2=3),
                                axis=-1,
                            )
                        ).flatten()

                        if "zero_mean" in self.predict:
                            errors = np.linalg.norm(
                                se3_error_batch(batch["gt_poses"], batch["est_poses"])
                                .reshape(-1, 6)
                                .cpu()
                                .numpy(),
                                axis=1,
                            )
                        else:
                            errors = np.linalg.norm(
                                se3_error_batch(batch["gt_poses"], batch["est_poses"])
                                .reshape(-1, 6)
                                .cpu()
                                .numpy()
                                - output[:, :, :6].reshape(-1, 6).cpu().numpy(),
                                axis=1,
                            )
                        for e, cov in zip(errors, covs):
                            error_lists.append(e)
                            confidence_lists.append(cov)

                        if "zero_mean" in self.predict:
                            nll_after, _, _ = compute_nll(
                                batch["est_poses"], covs_mat, batch["gt_poses"]
                            )
                        else:
                            nll_after, _, _ = compute_nll(
                                poses_corr, covs_mat, batch["gt_poses"]
                            )
                        nll_after = nll_after.item()
                    nll_before = 0.0
                    if "msckf" in self.cfg["dataset"]["pose_type"]:
                        nll_before, acc_measure_before, conf_measure_before = (
                            compute_nll(
                                batch["est_poses"],
                                batch["cov"].float(),
                                batch["gt_poses"],
                            )
                        )
                        # cov is now (B, T, 6, 6); per-step total variance = trace.
                        for cov in np.sqrt(
                            np.trace(batch["cov"].cpu().numpy(), axis1=-2, axis2=-1)
                        ).flatten():
                            empirical_confidence_lists.append(cov)
                    else:
                        B = batch["est_poses"].shape[0]
                        nll_before, acc_measure_before, conf_measure_before = (
                            compute_nll(
                                batch["est_poses"],
                                torch.from_numpy(self.emp_zero_mean_cov[0])[None, ...]
                                .repeat(B, 1, 1, 1)
                                .cuda()
                                .float(),
                                batch["gt_poses"],
                            )
                        )
                        # empirical_confidence_lists.append(np.tile(np.sum(self.emp_zero_mean_cov[0], axis=-1), (B, 1)).flatten())
                        for cov in np.tile(
                            np.sqrt(
                                np.sum(
                                    np.diagonal(
                                        self.emp_zero_mean_cov[0], axis1=1, axis2=2
                                    ),
                                    axis=-1,
                                )
                            ),
                            (B, 1),
                        ).flatten():
                            empirical_confidence_lists.append(cov)
                    # accumulate
                    rmse_before_total += rmse_before * batch_size
                    rmse_after_total += rmse_after * batch_size
                    geo_before_total += geo_before * batch_size
                    geo_after_total += geo_after * batch_size
                    nll_before_total += nll_before * batch_size
                    nll_after_total += nll_after * batch_size

                    acc_measures_before.update(
                        acc_measure_before.item(), output.size(0)
                    )
                    conf_measures_before.update(
                        conf_measure_before.item(), output.size(0)
                    )

                    for i in range(batch_size):
                        data_dict["seq_name"].append(batch["seq_name"][i])
                        data_dict["chunk_idx"].append(
                            batch["chunk_idx"][i].detach().cpu().numpy()
                        )
                        data_dict["vio_poses"].append(
                            batch["est_poses"][i].detach().cpu().numpy()
                        )
                        data_dict["gt_poses"].append(
                            batch["gt_poses"][i].detach().cpu().numpy()
                        )
                        data_dict["predicted_mean"].append(
                            output[i, :, :6].detach().cpu().numpy()
                            if "zero_mean" not in self.predict
                            else np.zeros((self.chunk_size, 6))
                        )  # (chunk_size, 6)
                        data_dict["predicted_cov"].append(
                            np.eye(6)
                            if "mean_only" in self.predict
                            else covs_mat[i].detach().cpu().numpy()
                        )  # 21
                        data_dict["empirical_cov"].append(
                            self.emp_zero_mean_cov[0]
                        )  # 6
                        data_dict["output"].append(output[i].detach().cpu().numpy())

                # compute averages
                if sample_cnt > 0:
                    rmse_before_avg = rmse_before_total / sample_cnt
                    rmse_after_avg = rmse_after_total / sample_cnt
                    geo_before_avg = geo_before_total / sample_cnt
                    geo_after_avg = geo_after_total / sample_cnt
                    nll_before_avg = nll_before_total / sample_cnt
                    nll_after_avg = nll_after_total / sample_cnt


                if "mean_only" not in self.predict:
                    ece, fig_rel = self.visualizer.plot_reliability(
                        np.array(error_lists), np.array(confidence_lists)
                    )
                    ece_empirical, fig_rel_empirical = self.visualizer.plot_reliability(
                        np.array(error_lists), np.array(empirical_confidence_lists)
                    )

                else:
                    ece = 0
                    fig_rel = None
                    fig_rel_empirical = None
                    ece_empirical = 0
                print(ece, ece_empirical)
                if self.use_wandb:
                    log_dict = {
                        "epoch": epoch_id,
                        "val_loss": losses.avg,
                        "val_reg_loss": reg.item() if reg is not None else 0,
                        "val_mean_loss": (
                            mean_error.item()
                            if not self.freeze_mean and self.predict != "zero_mean"
                            else 0
                        ),
                        "Val RMSE (before)": rmse_before_avg,
                        "Val RMSE (after)": rmse_after_avg,
                        "Val Geodesic (before)": geo_before_avg,
                        "Val Geodesic (after)": geo_after_avg,
                        "Val NLL (before)": nll_before_avg,
                        "Val NLL (after)": nll_after_avg,
                        "Val Acc (before)": acc_measures_before.avg,
                        "Val Cons (before)": conf_measures_before.avg,
                        "Val Acc (after)": acc_measures_after.avg,
                        "Val Cons (after)": conf_measures_after.avg,
                        "Val ECE": ece,
                        "Val ECE (empirical)": ece_empirical,
                        "Best Val Loss": self.best_val_loss,
                    }
                    if fig_rel is not None:
                        log_dict["Val Reliability"] = wandb.Image(fig_rel)
                        log_dict["Val Reliability (empirical)"] = wandb.Image(
                            fig_rel_empirical
                        )
                    wandb.log(log_dict, commit=False)
                    if fig_rel is not None:
                        plt.close(fig_rel)
                        plt.close(fig_rel_empirical)

        return losses.avg, data_dict
