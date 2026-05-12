"""Base Trainer: dataloader setup, optimizer / scheduler, and the main
train+validate loop with best-checkpoint dumping.
"""

import datetime
import os
from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.optim as optim
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

try:
    import wandb
except ImportError:
    wandb = None

from muse import PROJECT_DIR
from muse.datasets.uncertainty_dataset import UncertaintyDataset
from muse.models.encoders.ronin_lstm import DEFAULT_RONIN_LSTM_CKPT_PATH


class Trainer(ABC):
    def __init__(self, cfg, model=None, rank=0, world_size=1):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.model = model
        self.output_dim = cfg["model"]["decoder"]["output_dim"]
        self.test_only = cfg["train"]["test_only"]

        self.init_optimizer()
        self.init_scheduler()

        if not self.test_only:
            common_kwargs = dict(
                dataset_path=self.cfg["dataset"]["path"],
                chunk_size=cfg["dataset"]["chunk_size"],
                chunk_step=self.cfg["dataset"]["chunk_step"],
                modalities=self.cfg["dataset"]["modalities"],
                dataset=self.cfg["dataset"]["dataset"],
                pose_type=self.cfg["dataset"]["pose_type"],
                use_features=self.cfg["model"]["use_features"],
                ronin_ckpt_path=DEFAULT_RONIN_LSTM_CKPT_PATH,
                cam0_dir=self.cfg["dataset"].get("cam0_dir"),
                cam1_dir=self.cfg["dataset"].get("cam1_dir"),
                cam_grayscale=self.cfg["dataset"].get("cam_grayscale", False),
            )
            self.train_loader = DataLoader(
                UncertaintyDataset(split="train", **common_kwargs),
                drop_last=False,
                shuffle=True,
                batch_size=cfg["dataset"]["batch_size"],
            )
            self.val_loader = DataLoader(
                UncertaintyDataset(split="validation", **common_kwargs),
                drop_last=False,
                shuffle=False,
                batch_size=cfg["dataset"]["batch_size"],
            )
            print(f"Train dataset size: {len(self.train_loader.dataset)}")
            print(f"Validation dataset size: {len(self.val_loader.dataset)}")

        self.unique_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_folder = os.path.join(
            PROJECT_DIR, "_ckpt", self.cfg["wandb"]["group"], self.unique_id
        )
        os.makedirs(self.log_folder, exist_ok=True)

        self.use_wandb = self.cfg["wandb"]["enable"]
        if self.use_wandb and wandb is None:
            raise ImportError(
                "wandb.enable=True but wandb is not installed. "
                "Install with `pip install wandb`, or set wandb.enable=False."
            )
        if self.use_wandb and self.rank == 0:
            wandb.init(
                entity=self.cfg["wandb"]["entity"],
                project=self.cfg["wandb"]["project"],
                group=self.cfg["wandb"]["group"],
                name=f'{self.cfg["wandb"]["name"]}_{self.unique_id}',
                config=OmegaConf.to_container(self.cfg, resolve=True),
            )

        if not torch.cuda.is_available():
            raise ValueError("GPU not available")
        self.device = torch.device("cuda")

    def init_optimizer(self):
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.cfg["train"]["optimizer"]["lr"],
            weight_decay=self.cfg["train"]["optimizer"]["w_decay"],
        )

    def init_scheduler(self):
        sch = self.cfg["train"]["scheduler"]
        if sch["type"] == "step":
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=sch["step"]["step_size"],
                gamma=sch["step"]["gamma"],
            )
        elif sch["type"] == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.cfg["train"]["max_epochs"],
                eta_min=sch["cosine"]["min_lr"],
            )
        else:
            raise ValueError(f"Invalid scheduler type {sch['type']}")

    def train(self):
        self.best_val_loss = float("inf")
        for epoch in range(self.cfg["train"]["max_epochs"]):
            self.train_epoch(epoch)

            if epoch % self.cfg["train"]["report_epoch"] != 0:
                continue

            val_loss, data_dict = self.validate(epoch)

            if hasattr(self, "_check_early_stopping") and self._check_early_stopping(val_loss):
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break

            if val_loss <= self.best_val_loss:
                self.best_val_loss = val_loss
                self._dump_validation_artifacts(data_dict)
                model = self.model.module if hasattr(self.model, "module") else self.model
                model.save_checkpoint(self.log_folder, suffix="_val.pt")
                print(f"Saved weights to {self.log_folder}/model_val.pt")

        print("Finished Training")

    def _dump_validation_artifacts(self, data_dict):
        output_dir = os.path.join(self.log_folder, "dumped_output")
        os.makedirs(output_dir, exist_ok=True)
        for i in range(len(data_dict["seq_name"])):
            seq_name = data_dict["seq_name"][i]
            chunk_idx = str(data_dict["chunk_idx"][i])
            chunk_dir = os.path.join(output_dir, seq_name, chunk_idx)
            os.makedirs(chunk_dir, exist_ok=True)
            for key, value in data_dict.items():
                if key in ("seq_name", "chunk_idx"):
                    continue
                np.save(os.path.join(chunk_dir, f"{key}.npy"), value[i])

    def _check_early_stopping(self, val_loss):
        if self.best_val_loss != float("inf"):
            percent = abs((self.best_val_loss - val_loss) / self.best_val_loss * 100)
        else:
            percent = float("inf")

        if val_loss < self.best_val_loss and percent > self.early_stopping_min_percent:
            self.patience_counter = 0
            print(f"\nValidation loss improved by {percent:.2f}%")
            return False
        self.patience_counter += 1
        if self.patience_counter >= self.early_stopping_patience:
            print(
                f"\nEarly stopping triggered: no improvement > "
                f"{self.early_stopping_min_percent}% for "
                f"{self.early_stopping_patience} epochs."
            )
            return True
        return False

    @abstractmethod
    def train_epoch(self, epoch_id):
        ...

    @abstractmethod
    def validate(self, epoch_id):
        ...
