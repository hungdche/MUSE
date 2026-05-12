"""Train an UncertaintyModel from a Hydra config.

Usage:
    python scripts/train_uncertainty.py --config-path ../configs --config-name uncal_flight
"""

import os
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = str(PROJECT_DIR / "configs")
CONFIG_NAME = "uncal_flight"


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig):
    OmegaConf.resolve(cfg)

    if "gpu_id" in cfg:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)

    # Import after CUDA_VISIBLE_DEVICES is set so torch sees the right devices.
    from muse.trainers.uncertainty_trainer import UncertaintyTrainer, set_seed

    set_seed(int(cfg.get("seed", 0)))
    trainer = UncertaintyTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
