import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, not training/

import hydra

from training.trainer import Trainer


@hydra.main(version_base="1.2", config_path="config", config_name="default")
def main(cfg):
    Trainer(cfg).train()


if __name__ == "__main__":
    main()
