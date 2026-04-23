"""Hydra entry point for RADIOv4 tasks.

Examples:
  python scripts/run_hydra.py
  python scripts/run_hydra.py model=radio_huge data.stride=10
  python scripts/run_hydra.py task.out_dir=/tmp/out
"""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radiov4.tasks import run_adaptors_task

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs" / "hydra")


TASK_RUNNERS = {
    "adaptors": lambda cfg: run_adaptors_task(
        images_dir=cfg.data.images_dir,
        out_dir=cfg.task.out_dir,
        size=cfg.model.size,
        adaptors=tuple(cfg.model.adaptors),
        stride=cfg.data.stride,
        limit=cfg.data.limit,
        resolution=cfg.model.resolution,
        tile=cfg.viz.tile,
        device=cfg.device,
        dtype=cfg.model.dtype,
    ),
}


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    print("[hydra] resolved config:")
    print(OmegaConf.to_yaml(cfg, resolve=True))
    task_name = cfg.task.name
    if task_name not in TASK_RUNNERS:
        raise ValueError(f"Unknown task {task_name!r}; known: {list(TASK_RUNNERS)}")
    TASK_RUNNERS[task_name](cfg)


if __name__ == "__main__":
    main()
