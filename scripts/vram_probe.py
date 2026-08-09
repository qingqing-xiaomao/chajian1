# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""VRAM peak probe for RF-DETR Nano at the worst-case multi-scale size.

Uses the real dataset pipeline with ``skip_random_resize=True`` (which forces the
largest multi-scale size, 512 for the Nano variant) and a real Trainer, so the
measured peak is representative of actual training.  ``pretrain_weights=None`` —
no network access.

Usage:
    python scripts/vram_probe.py --batch_size 8 --max_steps 3
"""

from __future__ import annotations

import argparse

import torch

from rfdetr import RFDETRNano
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from rfdetr.utilities.reproducibility import seed_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_steps", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--dataset_dir", default="/home/liu/datasets/SHWX-dataset-dict")
    parser.add_argument("--output_dir", default="/tmp/vram_probe_out")
    parser.add_argument("--num_classes", type=int, default=25)
    args = parser.parse_args()

    seed_all(42)
    variant = RFDETRNano(num_classes=args.num_classes, resolution=384, pretrain_weights=None)
    variant.model_config.model_name = type(variant).__name__

    train_config = TrainConfig(
        dataset_file="roboflow",
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        epochs=1,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tensorboard=False,
        run_test=False,
        compute_train_metrics=True,
        compute_val_loss=True,
    )

    datamodule = RFDETRDataModule(variant.model_config, train_config)
    model = RFDETRModelModule(variant.model_config, train_config)
    trainer = build_trainer(
        train_config,
        variant.model_config,
        max_steps=args.max_steps,
        limit_train_batches=args.max_steps,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )
    trainer.fit(model, datamodule=datamodule)
    peak_mib = torch.cuda.max_memory_allocated() / 1048576
    print(f"PROBE batch={args.batch_size} peak={peak_mib:.0f} MiB / 11264 MiB ({peak_mib / 11264 * 100:.0f}%)")


if __name__ == "__main__":
    main()
