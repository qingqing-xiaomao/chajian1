# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Smoke test for the full RF-DETR Nano training path WITHOUT pretrained weights.

Validates model construction, dataloader, one training step (forward+backward),
val loss, checkpoint callbacks, and tensorboard logging — everything except the
user-uploaded pretrained weights.  Runs with ``pretrain_weights=None`` (from
scratch) so no network download is ever attempted.

Usage:
    python scripts/smoke_test_nano.py --max_steps 5 --limit_val_batches 2 --batch_size 16
"""

from __future__ import annotations

import argparse

from rfdetr import RFDETRNano
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from rfdetr.utilities.reproducibility import seed_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--dataset_dir", default="/home/liu/datasets/SHWX-dataset-dict")
    parser.add_argument("--output_dir", default="/tmp/smoke_output")
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--num_classes", type=int, default=25)
    parser.add_argument("--limit_train_batches", type=int, default=8)
    parser.add_argument("--limit_val_batches", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=5)
    args = parser.parse_args()

    seed_all(42)
    # pretrain_weights=None -> from scratch, no network access ever.
    variant = RFDETRNano(
        num_classes=args.num_classes,
        resolution=args.resolution,
        pretrain_weights=None,
    )
    variant.model_config.model_name = type(variant).__name__

    train_config = TrainConfig(
        dataset_file="roboflow",
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        epochs=1,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tensorboard=True,
        run_test=False,
        compute_train_metrics=True,
        compute_val_loss=True,
    )

    datamodule = RFDETRDataModule(variant.model_config, train_config)
    model = RFDETRModelModule(variant.model_config, train_config)
    trainer = build_trainer(
        train_config,
        variant.model_config,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        max_steps=args.max_steps,
    )
    trainer.fit(model, datamodule=datamodule)
    print(f"SMOKE OK: output_dir={train_config.output_dir}")


if __name__ == "__main__":
    main()
