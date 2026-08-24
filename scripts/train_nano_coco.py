# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Train RF-DETR Nano on the 25-class SHWX dataset (/home/liu/datasets/SHWX-dataset-dict).

The dataset is already in YOLO format (Ultralytics layout: data.yaml + images/{train,val,test}
+ labels/{train,val,test}). RF-DETR reads it directly via dataset_file="roboflow" (auto-detects
the YOLO layout and resolves split dirs from data.yaml path keys) — no COCO conversion needed.

Uses the documented Python API (same as docs/cookbooks/fine-tune_detection.ipynb)
because the current CLI yaml parser in this checkout rejects the stock config
files (jsonargparse/LightningCLI version mismatch).

Note: training uses the default linear class_embed head. The prototype branch
is eval-only and disabled during training.
"""

from __future__ import annotations

import argparse
import os

from rfdetr import RFDETRNano
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from rfdetr.utilities.reproducibility import seed_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--dataset_dir",
        default="/home/liu/datasets/SHWX-dataset-dict",
        help="YOLO-format dataset root (data.yaml + images/{train,val,test} + labels/...).",
    )
    parser.add_argument("--output_dir", default="output/rfdetr_nano_shwx")
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--num_classes", type=int, default=25)
    parser.add_argument(
        "--pretrain_weights",
        default="/home/liu/fyh/rf-detr/pretrained/rf-detr-nano.pth",
        help="Local path to the pretrained checkpoint (user-uploaded). "
        "An absolute path is used as-is and never downloaded from the network.",
    )
    parser.add_argument("--limit_train_batches", type=int, default=None, help="debug: cap train batches")
    parser.add_argument("--limit_val_batches", type=int, default=None, help="debug: cap val batches")
    parser.add_argument("--max_steps", type=int, default=None, help="debug: cap total steps")
    parser.add_argument("--run_test", type=int, default=1, help="run test() on best model at the end")
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=5,
        help="Persist an archive checkpoint (checkpoint_{epoch}.ckpt) every N epochs. "
        "last.ckpt is always overwritten every epoch for resume.",
    )
    parser.add_argument(
        "--resume",
        default="",
        help="Path to a .ckpt to resume training from (e.g. output/rfdetr_nano_shwx/last.ckpt). "
        "Empty disables resume. Passed to trainer.fit(ckpt_path=...).",
    )
    parser.add_argument(
        "--use_wavelet_prototype",
        action="store_true",
        help="Enable the wavelet-prototype false-alarm branch (builds a per-class prototype "
        "library from GT boxes; gates detections by wavelet-detail similarity).",
    )
    parser.add_argument("--wavelet_gate_beta", type=float, default=4.0, help="Multiplicative gate exponent.")
    parser.add_argument("--wavelet_warmup_epochs", type=int, default=3, help="Epochs before the gate turns on.")
    parser.add_argument(
        "--wavelet_learnable_gate",
        action="store_true",
        help="Enable the learnable wavelet gate: a trainable stride-4 refinement branch plus an "
        "MLP gate trained by the dedicated loss_gate (requires --use_wavelet_prototype).",
    )
    parser.add_argument("--wavelet_gate_hidden", type=int, default=128, help="WaveletGateNet hidden width.")
    parser.add_argument(
        "--wavelet_gate_topk_sims",
        type=int,
        default=5,
        help="Top prototype similarities per predicted class fed to the gate MLP.",
    )
    parser.add_argument(
        "--wavelet_gate_neg_threshold",
        type=float,
        default=0.3,
        help="Raw foreground confidence above which an unmatched query is a false-alarm negative.",
    )
    parser.add_argument(
        "--wavelet_gate_pos_weight",
        type=float,
        default=2.0,
        help="BCE weight applied to matched (positive) queries in loss_gate.",
    )
    parser.add_argument(
        "--wavelet_gate_loss_coef", type=float, default=1.0, help="Weight of loss_gate in the total loss."
    )
    args = parser.parse_args()

    # Fail fast if the user-uploaded weights are not in place yet — never download
    # from the network. An absolute path is loaded as-is (no cache-dir resolution).
    if not os.path.isfile(args.pretrain_weights):
        raise FileNotFoundError(
            f"pretrain weights not found at {args.pretrain_weights}. "
            "Please upload rf-detr-nano.pth there (the script never downloads from the network)."
        )

    seed_all(42)
    variant = RFDETRNano(
        num_classes=args.num_classes,
        resolution=args.resolution,
        pretrain_weights=args.pretrain_weights,
        use_wavelet_prototype=args.use_wavelet_prototype,
        wavelet_gate_beta=args.wavelet_gate_beta,
        wavelet_warmup_epochs=args.wavelet_warmup_epochs,
        wavelet_learnable_gate=args.wavelet_learnable_gate,
        wavelet_gate_hidden=args.wavelet_gate_hidden,
        wavelet_gate_topk_sims=args.wavelet_gate_topk_sims,
        wavelet_gate_neg_threshold=args.wavelet_gate_neg_threshold,
        wavelet_gate_pos_weight=args.wavelet_gate_pos_weight,
    )
    variant.model_config.model_name = type(variant).__name__

    train_config = TrainConfig(
        dataset_file="roboflow",
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tensorboard=True,
        run_test=bool(args.run_test),
        compute_train_metrics=True,
        compute_val_loss=True,
        checkpoint_interval=args.checkpoint_interval,
        wavelet_gate_loss_coef=args.wavelet_gate_loss_coef,
    )

    trainer_kwargs = {}
    if args.limit_train_batches is not None:
        trainer_kwargs["limit_train_batches"] = args.limit_train_batches
    if args.limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = args.limit_val_batches
    if args.max_steps is not None:
        trainer_kwargs["max_steps"] = args.max_steps

    datamodule = RFDETRDataModule(variant.model_config, train_config)
    model = RFDETRModelModule(variant.model_config, train_config)
    trainer = build_trainer(train_config, variant.model_config, **trainer_kwargs)
    trainer.fit(model, datamodule=datamodule, ckpt_path=args.resume or None)
    print(f"output_dir={train_config.output_dir}")

    # Fallback library save on the main rank (the WaveletPrototypeSaveCallback also saves on
    # train_end; this covers custom trainer setups where callbacks are not appended).
    if args.use_wavelet_prototype and trainer.is_global_zero:
        wavelet_library = getattr(model.model, "_wavelet_library", None)
        if wavelet_library is not None:
            wavelet_library.save(os.path.join(args.output_dir, "wavelet_prototypes.pt"))


if __name__ == "__main__":
    main()
