# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Wavelet-prototype callbacks: epoch warm-up switch and library persistence.

The wavelet-prototype branch lives on the ``LWDETR`` model as plain attributes
plus a non-persistent gate buffer.  These callbacks drive the two training-time
behaviours that require trainer knowledge:

- :class:`WaveletGateWarmupCallback` turns the gate off for the first
  ``wavelet_warmup_epochs`` epochs so early training only accumulates the
  prototype library without disturbing the detection loss.
- :class:`WaveletPrototypeSaveCallback` persists the accumulated library to
  ``output_dir / "wavelet_prototypes.pt"`` at the end of training.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from pytorch_lightning import Callback, LightningModule, Trainer

if TYPE_CHECKING:
    from rfdetr.models.lwdetr import LWDETR
    from rfdetr.training.module_model import RFDETRModelModule

__all__ = ["WaveletGateWarmupCallback", "WaveletPrototypeSaveCallback"]


def _unwrap_model(pl_module: LightningModule) -> torch.nn.Module:
    """Return the live ``nn.Module``, unwrapped from ``torch.compile`` when needed.

    Args:
        pl_module: The ``RFDETRModelModule`` being trained.

    Returns:
        The ``LWDETR`` module (not the ``OptimizedModule`` wrapper).
    """
    model = cast("RFDETRModelModule", pl_module).model
    orig = getattr(model, "_orig_mod", None)
    return orig if isinstance(orig, torch.nn.Module) else model


class WaveletGateWarmupCallback(Callback):
    """Disable the wavelet gate during the first ``wavelet_warmup_epochs`` epochs.

    The gate buffer ``_wavelet_gate_enabled`` is non-persistent and defaults on (eval always gates).  This callback
    turns it off for the warm-up window so early training only accumulates the prototype library without disturbing the
    detection loss; ``wavelet_warmup_epochs == 0`` keeps the gate on throughout.
    """

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Set the gate buffer from the current epoch each epoch start.

        Args:
            trainer: The Lightning Trainer instance.
            pl_module: The ``RFDETRModelModule`` being trained.
        """
        config = cast("RFDETRModelModule", pl_module).model_config
        enabled = trainer.current_epoch >= config.wavelet_warmup_epochs
        model = cast("LWDETR", _unwrap_model(pl_module))
        cast(torch.Tensor, model._wavelet_gate_enabled).fill_(enabled)


class WaveletPrototypeSaveCallback(Callback):
    """Persist the online wavelet prototype library at the end of training.

    Writes ``output_dir / "wavelet_prototypes.pt"`` on the main rank so the
    training run's accumulated GT-box prototypes are available to a later eval /
    ``from_checkpoint`` call.  Under DDP each rank builds a library only from its
    own data shard; only the main rank's library is saved, so classes absent
    from the main rank's shard gate as no-ops (score ``1.0``) at eval.

    Args:
        output_dir: Directory into which ``wavelet_prototypes.pt`` is written.
    """

    def __init__(self, output_dir: str | Path) -> None:
        super().__init__()
        self.output_dir = Path(output_dir)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Save the accumulated library on the main rank.

        Args:
            trainer: The Lightning Trainer instance.
            pl_module: The ``RFDETRModelModule`` being trained.
        """
        config = cast("RFDETRModelModule", pl_module).model_config
        if not getattr(config, "use_wavelet_prototype", False):
            return
        if not trainer.is_global_zero:
            return
        model = cast("LWDETR", _unwrap_model(pl_module))
        library = getattr(model, "_wavelet_library", None)
        if library is None:
            return
        library.save(self.output_dir / "wavelet_prototypes.pt")
