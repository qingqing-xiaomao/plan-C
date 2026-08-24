# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the wavelet-prototype branch wired into LWDETR.

Covers the P4-upsample wavelet feature branch (decoder inputs untouched), the online library build from GT boxes during
training, the multiplicative gate in train + eval, lazy library loading, and the epoch-based warm-up gate switch. The
model is built with MagicMock backbone/transformer objects (same pattern as ``tests/models/test_lwdetr_keypoints.py``)
so no heavy DINOv2 weights load.
"""

from __future__ import annotations

import logging
import types
from pathlib import Path
from unittest.mock import MagicMock

import torch
import torch.nn.functional as F  # noqa: N812

from rfdetr.models.lwdetr import LWDETR
from rfdetr.prototypes.wavelet import WaveletPrototypeLibrary
from rfdetr.utilities.tensors import NestedTensor

_NUM_DECODER_LAYERS = 2


def _build_feature_batch(batch_size: int, hidden_dim: int) -> list[NestedTensor]:
    """Build the single feature map consumed by the mocked backbone."""
    return [
        NestedTensor(
            torch.randn(batch_size, hidden_dim, 4, 4),
            torch.zeros(batch_size, 4, 4, dtype=torch.bool),
        )
    ]


def _make_model(
    *,
    hidden_dim: int = 8,
    num_queries: int = 2,
    num_classes: int = 3,
    hs: torch.Tensor | None = None,
    **kwargs: object,
) -> tuple[LWDETR, torch.Tensor]:
    """Build an LWDETR with a MagicMock backbone/transformer.

    The transformer is stubbed to return a fixed ``hs`` tensor of shape
    ``(num_decoder_layers, B, num_queries, hidden_dim)`` so tests can compare
    gated and ungated class logits directly.

    Returns:
        ``(model, hs)`` where *hs* is the decoder embedding tensor the
        transformer mock emits.
    """
    batch_size = 2
    if hs is None:
        hs = torch.randn(_NUM_DECODER_LAYERS, batch_size, num_queries, hidden_dim)
    features = _build_feature_batch(batch_size, hidden_dim)
    poss = [torch.zeros(batch_size, hidden_dim, 4, 4)]

    backbone = MagicMock()
    backbone.return_value = (features, poss, None)

    transformer = MagicMock()
    transformer.d_model = hidden_dim
    transformer.return_value = (
        hs,
        torch.zeros(_NUM_DECODER_LAYERS, batch_size, num_queries, 4),
        torch.zeros(batch_size, num_queries, hidden_dim),
        torch.zeros(batch_size, num_queries, 4),
    )

    model = LWDETR(
        backbone,
        transformer,
        None,
        num_classes=num_classes,
        num_queries=num_queries,
        aux_loss=False,
        group_detr=1,
        two_stage=False,
        lite_refpoint_refine=False,
        bbox_reparam=False,
        **kwargs,
    )
    return model, hs


def _make_targets(batch_size: int = 2) -> list[dict[str, torch.Tensor]]:
    """Build GT targets: normalized cxcywh boxes with labels in foreground range."""
    targets = []
    for _ in range(batch_size):
        targets.append(
            {
                "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.2, 0.3, 0.2, 0.1]], dtype=torch.float32),
                "labels": torch.tensor([0, 1]),
            }
        )
    return targets


def _write_library(tmp_path: Path, descriptor_dim: int = 536) -> Path:
    """Write a small wavelet prototype library file and return its path.

    The default ``descriptor_dim`` matches the spatial descriptor for the mocked
    model (``hidden_dim=8``, ``roi_size=16`` -> ``8*64 + 3*8 = 536``).
    """
    lib = WaveletPrototypeLibrary(num_classes=2, descriptor_dim=descriptor_dim, max_prototypes_per_class=20)
    lib.prototypes[0, 0] = torch.nn.functional.normalize(torch.randn(descriptor_dim), dim=-1)
    lib.prototypes[1, 0] = torch.nn.functional.normalize(torch.randn(descriptor_dim), dim=-1)
    lib.counts[0] = 1
    lib.counts[1] = 1
    path = tmp_path / "wavelet_prototypes.pt"
    lib.save(path)
    return path


class TestWaveletFeatureBranch:
    """The wavelet branch derives from the first projector level; decoder untouched."""

    def test_decoder_inputs_unchanged(self) -> None:
        model, _ = _make_model(use_wavelet_prototype=True)
        model.eval()
        model(torch.ones(2, 3, 8, 8))
        features = model.backbone.return_value[0]
        expected_srcs = [f.decompose()[0] for f in features]
        expected_poss = model.backbone.return_value[1]
        srcs = model.transformer.call_args.args[0]
        poss = model.transformer.call_args.args[2]
        assert len(srcs) == len(expected_srcs)
        assert len(poss) == len(expected_poss)
        for s, e in zip(srcs, expected_srcs):
            assert torch.equal(s, e)
        for p, e in zip(poss, expected_poss):
            assert torch.equal(p, e)


class TestStateDictInvariance:
    """Wavelet state must never leak into the model state dict."""

    def test_state_dict_has_no_wavelet_keys(self) -> None:
        model, _ = _make_model(use_wavelet_prototype=True)
        keys = model.state_dict().keys()
        assert not any("wavelet" in k or "prototype" in k for k in keys)

    def test_state_dict_round_trips_strict(self) -> None:
        model, _ = _make_model(use_wavelet_prototype=True)
        model.load_state_dict(model.state_dict(), strict=True)


class TestTrainingGatesAndLibrary:
    """Training forward builds the library from GT boxes and applies the gate."""

    def test_library_built_and_gate_applied(self) -> None:
        model, hs = _make_model(use_wavelet_prototype=True, wavelet_min_protos_for_gate=1)
        model.train()
        outputs = model(torch.ones(2, 3, 8, 8), _make_targets())
        assert model._wavelet_library is not None
        assert model._wavelet_library.counts.sum().item() > 0
        # Library must live on the model device so gate scoring never crosses devices.
        assert model._wavelet_library.prototypes.device == next(model.parameters()).device
        assert not torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])

    def test_no_targets_skips_library(self) -> None:
        model, _ = _make_model(use_wavelet_prototype=True)
        model.train()
        model(torch.ones(2, 3, 8, 8))
        assert model._wavelet_library is None

    def test_gate_only_topk_queries(self) -> None:
        # With topk=1 and two queries per image, exactly one query per image is gated;
        # the other keeps gate 1.0 and its logits must be untouched.
        model, hs = _make_model(
            use_wavelet_prototype=True, wavelet_min_protos_for_gate=1, wavelet_gate_topk=1, num_queries=2
        )
        model.train()
        outputs = model(torch.ones(2, 3, 8, 8), _make_targets())
        gated = outputs["pred_logits"]
        ungated = model.class_embed(hs)[-1]
        changed = (gated != ungated).any(dim=-1)  # (B, Q)
        assert changed.any()
        assert (~changed).any()
        # At eval the model emits num_queries == topk, so every query is gated (inference
        # behaviour is identical to gating all queries).
        model.eval()
        outputs_eval = model(torch.ones(2, 3, 8, 8))
        assert outputs_eval["pred_logits"].shape == (2, 2, 3)

    def test_gate_preserves_gradient_in_training(self) -> None:
        # Hard adjustment must detach only the gate, not the logits path: the class head
        # still has to receive gradients from the focal loss on the adjusted scores.
        hs = torch.randn(_NUM_DECODER_LAYERS, 2, 2, 8, requires_grad=True)
        model, _ = _make_model(use_wavelet_prototype=True, wavelet_min_protos_for_gate=1, hs=hs)
        model.train()
        outputs = model(torch.ones(2, 3, 8, 8), _make_targets())
        assert outputs["pred_logits"].requires_grad
        # A full backward must succeed and reach the class head (regression guard for the
        # in-place scatter autograd bug in apply_gate_logits).
        outputs["pred_logits"].square().mean().backward()
        assert model.class_embed.weight.grad is not None


class TestEvalGatesAndLoad:
    """Eval loads the library lazily and gates; missing file falls back cleanly."""

    def test_eval_loads_and_gates(self, tmp_path: Path) -> None:
        proto_path = _write_library(tmp_path)
        model, hs = _make_model(
            use_wavelet_prototype=True,
            wavelet_prototype_path=str(proto_path),
            wavelet_min_protos_for_gate=1,
        )
        model.eval()
        outputs = model(torch.ones(2, 3, 8, 8))
        assert model._wavelet_library is not None
        assert not torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])

    def test_eval_missing_path_warns_and_falls_back(self) -> None:
        model, hs = _make_model(use_wavelet_prototype=True, wavelet_prototype_path="missing.pt")
        model.eval()
        records: list[logging.LogRecord] = []
        probe = logging.Handler()
        probe.emit = records.append  # type: ignore[method-assign]
        logger = logging.getLogger("rf-detr")
        logger.addHandler(probe)
        try:
            outputs = model(torch.ones(2, 3, 8, 8))
        finally:
            logger.removeHandler(probe)
        assert model._wavelet_library is None
        assert torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])
        assert any("wavelet_prototype_path" in r.getMessage() for r in records)
        # Warning fires exactly once.
        model(torch.ones(2, 3, 8, 8))
        assert sum("wavelet_prototype_path" in r.getMessage() for r in records) == 1

    def test_eval_without_wavelet_flag_uses_linear(self) -> None:
        model, hs = _make_model()
        model.eval()
        outputs = model(torch.ones(2, 3, 8, 8))
        assert torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])


class TestWarmupGate:
    """Epoch-based warm-up disables the gate while the library still accumulates."""

    def test_gate_buffer_defaults_on(self) -> None:
        model, _ = _make_model(use_wavelet_prototype=True)
        assert bool(model._wavelet_gate_enabled)

    def test_gate_buffer_not_in_state_dict(self) -> None:
        model, _ = _make_model(use_wavelet_prototype=True)
        assert "_wavelet_gate_enabled" not in model.state_dict()

    def test_gate_disabled_but_library_built(self) -> None:
        model, hs = _make_model(use_wavelet_prototype=True, wavelet_min_protos_for_gate=1)
        model.train()
        model._wavelet_gate_enabled.fill_(False)
        outputs = model(torch.ones(2, 3, 8, 8), _make_targets())
        assert model._wavelet_library is not None
        assert model._wavelet_library.counts.sum().item() > 0
        assert torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])

    def test_min_protos_guard_forces_one(self) -> None:
        # Two GT boxes per class < wavelet_min_protos_for_gate=3 → gate forced to 1.0.
        model, hs = _make_model(use_wavelet_prototype=True, wavelet_min_protos_for_gate=3)
        model.train()
        outputs = model(torch.ones(2, 3, 8, 8), _make_targets())
        assert torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])


class TestWarmupCallback:
    """WaveletGateWarmupCallback flips the gate buffer by epoch."""

    def test_flag_flips_with_epoch(self) -> None:
        from rfdetr.training.callbacks.wavelet_prototype import WaveletGateWarmupCallback

        model, _ = _make_model(use_wavelet_prototype=True, wavelet_warmup_epochs=3)
        config = types.SimpleNamespace(wavelet_warmup_epochs=3, use_wavelet_prototype=True)
        module = types.SimpleNamespace(model=model, model_config=config)

        trainer = MagicMock()
        callback = WaveletGateWarmupCallback()
        trainer.current_epoch = 2
        callback.on_train_epoch_start(trainer, module)
        assert bool(model._wavelet_gate_enabled) is False
        trainer.current_epoch = 3
        callback.on_train_epoch_start(trainer, module)
        assert bool(model._wavelet_gate_enabled) is True

    def test_warmup_zero_disables_callback_effect(self) -> None:
        from rfdetr.training.callbacks.wavelet_prototype import WaveletGateWarmupCallback

        model, _ = _make_model(use_wavelet_prototype=True, wavelet_warmup_epochs=0)
        config = types.SimpleNamespace(wavelet_warmup_epochs=0, use_wavelet_prototype=True)
        module = types.SimpleNamespace(model=model, model_config=config)

        trainer = MagicMock()
        callback = WaveletGateWarmupCallback()
        trainer.current_epoch = 0
        callback.on_train_epoch_start(trainer, module)
        assert bool(model._wavelet_gate_enabled) is True


class TestSaveCallback:
    """WaveletPrototypeSaveCallback persists the online library on the main rank."""

    def test_save_writes_library(self, tmp_path: Path) -> None:
        from rfdetr.training.callbacks.wavelet_prototype import WaveletPrototypeSaveCallback

        model, _ = _make_model(use_wavelet_prototype=True)
        model.train()
        model(torch.ones(2, 3, 8, 8), _make_targets())  # build the library from GT boxes
        config = types.SimpleNamespace(use_wavelet_prototype=True)
        module = types.SimpleNamespace(model=model, model_config=config)
        trainer = MagicMock()
        trainer.is_global_zero = True
        callback = WaveletPrototypeSaveCallback(output_dir=str(tmp_path))
        callback.on_train_end(trainer, module)
        out = tmp_path / "wavelet_prototypes.pt"
        assert out.is_file()
        loaded = WaveletPrototypeLibrary.load(out)
        assert loaded.counts.sum().item() > 0

    def test_skipped_off_main_rank(self, tmp_path: Path) -> None:
        from rfdetr.training.callbacks.wavelet_prototype import WaveletPrototypeSaveCallback

        model, _ = _make_model(use_wavelet_prototype=True)
        config = types.SimpleNamespace(use_wavelet_prototype=True)
        module = types.SimpleNamespace(model=model, model_config=config)
        trainer = MagicMock()
        trainer.is_global_zero = False
        callback = WaveletPrototypeSaveCallback(output_dir=str(tmp_path))
        callback.on_train_end(trainer, module)
        assert not (tmp_path / "wavelet_prototypes.pt").exists()


class TestLearnableGate:
    """The learnable gate: stride-4 refine branch, MLP gate, and pred_gate/raw emission."""

    def test_modules_created_only_when_flag_on(self) -> None:
        off, _ = _make_model(use_wavelet_prototype=True)
        assert off.wavelet_refine is None
        assert off.wavelet_gate_net is None
        on, _ = _make_model(use_wavelet_prototype=True, wavelet_learnable_gate=True, wavelet_gate_hidden=16)
        assert on.wavelet_refine is not None
        assert on.wavelet_gate_net is not None

    def test_state_dict_includes_new_params_when_flag_on(self) -> None:
        on, _ = _make_model(use_wavelet_prototype=True, wavelet_learnable_gate=True, wavelet_gate_hidden=16)
        keys = on.state_dict().keys()
        assert any(k.startswith("wavelet_refine.") for k in keys)
        assert any(k.startswith("wavelet_gate_net.") for k in keys)
        on.load_state_dict(on.state_dict(), strict=True)
        off, _ = _make_model(use_wavelet_prototype=True)
        assert not any("wavelet_refine." in k or "wavelet_gate_net." in k for k in off.state_dict())

    def test_refine_branch_starts_identity(self) -> None:
        model, _ = _make_model(use_wavelet_prototype=True, wavelet_learnable_gate=True, wavelet_gate_hidden=16)
        feat = model.backbone.return_value[0][0].tensors
        base = F.interpolate(feat, scale_factor=4, mode="bilinear", align_corners=False)
        wavelet_feature = base + model.wavelet_refine(feat)
        assert torch.allclose(wavelet_feature, base, atol=1e-6)

    def test_forward_emits_gate_and_raw(self) -> None:
        model, _ = _make_model(
            use_wavelet_prototype=True,
            wavelet_learnable_gate=True,
            wavelet_min_protos_for_gate=1,
            wavelet_gate_hidden=16,
        )
        model.train()
        outputs = model(torch.ones(2, 3, 8, 8), _make_targets())
        assert outputs["pred_logits_raw"].shape == (2, 2, 3)
        assert outputs["pred_gate"].shape == (2, 2)
        assert outputs["pred_gate_valid"].shape == (2, 2)
        # Init gate is sigmoid(3) ~ 0.95 (fc2 zero, bias 3.0) so suppression is negligible.
        assert bool((outputs["pred_gate"] > 0.5).all())
        assert bool((outputs["pred_gate"] <= 1.0).all())

    def test_no_gate_outputs_without_flag(self) -> None:
        model, _ = _make_model(use_wavelet_prototype=True)
        model.train()
        outputs = model(torch.ones(2, 3, 8, 8), _make_targets())
        assert "pred_gate" not in outputs
        assert "pred_logits_raw" not in outputs

    def test_gate_gradient_reaches_refine_and_net_only(self) -> None:
        model, _ = _make_model(
            use_wavelet_prototype=True,
            wavelet_learnable_gate=True,
            wavelet_min_protos_for_gate=1,
            wavelet_gate_hidden=16,
        )
        model.train()
        outputs = model(torch.ones(2, 3, 8, 8), _make_targets())
        outputs["pred_gate"].square().mean().backward()
        # Gradient flows into the refine branch and the gate MLP via the differentiable sims.
        assert model.wavelet_refine.conv1.weight.grad is not None
        assert torch.isfinite(model.wavelet_refine.conv1.weight.grad).all()
        assert model.wavelet_gate_net.fc1.weight.grad is not None
        # The detached logit offset must not back-propagate into the class head from pred_gate.
        assert model.class_embed.weight.grad is None

    def test_detection_loss_reaches_class_head(self) -> None:
        hs = torch.randn(_NUM_DECODER_LAYERS, 2, 2, 8, requires_grad=True)
        model, _ = _make_model(
            use_wavelet_prototype=True,
            wavelet_learnable_gate=True,
            wavelet_min_protos_for_gate=1,
            wavelet_gate_hidden=16,
            hs=hs,
        )
        model.train()
        outputs = model(torch.ones(2, 3, 8, 8), _make_targets())
        # The gated logits must stay differentiable into the class head.
        outputs["pred_logits"].square().mean().backward()
        assert model.class_embed.weight.grad is not None
