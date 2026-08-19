# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the optional prototype classification head in LWDETR.

Covers the eval-only prototype branch: lazy classifier build, linear-head fallback, TSMa semantic-mask application, and
config plumbing.  The model is built with MagicMock backbone/transformer objects (same pattern as
``tests/models/test_lwdetr_keypoints.py``) so no heavy DINOv2 weights load.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from rfdetr.models.lwdetr import LWDETR, build_model
from rfdetr.prototypes.classifier import PrototypeClassifier
from rfdetr.utilities.tensors import NestedTensor

_NUM_DECODER_LAYERS = 2


def _build_feature_batch(batch_size: int, hidden_dim: int) -> list[NestedTensor]:
    """Build the single feature map consumed by the mocked backbone."""
    return [
        NestedTensor(
            torch.zeros(batch_size, hidden_dim, 4, 4),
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
    prototype and linear-head outputs directly.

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


def _write_prototypes(
    tmp_path: Path,
    *,
    hidden_dim: int = 8,
    num_classes_fg: int = 2,
    class_names: list[str] | None = None,
    background_logit: float | None = None,
    seed: int = 0,
    backfill_names: bool = True,
) -> Path:
    """Write a classifier payload to ``tmp_path/prototypes.pkl`` and return its path.

    ``backfill_names=False`` writes the payload with ``class_names=None`` (the classifier's own default), letting tests
    exercise the missing-names path.
    """
    if class_names is None and backfill_names:
        class_names = [f"class_{i}" for i in range(num_classes_fg)]
    generator = torch.Generator().manual_seed(seed)
    prototypes = torch.randn(num_classes_fg, 1, hidden_dim, generator=generator)
    clf = PrototypeClassifier.from_prototypes(
        prototypes,
        class_names=class_names,
        background_logit=background_logit,
    )
    path = tmp_path / "prototypes.pkl"
    clf.save(path)
    return path


def _write_mask(tmp_path: Path, embed_dim: int, base: object, novel: object) -> Path:
    """Write a ReSet-format semantic-mask JSON and return its path."""
    path = tmp_path / "mask.json"
    path.write_text(json.dumps({"base": base, "novel": novel}))
    return path


class TestLinearHeadDefault:
    """With the prototype head off, behaviour is byte-identical to the default model."""

    def test_eval_uses_linear_head(self) -> None:
        model, hs = _make_model()
        model.eval()
        outputs = model(torch.ones(2, 3, 8, 8))
        assert torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])

    def test_state_dict_has_no_prototype_keys(self) -> None:
        model, _ = _make_model(use_prototype_head=True, prototype_path="ignored.pkl")
        keys = model.state_dict().keys()
        assert not any("prototype" in k or "semantic" in k for k in keys)

    def test_state_dict_round_trips_strict(self) -> None:
        model, _ = _make_model()
        model.load_state_dict(model.state_dict(), strict=True)

    def test_prototype_classifier_not_built_before_eval(self, tmp_path: Path) -> None:
        proto_path = _write_prototypes(tmp_path)
        model, _ = _make_model(use_prototype_head=True, prototype_path=str(proto_path))
        assert model._prototype_classifier is None
        assert model._semantic_mask_module is None
        # Training forward never touches the prototype path either.
        model.train()
        model(torch.ones(2, 3, 8, 8))
        assert model._prototype_classifier is None


class TestPrototypeBranchEval:
    """The eval prototype branch replaces the linear head output."""

    def _proto_model(self, tmp_path: Path, **kwargs: object) -> tuple[LWDETR, torch.Tensor]:
        proto_path = _write_prototypes(tmp_path)
        return _make_model(
            use_prototype_head=True,
            prototype_path=str(proto_path),
            **kwargs,
        )

    def test_eval_uses_prototype_head(self, tmp_path: Path) -> None:
        model, hs = self._proto_model(tmp_path)
        model.eval()
        outputs = model(torch.ones(2, 3, 8, 8))
        assert outputs["pred_logits"].shape == (2, 2, 3)
        # Prototype logits differ from the linear head (cosine vs dot-product, no bg bias).
        assert not torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])

    def test_lazy_build_caches_classifier(self, tmp_path: Path) -> None:
        model, _ = self._proto_model(tmp_path)
        model.eval()
        assert model._prototype_classifier is None
        model(torch.ones(2, 3, 8, 8))
        clf = model._prototype_classifier
        assert clf is not None
        assert clf.prototypes.shape == (2, 1, 8)
        assert clf.class_names == ["class_0", "class_1"]

    def test_train_keeps_linear_head(self, tmp_path: Path) -> None:
        model, hs = self._proto_model(tmp_path)
        model.train()
        outputs = model(torch.ones(2, 3, 8, 8))
        assert torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])
        assert model._prototype_classifier is None

    def test_background_logit_none_pads_background(self, tmp_path: Path) -> None:
        model, _ = self._proto_model(tmp_path)  # prototype file has background_logit=None
        model.eval()
        outputs = model(torch.ones(2, 3, 8, 8))
        assert outputs["pred_logits"].shape == (2, 2, 3)
        assert torch.allclose(outputs["pred_logits"][..., 2], torch.zeros(2, 2))

    def test_background_logit_override_applies(self, tmp_path: Path) -> None:
        model, _ = self._proto_model(tmp_path, prototype_background_logit=-2.0)
        model.eval()
        outputs = model(torch.ones(2, 3, 8, 8))
        assert torch.allclose(outputs["pred_logits"][..., 2], torch.full((2, 2), -2.0))

    def test_forward_reuses_cached_classifier(self, tmp_path: Path) -> None:
        model, _ = self._proto_model(tmp_path)
        model.eval()
        model(torch.ones(2, 3, 8, 8))
        first = model._prototype_classifier
        assert first is not None
        model(torch.ones(2, 3, 8, 8))
        assert model._prototype_classifier is first

    def test_dtype_change_remounts_classifier(self, tmp_path: Path) -> None:
        model, _ = self._proto_model(tmp_path)
        model.eval()
        model(torch.ones(2, 3, 8, 8))
        first = model._prototype_classifier
        assert first is not None and first.prototypes.dtype == torch.float32

        # Half the model and feed float16 decoder embeddings: the cached float32
        # classifier no longer matches hs.dtype, so forward must re-mount it
        # (nn.Module.to() converts in place and returns self, identity unchanged).
        model.half()
        transformer = model.transformer
        ret = transformer.return_value
        hs16 = torch.randn(_NUM_DECODER_LAYERS, 2, 2, 8, dtype=torch.float16)
        ref, hs_enc, ref_enc = ret[1], ret[2], ret[3]
        transformer.return_value = (hs16, ref.half(), hs_enc, ref_enc)
        model(torch.ones(2, 3, 8, 8))
        remounted = model._prototype_classifier
        assert remounted is first  # same object, converted in place
        assert remounted.prototypes.dtype == torch.float16

    def test_reinitialize_detection_head_clears_cache(self, tmp_path: Path) -> None:
        model, _ = self._proto_model(tmp_path)
        model.eval()
        model(torch.ones(2, 3, 8, 8))
        assert model._prototype_classifier is not None
        model.reinitialize_detection_head(3)
        assert model._prototype_classifier is None
        assert model._semantic_mask_module is None


class TestFallbacksAndValidation:
    """Missing/malformed prototype files degrade gracefully or raise ValueError."""

    def test_missing_path_falls_back_with_warning(self, tmp_path: Path) -> None:
        model, hs = _make_model(use_prototype_head=True, prototype_path=str(tmp_path / "nope.pkl"))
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
        assert torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])
        assert any("prototype_path" in r.getMessage() for r in records)
        # Warning fires exactly once.
        model(torch.ones(2, 3, 8, 8))
        assert sum("prototype_path" in r.getMessage() for r in records) == 1

    def test_disabled_when_flag_off_ignores_missing_path(self, tmp_path: Path) -> None:
        model, hs = _make_model(use_prototype_head=False, prototype_path=str(tmp_path / "nope.pkl"))
        model.eval()
        outputs = model(torch.ones(2, 3, 8, 8))
        assert torch.allclose(outputs["pred_logits"], model.class_embed(hs)[-1])

    def test_class_count_mismatch_raises(self, tmp_path: Path) -> None:
        # One foreground class in the file, but class_embed expects two.
        proto_path = _write_prototypes(tmp_path, num_classes_fg=1, class_names=["a"])
        model, _ = _make_model(use_prototype_head=True, prototype_path=str(proto_path))
        model.eval()
        with pytest.raises(ValueError, match="foreground classes"):
            model(torch.ones(2, 3, 8, 8))

    def test_missing_class_names_raises(self, tmp_path: Path) -> None:
        proto_path = _write_prototypes(tmp_path, backfill_names=False)
        model, _ = _make_model(use_prototype_head=True, prototype_path=str(proto_path))
        model.eval()
        with pytest.raises(ValueError, match="class name"):
            model(torch.ones(2, 3, 8, 8))

    def test_duplicate_class_names_raises(self, tmp_path: Path) -> None:
        proto_path = _write_prototypes(tmp_path, class_names=["a", "a"])
        model, _ = _make_model(use_prototype_head=True, prototype_path=str(proto_path))
        model.eval()
        with pytest.raises(ValueError, match="duplicate"):
            model(torch.ones(2, 3, 8, 8))


class TestSemanticMaskApplication:
    """TSMa JSON masks the cached prototypes before scoring."""

    def test_mask_applied_to_cached_prototypes(self, tmp_path: Path) -> None:
        proto_path = _write_prototypes(tmp_path, seed=1)
        mask_path = _write_mask(
            tmp_path,
            embed_dim=8,
            base={"class_0": {"indices": {"0": 5.0}}},
            novel={"class_1": {"indices": {"1": 5.0}}},
        )
        model, _ = _make_model(
            use_prototype_head=True,
            prototype_path=str(proto_path),
            semantic_mask_path=str(mask_path),
        )
        model.eval()
        model(torch.ones(2, 3, 8, 8))
        clf = model._prototype_classifier
        assert clf is not None
        assert model._semantic_mask_module is not None
        saved = PrototypeClassifier.from_file(proto_path)
        # Channel 0/1 got a ~0.5 mask on the top-ranked channel, so vectors differ.
        assert not torch.allclose(clf.prototypes, saved.prototypes)

    def test_mask_uncovered_class_raises(self, tmp_path: Path) -> None:
        proto_path = _write_prototypes(tmp_path, class_names=["class_0", "class_1"])
        mask_path = _write_mask(
            tmp_path,
            embed_dim=8,
            base={"class_0": {"indices": {"0": 5.0}}},
            novel={},  # class_1 not covered
        )
        model, _ = _make_model(
            use_prototype_head=True,
            prototype_path=str(proto_path),
            semantic_mask_path=str(mask_path),
        )
        model.eval()
        with pytest.raises(ValueError, match="does not cover prototype classes"):
            model(torch.ones(2, 3, 8, 8))

    def test_mask_absent_when_path_empty(self, tmp_path: Path) -> None:
        proto_path = _write_prototypes(tmp_path)
        model, _ = _make_model(
            use_prototype_head=True,
            prototype_path=str(proto_path),
            semantic_mask_path="",
        )
        model.eval()
        model(torch.ones(2, 3, 8, 8))
        assert model._prototype_classifier is not None
        assert model._semantic_mask_module is None


class TestConfigPlumbing:
    """The five prototype fields flow from ModelConfig to build_model()."""

    def test_namespace_from_configs_exposes_fields(self) -> None:
        from rfdetr._namespace import _namespace_from_configs
        from rfdetr.config import RFDETRBaseConfig, TrainConfig

        mc = RFDETRBaseConfig(
            use_prototype_head=True,
            prototype_path="p.pkl",
            semantic_mask_path="m.json",
            semantic_mask_smoothness=3.5,
            prototype_background_logit=-1.0,
        )
        ns = _namespace_from_configs(mc, TrainConfig(dataset_dir="/tmp"))
        assert ns.use_prototype_head is True
        assert ns.prototype_path == "p.pkl"
        assert ns.semantic_mask_path == "m.json"
        assert ns.semantic_mask_smoothness == 3.5
        assert ns.prototype_background_logit == -1.0

    def test_namespace_defaults_off(self) -> None:
        from rfdetr._namespace import _namespace_from_configs
        from rfdetr.config import RFDETRBaseConfig, TrainConfig

        ns = _namespace_from_configs(RFDETRBaseConfig(num_classes=3), TrainConfig(dataset_dir="/tmp"))
        assert ns.use_prototype_head is False
        assert ns.prototype_path == ""
        assert ns.semantic_mask_path == ""
        assert ns.semantic_mask_smoothness == 2.0
        assert ns.prototype_background_logit is None

    def test_build_model_passes_prototype_args(self, tmp_path: Path) -> None:
        from rfdetr._namespace import _namespace_from_configs
        from rfdetr.config import RFDETRBaseConfig, TrainConfig

        mc = RFDETRBaseConfig(
            use_prototype_head=True,
            prototype_path=str(tmp_path / "p.pkl"),
            semantic_mask_path=str(tmp_path / "m.json"),
            semantic_mask_smoothness=4.0,
            prototype_background_logit=-1.0,
        )
        ns = _namespace_from_configs(mc, TrainConfig(dataset_dir="/tmp"))

        transformer = MagicMock()
        transformer.d_model = 8
        with (
            patch("rfdetr.models.lwdetr.build_backbone", return_value=MagicMock()),
            patch("rfdetr.models.lwdetr.build_transformer", return_value=transformer),
        ):
            model = build_model(ns)

        assert model.use_prototype_head is True
        assert model.prototype_path == str(tmp_path / "p.pkl")
        assert model.semantic_mask_path == str(tmp_path / "m.json")
        assert model.semantic_mask_smoothness == 4.0
        assert model.prototype_background_logit == -1.0
