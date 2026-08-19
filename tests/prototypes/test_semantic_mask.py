# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for :mod:`rfdetr.prototypes.semantic_mask`."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from rfdetr.prototypes.semantic_mask import SemanticMask


class TestMaskConstruction:
    """The per-class channel mask matches ReSet's reference semantics."""

    def test_base_row_matches_reference_scatter(self) -> None:
        mask = SemanticMask.from_dict(
            {"base": {"a": {"indices": {"0": 1.0, "1": 0.5}}}, "novel": {}},
            embed_dim=4,
        )
        proto = torch.ones(1, 4)
        out = mask.mask_prototypes(proto, ["a"])

        threshold_values, _ = mask._base_threshold(proto.device, proto.dtype)
        threshold = threshold_values[0]
        rank_vals = torch.sigmoid((threshold - torch.arange(2)) / 2.0)
        expected = torch.zeros(4)
        expected[0] = rank_vals[0]
        expected[1] = rank_vals[1]
        assert torch.allclose(out[0], expected)

    def test_base_uses_per_class_threshold(self) -> None:
        # Two base classes with different channel counts get different thresholds.
        mask = SemanticMask.from_dict(
            {
                "base": {
                    "a": {"indices": {"0": 1.0, "1": 0.5}},
                    "b": {"indices": {"2": 1.0, "3": 0.8, "4": 0.3}},
                },
                "novel": {},
            },
            embed_dim=8,
        )
        proto = torch.ones(2, 8)
        mask.mask_prototypes(proto, ["a", "b"])
        threshold_values, _ = mask._base_threshold(proto.device, proto.dtype)
        assert threshold_values[0] > 0
        assert threshold_values[1] > threshold_values[0]

    def test_novel_uses_base_mean_capped_at_max_rank(self) -> None:
        mask = SemanticMask.from_dict(
            {
                "base": {"a": {"indices": {"0": 1.0, "1": 0.5}}},
                "novel": {"b": {"indices": {"2": 1.0, "3": 0.5, "4": 0.1, "5": 0.1}}},
            },
            embed_dim=8,
        )
        proto = torch.ones(2, 8)
        out = mask.mask_prototypes(proto, ["a", "b"])
        threshold_values, base_mean = mask._base_threshold(proto.device, proto.dtype)
        # b is novel: threshold = min(base_mean, max_rank=3); base_mean < 3 here.
        b_threshold = torch.minimum(base_mean, torch.tensor(3.0))
        b_expected = torch.zeros(8)
        b_expected[torch.tensor([2, 3, 4, 5])] = torch.sigmoid((b_threshold - torch.arange(4)) / 2.0)
        assert torch.allclose(out[1], b_expected)

    def test_smoothness_changes_values(self) -> None:
        data = {"base": {"a": {"indices": {"0": 1.0, "1": 0.5}}}, "novel": {}}
        mask2 = SemanticMask.from_dict(data, embed_dim=4, threshold_smoothness=2.0)
        mask8 = SemanticMask.from_dict(data, embed_dim=4, threshold_smoothness=8.0)
        proto = torch.ones(1, 4)
        assert not torch.allclose(
            mask2.mask_prototypes(proto, ["a"]),
            mask8.mask_prototypes(proto, ["a"]),
        )

    def test_empty_indices_passthrough(self) -> None:
        mask = SemanticMask.from_dict({"base": {"a": {"indices": {}}}, "novel": {}}, embed_dim=4)
        proto = torch.ones(1, 4)
        assert torch.allclose(mask.mask_prototypes(proto, ["a"]), proto)

    def test_unknown_class_passthrough(self) -> None:
        mask = SemanticMask.from_dict({"base": {"a": {"indices": {"0": 1.0}}}, "novel": {}}, embed_dim=4)
        proto = torch.ones(1, 4)
        assert torch.allclose(mask.mask_prototypes(proto, ["zzz"]), proto)

    def test_2d_and_3d_prototypes(self) -> None:
        mask = SemanticMask.from_dict(
            {"base": {"a": {"indices": {"0": 1.0, "1": 0.5}}}, "novel": {}},
            embed_dim=4,
        )
        proto2d = torch.ones(1, 4)
        proto3d = torch.ones(1, 3, 4)
        out2d = mask.mask_prototypes(proto2d, ["a"])
        out3d = mask.mask_prototypes(proto3d, ["a"])
        assert out3d.shape == (1, 3, 4)
        assert torch.allclose(out3d[:, 0], out2d)
        assert torch.allclose(out3d[:, 1], out2d)

    def test_invalid_dim_is_rejected(self) -> None:
        mask = SemanticMask.from_dict({"base": {"a": {"indices": {"0": 1.0}}}, "novel": {}}, embed_dim=4)
        with pytest.raises(ValueError):
            mask.mask_prototypes(torch.ones(1, 1, 1, 4), ["a"])

    def test_class_name_count_mismatch_is_rejected(self) -> None:
        mask = SemanticMask.from_dict({"base": {"a": {"indices": {"0": 1.0}}}, "novel": {}}, embed_dim=4)
        with pytest.raises(ValueError):
            mask.mask_prototypes(torch.ones(2, 4), ["a"])


class TestThresholdInit:
    """Threshold buffer/parameter initialisation mirrors ReSet."""

    def test_base_rank_max_buffer(self) -> None:
        mask = SemanticMask.from_dict(
            {
                "base": {
                    "a": {"indices": {"0": 1.0, "1": 0.5}},
                    "b": {"indices": {"2": 1.0}},
                },
                "novel": {},
            },
            embed_dim=4,
        )
        assert mask.semantic_mask_base_rank_max.tolist() == [1.0, 0.0]

    def test_parameter_init_logit(self) -> None:
        mask = SemanticMask.from_dict(
            {"base": {"a": {"indices": {"0": 1.0, "1": 0.5}}}, "novel": {}},
            embed_dim=4,
        )
        # init_rank == max_rank == 1 → ratio clamps to (1 - eps) → logit = log((1-eps)/eps).
        expected = math.log((1.0 - 1e-6) / 1e-6)
        assert math.isclose(mask.semantic_mask_threshold_raw.item(), expected, rel_tol=1e-6)

    def test_single_channel_class_has_zero_param(self) -> None:
        mask = SemanticMask.from_dict({"base": {"a": {"indices": {"0": 1.0}}}, "novel": {}}, embed_dim=4)
        assert mask.semantic_mask_threshold_raw.item() == 0.0


class TestLoadingValidation:
    """Malformed semantic-mask data is rejected with a clear error."""

    def test_out_of_range_index_raises(self) -> None:
        with pytest.raises(ValueError):
            SemanticMask.from_dict({"base": {"a": {"indices": {"0": 1.0, "9": 0.5}}}, "novel": {}}, embed_dim=4)

    def test_duplicate_index_raises(self) -> None:
        with pytest.raises(ValueError):
            SemanticMask.from_dict({"base": {"a": {"indices": [0, 0]}}, "novel": {}}, embed_dim=4)

    def test_missing_sections_raises(self) -> None:
        with pytest.raises(ValueError):
            SemanticMask.from_dict({"base": {}}, embed_dim=4)

    def test_bad_indices_type_raises(self) -> None:
        with pytest.raises(ValueError):
            SemanticMask.from_dict({"base": {"a": {"indices": 42}}, "novel": {}}, embed_dim=4)

    def test_non_object_class_entry_raises(self) -> None:
        with pytest.raises(ValueError):
            SemanticMask.from_dict({"base": {"a": [0, 1]}, "novel": {}}, embed_dim=4)

    def test_missing_json_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            SemanticMask.from_json(tmp_path / "does_not_exist.json", embed_dim=4)


class TestSerialization:
    """Save / to_dict round-trips reproduce the same masks."""

    def test_save_load_roundtrip(self, tmp_path: Path) -> None:
        data = {"base": {"a": {"indices": {"0": 1.0, "1": 0.5}}}, "novel": {"b": {"indices": [2, 3]}}}
        mask = SemanticMask.from_dict(data, embed_dim=8)
        path = tmp_path / "mask.json"
        mask.save(path)
        reloaded = SemanticMask.from_json(path, embed_dim=8)
        proto = torch.ones(2, 8)
        assert torch.allclose(
            mask.mask_prototypes(proto, ["a", "b"]),
            reloaded.mask_prototypes(proto, ["a", "b"]),
        )

    def test_to_dict_schema(self) -> None:
        mask = SemanticMask.from_dict(
            {"base": {"a": {"indices": {"0": 1.0, "1": 0.5}}}, "novel": {"b": {"indices": [2, 3]}}},
            embed_dim=8,
        )
        data = mask.to_dict()
        assert set(data.keys()) == {"base", "novel"}
        assert data["base"]["a"]["indices"] == {"0": 1.0, "1": 0.5}
        assert data["novel"]["b"]["indices"] == {"2": 0.0, "3": 0.0}

    def test_base_names_and_covered(self) -> None:
        mask = SemanticMask.from_dict(
            {"base": {"a": {"indices": {"0": 1.0}}}, "novel": {"b": {"indices": {"1": 1.0}}}},
            embed_dim=4,
        )
        assert mask.base_names == ["a"]
        assert mask.novel_names == ["b"]
        assert mask.covered("a")
        assert mask.covered("b")
        assert not mask.covered("c")
