# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Unit tests for SetCriterion edge paths: _output_device and num_boxes_for_targets."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from rfdetr.models.criterion import SetCriterion


class _MatcherStub:
    """Minimal matcher that returns identity indices for every target in the batch."""

    def __call__(self, outputs, targets, group_detr=1):
        return [(torch.arange(len(t["labels"])), torch.arange(len(t["labels"]))) for t in targets]


def _bare_criterion() -> SetCriterion:
    """Return a SetCriterion with no losses so forward() is a no-op.

    Examples:
        >>> isinstance(_bare_criterion(), SetCriterion)
        True
    """
    criterion = SetCriterion.__new__(SetCriterion)
    criterion.training = True
    criterion.group_detr = 1
    criterion.sum_group_losses = False
    criterion.losses = []
    criterion.weight_dict = {}
    criterion.matcher = _MatcherStub()
    criterion.num_keypoints_per_class = []
    return criterion


class TestOutputDevice:
    """Tests for SetCriterion._output_device — probes top-level tensor values only."""

    def test_returns_device_of_first_tensor(self):
        """Device inferred from the first tensor value in outputs."""
        outputs = {"pred_logits": torch.zeros(1, 1, 1)}

        device = SetCriterion._output_device(outputs)

        assert device == torch.device("cpu")

    def test_raises_when_no_tensor_present(self):
        """ValueError raised when no top-level value is a tensor."""
        outputs = {"meta": "string_value", "count": 42}

        with pytest.raises(ValueError, match="at least one tensor"):
            SetCriterion._output_device(outputs)

    def test_skips_non_tensor_values(self):
        """Non-tensor entries at the top level are skipped; first tensor wins."""
        outputs = {"meta": "ignored", "pred_logits": torch.zeros(1, 1, 1)}

        device = SetCriterion._output_device(outputs)

        assert device == torch.device("cpu")


class TestNumBoxesForTargets:
    """Tests for SetCriterion.num_boxes_for_targets — clamp and empty-target edge cases."""

    def test_returns_tensor_gte_one(self):
        """Result must be clamped to >= 1.0 to prevent division by zero."""
        criterion = _bare_criterion()
        outputs = {"pred_logits": torch.zeros(1, 1, 1)}
        targets = [{"labels": torch.tensor([0, 1])}]

        result = criterion.num_boxes_for_targets(outputs, targets)

        assert result.item() >= 1.0

    def test_clamps_zero_box_count_to_one(self):
        """Empty targets (no labels) must clamp to 1.0 to avoid zero denominator."""
        criterion = _bare_criterion()
        outputs = {"pred_logits": torch.zeros(1, 1, 1)}
        targets = [{"labels": torch.zeros(0, dtype=torch.int64)}]

        result = criterion.num_boxes_for_targets(outputs, targets)

        assert result.item() == pytest.approx(1.0)

    def test_clamps_empty_target_list(self):
        """Empty target list (batch_size=0 edge case) must also clamp to 1.0."""
        criterion = _bare_criterion()
        outputs = {"pred_logits": torch.zeros(1, 1, 1)}
        targets = []

        result = criterion.num_boxes_for_targets(outputs, targets)

        assert result.item() == pytest.approx(1.0)

    def test_counts_labels_correctly(self):
        """Box count equals total number of labels across all targets in the batch."""
        criterion = _bare_criterion()
        outputs = {"pred_logits": torch.zeros(1, 1, 1)}
        targets = [
            {"labels": torch.tensor([0, 1])},
            {"labels": torch.tensor([0])},
        ]

        result = criterion.num_boxes_for_targets(outputs, targets)

        # 2 + 1 = 3 boxes; single-process so no all-reduce
        assert result.item() == pytest.approx(3.0)


class TestLossMasksEmptyMatch:
    """Tests for the dict-path zero-GT branch of SetCriterion.loss_masks."""

    def test_dict_path_zero_gt_stays_connected_to_graph(self):
        """Zero-match dict path returns a loss that back-propagates to every segmentation-head output."""
        criterion = _bare_criterion()
        spatial_features = torch.randn(1, 4, 8, 8, requires_grad=True)
        query_features = torch.randn(1, 5, 4, requires_grad=True)
        bias = torch.randn(1, requires_grad=True)
        outputs = {
            "pred_masks": {
                "spatial_features": spatial_features,
                "query_features": query_features,
                "bias": bias,
            }
        }
        empty = torch.empty(0, dtype=torch.long)
        indices = [(empty, empty)]

        losses = criterion.loss_masks(outputs, targets=[{}], indices=indices, num_boxes=1)

        assert losses["loss_mask_ce"].requires_grad
        (losses["loss_mask_ce"] + losses["loss_mask_dice"]).backward()
        assert spatial_features.grad is not None
        assert query_features.grad is not None
        assert bias.grad is not None


class TestLossGate:
    """BCE supervision for the learnable wavelet gate."""

    @staticmethod
    def _criterion(**overrides: object) -> SetCriterion:
        """Bare criterion with gate knobs set.

        Examples:
            >>> isinstance(TestLossGate._criterion(), SetCriterion)
            True
        """
        criterion = SetCriterion.__new__(SetCriterion)
        criterion.training = True
        criterion.num_classes = 3  # foreground 0..1, background slot 2
        criterion.wavelet_gate_neg_threshold = 0.3
        criterion.wavelet_gate_pos_weight = 2.0
        for k, v in overrides.items():
            setattr(criterion, k, v)
        return criterion

    def test_matched_positive_and_confident_unmatched_negative(self) -> None:
        criterion = self._criterion()
        gate = torch.tensor([[0.9, 0.1, 0.1], [0.9, 0.9, 0.1]])
        valid = torch.ones(2, 3, dtype=torch.bool)
        raw = torch.zeros(2, 3, 3)
        raw[0, 0, 0] = 2.0  # matched -> keep
        raw[0, 1, 0] = 2.0  # confident unmatched -> suppress
        raw[0, 2, :] = -3.0  # low-conf unmatched -> ignored
        raw[1, 0, 0] = 2.0  # matched -> keep
        raw[1, 1, 2] = 2.0  # argmax is the background slot -> ignored
        raw[1, 2, 0] = 2.0  # confident unmatched -> suppress
        outputs = {"pred_gate": gate, "pred_gate_valid": valid, "pred_logits_raw": raw}
        indices = [
            (torch.tensor([0]), torch.tensor([0])),  # image 0: query 0 matched
            (torch.tensor([0]), torch.tensor([0])),  # image 1: query 0 matched
        ]
        loss = criterion.loss_gate(outputs, [], indices, torch.tensor(1.0))
        assert "loss_gate" in loss
        g = torch.tensor([0.9, 0.9, 0.1, 0.1], dtype=torch.float32)
        t = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        w = torch.tensor([2.0, 2.0, 1.0, 1.0], dtype=torch.float32)
        expected = (F.binary_cross_entropy(g, t, reduction="none") * w).sum()
        assert torch.allclose(loss["loss_gate"], expected)

    def test_no_selected_returns_connected_zero(self) -> None:
        criterion = self._criterion()
        outputs = {
            "pred_gate": torch.ones(2, 2),
            "pred_gate_valid": torch.zeros(2, 2, dtype=torch.bool),
            "pred_logits_raw": torch.zeros(2, 2, 3),
        }
        loss = criterion.loss_gate(outputs, [], [(torch.tensor([0]), torch.tensor([0]))], torch.tensor(1.0))
        assert loss["loss_gate"].item() == 0.0

    def test_normalized_by_num_boxes(self) -> None:
        criterion = self._criterion()
        outputs = {
            "pred_gate": torch.tensor([[0.9, 0.1]]),
            "pred_gate_valid": torch.ones(1, 2, dtype=torch.bool),
            "pred_logits_raw": torch.tensor([[[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]),
        }
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        loss_4 = criterion.loss_gate(outputs, [], indices, torch.tensor(4.0))
        loss_1 = criterion.loss_gate(outputs, [], indices, torch.tensor(1.0))
        assert torch.allclose(loss_4["loss_gate"] * 4.0, loss_1["loss_gate"])

    def test_matcher_inputs_swaps_raw_when_present(self) -> None:
        d = {"pred_logits": torch.zeros(1), "pred_logits_raw": torch.ones(1)}
        out = SetCriterion._matcher_inputs(d)
        assert torch.equal(out["pred_logits"], d["pred_logits_raw"])
        d2 = {"pred_logits": torch.zeros(1)}
        out2 = SetCriterion._matcher_inputs(d2)
        assert torch.equal(out2["pred_logits"], d2["pred_logits"])
        assert "pred_logits_raw" not in out2
