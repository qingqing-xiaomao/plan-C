# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for :mod:`rfdetr.prototypes.saliency`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from rfdetr.prototypes.extract import ExtractedTokens
from rfdetr.prototypes.saliency import build_semantic_mask_json, compute_channel_saliency, main, save_semantic_mask_json

_CLASS_NAMES = ["a", "b", "c"]


def _three_class_tokens() -> tuple[torch.Tensor, torch.Tensor]:
    """Three classes peaking on channels ``{0}``, ``{1}`` and ``{2}`` (dim=3)."""
    generator = torch.Generator().manual_seed(7)
    clusters = []
    for class_id in range(3):
        mean = torch.zeros(3)
        mean[class_id] = 3.0
        clusters.append(mean + 0.1 * torch.randn(20, 3, generator=generator))
    tokens = torch.cat(clusters)
    labels = torch.tensor([c for c in range(3) for _ in range(20)], dtype=torch.long)
    return tokens, labels


class TestComputeChannelSaliency:
    """Per-class channel saliency matches the reference formula."""

    def test_matches_reference_formula(self) -> None:
        tokens, labels = _three_class_tokens()
        sal = compute_channel_saliency(tokens, labels, _CLASS_NAMES)

        num_classes = len(_CLASS_NAMES)
        mu_c = torch.stack([tokens[labels == c].mean(dim=0) for c in range(num_classes)])
        mu = tokens.mean(dim=0)
        within_var = ((tokens - mu_c[labels]) ** 2).mean(dim=0)
        prominence = (mu_c > mu).sum(dim=0)
        idf = torch.log(torch.tensor(float(num_classes)) / (1.0 + prominence))
        ref = (mu_c - mu) / torch.sqrt(within_var + 1e-6) * idf

        for class_id, name in enumerate(_CLASS_NAMES):
            got = torch.tensor([sal[name][d] for d in range(tokens.shape[1])])
            assert torch.allclose(ref[class_id], got, atol=1e-6)

    def test_top_channel_follows_class_peak(self) -> None:
        tokens, labels = _three_class_tokens()
        sal = compute_channel_saliency(tokens, labels, _CLASS_NAMES)
        assert sorted(sal["a"], key=lambda c: -sal["a"][c])[0] == 0
        assert sorted(sal["b"], key=lambda c: -sal["b"][c])[0] == 1
        assert sorted(sal["c"], key=lambda c: -sal["c"][c])[0] == 2

    def test_scores_are_positive_on_peaks(self) -> None:
        tokens, labels = _three_class_tokens()
        sal = compute_channel_saliency(tokens, labels, _CLASS_NAMES)
        # idf = log(3/2) > 0 here, so the z-score dominates and peak channels are positive.
        assert sal["a"][0] > 0
        assert sal["a"][1] < 0

    def test_deterministic(self) -> None:
        tokens, labels = _three_class_tokens()
        assert compute_channel_saliency(tokens, labels, _CLASS_NAMES) == compute_channel_saliency(
            tokens, labels, _CLASS_NAMES
        )

    def test_empty_tokens_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            compute_channel_saliency(torch.empty(0, 3), torch.empty(0, dtype=torch.long), ["a"])

    def test_non_contiguous_labels_are_rejected(self) -> None:
        tokens = torch.rand(6, 3)
        labels = torch.tensor([0, 0, 1, 1, 3, 3])  # class 2 missing
        with pytest.raises(ValueError):
            compute_channel_saliency(tokens, labels, ["a", "b", "c", "d"])

    def test_unrepresented_class_is_rejected(self) -> None:
        tokens = torch.rand(6, 3)
        labels = torch.tensor([0, 0, 0, 0, 0, 0])
        with pytest.raises(ValueError):
            compute_channel_saliency(tokens, labels, _CLASS_NAMES)

    def test_out_of_range_labels_are_rejected(self) -> None:
        tokens = torch.rand(6, 3)
        labels = torch.tensor([0, 1, 0, 1, 0, 1])
        with pytest.raises(ValueError):
            compute_channel_saliency(tokens, labels, ["a"])

    def test_label_count_mismatch_is_rejected(self) -> None:
        tokens = torch.rand(6, 3)
        labels = torch.tensor([0, 0, 0, 0, 0, 0])
        with pytest.raises(ValueError):
            compute_channel_saliency(tokens, labels, ["a", "b"])


class TestBuildSemanticMaskJson:
    """Assembling the ReSet-format JSON from the saliency map."""

    def test_json_schema_and_topk(self) -> None:
        tokens, labels = _three_class_tokens()
        data = build_semantic_mask_json(
            tokens,
            labels,
            _CLASS_NAMES,
            base_classes=["a"],
            novel_classes=["b", "c"],
            top_k=1,
        )
        assert set(data.keys()) == {"base", "novel"}
        assert set(data["base"]["a"]["indices"].keys()) == {"0"}
        assert set(data["novel"]["b"]["indices"].keys()) == {"1"}
        assert set(data["novel"]["c"]["indices"].keys()) == {"2"}
        assert all(isinstance(v, float) for v in data["base"]["a"]["indices"].values())

    def test_split_mismatch_raises(self) -> None:
        tokens, labels = _three_class_tokens()
        with pytest.raises(ValueError):
            build_semantic_mask_json(tokens, labels, _CLASS_NAMES, base_classes=["a"], novel_classes=[], top_k=1)

    def test_overlap_raises(self) -> None:
        tokens, labels = _three_class_tokens()
        with pytest.raises(ValueError):
            build_semantic_mask_json(
                tokens,
                labels,
                _CLASS_NAMES,
                base_classes=["a", "b"],
                novel_classes=["b"],
                top_k=1,
            )

    def test_extra_class_raises(self) -> None:
        tokens, labels = _three_class_tokens()
        with pytest.raises(ValueError):
            build_semantic_mask_json(
                tokens,
                labels,
                _CLASS_NAMES,
                base_classes=["a"],
                novel_classes=["b", "c", "d"],
                top_k=1,
            )

    def test_invalid_topk_raises(self) -> None:
        tokens, labels = _three_class_tokens()
        with pytest.raises(ValueError):
            build_semantic_mask_json(
                tokens, labels, _CLASS_NAMES, base_classes=["a"], novel_classes=["b", "c"], top_k=0
            )

    def test_deterministic(self) -> None:
        tokens, labels = _three_class_tokens()
        kwargs = dict(base_classes=["a"], novel_classes=["b", "c"], top_k=1)
        assert build_semantic_mask_json(tokens, labels, _CLASS_NAMES, **kwargs) == build_semantic_mask_json(
            tokens, labels, _CLASS_NAMES, **kwargs
        )


class TestSaveLoad:
    """The generated JSON round-trips through SemanticMask."""

    def test_output_consumable_by_semantic_mask(self, tmp_path: Path) -> None:
        tokens, labels = _three_class_tokens()
        data = build_semantic_mask_json(
            tokens, labels, _CLASS_NAMES, base_classes=["a"], novel_classes=["b", "c"], top_k=1
        )
        path = tmp_path / "mask.json"
        save_semantic_mask_json(path, data)

        from rfdetr.prototypes.semantic_mask import SemanticMask

        mask = SemanticMask.from_json(path, embed_dim=3)
        assert mask.covered("a")
        assert mask.covered("b")
        proto = torch.ones(3, 3)
        assert mask.mask_prototypes(proto, _CLASS_NAMES).shape == (3, 3)


class TestCliMain:
    """End-to-end CLI: ExtractedTokens payload → semantic-mask JSON."""

    def _write_payload(self, tmp_path: Path, *, class_names: list[str] | None = None) -> Path:
        tokens, labels = _three_class_tokens()
        path = tmp_path / "tokens.pkl"
        ExtractedTokens(tokens=tokens, labels=labels, class_names=class_names).save(path)
        return path

    def test_cli_writes_json(self, tmp_path: Path) -> None:
        inp = self._write_payload(tmp_path, class_names=_CLASS_NAMES)
        out = tmp_path / "mask.json"
        main(["--input", str(inp), "--out", str(out), "--top-k", "1", "--base", "a", "--novel", "b,c"])
        data = json.loads(out.read_text())
        assert set(data.keys()) == {"base", "novel"}
        assert set(data["base"]["a"]["indices"].keys()) == {"0"}
        assert set(data["novel"]["b"]["indices"].keys()) == {"1"}
        assert set(data["novel"]["c"]["indices"].keys()) == {"2"}

    def test_cli_deterministic(self, tmp_path: Path) -> None:
        inp = self._write_payload(tmp_path, class_names=_CLASS_NAMES)
        out1 = tmp_path / "mask1.json"
        out2 = tmp_path / "mask2.json"
        args = ["--input", str(inp), "--top-k", "1", "--base", "a", "--novel", "b,c"]
        main(args + ["--out", str(out1)])
        main(args + ["--out", str(out2)])
        assert json.loads(out1.read_text()) == json.loads(out2.read_text())

    def test_cli_class_names_fallback(self, tmp_path: Path) -> None:
        inp = self._write_payload(tmp_path, class_names=None)
        out = tmp_path / "mask.json"
        main(
            [
                "--input",
                str(inp),
                "--out",
                str(out),
                "--top-k",
                "1",
                "--base",
                "class_0",
                "--novel",
                "class_1,class_2",
            ]
        )
        data = json.loads(out.read_text())
        assert set(data["base"]["class_0"]["indices"].keys()) == {"0"}
