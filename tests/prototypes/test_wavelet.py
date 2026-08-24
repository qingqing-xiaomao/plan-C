# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the wavelet-transform prototype library and multiplicative gate.

Covers the torch-native 2D Haar DWT, box-region wavelet descriptor extraction, the adaptive-threshold online prototype
library (80/20 EMA fusion, per-class cap), and the multiplicative log-space gate applied to detection logits.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from rfdetr.prototypes.wavelet import (
    WaveletPrototypeLibrary,
    adaptive_threshold,
    apply_gate_logits,
    box_descriptors,
    haar_2d,
    multiplicative_gate,
)


class TestHaarDWT:
    """One level of 2D Haar DWT via reshape/indexing."""

    def test_2x2_exact(self) -> None:
        x = torch.tensor([[[[1.0, 3.0], [5.0, 7.0]]]])
        ll, lh, hl, hh = haar_2d(x)
        assert torch.allclose(ll, torch.tensor([[[[8.0]]]]))
        assert torch.allclose(lh, torch.tensor([[[[-4.0]]]]))
        assert torch.allclose(hl, torch.tensor([[[[-2.0]]]]))
        assert torch.allclose(hh, torch.tensor([[[[0.0]]]]))

    def test_shape_preserved_half(self) -> None:
        x = torch.randn(2, 3, 4, 6)
        for sub in haar_2d(x):
            assert sub.shape == (2, 3, 2, 3)

    def test_odd_size_raises(self) -> None:
        with pytest.raises(ValueError):
            haar_2d(torch.randn(1, 1, 5, 4))
        with pytest.raises(ValueError):
            haar_2d(torch.randn(1, 1, 4, 5))

    def test_parseval_energy_preserved(self) -> None:
        # Orthonormal Haar: sum of subband energies equals the input energy.
        x = torch.randn(2, 3, 8, 8)
        subbands = haar_2d(x)
        total = sum(sub.square().sum() for sub in subbands)
        assert torch.allclose(total, x.square().sum(), atol=1e-5)


class TestAdaptiveThreshold:
    """Piecewise-linear fusion threshold tau(count)."""

    def test_boundaries(self) -> None:
        assert adaptive_threshold(0) == 0.6
        assert adaptive_threshold(2) == 0.6
        assert adaptive_threshold(3) == 0.6
        assert adaptive_threshold(10) == 0.85
        assert adaptive_threshold(11) == 0.85

    def test_monotone(self) -> None:
        vals = [adaptive_threshold(c) for c in range(0, 14)]
        assert vals == sorted(vals)


class TestBoxDescriptors:
    """Box-region wavelet descriptors from a single feature map."""

    def test_shape_and_unit_norm(self) -> None:
        feature = torch.randn(8, 16, 16)
        boxes = torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.25, 0.75, 0.3, 0.2]])
        desc = box_descriptors(feature, boxes)
        assert desc.shape == (2, 8 * 64 + 3 * 8)  # C*(roi//2)^2 + 3C
        assert torch.allclose(desc.norm(dim=-1), torch.ones(2), atol=1e-5)

    def test_constant_per_channel(self) -> None:
        c = 4
        feature = torch.arange(1, c + 1, dtype=torch.float32).view(c, 1, 1).expand(c, 16, 16)
        boxes = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
        desc = box_descriptors(feature, boxes)
        # LL spatial part: each channel block is 64 identical entries (constant feature).
        ll = desc[0, : c * 64].view(c, 64)
        assert torch.allclose(ll, ll[:, :1].expand(-1, 64), atol=1e-6)
        # Detail subband means are zero for a constant feature.
        assert torch.allclose(desc[0, c * 64 :], torch.zeros(3 * c), atol=1e-6)

    def test_constant_feature_translation_invariant(self) -> None:
        feature = torch.full((3, 16, 16), 0.5)
        b1 = torch.tensor([[0.5, 0.5, 0.4, 0.4]])
        b2 = torch.tensor([[0.3, 0.7, 0.5, 0.3]])
        assert torch.allclose(box_descriptors(feature, b1), box_descriptors(feature, b2))


class TestMultiplicativeGate:
    """gate = clamp(sim, 0, 1)**beta, floored at min_gate."""

    def test_math(self) -> None:
        sim = torch.tensor([0.5, 0.0, -0.5, 1.0, 0.8])
        gate = multiplicative_gate(sim, 4.0, 0.02)
        expected = torch.tensor([0.5**4, 0.02, 0.02, 1.0, 0.8**4])
        assert torch.allclose(gate, expected)

    def test_beta_one(self) -> None:
        sim = torch.tensor([0.3, 0.7])
        assert torch.allclose(multiplicative_gate(sim, 1.0, 0.02), torch.tensor([0.3, 0.7]))


class TestApplyGateLogits:
    """Add log(gate) to the predicted class column only."""

    def test_modifies_predicted_class_column(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        class_ids = torch.tensor([2, 1])
        gates = torch.tensor([0.5, 0.25])
        out = apply_gate_logits(logits, class_ids, gates)
        assert torch.allclose(out[0], torch.tensor([1.0, 2.0, 3.0 + math.log(0.5)]))
        assert torch.allclose(out[1], torch.tensor([4.0, 5.0 + math.log(0.25), 6.0]))

    def test_input_untouched(self) -> None:
        logits = torch.randn(3, 4)
        original = logits.clone()
        apply_gate_logits(logits, torch.tensor([1, 0, 3]), torch.tensor([0.5, 0.5, 0.5]))
        assert torch.equal(logits, original)

    def test_gates_synced_to_logits_dtype(self) -> None:
        # The gate library may live on a different dtype than the logits; the function must
        # sync gates defensively (avoids device/dtype mismatch on GPU during training).
        logits = torch.randn(2, 3, dtype=torch.float32)
        class_ids = torch.tensor([0, 1])
        gates = torch.tensor([0.5, 0.5], dtype=torch.float64)
        out = apply_gate_logits(logits, class_ids, gates)
        assert out.dtype == torch.float32
        assert out.shape == logits.shape


class TestWaveletPrototypeLibrary:
    """Online per-class prototype library with adaptive-threshold EMA fusion."""

    def test_first_descriptor_appends(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=2, descriptor_dim=4)
        v = F.normalize(torch.randn(4), dim=-1)
        lib.update_from_descriptors(v[None], torch.tensor([0]))
        assert lib.counts[0] == 1
        assert torch.allclose(lib.prototypes[0, 0], v)

    def test_base_forms_always_appended(self) -> None:
        # The first threshold_lo_n (3) samples per class always append — even identical ones —
        # so every class reaches at least 3 prototypes; the 4th identical sample then fuses.
        lib = WaveletPrototypeLibrary(num_classes=1, descriptor_dim=4)
        v = F.normalize(torch.tensor([1.0, 0, 0, 0]), dim=-1)
        lib.update_from_descriptors(v.repeat(4, 1), torch.zeros(4, dtype=torch.long))
        assert lib.counts[0] == 3
        assert torch.allclose(lib.prototypes[0, 0], v)

    def test_identical_descriptors_append_to_floor_then_fuse(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=2, descriptor_dim=4)
        v = F.normalize(torch.randn(4), dim=-1)
        for _ in range(3):
            lib.update_from_descriptors(v[None], torch.tensor([0]))
        assert lib.counts[0] == 3  # base forms always appended up to the floor
        lib.update_from_descriptors(v[None], torch.tensor([0]))
        assert lib.counts[0] == 3  # identical descriptor now fuses; count unchanged
        assert torch.allclose(lib.prototypes[0, 0], v)

    def test_orthogonal_descriptor_appends(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=1, descriptor_dim=4)
        v1 = torch.tensor([1.0, 0, 0, 0])
        v2 = torch.tensor([0.0, 1, 0, 0])
        lib.update_from_descriptors(torch.stack([v1, v2]), torch.tensor([0, 0]))
        assert lib.counts[0] == 2
        assert torch.allclose(lib.prototypes[0, 1], v2)

    def test_fusion_80_20_exact(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=1, descriptor_dim=4, max_prototypes_per_class=5)
        p = torch.tensor([1.0, 0, 0, 0])
        v = F.normalize(torch.tensor([0.95, math.sqrt(1 - 0.95**2), 0, 0]), dim=-1)
        assert torch.allclose(F.cosine_similarity(p, v, dim=-1), torch.tensor(0.95), atol=1e-5)
        # Seed three prototypes so the adaptive-threshold fusion path is active (count >= 3).
        lib.prototypes[0, 0] = p
        lib.prototypes[0, 1] = torch.tensor([0.0, 1, 0, 0])
        lib.prototypes[0, 2] = torch.tensor([0.0, 0, 1, 0])
        lib.counts[0] = 3
        lib.update_from_descriptors(v[None], torch.tensor([0]))
        expected = F.normalize(0.8 * p + 0.2 * v, dim=-1)
        assert torch.allclose(lib.prototypes[0, 0], expected, atol=1e-6)

    def test_max_cap_drops_low_sim(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=1, descriptor_dim=4, max_prototypes_per_class=3)
        basis = torch.eye(4)
        lib.update_from_descriptors(basis[:3], torch.zeros(3, dtype=torch.long))
        assert lib.counts[0] == 3
        new = F.normalize(torch.tensor([1.0, 1.0, 1.0, 0.0]), dim=-1)
        lib.update_from_descriptors(new[None], torch.tensor([0]))
        assert lib.counts[0] == 3
        # Stored prototypes are untouched when a new prototype would exceed the cap.
        assert torch.allclose(lib.prototypes[0, :3], basis[:3])

    def test_score_max_sim_and_padding_masked(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=2, descriptor_dim=4)
        lib.prototypes[0, 0] = torch.tensor([1.0, 0, 0, 0])
        lib.prototypes[1, 0] = torch.tensor([0.0, 1, 0, 0])
        lib.counts[0] = 1
        lib.counts[1] = 1
        desc = torch.tensor([[1.0, 0, 0, 0], [0.0, 1, 0, 0], [-1.0, 0, 0, 0]])
        ids = torch.tensor([0, 1, 0])
        out = lib.score(desc, ids)
        # Third row: sim = -1 vs class 0, NOT 0 (padded zero prototype must be masked).
        assert torch.allclose(out, torch.tensor([1.0, 1.0, -1.0]))

    def test_score_empty_class_is_one(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=2, descriptor_dim=4)
        desc = F.normalize(torch.randn(2, 4), dim=-1)
        assert torch.allclose(lib.score(desc, torch.tensor([0, 1])), torch.ones(2))

    def test_score_out_of_range_id_is_one(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=2, descriptor_dim=4)
        lib.prototypes[0, 0] = torch.tensor([1.0, 0, 0, 0])
        lib.counts[0] = 1
        desc = torch.tensor([[1.0, 0, 0, 0]])
        assert torch.allclose(lib.score(desc, torch.tensor([5])), torch.ones(1))

    def test_save_load_roundtrip(self, tmp_path) -> None:
        lib = WaveletPrototypeLibrary(num_classes=2, descriptor_dim=4, max_prototypes_per_class=7)
        lib.update_from_descriptors(F.normalize(torch.randn(4), dim=-1)[None], torch.tensor([0]))
        path = tmp_path / "lib.pt"
        lib.save(path)
        loaded = WaveletPrototypeLibrary.load(path)
        assert torch.equal(loaded.prototypes, lib.prototypes)
        assert torch.equal(loaded.counts, lib.counts)
        assert loaded.descriptor_dim == lib.descriptor_dim
        assert loaded.max_prototypes_per_class == lib.max_prototypes_per_class

    def test_update_detaches(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=1, descriptor_dim=4)
        lib.update_from_descriptors(F.normalize(torch.randn(4), dim=-1)[None], torch.tensor([0]))
        assert not lib.prototypes.requires_grad


class TestSims:
    """The differentiable per-class similarity matrix consumed by the learnable gate."""

    def test_shape_and_padding(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=3, descriptor_dim=8, max_prototypes_per_class=4)
        lib.prototypes[0, 0] = F.normalize(torch.randn(8), dim=-1)
        lib.counts[0] = 1
        desc = F.normalize(torch.randn(2, 8), dim=-1)
        out = lib.sims(desc)
        assert out.shape == (2, 3, 4)
        # Padded slots of every class are -inf so an all-zero pad cannot outscore a real negative.
        assert torch.isinf(out[..., 2]).all()
        assert torch.isinf(out[..., 3]).all()
        # The single real prototype slot is finite and the cosine sim is in [-1, 1].
        assert torch.isfinite(out[0, 0, 0])
        assert -1.0 <= out[0, 0, 0].item() <= 1.0

    def test_differentiable_wrt_descriptors(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=1, descriptor_dim=8, max_prototypes_per_class=2)
        lib.prototypes[0, 0] = F.normalize(torch.randn(8), dim=-1)
        lib.counts[0] = 1
        raw = torch.randn(1, 8, requires_grad=True)
        desc = F.normalize(raw, dim=-1)
        out = lib.sims(desc)
        assert out.requires_grad
        out.sum().backward()
        assert raw.grad is not None
        assert torch.isfinite(raw.grad).all()

    def test_score_equals_max_of_sims(self) -> None:
        lib = WaveletPrototypeLibrary(num_classes=2, descriptor_dim=8, max_prototypes_per_class=3)
        lib.prototypes[0, 0] = F.normalize(torch.randn(8), dim=-1)
        lib.prototypes[0, 1] = F.normalize(torch.randn(8), dim=-1)
        lib.counts[0] = 2
        desc = F.normalize(torch.randn(4, 8), dim=-1)
        class_ids = torch.zeros(4, dtype=torch.long)
        expected = lib.sims(desc).max(dim=-1).values[:, 0]
        assert torch.allclose(lib.score(desc, class_ids), expected)
