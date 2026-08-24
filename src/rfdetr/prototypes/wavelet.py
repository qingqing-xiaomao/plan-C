# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Wavelet-transform prototype library and multiplicative log-space gate.

This module implements a false-alarm reduction mechanism for RF-DETR.  For
every ground-truth box of a class, a wavelet descriptor is extracted from the
box's region on a shallow (stride-8) feature map and accumulated online into a
per-class prototype library.  At the detection head, each predicted box gets
the same transform and is scored against its predicted class's prototypes; the
max cosine similarity drives a multiplicative gate that suppresses detections
whose "detail signature" does not match the class.

Design notes:

- The 2D Haar transform is implemented natively in torch (reshape/indexing),
  so no PyWavelets dependency is required and the pipeline stays on-GPU.
- Box regions are sampled to a fixed ``roi_size x roi_size`` grid with
  :func:`torch.nn.functional.grid_sample` before the transform, so descriptors
  are comparable across box sizes.
- The library is a plain object holding tensors (never an ``nn.Module``), so it
  can live as a model attribute without touching ``state_dict()``.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from rfdetr.utilities.io import _safe_torch_load

__all__ = [
    "WaveletPrototypeLibrary",
    "adaptive_threshold",
    "apply_gate_logits",
    "batch_box_descriptors",
    "box_descriptors",
    "descriptor_dim",
    "haar_2d",
    "multiplicative_gate",
]

_WAVELET_PROTOTYPE_FILE_VERSION = 1

# Batch size for the per-box grid_sample. Bounding the number of boxes sampled
# per call keeps peak memory flat when gating thousands of queries per image.
_CHUNK = 256


def haar_2d(x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """One level of an orthonormal 2D Haar DWT via reshape/indexing.

    The transform is applied first along the width (columns), then along the
    height (rows), each split into even/odd samples.  The ``1/sqrt(2)`` scale
    makes the transform orthonormal (Parseval's theorem holds); the constant is
    absorbed anyway because descriptors are L2-normalised.

    Args:
        x: Batch of feature maps of shape ``(N, C, H, W)`` with even ``H``/``W``.

    Returns:
        ``(LL, LH, HL, HH)`` each of shape ``(N, C, H // 2, W // 2)`` where
        ``L``/``H`` denote low/high-pass along (width, height).

    Raises:
        ValueError: If ``H`` or ``W`` is odd.

    Examples:
        >>> x = torch.tensor([[[[1.0, 3.0], [5.0, 7.0]]]])
        >>> ll, lh, hl, hh = haar_2d(x)
        >>> round(ll.squeeze().item(), 2)
        8.0
        >>> round(lh.squeeze().item(), 2)
        -4.0
    """
    n, c, h, w = x.shape
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"haar_2d requires even spatial dimensions, got {tuple(x.shape)}")
    sqrt2 = math.sqrt(2.0)

    # Horizontal: split columns into even/odd.
    cols = x.reshape(n, c, h, w // 2, 2)
    lo_h = (cols[..., 0] + cols[..., 1]) / sqrt2  # (N, C, H, W//2)
    hi_h = (cols[..., 0] - cols[..., 1]) / sqrt2

    def _vertical(band: Tensor) -> tuple[Tensor, Tensor]:
        rows = band.reshape(n, c, h // 2, 2, w // 2)
        return (rows[..., 0, :] + rows[..., 1, :]) / sqrt2, (rows[..., 0, :] - rows[..., 1, :]) / sqrt2

    ll, lh = _vertical(lo_h)
    hl, hh = _vertical(hi_h)
    return ll, lh, hl, hh


def adaptive_threshold(
    count: int,
    lo: float = 0.6,
    hi: float = 0.85,
    lo_n: int = 3,
    hi_n: int = 10,
) -> float:
    """Fusion threshold ``tau(count)``: relaxed early, tightened as the class matures.

    ``count < lo_n`` returns ``lo`` (quickly accumulate base shapes); ``count > hi_n``
    returns ``hi`` (strictly control library capacity); otherwise the threshold is
    linearly interpolated between the two bounds.

    Args:
        count: Number of prototypes currently stored for the class.
        lo: Relaxed threshold for young classes.
        hi: Tightened threshold for mature classes.
        lo_n: Prototype count below which ``lo`` applies.
        hi_n: Prototype count above which ``hi`` applies.

    Returns:
        The fusion threshold in ``[lo, hi]``.

    Examples:
        >>> adaptive_threshold(2)
        0.6
        >>> round(adaptive_threshold(6), 3)
        0.707
        >>> adaptive_threshold(11)
        0.85
    """
    if count < lo_n:
        return lo
    if count > hi_n:
        return hi
    return lo + (hi - lo) * (count - lo_n) / (hi_n - lo_n)


def descriptor_dim(channels: int, roi_size: int) -> int:
    """Dimensionality of the spatial wavelet descriptor.

    ``box_descriptors`` returns ``C * (roi_size//2)^2`` (the flattened LL subband) plus
    ``3 * C`` (the LH/HL/HH per-channel energies).

    Args:
        channels: Number of feature-map channels ``C``.
        roi_size: Even ROI side length used by :func:`box_descriptors`.

    Returns:
        The descriptor dimensionality.
    """
    half = roi_size // 2
    return channels * (half * half) + 3 * channels


def _subband_mean(sub: Tensor) -> Tensor:
    """Spatial mean of a wavelet subband.

    Args:
        sub: Subband tensor of shape ``(N, C, H, W)``.

    Returns:
        Per-channel spatial mean of shape ``(N, C)``.
    """
    return sub.mean(dim=(-2, -1))


def box_descriptors(feature: Tensor, boxes: Tensor, roi_size: int = 16) -> Tensor:
    """Wavelet descriptors for normalized boxes on a single feature map.

    Args:
        feature: Single-channel feature map of shape ``(C, H, W)`` (the stride-8
            wavelet branch input).
        boxes: ``(N, 4)`` normalized ``(cx, cy, w, h)`` boxes in ``[0, 1]``.
        roi_size: Even side length of the sampled box region (default 16).

    Returns:
        ``(N, 4 * C)`` L2-normalized descriptors: one Haar level over the ROI,
        concatenated per-subband spatial means (LL, LH, HL, HH per channel).

    Examples:
        >>> feature = torch.arange(2 * 8 * 8).reshape(2, 8, 8).float()
        >>> boxes = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
        >>> box_descriptors(feature, boxes).shape
        torch.Size([1, 8])
    """
    c, h, w = feature.shape
    n = boxes.shape[0]
    if n == 0:
        return feature.new_empty((0, 4 * c))

    boxes = boxes.to(device=feature.device, dtype=feature.dtype)
    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = (cx - bw / 2).clamp(0.0, 1.0)
    x2 = (cx + bw / 2).clamp(0.0, 1.0)
    y1 = (cy - bh / 2).clamp(0.0, 1.0)
    y2 = (cy + bh / 2).clamp(0.0, 1.0)
    min_span = 1.0 / max(h, w)
    x2 = torch.maximum(x2, x1 + min_span).clamp(max=1.0)
    y2 = torch.maximum(y2, y1 + min_span).clamp(max=1.0)

    # Sampling grid: normalized box coords -> grid_sample coords (align_corners=False).
    u = torch.linspace(0.0, 1.0, roi_size, device=feature.device, dtype=feature.dtype)
    v = torch.linspace(0.0, 1.0, roi_size, device=feature.device, dtype=feature.dtype)
    grid_u, grid_v = torch.meshgrid(u, v, indexing="xy")  # (roi, roi) width along dim 1, height along dim 0
    grid_x = (x1[:, None, None] + grid_u[None] * (x2 - x1)[:, None, None]) * 2.0 - 1.0
    grid_y = (y1[:, None, None] + grid_v[None] * (y2 - y1)[:, None, None]) * 2.0 - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)  # (N, roi, roi, 2)

    # Process each chunk through the full DWT -> subband-mean -> descriptor pipeline and only
    # concatenate the compact (chunk, 4C) descriptors. Never materialize the (N, C, roi, roi)
    # patch tensor for all boxes at once: with group_detr training that would be N = num_queries
    # x group_detr ~ 3900 boxes per image -> a ~1GB tensor that OOMs an 11GB GPU.
    #
    # grid_sample is called with a single image copy (batch=1) and a flattened (1, m*roi^2, 1, 2)
    # grid rather than ``feature[None].expand(m, -1, -1, -1)``.  Both sample identical points, but
    # the expand path's backward materialises an (m, C, H, W) input gradient (one copy per box —
    # ~4.8GB at m=256 on a stride-4 map), while the flattened path keeps a single (C, H, W)
    # gradient (measured ~420MB) — which is what lets the learnable gate train on an 11GB GPU.
    desc_chunks: list[Tensor] = []
    for start in range(0, n, _CHUNK):
        chunk = grid[start : start + _CHUNK]  # (m, roi, roi, 2)
        flat_grid = chunk.reshape(chunk.shape[0] * roi_size * roi_size, 2)[None, :, None, :]  # (1, m*roi^2, 1, 2)
        patches = F.grid_sample(
            feature[None],
            flat_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )  # (1, C, m*roi^2, 1)
        patches = patches.squeeze(3).transpose(1, 2).reshape(chunk.shape[0], roi_size, roi_size, -1).permute(0, 3, 1, 2)
        ll, lh, hl, hh = haar_2d(patches)
        # Spatial descriptor: keep the LL subband's spatial layout (so differently-shaped
        # instances of a class are distinguishable) plus the high-frequency detail-subband
        # energies. The old per-subband-mean descriptor averaged away intra-class variation,
        # which made every instance of a class look near-identical and fused them into a
        # single prototype; preserving spatial structure lets diverse forms accumulate as
        # separate prototypes.
        desc_chunks.append(
            torch.cat(
                [
                    ll.flatten(start_dim=1),  # (chunk, C * (roi//2)^2)
                    _subband_mean(lh),
                    _subband_mean(hl),
                    _subband_mean(hh),
                ],
                dim=-1,
            )
        )
    descriptor = torch.cat(desc_chunks, dim=0)  # (N, C*(roi//2)^2 + 3C)
    return F.normalize(descriptor, dim=-1)


def batch_box_descriptors(features: Tensor, boxes: Tensor, roi_size: int = 16) -> Tensor:
    """Batched wrapper around :func:`box_descriptors`.

    Args:
        features: Feature maps of shape ``(B, C, H, W)``.
        boxes: ``(B, N, 4)`` normalized ``(cx, cy, w, h)`` boxes.
        roi_size: Even side length of the sampled box region.

    Returns:
        ``(B, N, 4 * C)`` L2-normalized descriptors.
    """
    descriptors = [box_descriptors(features[i], boxes[i], roi_size) for i in range(features.shape[0])]
    return torch.stack(descriptors, dim=0)


def multiplicative_gate(sim: Tensor, beta: float, min_gate: float) -> Tensor:
    """Multiplicative gate ``clamp(sim, 0, 1) ** beta``, floored at ``min_gate``.

    Args:
        sim: Cosine similarities in ``[-1, 1]``.
        beta: Exponent sharpening the gate (higher = more aggressive suppression).
        min_gate: Lower bound so no detection is fully zeroed.

    Returns:
        Gates in ``[min_gate, 1]``.

    Examples:
        >>> multiplicative_gate(torch.tensor([0.5, 1.0, -0.5]), 4.0, 0.02)
        tensor([0.0625, 1.0000, 0.0200])
    """
    gate = torch.clamp(sim, min=0.0, max=1.0).pow(beta)
    return gate.clamp(min=min_gate)


def apply_gate_logits(logits: Tensor, class_ids: Tensor, gates: Tensor) -> Tensor:
    """Add ``log(gate)`` to the predicted class column of each query.

    Returns a new tensor; the input ``logits`` is never mutated in place (it may
    be shared with the aux-loss path).

    Args:
        logits: Class logits of shape ``(..., C)``.
        class_ids: Predicted class per query of shape ``(...)``.
        gates: Multiplicative gates in ``[0, 1]`` of shape ``(...)``.

    Returns:
        Gated logits with the same shape as ``logits``.
    """
    # The library may live on a different device/dtype than the logits (e.g. GPU training
    # vs a CPU-default library); sync the gates so the scatter never mixes devices.
    gates = gates.to(device=logits.device, dtype=logits.dtype)
    adjusted = logits.clone()
    idx = class_ids.unsqueeze(-1)
    # Read the base logit from the ORIGINAL tensor (not the clone) so the in-place scatter
    # below never mutates a tensor the gradient path still depends on (avoids the autograd
    # "modified by an inplace operation" error). Under fp16/bf16 autocast ``log`` is an
    # fp32-category op, so the offset can be upcast to fp32; cast the final value back to
    # the logits' dtype so ``scatter_`` never sees a dtype mismatch.
    value = (logits.gather(-1, idx) + gates.unsqueeze(-1).log()).to(dtype=adjusted.dtype)
    return adjusted.scatter_(-1, idx, value)


class WaveletPrototypeLibrary:
    """Online per-class wavelet prototype library (plain tensors, not an nn.Module).

    Held as plain attributes so a containing model's ``state_dict()`` stays byte-identical to the linear-head default.
    Prototypes are L2-normalized wavelet descriptors; ``update_from_descriptors`` fuses or appends per the adaptive
    threshold, and :meth:`score` returns the max cosine similarity of a descriptor against its class's stored
    prototypes.
    """

    prototypes: Tensor
    counts: Tensor
    num_classes: int
    descriptor_dim: int
    max_prototypes_per_class: int
    fusion_alpha: float
    threshold_lo: float
    threshold_hi: float
    threshold_lo_n: int
    threshold_hi_n: int

    def __init__(
        self,
        num_classes: int,
        descriptor_dim: int,
        max_prototypes_per_class: int = 20,
        fusion_alpha: float = 0.8,
        threshold_lo: float = 0.6,
        threshold_hi: float = 0.85,
        threshold_lo_n: int = 3,
        threshold_hi_n: int = 10,
    ) -> None:
        """Initialize an empty library.

        Args:
            num_classes: Number of foreground classes (excluding background).
            descriptor_dim: Dimensionality of each prototype vector.
            max_prototypes_per_class: Hard cap on prototypes kept per class.
            fusion_alpha: EMA weight on the existing prototype during fusion
                (``fusion_alpha * p + (1 - fusion_alpha) * v``).
            threshold_lo: Relaxed fusion threshold for young classes.
            threshold_hi: Tightened fusion threshold for mature classes.
            threshold_lo_n: Count below which ``threshold_lo`` applies.
            threshold_hi_n: Count above which ``threshold_hi`` applies.
        """
        self.num_classes = num_classes
        self.descriptor_dim = descriptor_dim
        self.max_prototypes_per_class = max_prototypes_per_class
        self.fusion_alpha = fusion_alpha
        self.threshold_lo = threshold_lo
        self.threshold_hi = threshold_hi
        self.threshold_lo_n = threshold_lo_n
        self.threshold_hi_n = threshold_hi_n
        self.prototypes = torch.zeros(num_classes, max_prototypes_per_class, descriptor_dim)
        self.counts = torch.zeros(num_classes, dtype=torch.long)

    @torch.no_grad()
    def update_from_descriptors(self, descriptors: Tensor, class_ids: Tensor) -> None:
        """Fuse or append each descriptor into its class's prototype set.

        The first ``threshold_lo_n`` (default 3) samples per class are **always appended** as
        new prototypes ("前三个的要求不要那么紧"): the base forms are built up first, so every
        class with enough samples ends up with at least ``threshold_lo_n`` prototypes.  Once a
        class has reached that floor, a descriptor is fused into the best-matching prototype when
        its max cosine similarity meets the class's adaptive threshold, otherwise it is appended
        as a new prototype (up to ``max_prototypes_per_class``).  Everything is detached and
        runs under ``no_grad``.

        Args:
            descriptors: ``(N, D)`` descriptors (L2-normalised defensively).
            class_ids: ``(N,)`` int64 class ids in ``[0, num_classes)``.
        """
        descriptors = F.normalize(descriptors.detach(), dim=-1).to(self.prototypes.device, self.prototypes.dtype)
        class_ids = class_ids.detach().to(self.counts.device)
        for descriptor, cid in zip(descriptors, class_ids):
            c = int(cid)
            if c < 0 or c >= self.num_classes:
                continue
            count = int(self.counts[c])
            # Base-form guarantee: accumulate up to ``threshold_lo_n`` prototypes per class
            # without any fusion, so each class reaches the per-class gate floor.
            if count < self.threshold_lo_n:
                if count < self.max_prototypes_per_class:
                    self.prototypes[c, count] = descriptor
                    self.counts[c] = count + 1
                continue
            sims = self.prototypes[c, :count] @ descriptor
            best, best_j = sims.max(dim=0)
            if float(best) >= adaptive_threshold(
                count, self.threshold_lo, self.threshold_hi, self.threshold_lo_n, self.threshold_hi_n
            ):
                prototype = self.prototypes[c, best_j]
                self.prototypes[c, best_j] = F.normalize(
                    self.fusion_alpha * prototype + (1 - self.fusion_alpha) * descriptor, dim=-1
                )
            elif count < self.max_prototypes_per_class:
                self.prototypes[c, count] = descriptor
                self.counts[c] = count + 1

    def sims(self, descriptors: Tensor) -> Tensor:
        """Cosine similarity of each descriptor against every prototype slot (differentiable).

        Unlike :meth:`score`, this method does **not** run under ``no_grad`` and does not
        reduce over classes: it returns the full per-class similarity matrix, so a learnable
        gate can consume (and back-propagate through) the top-k prototype similarities of
        each query's predicted class.  Padded (unused) prototype slots are masked to ``-inf``
        so an all-zero padding vector can never outscore a genuine negative similarity.

        Args:
            descriptors: Descriptors of shape ``(..., D)``.

        Returns:
            Similarities of shape ``(..., num_classes, max_prototypes_per_class)`` in
            ``[-1, 1]`` with padded slots set to ``-inf``.
        """
        descriptors = F.normalize(descriptors, dim=-1).to(self.prototypes.device, self.prototypes.dtype)
        protos = F.normalize(self.prototypes, dim=-1)
        sims = torch.einsum("...d,ckd->...ck", descriptors, protos)  # (..., C, max_protos)
        padded = (
            torch.arange(self.max_prototypes_per_class, device=sims.device)[None, :]
            >= self.counts.to(sims.device)[:, None]
        )
        return sims.masked_fill(padded, float("-inf"))

    @torch.no_grad()
    def score(self, descriptors: Tensor, class_ids: Tensor) -> Tensor:
        """Max cosine similarity of each descriptor against its class's prototypes.

        Padded (unused) prototype slots are masked to ``-inf`` so an all-zero
        padding vector can never outscore a genuine negative similarity.  Classes
        with no prototypes (or out-of-range ids, e.g. the background slot) score
        ``1.0`` — the multiplicative gate treats ``1.0`` as a no-op.

        Args:
            descriptors: Descriptors of shape ``(..., D)``.
            class_ids: Class ids of shape ``(...)``.

        Returns:
            Similarities of shape ``(...)`` in ``[-1, 1]`` (``1.0`` for empty
            or out-of-range classes).
        """
        max_sim = self.sims(descriptors).max(dim=-1).values  # (..., C)
        ids = class_ids.to(max_sim.device).clamp(0, self.num_classes - 1)
        out = max_sim.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        valid = (class_ids >= 0) & (class_ids < self.num_classes)
        has_protos = self.counts.to(max_sim.device)[ids] > 0
        return torch.where(valid & has_protos, out, torch.ones_like(out))

    def to(self, device: torch.device | str, dtype: torch.dtype) -> WaveletPrototypeLibrary:
        """Move the library to a device/dtype (used when loading for eval)."""
        self.prototypes = self.prototypes.to(device=device, dtype=dtype)
        self.counts = self.counts.to(device=device)
        return self

    def save(self, path: str | Path) -> None:
        """Serialize the library to *path* via ``torch.save``.

        Args:
            path: Destination file path; parent directories are created if missing.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _WAVELET_PROTOTYPE_FILE_VERSION,
            "prototypes": self.prototypes,
            "counts": self.counts,
            "num_classes": self.num_classes,
            "descriptor_dim": self.descriptor_dim,
            "max_prototypes_per_class": self.max_prototypes_per_class,
            "fusion_alpha": self.fusion_alpha,
            "threshold_lo": self.threshold_lo,
            "threshold_hi": self.threshold_hi,
            "threshold_lo_n": self.threshold_lo_n,
            "threshold_hi_n": self.threshold_hi_n,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, *, trust: bool = False) -> WaveletPrototypeLibrary:
        """Load a library previously written by :meth:`save`.

        The payload is loaded through :func:`rfdetr.utilities.io._safe_torch_load`,
        so weights-only loading applies by default.

        Args:
            path: Path to the serialized library.
            trust: Forwarded to ``_safe_torch_load`` as its ``trust`` argument.

        Returns:
            A :class:`WaveletPrototypeLibrary` restored with the saved state.
        """
        payload = _safe_torch_load(path, trust=trust)
        library = cls(
            num_classes=payload["num_classes"],
            descriptor_dim=payload["descriptor_dim"],
            max_prototypes_per_class=payload["max_prototypes_per_class"],
            fusion_alpha=payload["fusion_alpha"],
            threshold_lo=payload["threshold_lo"],
            threshold_hi=payload["threshold_hi"],
            threshold_lo_n=payload["threshold_lo_n"],
            threshold_hi_n=payload["threshold_hi_n"],
        )
        library.prototypes = payload["prototypes"]
        library.counts = payload["counts"]
        return library
