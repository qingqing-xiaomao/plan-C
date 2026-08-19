# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Ported from ReSet (https://github.com/Ray2OU/ReSet), the TSMa "semantic mask"
# channel-filtering mechanism (detectron2/modeling/meta_arch/ReSet.py,
# ``_init_semantic_mask`` / ``_apply_semantic_mask``).
"""Per-class channel gating of prototypes from a semantic-mask JSON file.

ReSet's TSMa builds a *semantic mask*: a per-class, per-channel importance filter
that is multiplied onto prototype vectors before similarity scoring, suppressing
channels dominated by shared visual style and enlarging inter-class margins. In
the released ReSet code this mask is *not* derived from text features at runtime;
it is a precomputed JSON mapping each class name to a set of ``{channel: score}``
pairs (the saliency generator in :mod:`rfdetr.prototypes.saliency` produces this
file data-driven). A per-base-class learnable soft threshold controls how many of
the top-ranked channels survive, mirroring ReSet's ``semantic_mask_threshold_raw``.

This module is a faithful port of the two ReSet halves:

- :func:`SemanticMask.from_dict` / :func:`SemanticMask.from_json` mirror ReSet's
  ``_load_semantic_mask`` / ``_init_semantic_mask`` (JSON parsing, per-class
  rank bookkeeping, and the base-class threshold logit initialisation).
- :meth:`SemanticMask.mask_prototypes` mirrors ReSet's ``_apply_semantic_mask``
  (soft sigmoid mask scattered onto the class's channels, base classes using their
  own learned threshold and novel classes a base-mean-derived one).

The masking is a pure function of the module's buffers/parameters, so it is fully
testable in isolation and free of any detection-head dependency.

Examples:
    >>> mask = SemanticMask.from_dict(
    ...     {"base": {"person": {"indices": {"0": 1.0, "1": 0.5}}}, "novel": {}},
    ...     embed_dim=4,
    ... )
    >>> mask.covered("person")
    True
    >>> mask.covered("dog")
    False
    >>> proto = torch.ones(1, 4)
    >>> masked = mask.mask_prototypes(proto, ["person"])
    >>> tuple(masked.shape)
    (1, 4)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["SemanticMask"]

_EPS = 1e-6


@dataclass(frozen=True)
class _ClassMaskInfo:
    """Per-class channel-importance bookkeeping (sorted, validated)."""

    items: tuple[tuple[int, float], ...]
    indices: tuple[int, ...]
    max_rank: float
    count: int
    init_rank: float

    @classmethod
    def from_items(
        cls, items: list[tuple[int, float]] | tuple[tuple[int, float], ...], *, embed_dim: int
    ) -> _ClassMaskInfo:
        """Build an info record from raw ``(channel, score)`` pairs.

        Sorts descending by score (ties by channel), validates uniqueness and the
        channel range, and derives ``max_rank`` / ``init_rank`` as ``count - 1``
        (mirroring ReSet's ``_init_semantic_mask``).

        Args:
            items: Raw ``(channel, score)`` pairs, not necessarily sorted.
            embed_dim: Number of channels; every channel must satisfy ``0 <= c < embed_dim``.

        Returns:
            A validated :class:`_ClassMaskInfo`.

        Raises:
            ValueError: If channels are duplicated or out of range.
        """
        items_sorted = tuple(sorted(items, key=lambda x: (-x[1], x[0])))
        indices = tuple(idx for idx, _ in items_sorted)
        if len(indices) != len(set(indices)):
            raise ValueError("semantic_mask has duplicate channel indices")
        bad = [i for i in indices if i < 0 or i >= embed_dim]
        if bad:
            raise ValueError(f"semantic_mask channel index out of range [0, {embed_dim}): {bad}")
        count = len(indices)
        max_rank = float(count - 1) if count > 0 else 0.0
        return cls(items=items_sorted, indices=indices, max_rank=max_rank, count=count, init_rank=max_rank)


def _parse_class_info(indices_raw: Any, *, embed_dim: int) -> _ClassMaskInfo:
    """Parse a single class's ``indices`` JSON value into an info record.

    Mirrors ReSet's ``_load_semantic_mask``: a dict of ``{str(channel): score}``
    (where a score may itself be ``{"score": value}``) or a plain list of channels
    (scores default to ``0.0``).

    Args:
        indices_raw: The JSON ``indices`` value for one class.
        embed_dim: Number of channels; forwarded to :meth:`_ClassMaskInfo.from_items`.

    Returns:
        A validated :class:`_ClassMaskInfo`.

    Raises:
        ValueError: If *indices_raw* is neither a dict nor a list, or an item is invalid.
    """
    if isinstance(indices_raw, dict):
        items: list[tuple[int, float]] = []
        for key, value in indices_raw.items():
            idx = int(key)
            if isinstance(value, dict):
                score_val = value.get("score", 0.0)
            else:
                score_val = value
            try:
                score = float(score_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"semantic_mask index {key} has an invalid score") from exc
            items.append((idx, score))
    elif isinstance(indices_raw, list):
        items = [(int(value), 0.0) for value in indices_raw]
    else:
        raise ValueError("semantic_mask class indices must be a dict or a list")
    return _ClassMaskInfo.from_items(items, embed_dim=embed_dim)


class SemanticMask(nn.Module):
    """Per-class channel gating applied to prototype vectors (TSMa port).

    Loads a ReSet-format semantic-mask JSON (``{"base": {...}, "novel": {...}}``
    mapping class names to ``{"indices": {channel: score}}``) and, for each class,
    builds a soft channel mask ``sigmoid((threshold - rank) / smoothness)``
    scattered onto the class's top-ranked channels. Base classes use a learnable
    per-class threshold; novel classes fall back to the base-class mean threshold,
    capped at the class's ``max_rank`` — exactly ReSet's ``_apply_semantic_mask``.

    Args:
        base_info: Sorted per-class info for base classes (in label order).
        novel_info: Sorted per-class info for novel classes.
        threshold_smoothness: Sigmoid temperature ``smoothness`` in the mask formula.
    """

    semantic_mask_base_rank_max: Tensor
    semantic_mask_threshold_raw: Tensor

    def __init__(
        self,
        base_info: Mapping[str, _ClassMaskInfo],
        novel_info: Mapping[str, _ClassMaskInfo],
        *,
        threshold_smoothness: float = 2.0,
    ) -> None:
        """Initialise the mask with parsed per-class info records."""
        super().__init__()
        if threshold_smoothness <= 0:
            raise ValueError(f"threshold_smoothness must be > 0, got {threshold_smoothness}")
        self.threshold_smoothness = threshold_smoothness
        self._base_info = dict(base_info)
        self._novel_info = dict(novel_info)
        self._all_info = {**self._base_info, **self._novel_info}
        base_names = list(self._base_info.keys())
        self._seen_map = {name: index for index, name in enumerate(base_names)}

        base_rank_max = torch.tensor(
            [info.max_rank if info.count > 0 else 0.0 for info in self._base_info.values()],
            dtype=torch.float32,
        )
        self.register_buffer("semantic_mask_base_rank_max", base_rank_max)

        threshold_raw: list[float] = []
        for info in self._base_info.values():
            max_rank = info.max_rank
            if max_rank <= 0:
                threshold_raw.append(0.0)
                continue
            threshold_init = min(info.init_rank, max_rank)
            ratio = threshold_init / max_rank
            ratio = min(max(ratio, _EPS), 1.0 - _EPS)
            threshold_raw.append(math.log(ratio / (1.0 - ratio)))
        self.semantic_mask_threshold_raw = nn.Parameter(torch.tensor(threshold_raw, dtype=torch.float32))

    # -- constructors -------------------------------------------------------

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        embed_dim: int,
        threshold_smoothness: float = 2.0,
    ) -> SemanticMask:
        """Build a mask from an in-memory ReSet-format mapping.

        Args:
            data: ``{"base": {...}, "novel": {...}}`` with per-class
                ``{"indices": {channel: score} | list}`` values.
            embed_dim: Number of channels; every listed channel must be in range.
            threshold_smoothness: Sigmoid temperature forwarded to the constructor.

        Returns:
            A :class:`SemanticMask` ready to mask prototypes.

        Raises:
            ValueError: If *data* is malformed (missing sections, bad class entries,
                duplicate or out-of-range channels).
        """
        if not isinstance(data, Mapping) or "base" not in data or "novel" not in data:
            raise ValueError("semantic_mask JSON must contain 'base' and 'novel' sections")
        base_section = data["base"]
        novel_section = data["novel"]
        if not isinstance(base_section, Mapping) or not isinstance(novel_section, Mapping):
            raise ValueError("semantic_mask 'base' and 'novel' sections must be objects")

        def parse_section(section: Mapping[str, Any], section_name: str) -> dict[str, _ClassMaskInfo]:
            parsed: dict[str, _ClassMaskInfo] = {}
            for class_name, class_info in section.items():
                if not isinstance(class_info, Mapping):
                    raise ValueError(f"semantic_mask.{section_name}.{class_name} must be an object")
                parsed[str(class_name)] = _parse_class_info(class_info.get("indices"), embed_dim=embed_dim)
            return parsed

        base_info = parse_section(base_section, "base")
        novel_info = parse_section(novel_section, "novel")
        return cls(base_info, novel_info, threshold_smoothness=threshold_smoothness)

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        embed_dim: int,
        threshold_smoothness: float = 2.0,
    ) -> SemanticMask:
        """Build a mask from a ReSet-format JSON file.

        Args:
            path: Path to the ``{"base": ..., "novel": ...}`` JSON file.
            embed_dim: Number of channels; forwarded to :meth:`from_dict`.
            threshold_smoothness: Sigmoid temperature forwarded to :meth:`from_dict`.

        Returns:
            A :class:`SemanticMask` parsed from *path*.

        Raises:
            ValueError: If the file is unreadable or its contents are malformed.
        """
        try:
            with open(path) as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError(f"failed to load semantic_mask JSON: {path}") from exc
        return cls.from_dict(data, embed_dim=embed_dim, threshold_smoothness=threshold_smoothness)

    # -- serialisation ------------------------------------------------------

    def to_dict(self) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
        """Serialise the mask back to the ReSet JSON schema.

        Returns:
            A ``{"base": ..., "novel": ...}`` dict where each class maps to
            ``{"indices": {str(channel): score}}`` preserving the original scores.
        """

        def section(info_map: Mapping[str, _ClassMaskInfo]) -> dict[str, dict[str, dict[str, float]]]:
            return {
                name: {"indices": {str(idx): float(score) for idx, score in info.items}}
                for name, info in info_map.items()
            }

        return {"base": section(self._base_info), "novel": section(self._novel_info)}

    def save(self, path: str | Path) -> None:
        """Write the mask to *path* as a ReSet-format JSON file.

        Args:
            path: Destination file path; parent directories are created if missing.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    # -- queries ------------------------------------------------------------

    def covered(self, class_name: str) -> bool:
        """Return whether *class_name* has a mask entry (base or novel)."""
        return class_name in self._all_info

    @property
    def base_names(self) -> list[str]:
        """Base class names, in label order."""
        return list(self._base_info.keys())

    @property
    def novel_names(self) -> list[str]:
        """Novel class names, in label order."""
        return list(self._novel_info.keys())

    # -- masking ------------------------------------------------------------

    def _base_threshold(self, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """Compute per-base-class thresholds and their mean.

        Args:
            device: Device to materialise the values on.
            dtype: Dtype to materialise the values in.

        Returns:
            A ``(threshold_values, base_mean)`` pair where ``threshold_values`` has
            shape ``(num_base,)`` and ``base_mean`` is the mean over base classes
            with ``max_rank > 0`` (``0.0`` when none qualify).
        """
        base_rank_max = self.semantic_mask_base_rank_max.to(device=device, dtype=dtype)
        threshold_values = base_rank_max * torch.sigmoid(
            self.semantic_mask_threshold_raw.to(device=device, dtype=dtype)
        )
        valid = base_rank_max > 0
        if valid.any():
            base_mean = threshold_values[valid].mean()
        else:
            base_mean = threshold_values.new_tensor(0.0)
        return threshold_values, base_mean

    def mask_prototypes(self, proto_vecs: Tensor, class_names: list[str]) -> Tensor:
        """Multiply a per-class channel mask onto prototype vectors.

        Mirrors ReSet's ``_apply_semantic_mask``. Each class row is built by
        scattering ``sigmoid((threshold - rank) / smoothness)`` onto the class's
        top-ranked channels; classes without an entry (or with an empty entry)
        pass through unmasked.

        Args:
            proto_vecs: Prototype vectors of shape ``(num_classes, embed_dim)`` or
                ``(num_classes, num_prototypes, embed_dim)``.
            class_names: One name per prototype row.

        Returns:
            ``proto_vecs`` element-wise multiplied by the per-class channel mask
            (broadcast over ``num_prototypes`` for 3D inputs).

        Raises:
            ValueError: If *proto_vecs* is not 2D/3D, or ``len(class_names)``
                does not match ``proto_vecs.shape[0]``.
        """
        if proto_vecs.dim() not in (2, 3):
            raise ValueError(f"expected 2D or 3D prototypes, got {tuple(proto_vecs.shape)}")
        if len(class_names) != proto_vecs.shape[0]:
            raise ValueError(f"expected {proto_vecs.shape[0]} class names, got {len(class_names)}")
        device = proto_vecs.device
        dtype = proto_vecs.dtype
        embed_dim = proto_vecs.shape[-1]
        threshold_values, base_mean = self._base_threshold(device, dtype)

        mask_rows: list[Tensor] = []
        for label in class_names:
            info = self._all_info.get(label)
            if info is None or info.count == 0:
                mask_rows.append(torch.ones(embed_dim, dtype=dtype, device=device))
                continue
            indices = torch.as_tensor(info.indices, dtype=torch.long, device=device)
            ranks = torch.arange(len(indices), dtype=dtype, device=device)
            if label in self._seen_map:
                threshold = threshold_values[self._seen_map[label]]
            else:
                threshold = torch.minimum(base_mean, proto_vecs.new_tensor(float(info.max_rank)))
            mask_vals = torch.sigmoid((threshold - ranks) / self.threshold_smoothness)
            row = torch.zeros(embed_dim, dtype=dtype, device=device)
            row = row.scatter(0, indices, mask_vals)
            mask_rows.append(row)

        mask = torch.stack(mask_rows, dim=0)
        if proto_vecs.dim() == 3:
            mask = mask[:, None, :]
        return proto_vecs * mask
