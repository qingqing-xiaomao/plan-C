# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Data-driven channel saliency → ReSet-format semantic-mask JSON generator.

ReSet's TSMa consumes a *semantic mask* JSON mapping each class name to a set of
top-ranked ``{channel: score}`` pairs. In the released ReSet code this file is
supplied externally (the paper derives it from text features); this module instead
*generates* it from extracted instance tokens, giving a self-contained way to
produce the file with a TF-IDF-style class-discrimination score.

For each class ``c`` and channel ``d``:

- ``mu_c[d]``: mean of class ``c``'s tokens on channel ``d``;
- ``mu[d]``: global channel mean over all tokens;
- ``within_var[d]``: pooled within-class variance of channel ``d``;
- ``prominence[d]``: how many classes have ``mu_c[d] > mu[d]``;
- ``idf[d] = log(C / (1 + prominence[d]))``;
- ``score(c, d) = (mu_c[d] - mu[d]) / sqrt(within_var[d] + eps) * idf[d]``.

The first factor is a per-class Fisher-like z-score (channels strongly above the
global mean); ``idf`` down-weights channels active across many classes, so
"channel appearing strongly in few classes" wins — a data-driven proxy for the
paper's text-derived importance. Everything is deterministic (no RNG).

The JSON schema matches ReSet exactly::

    {
      "base":  {"person": {"indices": {"5": 0.92, "12": 0.87, ...}}, ...},
      "novel": {"dog":    {"indices": {"3": 0.5, ...}}, ...}
    }

so the output is directly consumable by
:class:`rfdetr.prototypes.semantic_mask.SemanticMask`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor

from rfdetr.prototypes.extract import ExtractedTokens

__all__ = [
    "build_semantic_mask_json",
    "compute_channel_saliency",
    "main",
    "save_semantic_mask_json",
]

_SemanticMaskJson = dict[str, dict[str, dict[str, dict[str, float]]]]


def compute_channel_saliency(
    tokens: Tensor,
    labels: Tensor,
    class_names: list[str],
    *,
    epsilon: float = 1e-6,
) -> dict[str, dict[int, float]]:
    """Compute a per-class, per-channel saliency score.

    Args:
        tokens: Token embeddings of shape ``(N, embed_dim)``.
        labels: Integer class label per token, of shape ``(N,)``. Must form a
            contiguous ``[0, num_classes)`` range with every class represented.
        class_names: One name per label index (length ``num_classes``).
        epsilon: Small constant stabilising the within-class variance denominator.

    Returns:
        A ``{class_name: {channel: score}}`` mapping covering every channel.

    Raises:
        ValueError: If *tokens* is not 2D, the shapes of *tokens* and *labels*
            mismatch, *labels* is malformed, or a class has no tokens.
    """
    if tokens.dim() != 2:
        raise ValueError(f"expected 2D tokens of shape (N, embed_dim), got {tuple(tokens.shape)}")
    if labels.shape != (tokens.shape[0],):
        raise ValueError(f"expected {tokens.shape[0]} labels, got {tuple(labels.shape)}")
    if tokens.shape[0] == 0:
        raise ValueError("tokens must be non-empty")
    num_classes = len(class_names)
    if num_classes == 0:
        raise ValueError("class_names must be non-empty")
    if labels.min().item() < 0 or labels.max().item() >= num_classes:
        raise ValueError(f"labels must be in [0, {num_classes})")
    present = torch.sort(torch.unique(labels)).values
    if not torch.equal(present, torch.arange(num_classes, device=labels.device)):
        raise ValueError("labels must form a contiguous 0..num_classes-1 range")
    for class_id in range(num_classes):
        if (labels == class_id).sum() == 0:
            raise ValueError(f"class {class_names[class_id]} (label {class_id}) has no tokens")

    mu_c = torch.stack([tokens[labels == class_id].mean(dim=0) for class_id in range(num_classes)])
    mu = tokens.mean(dim=0)
    within_var = ((tokens - mu_c[labels]) ** 2).mean(dim=0)
    prominence = (mu_c > mu).sum(dim=0)
    idf = torch.log(mu.new_tensor(float(num_classes)) / (1.0 + prominence))
    scores = (mu_c - mu) / torch.sqrt(within_var + epsilon) * idf

    embed_dim = tokens.shape[1]
    return {
        class_names[class_id]: {channel: float(scores[class_id, channel].item()) for channel in range(embed_dim)}
        for class_id in range(num_classes)
    }


def build_semantic_mask_json(
    tokens: Tensor,
    labels: Tensor,
    class_names: list[str],
    *,
    base_classes: list[str],
    novel_classes: list[str],
    top_k: int,
    epsilon: float = 1e-6,
) -> _SemanticMaskJson:
    """Build a ReSet-format semantic-mask mapping from extracted tokens.

    Validates that ``base_classes ∪ novel_classes == set(class_names)`` with no
    overlap, then keeps the ``top_k`` highest-scoring channels per class (ties
    broken by channel index), emitting the schema consumed by
    :class:`rfdetr.prototypes.semantic_mask.SemanticMask`.

    Args:
        tokens: Token embeddings of shape ``(N, embed_dim)``.
        labels: Integer class label per token, of shape ``(N,)``.
        class_names: One name per label index.
        base_classes: Class names to emit under the ``"base"`` section.
        novel_classes: Class names to emit under the ``"novel"`` section.
        top_k: Number of top channels to keep per class; must be ``>= 1``.
        epsilon: Small constant forwarded to :func:`compute_channel_saliency`.

    Returns:
        A ``{"base": ..., "novel": ...}`` dict with per-class
        ``{"indices": {str(channel): score}}``.

    Raises:
        ValueError: If the class split is inconsistent, *top_k* is invalid, or the
            token/label inputs are malformed (forwarded from the saliency computation).
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    base_set = set(base_classes)
    novel_set = set(novel_classes)
    class_set = set(class_names)
    overlap = base_set & novel_set
    if overlap:
        raise ValueError(f"base and novel class lists overlap: {sorted(overlap)}")
    missing = class_set - base_set - novel_set
    extra = (base_set | novel_set) - class_set
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing={sorted(missing)}")
        if extra:
            parts.append(f"extra={sorted(extra)}")
        raise ValueError("semantic mask class split does not match class_names; " + "; ".join(parts))

    saliency = compute_channel_saliency(tokens, labels, class_names, epsilon=epsilon)

    def section(classes: list[str]) -> dict[str, dict[str, dict[str, float]]]:
        out: dict[str, dict[str, dict[str, float]]] = {}
        for name in classes:
            ranked = sorted(saliency[name].items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            out[name] = {"indices": {str(channel): float(score) for channel, score in ranked}}
        return out

    return {"base": section(base_classes), "novel": section(novel_classes)}


def save_semantic_mask_json(path: str | Path, data: Mapping[str, Any]) -> None:
    """Write a semantic-mask mapping to *path* as JSON.

    Args:
        path: Destination file path; parent directories are created if missing.
        data: The ``{"base": ..., "novel": ...}`` mapping to serialise.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for ``rfdetr-prototypes-channel-saliency``.

    Loads an :class:`ExtractedTokens` payload, computes per-class channel
    saliency, keeps the ``top_k`` channels per class, and writes a ReSet-format
    semantic-mask JSON. Class names come from the payload when present; otherwise
    from ``--class-names`` (comma-separated) or ``class_{i}`` fallbacks.

    Args:
        argv: CLI arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(
        description="Generate a ReSet-format semantic-mask JSON from extracted instance tokens."
    )
    parser.add_argument(
        "--input", required=True, help="Path to an extracted-tokens *.pkl from rfdetr-prototypes-extract."
    )
    parser.add_argument("--out", required=True, help="Destination *.json path.")
    parser.add_argument("--top-k", type=int, default=32, help="Top channels to keep per class (default: 32).")
    parser.add_argument("--base", required=True, help="Comma-separated base class names.")
    parser.add_argument("--novel", required=True, help="Comma-separated novel class names.")
    parser.add_argument(
        "--class-names",
        default=None,
        help="Comma-separated class names, used only when the input payload has none.",
    )
    args = parser.parse_args(argv)

    data = ExtractedTokens.from_file(args.input)
    if data.labels.numel() == 0:
        raise ValueError("extracted-tokens payload contains no tokens")
    class_names = data.class_names
    if class_names is None:
        if args.class_names is not None:
            class_names = [name.strip() for name in args.class_names.split(",")]
        else:
            class_names = [f"class_{i}" for i in range(int(data.labels.max().item()) + 1)]
    base_classes = [name.strip() for name in args.base.split(",")]
    novel_classes = [name.strip() for name in args.novel.split(",")]

    result = build_semantic_mask_json(
        data.tokens,
        data.labels,
        class_names,
        base_classes=base_classes,
        novel_classes=novel_classes,
        top_k=args.top_k,
    )
    save_semantic_mask_json(args.out, result)
    print(
        f"Saved semantic-mask JSON for {len(base_classes)} base and {len(novel_classes)} novel classes to {args.out}."
    )
