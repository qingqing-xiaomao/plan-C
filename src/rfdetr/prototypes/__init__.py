# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Ported from ReSet (https://github.com/Ray2OU/ReSet).
"""Prototype-based classification utilities ported from ReSet.

This subpackage provides the building blocks for prototype-based few-shot
object detection, decoupled from the RF-DETR detection head:

- :func:`sinkhorn` / :func:`mask_sinkhorn`: log-domain Sinkhorn optimal
  transport (pure functions).
- :class:`PrototypeLearner`: online prototype clustering with EMA updates.
- :class:`PrototypeClassifier`: inference-time prototype similarity head.
- :func:`extract_instance_features` / :func:`tokens_from_boxes`: per-instance
  feature-token extraction from the RF-DETR backbone.
- :func:`cluster_tokens` / :func:`save_prototypes` / :func:`load_prototypes`:
  offline clustering and prototype persistence.

The feature space these modules operate on is the RF-DETR backbone output
(``hidden_dim`` per-location embeddings), so learned prototypes live in the
same space as decoder queries and can later replace ``class_embed``.
"""

from rfdetr.prototypes.classifier import PrototypeClassifier
from rfdetr.prototypes.cluster import (
    ClusterResult,
    cluster_tokens,
    load_prototypes,
    save_prototypes,
)
from rfdetr.prototypes.extract import (
    ExtractedTokens,
    build_feature_extractor,
    extract_instance_features,
    tokens_from_boxes,
)
from rfdetr.prototypes.learner import PrototypeLearner
from rfdetr.prototypes.saliency import build_semantic_mask_json, compute_channel_saliency, save_semantic_mask_json
from rfdetr.prototypes.semantic_mask import SemanticMask
from rfdetr.prototypes.sinkhorn import mask_sinkhorn, sinkhorn
from rfdetr.prototypes.wavelet import (
    WaveletPrototypeLibrary,
    adaptive_threshold,
    apply_gate_logits,
    batch_box_descriptors,
    box_descriptors,
    haar_2d,
    multiplicative_gate,
)

__all__ = [
    "ClusterResult",
    "ExtractedTokens",
    "PrototypeClassifier",
    "PrototypeLearner",
    "SemanticMask",
    "WaveletPrototypeLibrary",
    "adaptive_threshold",
    "apply_gate_logits",
    "batch_box_descriptors",
    "box_descriptors",
    "build_feature_extractor",
    "build_semantic_mask_json",
    "cluster_tokens",
    "compute_channel_saliency",
    "extract_instance_features",
    "haar_2d",
    "load_prototypes",
    "mask_sinkhorn",
    "multiplicative_gate",
    "save_prototypes",
    "save_semantic_mask_json",
    "sinkhorn",
    "tokens_from_boxes",
]
