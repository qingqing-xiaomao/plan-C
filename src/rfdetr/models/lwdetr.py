# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR)
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
"""LW-DETR model and criterion classes."""

from __future__ import annotations

import contextlib
import copy
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

if TYPE_CHECKING:
    from rfdetr.config import ModelConfig, TrainConfig
    from rfdetr.prototypes.classifier import PrototypeClassifier
    from rfdetr.prototypes.semantic_mask import SemanticMask
    from rfdetr.prototypes.wavelet import WaveletPrototypeLibrary

from rfdetr.models._defaults import MODEL_DEFAULTS, ModelDefaults
from rfdetr.models._types import BuilderArgs
from rfdetr.models.backbone import Joiner, build_backbone

# Backward-compat re-exports: loss functions that used to live in this module
from rfdetr.models.criterion import (  # noqa: F401 — backward compat
    SetCriterion,
    dice_loss,
    dice_loss_jit,
    position_supervised_loss,
    sigmoid_ce_loss,
    sigmoid_ce_loss_jit,
    sigmoid_focal_loss,
    sigmoid_varifocal_loss,
)
from rfdetr.models.heads.segmentation import SegmentationHead
from rfdetr.models.matcher import build_matcher
from rfdetr.models.math import MLP
from rfdetr.models.postprocess import PostProcess
from rfdetr.models.transformer import Transformer, build_transformer
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.tensors import NestedTensor, nested_tensor_from_tensor_list

logger = get_logger()


def _resize_linear(linear: nn.Linear, num_classes: int) -> nn.Linear:
    """Return a new :class:`~torch.nn.Linear` resized to *num_classes* outputs.

    Tiles the existing weight rows when *num_classes* is larger than the current output size, or truncates them when
    smaller.  The returned module has ``out_features == num_classes`` so that ``nn.Linear`` metadata stays consistent
    with the actual weight shape — a requirement for correct ONNX export and ``torch.jit.trace`` serialisation.

    Args:
        linear: Source linear layer whose weights are used as the starting point.
        num_classes: Target number of output features.

    Returns:
        A new :class:`~torch.nn.Linear` with ``in_features`` unchanged and ``out_features == num_classes``.
    """
    base = linear.weight.shape[0]
    num_repeats = int(math.ceil(num_classes / base))
    new_weight = linear.weight.detach().repeat(num_repeats, 1)[:num_classes]
    new_bias = linear.bias.detach().repeat(num_repeats)[:num_classes] if linear.bias is not None else None
    new_linear = nn.Linear(linear.in_features, num_classes, bias=new_bias is not None)
    # Copy resized weights/bias into the new layer while preserving requires_grad flags.
    with torch.no_grad():
        new_linear.weight.copy_(new_weight)
        if new_bias is not None and new_linear.bias is not None:
            new_linear.bias.copy_(new_bias)
    new_linear.weight.requires_grad = linear.weight.requires_grad
    if linear.bias is not None and new_linear.bias is not None:
        new_linear.bias.requires_grad = linear.bias.requires_grad
    return new_linear


def _resize_parameter_rows(parameter: nn.Parameter, num_rows: int) -> nn.Parameter:
    """Return a parameter with the first dimension resized by tiling or truncating rows."""
    current_rows = parameter.shape[0]
    if current_rows == num_rows:
        return parameter

    if current_rows == 0:
        new_data = parameter.detach().new_zeros((num_rows, *parameter.shape[1:]))
    else:
        repeats = [int(math.ceil(num_rows / current_rows)), *([1] * (parameter.dim() - 1))]
        new_data = parameter.detach().repeat(*repeats)[:num_rows]
    return nn.Parameter(new_data.clone(), requires_grad=parameter.requires_grad)


def _reset_keypoint_gaussian_output_rows(module: nn.Module) -> None:
    """Reset keypoint precision-Cholesky output rows to unit Gaussian values."""
    layers = getattr(module, "layers", None)
    if layers is None or len(layers) == 0:
        return

    final_layer = layers[-1]
    if not isinstance(final_layer, nn.Linear) or final_layer.out_features <= 6:
        return

    with torch.no_grad():
        final_layer.weight[4:7].zero_()
        if final_layer.bias is not None:
            final_layer.bias[4:7].zero_()


class WaveletRefineBranch(nn.Module):
    """Trainable residual refinement for the wavelet branch feature (identity init).

    The wavelet feature is ``bilinear4x(P4) + WaveletRefineBranch(P4)``: the branch outputs a residual at the projector
    level's resolution which is bilinearly upsampled to the stride-4 wavelet map and added.  The final ``conv2`` is
    zero-initialized, so at initialization the wavelet feature is exactly the deterministic 4x bilinear upsampling of
    the frozen path — the branch only starts shaping the feature once the dedicated gate loss flows (identity-init
    precedent: the FGAE module and the bbox/keypoint heads).
    """

    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        """Initialize the residual refinement stack.

        Args:
            in_channels: Channel count of the projector level feeding the wavelet branch.
            hidden_channels: Hidden channel count of the middle convolution.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(cast(Tensor, self.conv2.bias))

    def forward(self, x: Tensor) -> Tensor:
        """Return the stride-4 residual to add to the bilinear base map.

        Args:
            x: Projector level feature map of shape ``(B, C, H, W)``.

        Returns:
            Residual of shape ``(B, C, 4H, 4W)``.
        """
        hidden = F.relu(self.conv1(x))
        residual = self.conv2(hidden)
        return F.interpolate(residual, scale_factor=4, mode="bilinear", align_corners=False)


class WaveletGateNet(nn.Module):
    """Learnable wavelet gate: maps (top-k prototype sims + raw logit) to a gate logit.

    The gate value is ``sigmoid(fc2(...))`` in ``(0, 1)`` and is applied to the predicted-class logit as a detached
    offset ``log(gate)``.  ``fc2`` is zero-initialized with bias ``3.0`` so the initial gate is ``sigmoid(3) ~ 0.95`` —
    no suppression until the dedicated ``loss_gate`` starts training (mirrors the near-identity init of the
    bbox/keypoint heads).
    """

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        """Initialize the gate MLP.

        Args:
            input_dim: Number of gate features (``wavelet_gate_topk_sims + 1`` for the
                raw predicted-class logit).
            hidden_dim: Hidden dimension of the single hidden layer.
        """
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(cast(Tensor, self.fc2.bias), 3.0)

    def forward(self, features: Tensor) -> Tensor:
        """Map gate features to a pre-sigmoid gate logit.

        Args:
            features: Gate features of shape ``(..., input_dim)``.

        Returns:
            Gate logits of shape ``(..., 1)``.
        """
        hidden = F.relu(self.fc1(features))
        return cast(Tensor, self.fc2(hidden))


class LWDETR(nn.Module):
    """This is the Group DETR v3 module that performs object detection."""

    def __init__(
        self,
        backbone: Joiner,
        transformer: Transformer,
        segmentation_head: SegmentationHead | None,
        num_classes: int,
        num_queries: int,
        aux_loss: bool = False,
        group_detr: int = 1,
        two_stage: bool = False,
        lite_refpoint_refine: bool = False,
        bbox_reparam: bool = False,
        use_grouppose_keypoints: bool = False,
        num_keypoints_per_class: list[int] | None = None,
        grouppose_keypoint_dim_downscale: int = 1,
        use_prototype_head: bool = False,
        prototype_path: str = "",
        semantic_mask_path: str = "",
        semantic_mask_smoothness: float = 2.0,
        prototype_background_logit: float | None = None,
        use_wavelet_prototype: bool = False,
        wavelet_prototype_path: str = "",
        wavelet_roi_size: int = 16,
        wavelet_gate_beta: float = 4.0,
        wavelet_gate_min: float = 0.02,
        wavelet_fusion_alpha: float = 0.8,
        wavelet_threshold_lo: float = 0.6,
        wavelet_threshold_hi: float = 0.85,
        wavelet_threshold_lo_n: int = 3,
        wavelet_threshold_hi_n: int = 10,
        wavelet_max_protos_per_class: int = 20,
        wavelet_warmup_epochs: int = 3,
        wavelet_min_protos_for_gate: int = 3,
        wavelet_gate_topk: int = 300,
        wavelet_learnable_gate: bool = False,
        wavelet_gate_hidden: int = 128,
        wavelet_gate_topk_sims: int = 5,
        wavelet_gate_neg_threshold: float = 0.3,
        wavelet_gate_pos_weight: float = 2.0,
    ) -> None:
        """Initializes the model.

        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_classes: number of object classes
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         Conditional DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
            group_detr: Number of groups to speed detr training. Default is 1.
            lite_refpoint_refine: TODO
            use_prototype_head: If ``True``, replace the linear ``class_embed`` output with a
                prototype-based classifier during ``eval()`` (training keeps the linear head).
            prototype_path: Path to a prototype ``*.pkl`` written by ``save_prototypes`` / the
                ``rfdetr-prototypes-cluster`` CLI. Ignored unless ``use_prototype_head`` is set.
            semantic_mask_path: Optional ReSet-format semantic-mask JSON; when set, prototypes are
                channel-masked before scoring (TSMa).
            semantic_mask_smoothness: Sigmoid temperature for the semantic-mask threshold.
            prototype_background_logit: Optional fixed logit for the implicit background slot; when
                ``None`` the classifier emits no background column and one is zero-padded.
            use_wavelet_prototype: If ``True``, enable the wavelet-prototype false-alarm
                branch: a per-class prototype library is built online from GT-box regions
                (training) and every predicted box is gated by the cosine similarity of its
                wavelet descriptor against its predicted class's prototypes.
            wavelet_prototype_path: Path to a serialized wavelet prototype library
                (written by ``WaveletPrototypeLibrary.save``).  Eval lazily loads it and
                applies the gate; when empty/missing the gate falls back to the linear head
                with a one-time warning.
            wavelet_roi_size: Even side length of the box region sampled before the Haar
                transform.
            wavelet_gate_beta: Exponent of the multiplicative gate ``clamp(sim, 0, 1)**beta``.
            wavelet_gate_min: Lower bound on the gate so no detection is fully zeroed.
            wavelet_fusion_alpha: EMA weight on the existing prototype during fusion
                (``alpha * p + (1 - alpha) * v``).
            wavelet_threshold_lo: Relaxed fusion threshold for young classes.
            wavelet_threshold_hi: Tightened fusion threshold for mature classes.
            wavelet_threshold_lo_n: Count below which ``wavelet_threshold_lo`` applies.
            wavelet_threshold_hi_n: Count above which ``wavelet_threshold_hi`` applies.
            wavelet_max_protos_per_class: Hard cap on prototypes kept per class.
            wavelet_warmup_epochs: Number of initial epochs where the gate stays off
                (the library is still built) to avoid destabilising early training; ``0``
                disables the warm-up.
            wavelet_min_protos_for_gate: Minimum prototype count per class before the gate
                applies to that class; classes below this are gated with ``1.0`` (no-op).
            wavelet_gate_topk: Number of most-confident queries per image to gate. At eval the
                model emits ``num_queries`` (== ``topk``) queries so every detection is gated;
                during group_detr training only the ``topk`` most-confident of the
                ``num_queries * group_detr`` queries are gated (the source of false alarms),
                cutting the descriptor computation by roughly ``group_detr``.
            wavelet_learnable_gate: If ``True`` (with ``use_wavelet_prototype``), replace the
                fixed ``clamp(sim,0,1)**beta`` gate with a learned MLP gate fed by the
                top-k prototype similarities + the raw predicted-class logit, and add a
                trainable stride-4 ``WaveletRefineBranch`` as the wavelet feature source.
                The gate is trained by the dedicated ``loss_gate`` in the criterion.
            wavelet_gate_hidden: Hidden width of the ``WaveletGateNet`` MLP.
            wavelet_gate_topk_sims: Number of top prototype similarities per predicted class
                fed to the gate MLP.
            wavelet_gate_neg_threshold: Raw foreground confidence above which an unmatched
                query is treated as a false-alarm negative in ``loss_gate``.
            wavelet_gate_pos_weight: BCE weight applied to matched (positive) queries in
                ``loss_gate``, rebalancing the negative-heavy pool to protect recall.
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.segmentation_head = segmentation_head
        query_dim = 4
        self.refpoint_embed = nn.Embedding(num_queries * group_detr, query_dim)
        self.query_feat = nn.Embedding(num_queries * group_detr, hidden_dim)
        nn.init.constant_(self.refpoint_embed.weight.data, 0)

        self.backbone = backbone
        self.aux_loss = aux_loss
        self.group_detr = group_detr

        # iter update
        self.lite_refpoint_refine = lite_refpoint_refine
        if not self.lite_refpoint_refine:
            self.transformer.decoder.bbox_embed = self.bbox_embed
        else:
            self.transformer.decoder.bbox_embed = None

        self.bbox_reparam = bbox_reparam

        # GroupPose keypoint heads (group_detr style) — only if GroupPose keypoint mode is active.
        self.use_grouppose_keypoints = use_grouppose_keypoints
        self.num_keypoints_per_class = num_keypoints_per_class or []
        self.grouppose_keypoint_dim_downscale = grouppose_keypoint_dim_downscale
        if self.use_grouppose_keypoints and len(self.num_keypoints_per_class) > num_classes:
            raise ValueError(
                f"num_keypoints_per_class has {len(self.num_keypoints_per_class)} entries but the detection head "
                f"only has {num_classes} classes. Class-logit boosts for keypoint classes with id >= {num_classes} "
                "would be silently truncated. Increase num_classes or shorten num_keypoints_per_class."
            )
        # Flag to ensure the zero-pad warning in ``_aggregate_keypoint_class_logits`` is emitted at most once.
        self._kp_zero_pad_warned = False
        self.keypoint_embed: MLP | None
        if self.use_grouppose_keypoints:
            self.keypoint_embed = MLP(
                hidden_dim // self.grouppose_keypoint_dim_downscale,
                hidden_dim // self.grouppose_keypoint_dim_downscale,
                8,
                3,
            )
            # Initialize keypoint head to near-identity behavior around zero delta.
            keypoint_out_layer = cast(nn.Linear, self.keypoint_embed.layers[-1])
            nn.init.constant_(keypoint_out_layer.weight.data, 0)
            nn.init.constant_(keypoint_out_layer.bias.data, 0)
        else:
            self.keypoint_embed = None

        self._kp_active_mask: Tensor
        self.register_buffer("_kp_active_mask", self._create_kp_active_mask(self.num_keypoints_per_class))

        # init prior_prob setting for focal loss
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value

        # init bbox_mebed
        bbox_out_layer = cast(nn.Linear, self.bbox_embed.layers[-1])
        nn.init.constant_(bbox_out_layer.weight.data, 0)
        nn.init.constant_(bbox_out_layer.bias.data, 0)

        # two_stage
        self.two_stage = two_stage
        if self.two_stage:
            self.transformer.enc_out_bbox_embed = nn.ModuleList(
                [copy.deepcopy(self.bbox_embed) for _ in range(group_detr)]
            )
            self.transformer.enc_out_class_embed = nn.ModuleList(
                [copy.deepcopy(self.class_embed) for _ in range(group_detr)]
            )
            if self.use_grouppose_keypoints and self.keypoint_embed is not None:
                self.transformer.enc_out_keypoint_embed = nn.ModuleList(
                    [copy.deepcopy(self.keypoint_embed) for _ in range(group_detr)]
                )

        # Optional prototype-based classification branch (TSMa). Held as plain attributes --
        # never registered as submodules/parameters/buffers -- so ``state_dict()`` is byte-for-byte
        # identical to the linear-head default (pretrained ``class_embed`` loading and checkpoint
        # saving are untouched), and strict ``load_state_dict`` keeps working.
        self.use_prototype_head = use_prototype_head
        self.prototype_path = prototype_path
        self.semantic_mask_path = semantic_mask_path
        self.semantic_mask_smoothness = semantic_mask_smoothness
        self.prototype_background_logit = prototype_background_logit
        self._prototype_classifier: PrototypeClassifier | None = None
        self._semantic_mask_module: SemanticMask | None = None
        self._prototype_warned = False

        # Optional wavelet-prototype false-alarm branch. Held as plain attributes (the library
        # and its config) plus one non-persistent bool buffer (the epoch warm-up switch), so
        # ``state_dict()`` stays byte-identical to the linear-head default. The library is
        # never registered as a submodule/buffer; it is saved to a sidecar file instead.
        self.use_wavelet_prototype = use_wavelet_prototype
        self.wavelet_prototype_path = wavelet_prototype_path
        self.wavelet_roi_size = wavelet_roi_size
        self.wavelet_gate_beta = wavelet_gate_beta
        self.wavelet_gate_min = wavelet_gate_min
        self.wavelet_fusion_alpha = wavelet_fusion_alpha
        self.wavelet_threshold_lo = wavelet_threshold_lo
        self.wavelet_threshold_hi = wavelet_threshold_hi
        self.wavelet_threshold_lo_n = wavelet_threshold_lo_n
        self.wavelet_threshold_hi_n = wavelet_threshold_hi_n
        self.wavelet_max_protos_per_class = wavelet_max_protos_per_class
        self.wavelet_warmup_epochs = wavelet_warmup_epochs
        self.wavelet_min_protos_for_gate = wavelet_min_protos_for_gate
        self.wavelet_gate_topk = wavelet_gate_topk
        self.wavelet_learnable_gate = wavelet_learnable_gate
        self.wavelet_gate_hidden = wavelet_gate_hidden
        self.wavelet_gate_topk_sims = wavelet_gate_topk_sims
        self.wavelet_gate_neg_threshold = wavelet_gate_neg_threshold
        self.wavelet_gate_pos_weight = wavelet_gate_pos_weight
        self.wavelet_refine: WaveletRefineBranch | None = None
        self.wavelet_gate_net: WaveletGateNet | None = None
        if use_wavelet_prototype and wavelet_learnable_gate:
            self.wavelet_refine = WaveletRefineBranch(hidden_dim, max(16, hidden_dim // 2))
            self.wavelet_gate_net = WaveletGateNet(wavelet_gate_topk_sims + 1, wavelet_gate_hidden)
        self._wavelet_library: WaveletPrototypeLibrary | None = None
        self._wavelet_warned = False
        # Default on so eval always gates; a training callback turns it off during warm-up.
        # ``persistent=False`` keeps the buffer out of ``state_dict()``.
        self.register_buffer("_wavelet_gate_enabled", torch.tensor(True), persistent=False)

        self._export = False

    def reinitialize_detection_head(self, num_classes: int) -> None:
        """Resize the detection classification head to *num_classes* outputs.

        Replaces ``self.class_embed`` (and each ``enc_out_class_embed`` when the model uses two-stage detection) with a
        new :class:`torch.nn.Linear` whose ``out_features`` equals *num_classes*.  When *num_classes* is larger than the
        current head the existing weights are tiled; when smaller they are truncated.  Replacing the module (rather than
        mutating ``.data``) keeps ``nn.Linear.out_features`` consistent with the actual weight shape, which is required
        for correct ONNX export.

        Args:
            num_classes: Target number of output classes (including background).
        """
        self.class_embed = _resize_linear(self.class_embed, num_classes)

        if self.two_stage:
            assert self.transformer.enc_out_class_embed is not None
            self.transformer.enc_out_class_embed = nn.ModuleList(
                [_resize_linear(cast(nn.Linear, m), num_classes) for m in self.transformer.enc_out_class_embed]
            )

        # The cached prototype classifier was validated against the old head width; rebuild lazily.
        self._prototype_classifier = None
        self._semantic_mask_module = None
        # The wavelet library class count derives from the head width; rebuild lazily too.
        self._wavelet_library = None

    def _build_prototype_classifier(self) -> None:
        """Load, validate and cache the prototype classifier and optional semantic mask.

        Lazily loads the prototype ``*.pkl`` (via
        :func:`rfdetr.prototypes.cluster.load_prototypes`), applies the TSMa semantic-mask
        channel filter when configured, and caches the result on ``self._prototype_classifier``.
        The classifier is never registered as a submodule, keeping ``state_dict()`` untouched.

        Raises:
            ValueError: If the prototype file is missing, its class count does not match the
                detection head width, its ``class_names`` are malformed, or the semantic-mask
                JSON does not cover every prototype class.
        """
        from rfdetr.prototypes.cluster import load_prototypes
        from rfdetr.prototypes.semantic_mask import SemanticMask

        clf = load_prototypes(self.prototype_path)
        expected = self.class_embed.out_features
        if clf.num_classes + 1 != expected:
            raise ValueError(
                f"prototype file {self.prototype_path!r} has {clf.num_classes} foreground classes, but the "
                f"detection head expects {expected - 1}. Build prototypes over the same class list as the dataset."
            )
        class_names = clf.class_names
        if class_names is None or len(class_names) != clf.num_classes:
            raise ValueError(
                f"prototype file {self.prototype_path!r} must carry one class name per prototype row "
                f"({clf.num_classes} rows)."
            )
        if len(set(class_names)) != clf.num_classes:
            raise ValueError(f"prototype file {self.prototype_path!r} has duplicate class_names")

        device, dtype = next(self.parameters()).device, next(self.parameters()).dtype
        clf = clf.to(device=device, dtype=dtype)
        if self.prototype_background_logit is not None:
            clf.background_logit = self.prototype_background_logit

        if self.semantic_mask_path:
            semantic_mask = SemanticMask.from_json(
                self.semantic_mask_path,
                embed_dim=clf.embed_dim,
                threshold_smoothness=self.semantic_mask_smoothness,
            ).to(device=device, dtype=dtype)
            missing = [name for name in class_names if not semantic_mask.covered(name)]
            if missing:
                raise ValueError(f"semantic mask JSON does not cover prototype classes: {missing}")
            with torch.no_grad():
                clf.prototypes = semantic_mask.mask_prototypes(clf.prototypes, class_names)
            self._semantic_mask_module = semantic_mask
        else:
            self._semantic_mask_module = None

        self._prototype_classifier = clf

    def _prototype_classify(self, hs: Tensor) -> Tensor:
        """Score decoder embeddings with the prototype head, falling back to ``class_embed``.

        Only called when ``use_prototype_head`` is set and the model is in ``eval()`` mode (see
        :meth:`forward`). Falls back to the linear head with a one-time warning when the prototype
        file is unset or missing, and re-moves the cached classifier if the model changed device/dtype.

        Args:
            hs: Decoder embeddings of shape ``(num_decoder_layers, B, num_queries, hidden_dim)``.

        Returns:
            Raw logits of shape ``(num_decoder_layers, B, num_queries, num_classes)`` where
            ``num_classes == self.class_embed.out_features`` (background column zero-padded when the
            classifier emits no background slot).
        """
        if not self.use_prototype_head:
            return cast(Tensor, self.class_embed(hs))
        if not self.prototype_path or not Path(self.prototype_path).is_file():
            if not self._prototype_warned:
                logger.warning(
                    "use_prototype_head=True but prototype_path %r is missing/empty; "
                    "falling back to the linear class_embed head.",
                    self.prototype_path,
                )
                self._prototype_warned = True
            return cast(Tensor, self.class_embed(hs))
        if self._prototype_classifier is None:
            self._build_prototype_classifier()
        clf = self._prototype_classifier
        if clf is None:
            return cast(Tensor, self.class_embed(hs))
        device = next(self.parameters()).device
        if clf.prototypes.device != device or clf.prototypes.dtype != hs.dtype:
            clf = clf.to(device=device, dtype=hs.dtype)
            self._prototype_classifier = clf
        logits = cast(Tensor, clf(hs))
        num_out = self.class_embed.out_features
        if logits.shape[-1] < num_out:
            logits = torch.cat([logits, logits.new_zeros((*logits.shape[:-1], num_out - logits.shape[-1]))], dim=-1)
        return logits

    def _update_wavelet_library(self, wavelet_feature: Tensor, targets: list[dict[str, Tensor]]) -> None:
        """Build the online wavelet prototype library from GT box regions (detached).

        Lazily instantiates :class:`WaveletPrototypeLibrary` sized to the head's foreground
        class count and accumulates one wavelet descriptor per GT box.  Runs under ``no_grad``
        so the library never carries gradients.

        Args:
            wavelet_feature: Stride-8 wavelet branch feature map of shape ``(B, C, H, W)``.
            targets: Per-image target dicts with normalized ``boxes`` (cxcywh) and int64
                ``labels``.
        """
        # Method-local import: the prototypes package imports back into ``_namespace`` and would
        # otherwise create a circular import at module load time.
        from rfdetr.prototypes.wavelet import WaveletPrototypeLibrary, box_descriptors, descriptor_dim

        if self._wavelet_library is None:
            # Create the library on the wavelet feature's device/dtype so gate scoring and the
            # logit adjustment never cross devices during GPU training/eval.
            self._wavelet_library = WaveletPrototypeLibrary(
                num_classes=self.class_embed.out_features - 1,
                descriptor_dim=descriptor_dim(wavelet_feature.shape[1], self.wavelet_roi_size),
                max_prototypes_per_class=self.wavelet_max_protos_per_class,
                fusion_alpha=self.wavelet_fusion_alpha,
                threshold_lo=self.wavelet_threshold_lo,
                threshold_hi=self.wavelet_threshold_hi,
                threshold_lo_n=self.wavelet_threshold_lo_n,
                threshold_hi_n=self.wavelet_threshold_hi_n,
            ).to(device=wavelet_feature.device, dtype=wavelet_feature.dtype)
        with torch.no_grad():
            for i, target in enumerate(targets):
                boxes = target["boxes"]
                labels = target["labels"]
                if boxes.numel() == 0:
                    continue
                descriptors = box_descriptors(wavelet_feature[i], boxes, self.wavelet_roi_size)
                self._wavelet_library.update_from_descriptors(descriptors, labels)

    def _load_wavelet_library(self) -> None:
        """Lazily load the wavelet prototype library for eval.

        Warns once and skips gating when ``wavelet_prototype_path`` is unset or missing
        (mirrors the prototype-head fallback in :meth:`_prototype_classify`).

        Raises:
            ValueError: If the loaded library's class count or descriptor dimensionality does
                not match the detection head.
        """
        from rfdetr.prototypes.wavelet import WaveletPrototypeLibrary

        if self._wavelet_library is not None or not self.use_wavelet_prototype:
            return
        if not self.wavelet_prototype_path or not Path(self.wavelet_prototype_path).is_file():
            if not self._wavelet_warned:
                logger.warning(
                    "use_wavelet_prototype=True but wavelet_prototype_path %r is missing/empty; "
                    "skipping the wavelet gate.",
                    self.wavelet_prototype_path,
                )
                self._wavelet_warned = True
            return
        library = WaveletPrototypeLibrary.load(self.wavelet_prototype_path)
        if library.num_classes != self.class_embed.out_features - 1:
            raise ValueError(
                f"wavelet prototype library {self.wavelet_prototype_path!r} has {library.num_classes} "
                f"classes, but the detection head expects {self.class_embed.out_features - 1}."
            )
        from rfdetr.prototypes.wavelet import descriptor_dim

        expected_dim = descriptor_dim(self.transformer.d_model, self.wavelet_roi_size)
        if library.descriptor_dim != expected_dim:
            raise ValueError(
                f"wavelet prototype library {self.wavelet_prototype_path!r} has descriptor_dim "
                f"{library.descriptor_dim}, but this model's wavelet branch produces {expected_dim} "
                f"(4 x hidden_dim); it was likely built from a different model variant."
            )
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        self._wavelet_library = library.to(device=device, dtype=dtype)

    def _apply_wavelet_gate(
        self,
        outputs_class: Tensor,
        outputs_coord: Tensor,
        wavelet_feature: Tensor,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Apply the wavelet gate to every decoder layer.

        Two modes:

        - **Frozen** (``wavelet_learnable_gate=False``): the fixed multiplicative gate
          ``clamp(sim,0,1)**beta`` applied as a detached ``log(gate)`` offset (previous
          behavior).  Skips entirely during the warm-up epochs.
        - **Learnable** (``wavelet_learnable_gate=True``): a :class:`WaveletGateNet` maps the
          per-query top-k prototype similarities (from the differentiable
          :meth:`WaveletPrototypeLibrary.sims`) plus the raw predicted-class logit to a gate in
          ``(0,1)``.  The descriptor path runs with gradient during training so ``loss_gate``
          back-propagates into :class:`WaveletRefineBranch`; the logit offset uses
          ``gate.detach()`` so the detection CE never trains the gate.  The gate value is always
          computed (so ``pred_gate`` exists and carries gradient); only the logit offset is
          gated by the warm-up switch.

        Args:
            outputs_class: Decoder class logits of shape ``(L, B, Q, C)``.
            outputs_coord: Decoder box coordinates (normalized cxcywh) of shape ``(L, B, Q, 4)``.
            wavelet_feature: Wavelet branch feature map of shape ``(B, C, H, W)``.

        Returns:
            A tuple ``(gated, gates, valid)``: ``gated`` has the same shape as
            ``outputs_class``; ``gates`` is ``(L, B, Q)`` per-query gate values in ``(0, 1]``
            (``None`` in frozen mode); ``valid`` is a ``(L, B, Q)`` bool mask of the queries the
            gate actually scored (``None`` in frozen mode).
        """
        from rfdetr.prototypes.wavelet import apply_gate_logits, batch_box_descriptors, multiplicative_gate

        learnable = self.wavelet_learnable_gate and self.wavelet_gate_net is not None
        gate_enabled = bool(self._wavelet_gate_enabled)
        if not learnable and not gate_enabled:
            return outputs_class, None, None
        if self._wavelet_library is None:
            self._load_wavelet_library()
            if self._wavelet_library is None:
                return outputs_class, None, None
        library = self._wavelet_library
        gated: list[Tensor] = []
        gates_all: list[Tensor] = []
        valid_all: list[Tensor] = []
        last_layer = outputs_class.shape[0] - 1
        for layer in range(outputs_class.shape[0]):
            logits_layer = outputs_class[layer]
            if learnable and layer != last_layer:
                # In learnable mode gate only the final decoder layer (the one that becomes
                # detections): intermediate-layer boxes are noisy, and retaining a descriptor
                # autograd graph per layer is what OOMs an 11GB GPU. Aux losses keep training
                # those layers on the ungated logits.
                gated.append(logits_layer)
                continue
            boxes_layer = outputs_coord[layer]
            class_ids = logits_layer.detach().argmax(dim=-1)  # (B, Q)
            # Gate only the top-K most-confident queries per image — the predictions that would
            # become detections (and the source of false alarms). Low-confidence queries are
            # background noise; skipping them cuts the descriptor computation by roughly
            # ``group_detr`` during training. At eval ``num_queries == topk`` so every query is
            # gated and inference behaviour is identical to gating all queries.
            topk = min(self.wavelet_gate_topk, logits_layer.shape[1])
            top_idx = torch.topk(logits_layer.max(dim=-1).values, topk, dim=-1).indices  # (B, topk)
            boxes_top = boxes_layer.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, 4))
            class_ids_top = class_ids.gather(1, top_idx)
            grad_ctx: Any = torch.no_grad() if not (learnable and self.training) else contextlib.nullcontext()
            with grad_ctx:
                descriptors = batch_box_descriptors(wavelet_feature, boxes_top, self.wavelet_roi_size)
                if learnable:
                    assert self.wavelet_gate_net is not None
                    gate_net = self.wavelet_gate_net
                    # Per-class prototype similarities (differentiable w.r.t. descriptors), the
                    # predicted class row's top-k similarities (padded -inf -> 0), concat the
                    # raw predicted-class logit (detached so the gate loss never perturbs the
                    # linear head), then gate = sigmoid(MLP(...)) in (0,1).
                    all_sims = library.sims(descriptors)  # (B, topk, C, max_protos)
                    ids = class_ids_top.clamp(0, library.num_classes - 1)
                    class_sims = all_sims.gather(
                        2, ids[:, :, None, None].expand(-1, -1, -1, library.max_prototypes_per_class)
                    ).squeeze(2)  # (B, topk, max_protos)
                    n_sims = min(self.wavelet_gate_topk_sims, library.max_prototypes_per_class)
                    topk_sims = torch.topk(class_sims, n_sims, dim=-1).values  # (B, topk, n_sims)
                    topk_sims = torch.nan_to_num(topk_sims, nan=0.0, posinf=0.0, neginf=0.0)
                    raw_logit = logits_layer.detach().gather(-1, class_ids_top.unsqueeze(-1)).squeeze(-1)
                    gate_features = torch.cat([topk_sims, raw_logit.unsqueeze(-1)], dim=-1)
                    gate_logits = gate_net(gate_features).squeeze(-1)  # (B, topk)
                    gates_top = torch.sigmoid(gate_logits).clamp(min=self.wavelet_gate_min)
                    gates_top = gates_top.to(device=logits_layer.device, dtype=logits_layer.dtype)
                    # Per-class maturity guard: classes below the minimum prototype count are not
                    # gated (gate forced to 1.0), matching the "counts > 3 before gating" intent.
                    below_min = library.counts.to(ids.device)[ids]
                    below_min = below_min < self.wavelet_min_protos_for_gate
                    gates_top = torch.where(below_min, torch.ones_like(gates_top), gates_top)
                    valid_layer = torch.zeros_like(class_ids, dtype=torch.bool)
                    valid_layer.scatter_(1, top_idx, torch.ones_like(top_idx, dtype=torch.bool))
                    # Non-detached per-query gate values for ``pred_gate`` (loss_gate gradient),
                    # scattered out-of-place so autograd tracks ``gates_top``.
                    full_gates = torch.ones_like(class_ids, dtype=gates_top.dtype, device=gates_top.device)
                    full_gates = full_gates.scatter(1, top_idx, gates_top)
                    gates_all.append(full_gates)
                    valid_all.append(valid_layer)
                else:
                    sim = library.score(descriptors, class_ids_top)
                    gates_top = multiplicative_gate(sim, self.wavelet_gate_beta, self.wavelet_gate_min)
                    gates_top = gates_top.to(device=logits_layer.device, dtype=logits_layer.dtype)
                    # Per-class maturity guard: classes below the minimum prototype count are not
                    # gated (gate forced to 1.0), matching the "counts > 3 before gating" intent.
                    below_min = library.counts.to(class_ids_top.device)[
                        class_ids_top.clamp(0, library.counts.numel() - 1)
                    ]
                    below_min = below_min < self.wavelet_min_protos_for_gate
                    gates_top = torch.where(below_min, torch.ones_like(gates_top), gates_top)
                    # Scatter the top-K gates back into a full per-query gate tensor (1.0 elsewhere
                    # is a no-op in log space).
                    full_gates = torch.ones_like(class_ids, dtype=gates_top.dtype, device=gates_top.device)
                    full_gates.scatter_(1, top_idx, gates_top)
            # Applied OUTSIDE the grad ctx so the logits path stays differentiable (the gate is
            # detached; only the logit column offset is a hard, non-differentiable shift). In
            # learnable mode during warm-up the gate value is computed but the offset is skipped.
            if learnable and not gate_enabled:
                gated.append(logits_layer)
            else:
                gated.append(apply_gate_logits(logits_layer, class_ids, full_gates.detach()))
        gates = torch.stack(gates_all, dim=0) if gates_all else None
        valid = torch.stack(valid_all, dim=0) if valid_all else None
        return torch.stack(gated, dim=0), gates, valid

    @staticmethod
    def _create_kp_active_mask(num_keypoints_per_class: list[int]) -> Tensor:
        """Create a compact class-by-keypoint active mask for a keypoint schema."""
        if not num_keypoints_per_class:
            return torch.zeros(0, 0, dtype=torch.bool)

        max_kp = max(num_keypoints_per_class)
        kp_active = torch.zeros(len(num_keypoints_per_class), max_kp, dtype=torch.bool)
        for class_idx, num_keypoints in enumerate(num_keypoints_per_class):
            kp_active[class_idx, :num_keypoints] = True
        return kp_active

    @staticmethod
    def _create_keypoint_class_mask(num_keypoints_per_class: list[int]) -> Tensor:
        """Create an attention mask that blocks cross-class keypoint interactions."""
        # NOTE: near-duplicate of TransformerDecoder._create_keypoint_class_mask in transformer.py
        # (same mask logic; that one reads self.num_keypoints_per_class and registers a buffer,
        # this pure static returns the mask). Keep in sync. Not extracted: lwdetr imports
        # transformer, so a shared helper in transformer would invert the dependency safely but
        # the differing signatures make a shared function awkward.
        if not num_keypoints_per_class:
            return torch.zeros(1, 1, dtype=torch.bool)

        total_keypoints = sum(num_keypoints_per_class)
        mask = torch.zeros(1 + total_keypoints, 1 + total_keypoints, dtype=torch.bool)
        for class_idx_i, num_keypoints_i in enumerate(num_keypoints_per_class):
            if num_keypoints_i == 0:
                continue
            start_i = 1 + sum(num_keypoints_per_class[:class_idx_i])
            end_i = start_i + num_keypoints_i
            for class_idx_j, num_keypoints_j in enumerate(num_keypoints_per_class):
                if num_keypoints_j == 0 or class_idx_i == class_idx_j:
                    continue
                start_j = 1 + sum(num_keypoints_per_class[:class_idx_j])
                end_j = start_j + num_keypoints_j
                mask[start_i:end_i, start_j:end_j] = True
        return mask

    def get_num_keypoints_per_class(self) -> list[int]:
        """Return the current keypoint schema inferred from the active-keypoint mask."""
        return [int(num_keypoints) for num_keypoints in self._kp_active_mask.sum(dim=1).tolist()]

    @staticmethod
    def get_num_keypoints_per_class_from_checkpoint(state_dict: dict[str, Tensor]) -> list[int] | None:
        """Infer the keypoint schema stored in a checkpoint state dict."""
        active_mask = state_dict.get("_kp_active_mask")
        if not isinstance(active_mask, Tensor) or active_mask.ndim != 2:
            return None
        return [int(num_keypoints) for num_keypoints in active_mask.sum(dim=1).tolist()]

    def reinitialize_keypoint_head(self, num_keypoints_per_class: list[int] | None) -> None:
        """Resize schema-dependent GroupPose state to match ``num_keypoints_per_class``."""
        if not self.use_grouppose_keypoints or not num_keypoints_per_class:
            return

        schema = list(num_keypoints_per_class)
        total_keypoints = sum(schema)
        self.num_keypoints_per_class = schema
        self._kp_active_mask = self._create_kp_active_mask(schema).to(self._kp_active_mask.device)

        if hasattr(self.transformer, "num_keypoints_per_class"):
            self.transformer.num_keypoints_per_class = schema

        decoder = getattr(self.transformer, "decoder", None)
        if decoder is not None:
            if hasattr(decoder, "num_keypoints_per_class"):
                decoder.num_keypoints_per_class = schema
            keypoint_pos_embed = getattr(decoder, "keypoint_pos_embed", None)
            if isinstance(keypoint_pos_embed, nn.Parameter):
                decoder.keypoint_pos_embed = _resize_parameter_rows(keypoint_pos_embed, total_keypoints)
            if hasattr(decoder, "_create_keypoint_class_mask"):
                decoder._create_keypoint_class_mask()
            elif hasattr(decoder, "keypoint_class_mask"):
                current_mask = decoder.keypoint_class_mask
                decoder.keypoint_class_mask = self._create_keypoint_class_mask(schema).to(current_mask.device)

        for initializer_name in ("keypoint_query_initializer", "keypoint_query_initializer_enc"):
            initializer = getattr(self.transformer, initializer_name, None)
            queries = getattr(initializer, "queries", None)
            if initializer is not None and isinstance(queries, nn.Parameter):
                initializer.queries = _resize_parameter_rows(queries, total_keypoints)

    def reset_keypoint_gaussian_parameters(self) -> None:
        """Reset keypoint Gaussian precision outputs to unit values.

        Keypoint channels 4, 5, and 6 encode the lower-triangular precision
        Cholesky parameters ``log_l11``, ``l21``, and ``log_l22``. Zeroing the
        final prediction rows gives ``L = identity`` at the start of finetuning
        while preserving learned keypoint location, visibility, findability, and
        class-logit channels loaded from the checkpoint.
        """
        if not self.use_grouppose_keypoints or self.keypoint_embed is None:
            return

        _reset_keypoint_gaussian_output_rows(self.keypoint_embed)
        enc_keypoint_embed = getattr(self.transformer, "enc_out_keypoint_embed", None)
        if isinstance(enc_keypoint_embed, nn.ModuleList):
            for keypoint_embed in enc_keypoint_embed:
                _reset_keypoint_gaussian_output_rows(keypoint_embed)

    def export(self) -> None:
        self._export = True
        self._forward_origin = self.forward
        self.forward = self.forward_export  # type: ignore[method-assign,assignment]
        for name, m in self.named_modules():
            if hasattr(m, "export") and callable(m.export) and hasattr(m, "_export") and not m._export:
                m.export()

    def _format_keypoint_output(
        self,
        keypoints_compact: Tensor,
        batch_size_expected: int,
        num_queries_expected: int,
    ) -> Tensor:
        """Convert compact GroupPose keypoints to class-padded keypoint layout."""
        if not self.use_grouppose_keypoints or not self.num_keypoints_per_class:
            return keypoints_compact

        if keypoints_compact.dim() != 4:
            return keypoints_compact

        batch_size, num_queries, total_compact_keypoints, keypoint_dim = keypoints_compact.shape
        if batch_size != batch_size_expected or num_queries != num_queries_expected:
            raise ValueError(
                f"_format_keypoint_output received tensor with batch_size={batch_size}, num_queries={num_queries} "
                f"but expected batch_size={batch_size_expected}, num_queries={num_queries_expected}. "
                "Shape mismatch silently bypassed in earlier versions; raise to surface upstream bugs."
            )

        max_num_keypoints = max(self.num_keypoints_per_class)
        total_padded_keypoints = len(self.num_keypoints_per_class) * max_num_keypoints
        total_actual_keypoints = sum(self.num_keypoints_per_class)

        if total_compact_keypoints == total_padded_keypoints:
            # Already in the per-class padded layout — pass through.
            return keypoints_compact
        if total_compact_keypoints != total_actual_keypoints:
            raise ValueError(
                f"_format_keypoint_output received tensor with total_compact_keypoints={total_compact_keypoints} "
                f"but schema expects either compact total={total_actual_keypoints} "
                f"or padded total={total_padded_keypoints} for num_keypoints_per_class={self.num_keypoints_per_class}."
            )

        padded = torch.zeros(
            batch_size,
            num_queries,
            total_padded_keypoints,
            keypoint_dim,
            dtype=keypoints_compact.dtype,
            device=keypoints_compact.device,
        )
        compact_idx = 0
        for class_idx, keypoint_count in enumerate(self.num_keypoints_per_class):
            class_offset = class_idx * max_num_keypoints
            for keypoint_idx in range(keypoint_count):
                padded[:, :, class_offset + keypoint_idx, :] = keypoints_compact[:, :, compact_idx, :]
                compact_idx += 1
        return padded

    def _aggregate_keypoint_class_logits(self, keypoint_predictions: Tensor) -> Tensor:
        """Aggregate keypoint class-logit contributions into detection-class logits."""
        if not self.num_keypoints_per_class:
            return torch.zeros(
                (*keypoint_predictions.shape[:-2], self.class_embed.out_features),
                dtype=keypoint_predictions.dtype,
                device=keypoint_predictions.device,
            )

        num_keypoint_classes = len(self.num_keypoints_per_class)
        max_num_keypoints = max(self.num_keypoints_per_class)
        class_contrib = keypoint_predictions[..., 7].view(
            *keypoint_predictions.shape[:-2], num_keypoint_classes, max_num_keypoints
        )
        class_contrib = class_contrib * self._kp_active_mask.to(class_contrib.dtype)
        class_boost = class_contrib.sum(dim=-1)

        detection_num_classes = self.class_embed.out_features
        foreground_num_classes = detection_num_classes - 1
        if class_boost.shape[-1] < detection_num_classes:
            if class_boost.shape[-1] < foreground_num_classes:
                # Only warn when the schema doesn't cover all foreground detection classes.
                # The background slot (index detection_num_classes-1) always receives zero boost,
                # so a schema that covers exactly num_classes foreground classes is correct and
                # does not warrant a warning.
                if not self._kp_zero_pad_warned:
                    logger.warning(
                        "Keypoint class-logit boost has %d classes but detection head has %d foreground classes; "
                        "zero-padding boost for classes %d..%d. Detection classes with no keypoint schema "
                        "will receive zero boost. This warning is emitted once per model instance.",
                        class_boost.shape[-1],
                        foreground_num_classes,
                        class_boost.shape[-1],
                        foreground_num_classes - 1,
                    )
                    self._kp_zero_pad_warned = True
            class_boost = torch.cat(
                [
                    class_boost,
                    class_boost.new_zeros(*class_boost.shape[:-1], detection_num_classes - class_boost.shape[-1]),
                ],
                dim=-1,
            )
        elif class_boost.shape[-1] > detection_num_classes:
            # Unreachable under normal use: ``__init__`` raises ``ValueError`` when
            # ``len(num_keypoints_per_class) > num_classes``. Kept defensively in case
            # ``class_embed`` is resized post-init.
            class_boost = class_boost[..., :detection_num_classes]
        return class_boost

    def forward(self, samples: NestedTensor, targets: list[dict[str, Tensor]] | None = None) -> dict[str, Any]:
        """The forward expects a NestedTensor, which consists of:

           - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
           - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

        It returns a dict with the following elements:
           - "pred_logits": the classification logits (including no-object) for all queries.
                            Shape= [batch_size x num_queries x num_classes]
           - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                           (center_x, center_y, width, height). These values are normalized in [0, 1], relative to the
                           size of each individual image (disregarding possible padding). See PostProcess for
                           information on how to retrieve the unnormalized bounding box.
           - "aux_outputs": Optional, only returned when auxiliary losses are activated. It is a list of
                            dictionaries containing the two above keys for each decoder layer.
        """
        if isinstance(samples, (list, Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        features, poss, cross_attn_features = self.backbone(samples)

        # Wavelet-prototype branch: a map derived from the decoder's first projector level
        # (P4 for Nano) — 2x bilinear (stride-8) in the frozen gate, or a 4x bilinear base plus
        # a trainable residual refinement (stride-4) in the learnable gate. It feeds only the
        # wavelet library/gate below — never the decoder cross-attention.
        if self.use_wavelet_prototype:
            if self.wavelet_refine is not None:
                # Detach the projector level so the gate loss only trains the refinement branch
                # (never the decoder's P4 features) and the stride-4 base stays out of the
                # autograd graph (saves GPU memory during backward).
                source = features[0].tensors.detach()
                base = F.interpolate(source, scale_factor=4, mode="bilinear", align_corners=False)
                wavelet_feature = base + self.wavelet_refine(source)
            else:
                wavelet_feature = F.interpolate(
                    features[0].tensors, scale_factor=2, mode="bilinear", align_corners=False
                )
            if self.training and targets is not None:
                self._update_wavelet_library(wavelet_feature, targets)
        else:
            wavelet_feature = None

        srcs = []
        masks = []
        for feat in features:
            src, mask = feat.decompose()
            srcs.append(src)
            masks.append(mask)
            assert mask is not None

        if self.training:
            refpoint_embed_weight = self.refpoint_embed.weight
            query_feat_weight = self.query_feat.weight
        else:
            # only use one group in inference
            refpoint_embed_weight = self.refpoint_embed.weight[: self.num_queries]
            query_feat_weight = self.query_feat.weight[: self.num_queries]

        if self.segmentation_head is not None:
            seg_head_fwd = self.segmentation_head.sparse_forward if self.training else self.segmentation_head.forward

        cross_attn_srcs = None
        if cross_attn_features is not None:
            cross_attn_srcs = []
            for feature in cross_attn_features:
                cross_src, _ = feature.decompose()
                cross_attn_srcs.append(cross_src)

        transformer_outputs = self.transformer(
            srcs,
            masks,
            poss,
            refpoint_embed_weight,
            query_feat_weight,
            cross_attn_srcs=cross_attn_srcs,
        )
        if self.use_grouppose_keypoints:
            hs, ref_unsigmoid, hs_enc, ref_enc, keypoint_hs, enc_kp_predictions, _ = transformer_outputs
        else:
            hs, ref_unsigmoid, hs_enc, ref_enc = transformer_outputs[:4]
            keypoint_hs = None
            enc_kp_predictions = None

        out: dict[str, Any] = {}
        if hs is not None:
            if self.bbox_reparam:
                outputs_coord_delta = self.bbox_embed(hs)
                outputs_coord_cxcy = outputs_coord_delta[..., :2] * ref_unsigmoid[..., 2:] + ref_unsigmoid[..., :2]
                outputs_coord_wh = outputs_coord_delta[..., 2:].exp() * ref_unsigmoid[..., 2:]
                outputs_coord = torch.concat([outputs_coord_cxcy, outputs_coord_wh], dim=-1)
            else:
                outputs_coord = (self.bbox_embed(hs) + ref_unsigmoid).sigmoid()

            use_prototype_classifier = self.use_prototype_head and not self.training
            if use_prototype_classifier:
                outputs_class = self._prototype_classify(hs)
            else:
                outputs_class = self.class_embed(hs)
            outputs_keypoints = None

            if self.use_grouppose_keypoints and self.keypoint_embed is not None:
                if keypoint_hs is None:
                    raise ValueError("use_grouppose_keypoints=True requires keypoint_hs from transformer outputs.")

                outputs_keypoints_delta = self.keypoint_embed(keypoint_hs)
                ref_wh = ref_unsigmoid[..., 2:].unsqueeze(-2)
                ref_xy = ref_unsigmoid[..., :2].unsqueeze(-2)
                keypoints_xy = outputs_keypoints_delta[..., :2] * ref_wh + ref_xy
                keypoints_other = outputs_keypoints_delta[..., 2:]
                outputs_keypoints_compact = torch.cat([keypoints_xy, keypoints_other], dim=-1)

                layer_outputs_keypoints = []
                for layer_idx in range(outputs_keypoints_compact.shape[0]):
                    compact_preds = outputs_keypoints_compact[layer_idx]
                    layer_outputs_keypoints.append(
                        self._format_keypoint_output(
                            compact_preds,
                            compact_preds.shape[0],
                            compact_preds.shape[1],
                        )
                    )
                outputs_keypoints = torch.stack(layer_outputs_keypoints, dim=0)
                # The prototype head emits logits with different semantics/scale; the learned
                # keypoint class-logit boost only applies to the linear head.
                if not use_prototype_classifier:
                    outputs_class = outputs_class + self._aggregate_keypoint_class_logits(outputs_keypoints)

            pred_gate: Tensor | None = None
            pred_gate_valid: Tensor | None = None
            raw_class = outputs_class
            if self.use_wavelet_prototype and wavelet_feature is not None:
                outputs_class, pred_gate, pred_gate_valid = self._apply_wavelet_gate(
                    outputs_class, outputs_coord, wavelet_feature
                )

            if self.segmentation_head is not None:
                outputs_masks = seg_head_fwd(features[0].tensors, hs, cast(tuple[int, int], samples.tensors.shape[-2:]))

            out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord[-1]}
            if self.wavelet_learnable_gate:
                # Pre-gate logits (the Hungarian matcher matches on these so the gate cannot
                # pull true positives out of the matching) and per-query gate values for the
                # dedicated ``loss_gate``.
                out["pred_logits_raw"] = raw_class[-1]
                if pred_gate is not None and pred_gate_valid is not None:
                    out["pred_gate"] = pred_gate[-1]
                    out["pred_gate_valid"] = pred_gate_valid[-1]
                else:
                    logits_last = outputs_class[-1]
                    out["pred_gate"] = logits_last.new_ones(logits_last.shape[:2])
                    out["pred_gate_valid"] = logits_last.new_zeros(logits_last.shape[:2], dtype=torch.bool)
            if self.segmentation_head is not None:
                out["pred_masks"] = outputs_masks[-1]
            if outputs_keypoints is not None:
                out["pred_keypoints"] = outputs_keypoints[-1]
            if self.aux_loss:
                out["aux_outputs"] = self._set_aux_loss(
                    outputs_class,
                    outputs_coord,
                    outputs_masks if self.segmentation_head is not None else None,
                    outputs_keypoints,
                    raw_class if self.wavelet_learnable_gate else None,
                )

        if self.two_stage:
            assert self.transformer.enc_out_class_embed is not None
            group_detr = self.group_detr if self.training else 1
            hs_enc_list = hs_enc.chunk(group_detr, dim=1)
            cls_enc_list = []
            for g_idx in range(group_detr):
                cls_enc_gidx = self.transformer.enc_out_class_embed[g_idx](hs_enc_list[g_idx])
                cls_enc_list.append(cls_enc_gidx)

            cls_enc = torch.cat(cls_enc_list, dim=1)
            keypoints_enc = None
            if self.use_grouppose_keypoints and enc_kp_predictions is not None:
                keypoints_enc = self._format_keypoint_output(
                    enc_kp_predictions,
                    enc_kp_predictions.shape[0],
                    enc_kp_predictions.shape[1],
                )
                cls_enc = cls_enc + self._aggregate_keypoint_class_logits(keypoints_enc)

            if self.segmentation_head is not None:
                masks_enc = seg_head_fwd(
                    features[0].tensors,
                    [
                        hs_enc,
                    ],
                    cast(tuple[int, int], samples.tensors.shape[-2:]),
                    skip_blocks=True,
                )[0]

            if hs is not None:
                out["enc_outputs"] = {"pred_logits": cls_enc, "pred_boxes": ref_enc}
                if self.segmentation_head is not None:
                    out["enc_outputs"]["pred_masks"] = masks_enc
                if keypoints_enc is not None:
                    out["enc_outputs"]["pred_keypoints"] = keypoints_enc
            else:
                out = {"pred_logits": cls_enc, "pred_boxes": ref_enc}
                if self.segmentation_head is not None:
                    out["pred_masks"] = masks_enc
                if keypoints_enc is not None:
                    out["pred_keypoints"] = keypoints_enc

        return out

    def forward_export(self, tensors: Tensor) -> tuple[Tensor, ...]:
        srcs, _, poss, cross_attn_srcs = self.backbone(tensors)
        # only use one group in inference
        refpoint_embed_weight = self.refpoint_embed.weight[: self.num_queries]
        query_feat_weight = self.query_feat.weight[: self.num_queries]

        transformer_outputs = self.transformer(
            srcs,
            None,
            poss,
            refpoint_embed_weight,
            query_feat_weight,
            cross_attn_srcs=cross_attn_srcs,
        )
        if self.use_grouppose_keypoints:
            hs, ref_unsigmoid, hs_enc, ref_enc, keypoint_hs, enc_kp_predictions, _ = transformer_outputs
        else:
            hs, ref_unsigmoid, hs_enc, ref_enc = transformer_outputs[:4]
            keypoint_hs = None
            enc_kp_predictions = None

        outputs_masks = None
        outputs_keypoints = None

        if hs is not None:
            if self.bbox_reparam:
                outputs_coord_delta = self.bbox_embed(hs)
                outputs_coord_cxcy = outputs_coord_delta[..., :2] * ref_unsigmoid[..., 2:] + ref_unsigmoid[..., :2]
                outputs_coord_wh = outputs_coord_delta[..., 2:].exp() * ref_unsigmoid[..., 2:]
                outputs_coord = torch.concat([outputs_coord_cxcy, outputs_coord_wh], dim=-1)
            else:
                outputs_coord = (self.bbox_embed(hs) + ref_unsigmoid).sigmoid()
            outputs_class = self.class_embed(hs)
            if self.use_grouppose_keypoints and self.keypoint_embed is not None:
                if keypoint_hs is None:
                    raise ValueError("use_grouppose_keypoints=True requires keypoint_hs from transformer outputs.")
                outputs_keypoints_delta = self.keypoint_embed(keypoint_hs)
                ref_wh = ref_unsigmoid[..., 2:].unsqueeze(-2)
                ref_xy = ref_unsigmoid[..., :2].unsqueeze(-2)
                keypoints_xy = outputs_keypoints_delta[..., :2] * ref_wh + ref_xy
                keypoints_other = outputs_keypoints_delta[..., 2:]
                outputs_keypoints = torch.cat([keypoints_xy, keypoints_other], dim=-1)
                if outputs_keypoints.dim() == 5:
                    outputs_keypoints = outputs_keypoints[-1]
                outputs_keypoints = self._format_keypoint_output(
                    outputs_keypoints,
                    outputs_keypoints.shape[0],
                    outputs_keypoints.shape[1],
                )
                outputs_class = outputs_class + self._aggregate_keypoint_class_logits(outputs_keypoints)
            if self.segmentation_head is not None:
                outputs_masks = self.segmentation_head(
                    srcs[0],
                    [
                        hs,
                    ],
                    tensors.shape[-2:],
                )[0]
        else:
            assert self.two_stage, "if not using decoder, two_stage must be True"
            assert self.transformer.enc_out_class_embed is not None
            outputs_class = self.transformer.enc_out_class_embed[0](hs_enc)
            outputs_coord = ref_enc
            if self.use_grouppose_keypoints and enc_kp_predictions is not None:
                outputs_keypoints = self._format_keypoint_output(
                    enc_kp_predictions,
                    enc_kp_predictions.shape[0],
                    enc_kp_predictions.shape[1],
                )
                outputs_class = outputs_class + self._aggregate_keypoint_class_logits(outputs_keypoints)
            if self.segmentation_head is not None:
                outputs_masks = self.segmentation_head(
                    srcs[0],
                    [
                        hs_enc,
                    ],
                    tensors.shape[-2:],
                    skip_blocks=True,
                )[0]

        if outputs_masks is not None:
            return outputs_coord, outputs_class, outputs_masks
        if outputs_keypoints is not None:
            return outputs_coord, outputs_class, outputs_keypoints
        else:
            return outputs_coord, outputs_class

    @torch.jit.unused
    def _set_aux_loss(
        self,
        outputs_class: Tensor,
        outputs_coord: Tensor,
        outputs_masks: list[Tensor] | list[dict[str, Tensor]] | None,
        outputs_keypoints: Tensor | None = None,
        outputs_class_raw: Tensor | None = None,
    ) -> list[dict[str, Any]]:
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        names = ["pred_logits", "pred_boxes"]
        values: list[Any] = [outputs_class[:-1], outputs_coord[:-1]]
        if outputs_masks is not None:
            names.append("pred_masks")
            values.append(outputs_masks[:-1])
        if outputs_keypoints is not None:
            names.append("pred_keypoints")
            values.append(outputs_keypoints[:-1])
        if outputs_class_raw is not None:
            names.append("pred_logits_raw")
            values.append(outputs_class_raw[:-1])
        return [{name: value for name, value in zip(names, layer_values)} for layer_values in zip(*values)]

    def _get_backbone_encoder_layers(self) -> nn.ModuleList | None:
        """Resolve the list of transformer blocks/layers from backbone[0].encoder.

        Supports multiple backbone architectures:
        - encoder.blocks (standard ViT)
        - encoder.trunk.blocks (aimv2)
        - encoder.encoder.encoder.layer (HuggingFace DinoV2)

        Returns:
            List of transformer layers, or None if not found.
        """
        enc = self.backbone[0].encoder
        if hasattr(enc, "blocks"):
            return cast(nn.ModuleList, enc.blocks)
        if hasattr(enc, "trunk") and hasattr(enc.trunk, "blocks"):
            return cast(nn.ModuleList, enc.trunk.blocks)
        if hasattr(enc, "encoder") and hasattr(enc.encoder, "encoder") and hasattr(enc.encoder.encoder, "layer"):
            return cast(nn.ModuleList, enc.encoder.encoder.layer)
        return None

    def update_drop_path(self, drop_path_rate: float, vit_encoder_num_layers: int) -> None:
        """Update drop_path rates for backbone encoder layers with linear schedule.

        Applies a linear schedule where the first layer has drop_path_rate=0 and the last layer has
        drop_path_rate=drop_path_rate. Intermediate layers are interpolated linearly.

        Args:
            drop_path_rate: Maximum drop path rate (applied to last layer).
            vit_encoder_num_layers: Number of encoder layers to update.
        """
        layers = self._get_backbone_encoder_layers()
        if layers is None:
            return
        n = min(vit_encoder_num_layers, len(layers))
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, n)]
        for i in range(n):
            if hasattr(layers[i], "drop_path") and hasattr(layers[i].drop_path, "drop_prob"):
                layers[i].drop_path.drop_prob = dp_rates[i]  # type: ignore[union-attr]

    def update_dropout(self, drop_rate: float) -> None:
        for module in self.transformer.modules():
            if isinstance(module, nn.Dropout):
                module.p = drop_rate


def build_model(args: "BuilderArgs") -> LWDETR | tuple[Any, None, None]:
    # the `num_classes` naming here is somewhat misleading.
    # it indeed corresponds to `max_obj_id + 1`, where max_obj_id
    # is the maximum id for a class in your dataset. For example,
    # COCO has a max_obj_id of 90, so we pass `num_classes` to be 91.
    # As another example, for a dataset that has a single class with id 1,
    # you should pass `num_classes` to be 2 (max_obj_id + 1).
    # For more details on this, check the following discussion
    # https://github.com/facebookresearch/detr/issues/108#issuecomment-650269223
    num_classes = args.num_classes + 1
    torch.device(args.device)

    backbone = build_backbone(
        encoder=args.encoder,
        vit_encoder_num_layers=args.vit_encoder_num_layers,
        pretrained_encoder=args.pretrained_encoder,
        window_block_indexes=args.window_block_indexes,
        drop_path=args.drop_path,
        out_channels=args.hidden_dim,
        out_feature_indexes=args.out_feature_indexes,
        projector_scale=args.projector_scale,
        use_cls_token=args.use_cls_token,
        hidden_dim=args.hidden_dim,
        position_embedding=args.position_embedding,
        freeze_encoder=args.freeze_encoder,
        layer_norm=args.layer_norm,
        target_shape=(
            args.shape
            if hasattr(args, "shape")
            else ((args.resolution, args.resolution) if hasattr(args, "resolution") else (640, 640))
        ),
        rms_norm=args.rms_norm,
        backbone_lora=args.backbone_lora,
        force_no_pretrain=args.force_no_pretrain,
        gradient_checkpointing=args.gradient_checkpointing,
        load_dinov2_weights=args.pretrain_weights is None,
        patch_size=args.patch_size,
        num_windows=args.num_windows,
        positional_encoding_size=args.positional_encoding_size,
        dual_projector=args.dual_projector,
    )
    if args.encoder_only:
        return backbone[0].encoder, None, None
    if args.backbone_only:
        return backbone, None, None

    args.num_feature_levels = len(args.projector_scale)  # type: ignore[attr-defined]
    transformer = build_transformer(args)

    segmentation_head = (
        SegmentationHead(
            args.hidden_dim,
            args.dec_layers,
            downsample_ratio=args.mask_downsample_ratio,
        )
        if args.segmentation_head
        else None
    )

    model = LWDETR(
        backbone,
        transformer,
        segmentation_head,
        num_classes=num_classes,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
        group_detr=args.group_detr,
        two_stage=args.two_stage,
        lite_refpoint_refine=args.lite_refpoint_refine,
        bbox_reparam=args.bbox_reparam,
        # Detection-only builder args may omit keypoint-only fields; default to the non-keypoint path.
        use_grouppose_keypoints=getattr(args, "use_grouppose_keypoints", False),
        num_keypoints_per_class=getattr(args, "num_keypoints_per_class", []),
        grouppose_keypoint_dim_downscale=getattr(args, "grouppose_keypoint_dim_downscale", 1),
        use_prototype_head=getattr(args, "use_prototype_head", False),
        prototype_path=getattr(args, "prototype_path", ""),
        semantic_mask_path=getattr(args, "semantic_mask_path", ""),
        semantic_mask_smoothness=getattr(args, "semantic_mask_smoothness", 2.0),
        prototype_background_logit=getattr(args, "prototype_background_logit", None),
        use_wavelet_prototype=getattr(args, "use_wavelet_prototype", False),
        wavelet_prototype_path=getattr(args, "wavelet_prototype_path", ""),
        wavelet_roi_size=getattr(args, "wavelet_roi_size", 16),
        wavelet_gate_beta=getattr(args, "wavelet_gate_beta", 4.0),
        wavelet_gate_min=getattr(args, "wavelet_gate_min", 0.02),
        wavelet_fusion_alpha=getattr(args, "wavelet_fusion_alpha", 0.8),
        wavelet_threshold_lo=getattr(args, "wavelet_threshold_lo", 0.6),
        wavelet_threshold_hi=getattr(args, "wavelet_threshold_hi", 0.85),
        wavelet_threshold_lo_n=getattr(args, "wavelet_threshold_lo_n", 3),
        wavelet_threshold_hi_n=getattr(args, "wavelet_threshold_hi_n", 10),
        wavelet_max_protos_per_class=getattr(args, "wavelet_max_protos_per_class", 20),
        wavelet_warmup_epochs=getattr(args, "wavelet_warmup_epochs", 3),
        wavelet_min_protos_for_gate=getattr(args, "wavelet_min_protos_for_gate", 3),
        wavelet_gate_topk=getattr(args, "wavelet_gate_topk", 300),
        wavelet_learnable_gate=getattr(args, "wavelet_learnable_gate", False),
        wavelet_gate_hidden=getattr(args, "wavelet_gate_hidden", 128),
        wavelet_gate_topk_sims=getattr(args, "wavelet_gate_topk_sims", 5),
        wavelet_gate_neg_threshold=getattr(args, "wavelet_gate_neg_threshold", 0.3),
        wavelet_gate_pos_weight=getattr(args, "wavelet_gate_pos_weight", 2.0),
    )
    return model


def build_criterion_and_postprocessors(args: "BuilderArgs") -> tuple[SetCriterion, PostProcess]:
    device = torch.device(args.device)
    matcher = build_matcher(args)
    weight_dict = {"loss_ce": args.cls_loss_coef, "loss_bbox": args.bbox_loss_coef}
    weight_dict["loss_giou"] = args.giou_loss_coef
    if args.segmentation_head:
        weight_dict["loss_mask_ce"] = args.mask_ce_loss_coef
        weight_dict["loss_mask_dice"] = args.mask_dice_loss_coef
    # Detection-only training args may omit keypoint loss knobs; read them only for keypoint mode.
    has_keypoints = getattr(args, "use_grouppose_keypoints", False)
    if has_keypoints:
        weight_dict["loss_keypoints_l1"] = getattr(args, "keypoint_l1_loss_coef", 0.0)
        weight_dict["loss_keypoints_findable"] = getattr(args, "keypoint_findable_loss_coef", 0.0)
        weight_dict["loss_keypoints_visible"] = getattr(args, "keypoint_visible_loss_coef", 0.0)
        weight_dict["loss_keypoints_nll"] = getattr(args, "keypoint_nll_loss_coef", 0.0)
    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
        if args.two_stage:
            aux_weight_dict.update({k + "_enc": v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    # The learnable-gate loss is supervised only on the final decoder layer (early-layer
    # boxes are noisy), so its weight is added after the aux/enc expansion and never gets
    # per-layer siblings.
    use_learnable_gate = getattr(args, "use_wavelet_prototype", False) and getattr(
        args, "wavelet_learnable_gate", False
    )
    if use_learnable_gate:
        weight_dict["loss_gate"] = getattr(args, "wavelet_gate_loss_coef", 1.0)

    losses = ["labels", "boxes", "cardinality"]
    if args.segmentation_head:
        losses.append("masks")
    if has_keypoints:
        losses.append("keypoints")
    if use_learnable_gate:
        losses.append("gate")

    sum_group_losses = getattr(args, "sum_group_losses", False)
    if args.segmentation_head:
        criterion = SetCriterion(
            args.num_classes + 1,
            matcher=matcher,
            weight_dict=weight_dict,
            focal_alpha=args.focal_alpha,
            losses=losses,
            group_detr=args.group_detr,
            sum_group_losses=sum_group_losses,
            use_varifocal_loss=args.use_varifocal_loss,
            use_position_supervised_loss=args.use_position_supervised_loss,
            ia_bce_loss=args.ia_bce_loss,
            mask_point_sample_ratio=args.mask_point_sample_ratio,
            num_keypoints_per_class=getattr(args, "num_keypoints_per_class", []),
            wavelet_gate_neg_threshold=getattr(args, "wavelet_gate_neg_threshold", 0.3),
            wavelet_gate_pos_weight=getattr(args, "wavelet_gate_pos_weight", 2.0),
        )
    else:
        criterion = SetCriterion(
            args.num_classes + 1,
            matcher=matcher,
            weight_dict=weight_dict,
            focal_alpha=args.focal_alpha,
            losses=losses,
            group_detr=args.group_detr,
            sum_group_losses=sum_group_losses,
            use_varifocal_loss=args.use_varifocal_loss,
            use_position_supervised_loss=args.use_position_supervised_loss,
            ia_bce_loss=args.ia_bce_loss,
            num_keypoints_per_class=getattr(args, "num_keypoints_per_class", []),
            wavelet_gate_neg_threshold=getattr(args, "wavelet_gate_neg_threshold", 0.3),
            wavelet_gate_pos_weight=getattr(args, "wavelet_gate_pos_weight", 2.0),
        )
    criterion.to(device)
    postprocess = PostProcess(
        num_select=args.num_select,
        num_keypoints_per_class=getattr(args, "num_keypoints_per_class", []),
        # Older detection-only namespaces may omit keypoint postprocess knobs; keep the ModelConfig default.
        trace_alpha=getattr(args, "postprocess_trace_alpha", 0.2),
        # Older namespaces may omit this TrainConfig-only knob; default preserves full upsample.
        upsample_masks_to_image_size=not getattr(args, "eval_masks_head_resolution", False),
    )

    return criterion, postprocess


def build_model_from_config(
    model_config: "ModelConfig",
    train_config: "TrainConfig" | None = None,
    defaults: ModelDefaults = MODEL_DEFAULTS,
) -> LWDETR:
    """Build an LWDETR model directly from a ModelConfig.

    A config-native alternative to ``build_model(build_namespace(mc, tc))``. Constructs the namespace internally from
    ``model_config``, an optional ``train_config``, and ``defaults``, then delegates to :func:`build_model`.

    Note:
        The internal ``SimpleNamespace`` bridge is transitional — it will be eliminated once all builder functions
        accept config objects directly. Callers should not rely on the namespace shape or pass it externally.

    Args:
        model_config: Architecture configuration.
        train_config: Training hyperparameter configuration. If ``None``,
            a minimal dummy ``TrainConfig(dataset_dir=".", output_dir=".")`` is constructed, matching the previous
            default behavior.
        defaults: Hardcoded architectural constants. Defaults to ``MODEL_DEFAULTS``.

    Returns:
        Fully initialised LWDETR model.

    Raises:
        ValueError: If ``defaults`` request ``encoder_only`` or ``backbone_only``,
            which would make the return type differ from ``LWDETR``.
    """
    from rfdetr._namespace import _namespace_from_configs

    if defaults.encoder_only or defaults.backbone_only:
        raise ValueError(
            "build_model_from_config() requires defaults.encoder_only=False and defaults.backbone_only=False."
        )

    if train_config is None:
        from rfdetr.config import TrainConfig

        train_config = TrainConfig(dataset_dir=".", output_dir=".")

    ns = _namespace_from_configs(model_config, train_config, defaults)
    model = build_model(ns)
    assert isinstance(model, LWDETR), (
        "build_model() returned a non-LWDETR result even though encoder_only/backbone_only were False."
    )
    return model


def build_criterion_from_config(
    model_config: "ModelConfig",
    train_config: "TrainConfig",
    defaults: ModelDefaults = MODEL_DEFAULTS,
) -> tuple[SetCriterion, PostProcess]:
    """Build criterion and postprocessor directly from config objects.

    A config-native alternative to ``build_criterion_and_postprocessors(build_namespace(mc, tc))``.

    Args:
        model_config: Architecture configuration.
        train_config: Training hyperparameter configuration.
        defaults: Hardcoded architectural constants. Defaults to ``MODEL_DEFAULTS``.

    Returns:
        A 2-tuple of ``(SetCriterion, PostProcess)``.
    """
    from rfdetr._namespace import _namespace_from_configs

    ns = _namespace_from_configs(model_config, train_config, defaults)
    return build_criterion_and_postprocessors(ns)
