"""2D pseudo-labels from open-vocabulary detection + segmentation (gaps #11, #12).

Each class that has prompts (``classes.prompts``; for Occ3D every class except
"others" and "free") plus the sky gets a few text prompts. Grounding-DINO finds boxes for the prompts, SAM turns each box into a
mask, and where masks overlap the detection with the highest Grounding-DINO
score wins (as in the paper). The pixel confidence is that score; pixels no
mask covers are left unlabelled (255).

The model-dependent part lives in scripts/generate_pseudo_labels.py; this
module holds the prompt table and the merging logic so they can be tested.
"""

from __future__ import annotations

import numpy as np
import torch

from ..constants import IGNORE_LABEL, SKY_LABEL
from ..taxonomy import SKY, Taxonomy


def class_id(classes: Taxonomy, name: str) -> int:
    return SKY_LABEL if name == SKY else classes.index(name)


def prompt_table(classes: Taxonomy) -> list[tuple[str, int]]:
    """All (prompt, label id) pairs of the taxonomy's ``prompts``."""
    return [
        (p, class_id(classes, name)) for name, prompts in classes.prompts.items() for p in prompts
    ]


def prompt_groups(classes: Taxonomy, group_size: int) -> list[list[str]]:
    """Prompts split into groups; Grounding-DINO is run once per group.

    Fewer phrases per query keeps detection quality up (the text encoder sees
    all phrases at once and long queries dilute it).
    """
    prompts = [p for p, _ in prompt_table(classes)]
    return [prompts[i : i + group_size] for i in range(0, len(prompts), group_size)]


def phrase_to_label(phrase: str, classes: Taxonomy) -> int:
    """Map a phrase returned by Grounding-DINO to a label id (IGNORE if unknown).

    The returned phrase is usually one of the prompts, but can be a fragment
    ("cone") or a merge of neighbouring prompts; pick the prompt sharing the
    most words, preferring longer prompts on ties.
    """
    phrase = phrase.strip().lower().rstrip(".")
    table = prompt_table(classes)
    for prompt, label in table:
        if phrase == prompt:
            return label
    words = set(phrase.split())
    best, best_key = IGNORE_LABEL, (0, 0)
    for prompt, label in table:
        overlap = len(words & set(prompt.split()))
        key = (overlap, len(prompt.split()))
        if overlap > 0 and key > best_key:
            best, best_key = label, key
    return best


def merge_detections(
    masks: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine (N, H, W) bool masks into one label map; the highest score wins.

    Returns ``(label uint8 (H, W), confidence float32 (H, W))``; uncovered
    pixels get label 255 and confidence 0. Masks whose label is IGNORE are dropped.
    """
    keep = labels != IGNORE_LABEL
    masks, scores, labels = masks[keep], scores[keep].float(), labels[keep]
    h, w = masks.shape[-2:]
    if masks.shape[0] == 0:
        return np.full((h, w), IGNORE_LABEL, np.uint8), np.zeros((h, w), np.float32)
    per_pixel = torch.where(
        masks.bool(), scores[:, None, None], torch.full_like(scores[:, None, None], -1.0)
    )
    best, idx = per_pixel.max(dim=0)
    label = torch.where(best >= 0, labels[idx].to(torch.int64), torch.full_like(idx, IGNORE_LABEL))
    conf = best.clamp(min=0.0)
    return label.to(torch.uint8).cpu().numpy(), conf.cpu().numpy().astype(np.float32)


def downsample_masks(masks: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """(N, H, W) bool -> (N, h, w) bool by the majority of each cell (area resize)."""
    if tuple(masks.shape[-2:]) == tuple(out_hw):
        return masks.bool()
    area = torch.nn.functional.interpolate(masks[:, None].float(), size=out_hw, mode="area")[:, 0]
    return area >= 0.5
