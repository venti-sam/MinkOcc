"""Generate 2D pseudo-labels with Grounding-DINO + SAM (gaps #11, #12).

    pip install -e .[pseudo]
    python scripts/generate_pseudo_labels.py configs/minkocc_zero.yaml --device cuda
    # in parallel: --shard 0 --num-shards 8
    # val, only to score the labels built from them (scripts/score_labels.py), in their own folder:
    python scripts/generate_pseudo_labels.py configs/minkocc_zero.yaml --split val --device cuda \
        'data.sup2d_template="{root}/minkocc/val_only/pseudo2d_ds4/{cam}/{stem}.npz"'

About 0.6 s per image on an RTX 5080 (nuScenes train: 168,780 images, about
28 hours). Both models run in half precision and the image features of
Grounding-DINO are shared by the prompt groups of an image; ``--fp32`` runs
at full precision, 3x slower. Half precision moves the detection scores by
0.003 on average with no bias, so about 1% of the detections land on the
other side of the box threshold.

Covers all Occ3D classes except "others" (prompts in
minkocc/data/pseudo_labels.py) plus the sky. Labels are written in the Occ3D
label space at 1/``data.sup2d_downsample`` resolution to
``data.sup2d_template``, one ``.npz`` per camera image, and a ``meta.json``
with the prompts, models and thresholds is written next to them.
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from tqdm import tqdm

from minkocc.config import load_config
from minkocc.data import load_infos
from minkocc.data.pseudo_labels import (
    downsample_masks,
    merge_detections,
    phrase_to_label,
    prompt_groups,
)
from minkocc.data.supervision2d import save_label_map
from minkocc.taxonomy import Taxonomy


class _BackboneCache:
    """Share Grounding-DINO's image features between the prompt groups of one image.

    Each group is a forward pass of its own over the same image, and the image
    backbone never sees the text, so its output is computed once per image.
    """

    def __init__(self, backbone):
        self._forward = backbone.forward
        self._value = None
        self.reuse = False
        backbone.forward = self

    def __call__(self, pixel_values, pixel_mask):
        if not (self.reuse and self._value is not None):
            self._value = self._forward(pixel_values, pixel_mask)
        features, positions = self._value
        return list(features), list(positions)  # the model appends to these lists


class GroundedSAM:
    def __init__(
        self,
        device: str,
        dino_id: str,
        sam_id: str,
        box_threshold: float,
        text_threshold: float,
        classes: Taxonomy,
        half: bool = True,
    ):
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            SamModel,
            SamProcessor,
        )

        self.classes = classes
        self.device = torch.device(device)
        self.dino_proc = AutoProcessor.from_pretrained(dino_id)
        self.dino = (
            AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(self.device).eval()
        )
        self.sam_proc = SamProcessor.from_pretrained(sam_id)
        self.sam = SamModel.from_pretrained(sam_id).to(self.device).eval()
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.half = half and self.device.type == "cuda"
        backbone = getattr(getattr(self.dino, "model", None), "backbone", None)
        self._cache = _BackboneCache(backbone) if backbone is not None else None

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half)

    def _post_process(self, outputs, inputs, size):
        kwargs = {"text_threshold": self.text_threshold, "target_sizes": [size]}
        fn = self.dino_proc.post_process_grounded_object_detection
        try:  # transformers >= 4.51
            return fn(outputs, inputs.input_ids, threshold=self.box_threshold, **kwargs)[0]
        except TypeError:
            return fn(outputs, inputs.input_ids, box_threshold=self.box_threshold, **kwargs)[0]

    @torch.no_grad()
    def detect(self, image, phrases: list[str]):
        text = ". ".join(phrases) + "."
        inputs = self.dino_proc(images=image, text=text, return_tensors="pt").to(self.device)
        with self._autocast():
            outputs = self.dino(**inputs)
        res = self._post_process(outputs, inputs, image.size[::-1])
        # transformers >= 4.51 returns the phrases as "text_labels" ("labels" becomes ids).
        names = res["text_labels"] if "text_labels" in res else res["labels"]
        labels = torch.tensor(
            [phrase_to_label(str(n), self.classes) for n in names], dtype=torch.int64
        )
        return res["boxes"].float().cpu(), res["scores"].float().cpu(), labels

    def detect_groups(self, image, groups: list[list[str]]):
        """Every prompt group on one image: boxes, scores and labels of all of them."""
        out = []
        try:
            for g, phrases in enumerate(groups):
                if self._cache is not None:
                    self._cache.reuse = g > 0
                out.append(self.detect(image, phrases))
        finally:
            if self._cache is not None:
                self._cache.reuse = False
        boxes, scores, labels = zip(*out)
        return torch.cat(boxes), torch.cat(scores), torch.cat(labels)

    @torch.no_grad()
    def segment(self, image, boxes: torch.Tensor, out_hw, chunk: int = 32) -> torch.Tensor:
        out = []
        for i in range(0, len(boxes), chunk):
            inputs = self.sam_proc(
                image, input_boxes=[boxes[i : i + chunk].tolist()], return_tensors="pt"
            )
            inputs = inputs.to(self.device)
            with self._autocast():
                pred = self.sam(**inputs, multimask_output=False)
            masks = self.sam_proc.image_processor.post_process_masks(
                pred.pred_masks.float().cpu(),
                inputs["original_sizes"].cpu(),
                inputs["reshaped_input_sizes"].cpu(),
            )[0][:, 0]
            out.append(downsample_masks(masks, out_hw))
        return torch.cat(out) if out else torch.zeros((0, *out_hw), dtype=torch.bool)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dino", default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--sam", default="facebook/sam-vit-huge")
    parser.add_argument("--box-threshold", type=float, default=0.3)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument(
        "--group-size", type=int, default=8, help="prompts per Grounding-DINO query"
    )
    parser.add_argument(
        "--fp32", action="store_true", help="full precision: 3x slower (default: half on CUDA)"
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_intermixed_args()

    from PIL import Image

    cfg = load_config(args.config, args.overrides)
    if cfg.data.sup2d_label_space != "occ3d":
        raise SystemExit(
            "set data.sup2d_label_space=occ3d: this script writes the ids of `classes`"
        )
    infos = load_infos(cfg.data.train_info if args.split == "train" else cfg.data.val_info)
    infos = infos[args.shard :: args.num_shards]
    ds = cfg.data.sup2d_downsample
    out_hw = (
        round(cfg.data.original_image_size[0] / ds),
        round(cfg.data.original_image_size[1] / ds),
    )
    model = GroundedSAM(
        args.device,
        args.dino,
        args.sam,
        args.box_threshold,
        args.text_threshold,
        cfg.classes,
        not args.fp32,
    )
    groups = prompt_groups(cfg.classes, args.group_size)

    meta_written = False
    for info in tqdm(infos, desc=f"frames (shard {args.shard}/{args.num_shards})"):
        for cam in cfg.data.cameras:
            img_rel = info["cams"][cam]["path"]
            stem = os.path.splitext(os.path.basename(img_rel))[0]
            out = cfg.data.sup2d_template.format(root=cfg.data.root, cam=cam, stem=stem)
            if not meta_written:
                _write_meta(os.path.dirname(os.path.dirname(out)), args, cfg, out_hw, model.half)
                meta_written = True
            if os.path.exists(out) and not args.overwrite:
                continue
            image = Image.open(os.path.join(cfg.data.root, img_rel)).convert("RGB")
            boxes, scores, labels = model.detect_groups(image, groups)
            masks = model.segment(image, boxes, out_hw)
            label, conf = merge_detections(masks, scores, labels)
            save_label_map(out, label, conf)


def _write_meta(directory: str, args, cfg, out_hw, half: bool) -> None:
    os.makedirs(directory, exist_ok=True)
    meta = {
        "prompts": cfg.classes.prompts,
        "classes": list(cfg.classes.names),
        "dino": args.dino,
        "sam": args.sam,
        "box_threshold": args.box_threshold,
        "text_threshold": args.text_threshold,
        "group_size": args.group_size,
        "precision": "fp16" if half else "fp32",
        "label_space": "class ids of `classes` (0 .. n-2), 254 sky, 255 unlabelled",
        "resolution_hw": list(out_hw),
        "overlap_rule": "highest Grounding-DINO score wins",
    }
    with open(os.path.join(directory, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
