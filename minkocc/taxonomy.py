"""The class list of a run: which classes there are, which of them move, how to find them.

Everything in the pipeline that depends on the classes (the model's output
size, the free label, the movable set of the label lifting and of the neural
map, the prompts of the 2D pseudo-labels, metric names) reads a
:class:`Taxonomy`, set in the config as ``classes:``. The default is the
Occ3D-nuScenes list, so a config that says nothing behaves as before.

Rules, checked when the taxonomy is built:

* ``names`` are the occupied classes followed by ``"free"``, which is always
  the last class, so ``free_label == num_classes - 1`` and ids ``0 ..
  free_label - 1`` are the classes a LiDAR point can have;
* ids 254 (sky, 2D labels only) and 255 (no label) are reserved, so there are
  at most 254 classes;
* ``movable`` names occupied classes that can move (the label lifting keeps
  their points out of the static scene, the neural map forgets them);
* ``prompts`` maps an occupied class, or ``"sky"``, to the text prompts the
  2D pseudo-labeller looks for (scripts/generate_pseudo_labels.py).
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

import numpy as np

from .constants import OCC3D_CLASSES, OCC3D_COLORS

OCC3D_MOVABLE: tuple[str, ...] = (
    "bicycle",
    "bus",
    "car",
    "construction_vehicle",
    "motorcycle",
    "pedestrian",
    "trailer",
    "truck",
)

# Class name -> prompts of the open-vocabulary detector (data/pseudo_labels.py).
OCC3D_PROMPTS: dict[str, tuple[str, ...]] = {
    "barrier": ("barrier", "jersey barrier"),
    "bicycle": ("bicycle",),
    "bus": ("bus",),
    "car": ("car", "van", "suv"),
    "construction_vehicle": ("construction vehicle", "excavator", "crane"),
    "motorcycle": ("motorcycle", "scooter"),
    "pedestrian": ("pedestrian", "person"),
    "traffic_cone": ("traffic cone",),
    "trailer": ("trailer",),
    "truck": ("truck",),
    "driveable_surface": ("road",),
    "other_flat": ("traffic island", "railway track"),
    "sidewalk": ("sidewalk",),
    "terrain": ("grass", "soil"),
    "manmade": ("building", "wall", "fence", "pole", "traffic sign", "traffic light", "bridge"),
    "vegetation": ("tree", "bush"),
    "sky": ("sky",),
}

FREE = "free"
SKY = "sky"
MAX_CLASSES = 254  # ids 254 (sky) and 255 (no label) are taken


@dataclass
class Taxonomy:
    names: tuple[str, ...] = OCC3D_CLASSES
    movable: tuple[str, ...] = OCC3D_MOVABLE
    prompts: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(OCC3D_PROMPTS))

    def __post_init__(self) -> None:
        self.names = tuple(self.names)
        self.movable = tuple(self.movable)
        self.prompts = {str(k): tuple(v) for k, v in self.prompts.items()}
        if len(self.names) < 2 or self.names[-1] != FREE:
            raise ValueError(f'classes.names must end with "{FREE}" (and have an occupied class)')
        if len(set(self.names)) != len(self.names):
            raise ValueError("classes.names must be distinct")
        if len(self.names) > MAX_CLASSES:
            raise ValueError(f"classes.names has {len(self.names)} entries, at most {MAX_CLASSES}")
        if SKY in self.names:
            raise ValueError(f'"{SKY}" is a 2D label, not a class: leave it out of classes.names')
        occupied = set(self.names[:-1])
        unknown = [c for c in self.movable if c not in occupied]
        if unknown or len(set(self.movable)) != len(self.movable):
            raise ValueError(
                f"classes.movable must be distinct occupied classes, got {self.movable!r}"
            )
        bad = [k for k in self.prompts if k not in occupied | {SKY}]
        if bad:
            raise ValueError(f"classes.prompts has keys that are no class: {bad}")
        if any(
            not v or not all(isinstance(p, str) and p.strip() for p in v)
            for v in self.prompts.values()
        ):
            raise ValueError("classes.prompts: every class needs at least one non-empty prompt")

    @property
    def num_classes(self) -> int:
        """Including the free class."""
        return len(self.names)

    @property
    def free_label(self) -> int:
        return len(self.names) - 1

    @property
    def num_occupied(self) -> int:
        """Classes a LiDAR point can have (ids ``0 .. num_occupied - 1``)."""
        return len(self.names) - 1

    def index(self, name: str) -> int:
        return self.names.index(name)

    def movable_mask(self) -> np.ndarray:
        """(num_occupied,) bool over the occupied classes."""
        mask = np.zeros(self.num_occupied, dtype=bool)
        mask[[self.index(c) for c in self.movable]] = True
        return mask

    def palette(self) -> np.ndarray:
        """(num_classes, 3) uint8 RGB. Occ3D's own colours for its list, else spread hues."""
        if self.names == OCC3D_CLASSES:
            return np.asarray(OCC3D_COLORS, dtype=np.uint8)
        colours = [
            tuple(int(255 * c) for c in colorsys.hsv_to_rgb((i * 0.381966) % 1.0, 0.65, 0.95))
            for i in range(self.num_occupied)
        ]
        return np.asarray([*colours, (255, 255, 255)], dtype=np.uint8)


OCC3D = Taxonomy()
