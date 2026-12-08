"""Batch sampler for the semi-supervised schedule.

Modes:
    ``"all"``       shuffle every frame (fully supervised, or the paper's phase 2).
    ``"labelled"``  only labelled frames (warm-start), cycled to fill the epoch.
    ``"mixed"``     every batch holds ``labelled_per_batch`` labelled frames and
                    the rest unlabelled, so each step has 3D semantic signal.

An epoch always has the same number of steps, ``len(dataset) // (batch_size *
world_size)``, whatever the mode, so the schedule is defined in nominal
epochs. Batches are drawn from one seeded global stream and split across
ranks, so distributed training sees disjoint batches.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from torch.utils.data import Sampler


class _Cycler:
    """Endless shuffled stream over a fixed index set."""

    def __init__(self, indices: np.ndarray, rng: np.random.Generator):
        if len(indices) == 0:
            raise ValueError("cannot sample from an empty index set")
        self.indices = np.asarray(indices)
        self.rng = rng
        self._buf = np.empty(0, dtype=np.int64)

    def take(self, n: int) -> np.ndarray:
        while len(self._buf) < n:
            self._buf = np.concatenate([self._buf, self.rng.permutation(self.indices)])
        out, self._buf = self._buf[:n], self._buf[n:]
        return out


class SemiSupervisedBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        labelled: np.ndarray,
        unlabelled: np.ndarray,
        batch_size: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
        mode: str = "all",
        labelled_per_batch: int = 1,
        max_batches: int = 0,
    ):
        self.labelled = np.asarray(labelled, dtype=np.int64)
        self.unlabelled = np.asarray(unlabelled, dtype=np.int64)
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0
        self.max_batches = max_batches
        self.configure(mode, labelled_per_batch)

    def configure(self, mode: str, labelled_per_batch: int = 1) -> None:
        if mode not in ("all", "labelled", "mixed"):
            raise ValueError(mode)
        if mode == "mixed" and not 0 < labelled_per_batch <= self.batch_size:
            raise ValueError("labelled_per_batch must be in [1, batch_size]")
        if mode in ("labelled", "mixed") and len(self.labelled) == 0:
            raise ValueError(f"mode {mode!r} needs labelled frames")
        if mode == "mixed" and labelled_per_batch < self.batch_size and len(self.unlabelled) == 0:
            mode = "labelled"  # fully labelled data: nothing to mix in
        self.mode = mode
        self.labelled_per_batch = labelled_per_batch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        total = len(self.labelled) + len(self.unlabelled)
        n = total // (self.batch_size * self.world_size)
        return min(n, self.max_batches) if self.max_batches > 0 else n

    def _global_batches(self) -> np.ndarray:
        rng = np.random.default_rng([self.seed, self.epoch])
        n_batches = len(self) * self.world_size
        bs = self.batch_size
        if self.mode == "all":
            perm = rng.permutation(np.concatenate([self.labelled, self.unlabelled]))
            return perm[: n_batches * bs].reshape(n_batches, bs)
        if self.mode == "labelled":
            return _Cycler(self.labelled, rng).take(n_batches * bs).reshape(n_batches, bs)
        n_lab = self.labelled_per_batch
        lab = _Cycler(self.labelled, rng).take(n_batches * n_lab).reshape(n_batches, n_lab)
        if n_lab == bs:
            return lab
        unl = (
            _Cycler(self.unlabelled, rng)
            .take(n_batches * (bs - n_lab))
            .reshape(n_batches, bs - n_lab)
        )
        return np.concatenate([lab, unl], axis=1)

    def __iter__(self) -> Iterator[list[int]]:
        batches = self._global_batches()[self.rank :: self.world_size]
        for b in batches:
            yield [int(i) for i in b]
