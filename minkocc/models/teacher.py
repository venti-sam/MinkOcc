"""Mean-teacher pseudo-labels for unlabelled frames."""

from __future__ import annotations

import copy

import torch
from torch import nn

from ..constants import IGNORE_LABEL


class EMATeacher:
    """An exponential moving average of the student, used to label unlabelled frames.

    The teacher is kept outside the student module (it is not trained, not
    wrapped by DDP and not part of the student's state dict). It is created
    from the warm-started student when the first phase with ``teacher: true``
    begins.
    """

    def __init__(self, student: nn.Module):
        self.model = copy.deepcopy(student)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, student: nn.Module, momentum: float) -> None:
        s_params = dict(student.named_parameters())
        for name, p in self.model.named_parameters():
            p.mul_(momentum).add_(s_params[name].detach(), alpha=1.0 - momentum)
        s_bufs = dict(student.named_buffers())
        for name, b in self.model.named_buffers():
            b.copy_(s_bufs[name])

    @torch.no_grad()
    def pseudo_labels(self, batch: dict, threshold: float, shape) -> torch.Tensor:
        """(B, X, Y, Z) int64 labels; IGNORE where the teacher is unsure or predicts nothing.

        Only voxels the teacher keeps and labels as an occupied class with
        probability >= ``threshold`` become targets: geometry is supervised
        by the LiDAR targets, the teacher only adds semantics.
        """
        self.model.eval()
        out = self.model(batch)
        prob, label = out.logits.float().softmax(dim=1).max(dim=1)
        keep = (prob >= threshold) & (label != out.logits.shape[1] - 1)  # the last class is free
        c = out.coords
        size = torch.tensor(shape, device=c.device)
        keep &= ((c[:, 1:] >= 0) & (c[:, 1:] < size)).all(dim=1)
        grid = torch.full((out.batch_size, *shape), IGNORE_LABEL, dtype=torch.long, device=c.device)
        c = c[keep]
        grid[c[:, 0], c[:, 1], c[:, 2], c[:, 3]] = label[keep]
        return grid

    def state_dict(self) -> dict:
        return self.model.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state)
