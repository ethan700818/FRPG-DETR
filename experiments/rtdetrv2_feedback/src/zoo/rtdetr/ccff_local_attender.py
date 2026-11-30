"""MIT License, Copyright (c) 2026 mwalmer-umd
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN
AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class JointLocalAttender(nn.Module):
    offsets = (
        (-2, -2), (-2, 0), (-2, 2),
        (-1, -1), (-1, 0), (-1, 1),
        (0, -2), (0, -1), (0, 0), (0, 1), (0, 2),
        (1, -1), (1, 0), (1, 1),
        (2, -2), (2, 0), (2, 2),
    )

    def __init__(self, in_channels, guide_channels, neighbors=17):
        super().__init__()
        if neighbors != len(self.offsets):
            raise ValueError('This CCFF adaptation uses the original 17-neighbor design')
        if min(in_channels, guide_channels) < 1:
            raise ValueError('Attender channel counts must be positive')
        self.fine_proj = nn.Conv2d(in_channels, guide_channels, 1, bias=False)
        self.coarse_proj = nn.Conv2d(in_channels, guide_channels, 1, bias=False)
        self.weight_generator = nn.Conv2d(3 * guide_channels, neighbors, 1)
        self.residual_gain = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

    def _pool(self, value, attention):
        height, width = value.shape[-2:]
        padded = F.pad(value, (2, 2, 2, 2), mode='replicate')
        output = torch.zeros_like(F.interpolate(value, scale_factor=2, mode='nearest'))
        for index, (dy, dx) in enumerate(self.offsets):
            neighbor = padded[:, :, 2 + dy:2 + dy + height, 2 + dx:2 + dx + width]
            expanded = F.interpolate(neighbor, scale_factor=2, mode='nearest')
            output = output + expanded * attention[:, index:index + 1]
        return output

    def pool(self, value, attention):
        if self.training and torch.is_grad_enabled() and (value.requires_grad or attention.requires_grad):
            return checkpoint(self._pool, value, attention, use_reentrant=False)
        return self._pool(value, attention)

    def forward(self, fine, coarse):
        if fine.shape[:2] != coarse.shape[:2]:
            raise ValueError('Fine and coarse features must have matching batch and channel counts')
        if fine.shape[-2:] != (2 * coarse.shape[-2], 2 * coarse.shape[-1]):
            raise ValueError('Fine feature dimensions must be exactly twice the coarse dimensions')
        fine_guide = self.fine_proj(fine)
        coarse_guide = F.interpolate(self.coarse_proj(coarse), scale_factor=2, mode='nearest')
        relation = (fine_guide - coarse_guide).abs()
        logits = self.weight_generator(torch.cat((fine_guide, coarse_guide, relation), dim=1))
        probabilities = logits.softmax(dim=1, dtype=torch.float32).to(coarse.dtype)
        attended = self.pool(coarse, probabilities)
        nearest = F.interpolate(coarse, scale_factor=2, mode='nearest')
        gain = self.residual_gain.to(coarse.dtype).tanh()
        return nearest + gain * (attended - nearest)
