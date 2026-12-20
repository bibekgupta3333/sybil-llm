"""Single-chip T32 convolution backend. FFT routing and optimizer state stay on the host."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TpuConvolutions:
    """Batch all top-k slots by grid shape and use bounded shapes on XLA."""

    def __init__(self, device: torch.device) -> None:
        self.device = device

    @classmethod
    def attach(cls, model: nn.Module) -> dict[str, str]:
        """Require actual TPU hardware and leave state_dict names and tensors unchanged."""
        import torch_xla
        import torch_xla.runtime as xr

        device = torch_xla.device()
        if xr.device_type() != "TPU" or xr.global_runtime_device_count() != 1:
            raise RuntimeError("Use one v6e-1 TPU VM per seed with PJRT_DEVICE=TPU")
        backend = cls(device)
        for block in model.encoder.blocks:
            block.accelerator = backend
        return {"backend": "TPU convolutions", "device": str(device), "torch_xla": str(torch_xla.__version__)}

    def _layer(self, layer: nn.Module, grid: torch.Tensor) -> torch.Tensor:
        """Copy parameters through autograd so AdamW sees the original CPU gradients."""
        outputs = [
            F.conv2d(grid, conv.weight.to(self.device), conv.bias.to(self.device), padding=conv.padding)
            for conv in layer.kernels
        ]
        return torch.stack(outputs, dim=-1).mean(dim=-1)

    def __call__(self, conv: nn.Sequential, x: torch.Tensor, periods: torch.Tensor) -> torch.Tensor:
        """Return (batch, time, channels, slots), retaining the original partial last cycle."""
        batch, length, channels = x.shape
        slots = periods.size(1)
        p = periods.flatten()
        if length != 32 or int(p.min()) < 1 or int(p.max()) > 16:
            raise ValueError("TPU backend requires T32 and periods 1..16")
        indices, chunks = [], []
        for low, high in ((1, 1), (2, 3), (4, 7), (8, 16)):
            members = torch.where((p >= low) & (p <= high))[0]
            if not members.numel():
                continue
            height = (length + low - 1) // low
            width = p[members, None, None]
            row = torch.arange(height)[None, :, None]
            col = torch.arange(high)[None, None, :]
            pos = row * width + col
            valid = (row * width < length) & (col < width)
            grid = x[members[:, None, None] // slots, pos.clamp_max(length - 1)]
            grid = grid.masked_fill(~(valid & (pos < length)).unsqueeze(-1), 0)
            # Round group sizes up to powers of two to reuse compiled convolutions.
            count = members.numel()
            pad = (1 << max(5, (count - 1).bit_length())) - count
            grid = F.pad(grid.permute(0, 3, 1, 2), (0, 0, 0, 0, 0, 0, 0, pad))
            keep = F.pad(valid[:, None], (0, 0, 0, 0, 0, 0, 0, pad))
            hidden = conv[1](self._layer(conv[0], grid.to(self.device)))
            # Extra cells outside a sample's grid must not leak through the second convolution.
            result = self._layer(conv[2], hidden * keep.to(self.device, dtype=hidden.dtype)).cpu()
            t = torch.arange(length)[None, :]
            w = width[:, 0]
            chunks.append(result.permute(0, 2, 3, 1)[torch.arange(count)[:, None], t // w, t % w])
            indices.append(members)
        ordered = torch.cat(chunks)[torch.cat(indices).argsort()]
        return ordered.reshape(batch, slots, length, channels).permute(0, 2, 3, 1)
