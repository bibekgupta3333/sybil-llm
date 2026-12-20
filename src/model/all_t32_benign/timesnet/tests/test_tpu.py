"""Compare the packed TPU algorithm with the original per-period convolution."""

import copy

import pytest
import torch

from ..config import T32BenignConfig
from ..encoder import TimesBlock
from ..tpu import TpuConvolutions


@pytest.mark.parametrize("all_periods", [True, False])
def test_packed_gradients(all_periods):
    torch.manual_seed(42)
    settings = T32BenignConfig(d_model=8, d_ff=4)
    reference = TimesBlock(settings)
    packed = copy.deepcopy(reference)
    packed.accelerator = TpuConvolutions(torch.device("cpu"))
    x = torch.randn(32, 32, 8, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    mask = torch.arange(32)[None, :] <= torch.arange(32)[:, None]
    if all_periods:
        periods = torch.arange(96).reshape(32, 3) % 16 + 1
        scores = torch.randn(32, 3)
        reference.period_finder = packed.period_finder = lambda *_: (periods, scores)
    a, b = reference(x, mask), packed(y, mask)
    torch.testing.assert_close(a, b)
    grad = torch.randn_like(a)
    a.backward(grad)
    b.backward(grad)
    torch.testing.assert_close(x.grad, y.grad, atol=2e-5, rtol=2e-5)
    for left, right in zip(reference.parameters(), packed.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, atol=5e-5, rtol=5e-5)
    reference.load_state_dict(packed.state_dict(), strict=True)


def test_hybrid_training_on_synthetic_data(encoder_input, tmp_path, monkeypatch):
    """Exercise optimizer, validation and checkpoint paths without requiring a TPU."""
    import json

    from ..train import T32Trainer
    from .test_train import tiny_settings

    def attach(model):
        for block in model.encoder.blocks:
            block.accelerator = TpuConvolutions(torch.device("cpu"))
        return {"backend": "CPU test double"}

    monkeypatch.setattr(TpuConvolutions, "attach", staticmethod(attach))
    settings = tiny_settings(encoder_input, tmp_path, device="tpu", max_epochs=1)
    run = tmp_path / "synthetic"
    trainer = T32Trainer(settings, run, resume=False)
    trainer.run()
    summary = json.loads((run / "summary.json").read_text())
    assert summary["real_updates"] == summary["planned_updates"] > 0
    assert json.loads((run / "env.json").read_text())["accelerator"]["backend"] == "CPU test double"
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    assert all(t.device.type == "cpu" for t in checkpoint["model"].values())
