"""UniShape embed device contract (regression for the signal2 dry-run probe failures).

The probe arms (`tor/signal/run.py::_embed`, `tor/signal/signal2.py::_embed_checked`) move the
input batch to the device and, by convention, move `adapter._backbone` too. UniShape keeps its
per-length backbones in a private cache that no caller can see, so `embed` itself must run the
cached backbone on the input's device. No clone/checkpoint is needed here: `_Backbone` and
`_model_for` are faked, and the `meta` device stands in for the second device (no GPU required).
"""
import pytest
import torch
from torch import nn

from tor.models import get_adapter


class _FakeBackbone(nn.Module):
    """Stand-in for the wrapped their-model: a parameter and a registered buffer (their
    `scales` and `pe` are buffers too), tensors in forward taken only from input and module."""

    def __init__(self, _full=None):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.register_buffer("scales", torch.tensor([1.0, 2.0, 3.0, 4.0]))

    def forward(self, x):
        n, c, _length = x.shape
        z = x[:, :, :4].reshape(n * c, 4)
        return (self.lin(z) * (self.scales + 1)).reshape(n, c * 4)


@pytest.fixture()
def fake_adapter(monkeypatch):
    import tor.models.unishape as U

    monkeypatch.setattr(U, "_Backbone", _FakeBackbone)
    a = get_adapter("unishape")()
    monkeypatch.setattr(a, "_model_for", lambda length, seed=None: _FakeBackbone())
    return a


def test_embed_runs_cached_backbone_on_input_device(fake_adapter):
    a = fake_adapter
    a.load(("random", 0))
    x = torch.randn(2, 1, 32)
    f = a.embed(x)  # first call builds and caches the backbone
    assert f.device == x.device and tuple(f.shape) == (2, 4)
    assert len(a._cache) == 1

    xm = x.to("meta")  # probe flow: the batch alone is moved to the target device
    fm = a.embed(xm)  # pre-fix: RuntimeError (cpu module, meta input)
    assert fm.device == xm.device
    bb = a._cache[32]
    assert next(bb.parameters()).device == xm.device
    assert bb.scales.device == xm.device  # buffers move too (their scales/pe)
    assert len(a._cache) == 1  # the cached entry moved, not rebuilt

    a.load(("random", 1))  # E3 random re-init resets the cache; must not resurrect a CPU backbone
    fm = a.embed(xm)
    assert fm.device == xm.device
    assert a._cache[32].scales.device == xm.device
