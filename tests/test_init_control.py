import pytest
import torch
from torch import nn

from tor.signal.init_control import apply_init_control


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(123)
        self.lin = nn.Linear(6, 4)
        self.conv = nn.Conv1d(2, 3, 5)
        self.big = nn.Linear(40, 30)
        self.ln = nn.LayerNorm(4)
        self.register_buffer("buf", torch.arange(5.0))
        self.a = nn.Linear(3, 3)
        self.b = nn.Module()
        self.b.shared = self.a.weight  # same Parameter in two submodules


def _params(m):
    return {n: p.detach().clone() for n, p in m.named_parameters()}


def test_meanvar_matches_moments():
    m = Small()
    before = _params(m)
    apply_init_control(m, "meanvar", 0)
    for n, p in m.named_parameters():
        if before[n].numel() >= 1000:
            assert not torch.equal(p, before[n])
            o, q = before[n], p.detach()
            assert abs(q.mean() - o.mean()) <= 0.05 * o.std()
            assert abs(q.std(unbiased=False) / o.std(unbiased=False) - 1) < 0.05
    assert not torch.equal(m.big.weight, before["big.weight"])


def test_meanvar_single_element_unchanged():
    m = nn.Linear(1, 1, bias=False)
    w = m.weight.detach().clone()
    apply_init_control(m, "meanvar", 0)
    assert torch.equal(m.weight, w)


def test_shuffle_preserves_multiset():
    m = Small()
    before = _params(m)
    apply_init_control(m, "shuffle", 0)
    for n, p in m.named_parameters():
        assert torch.equal(p.detach().flatten().sort().values, before[n].flatten().sort().values)
    assert not torch.equal(m.big.weight, before["big.weight"])
    assert not torch.equal(m.conv.weight, before["conv.weight"])


def test_spectrum_preserves_singular_values():
    m = Small()
    before = _params(m)
    info = apply_init_control(m, "spectrum", 0)
    assert info["n_matrices"] == 4
    for n in ("lin.weight", "conv.weight", "big.weight", "a.weight"):
        o = before[n].reshape(before[n].shape[0], -1)
        q = dict(m.named_parameters())[n].detach().reshape(o.shape)
        assert torch.allclose(torch.linalg.svdvals(q), torch.linalg.svdvals(o), rtol=1e-5, atol=1e-6)
        assert torch.allclose(q.norm(), o.norm(), rtol=1e-5)
        assert not torch.allclose(q, o)
        assert dict(m.named_parameters())[n].dtype == before[n].dtype
    # ndim<2 params permuted
    assert torch.equal(m.ln.weight.detach().sort().values, before["ln.weight"].sort().values)


def test_buffers_untouched():
    m = Small()
    b = m.buf.clone()
    for k in ("meanvar", "spectrum", "shuffle"):
        apply_init_control(m, k, 0)
    assert torch.equal(m.buf, b)


def test_counts_and_shared_once():
    m = Small()
    n_unique = len({id(p) for p in m.parameters()})
    info = apply_init_control(m, "shuffle", 0)
    assert info["n_tensors"] == n_unique
    assert m.b.shared is m.a.weight


def test_shared_param_changed_once():
    m = Small()
    before = m.a.weight.detach().clone()
    apply_init_control(m, "shuffle", 0)
    assert torch.equal(m.a.weight.detach().flatten().sort().values, before.flatten().sort().values)
    assert not torch.equal(m.a.weight, before)


@pytest.mark.parametrize("kind", ["meanvar", "spectrum", "shuffle"])
def test_deterministic_by_seed(kind):
    a, b, c = Small(), Small(), Small()
    apply_init_control(a, kind, 0)
    apply_init_control(b, kind, 0)
    apply_init_control(c, kind, 1)
    assert torch.equal(a.big.weight, b.big.weight)
    assert not torch.equal(a.big.weight, c.big.weight)


@pytest.mark.slow
def test_head_identical_to_pretrained_arm():
    from tor.models import get_adapter

    a = get_adapter("mantisv2")()
    a.load("pretrained")
    ref = a.classifier(3, "full", 1, 512, seed=0)
    ctl = a.classifier(3, "full", 1, 512, seed=0)
    apply_init_control(ctl.backbone, "spectrum", 0)
    for (n1, p1), (n2, p2) in zip(ref.head.named_parameters(), ctl.head.named_parameters()):
        assert torch.equal(p1, p2), n1
    assert any(not torch.equal(p, q) for p, q in zip(ref.backbone.parameters(), ctl.backbone.parameters()))
