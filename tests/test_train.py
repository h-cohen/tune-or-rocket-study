import numpy as np
import pytest
import torch

import tor.train
from tor.models.base import FMAdapter, Recipe
from tor.train import _batch_backward, count_params, train_epochs

class _ToyNet(torch.nn.Module):
    def __init__(self, n_classes, mode):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(16, 8), torch.nn.BatchNorm1d(8), torch.nn.Dropout(0.5)
        )
        self.head = torch.nn.Linear(8, n_classes)
        if mode == "head":
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def forward(self, x):
        return self.head(self.encoder(x))


class ToyAdapter(FMAdapter):
    name = "toy"
    hf_repo = None
    max_length = 16
    multivariate = "per_channel"
    pretraining_corpora = "none"
    recipe_source = "test"
    supported_modes = ("head", "full")

    def load(self, init):
        pass

    def preprocess(self, X):
        return torch.as_tensor(X, dtype=torch.float32).reshape(len(X), -1)

    def embed(self, X):
        return X[:, :8]

    def classifier(self, n_classes, mode, n_channels=1, seq_len=16, grad_ckpt=False, seed=0):
        self._check_mode(mode, grad_ckpt)
        return _ToyNet(n_classes, mode)

    def default_recipe(self):
        return Recipe(lr=1e-3, weight_decay=0.0, epochs=3, batch_size=8)


def _data(n=32):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 16, generator=g), torch.randint(0, 3, (n,), generator=g)


def test_modes_set_trainable_params():
    a = ToyAdapter()
    tot, th = count_params(a.classifier(3, "head", 1, 16))
    tot2, tf = count_params(a.classifier(3, "full", 1, 16))
    assert tot == tot2
    assert tf == tot2
    assert th == 8 * 3 + 3 < tf
    with pytest.raises(ValueError):
        a.classifier(3, "lora", 1, 16)


def test_train_epochs_records_times_and_losses():
    X, y = _data()
    m = ToyAdapter().classifier(3, "full", 1, 16)
    r = train_epochs(m, X, y, Recipe(1e-3, 0.0, 3, 8), 3, "cpu")
    assert len(r.losses) == 3 and len(r.epoch_times_s) == 3
    assert r.diverged is False


def _seeded_losses(seed):
    X, y = _data()
    torch.manual_seed(0)  # same init for every call; only the train seed varies
    m = ToyAdapter().classifier(3, "full", 1, 16)
    return train_epochs(m, X, y, Recipe(1e-3, 0.0, 3, 8), 3, "cpu", seed=seed).losses


def test_train_seed_reproducible():
    assert _seeded_losses(3) == _seeded_losses(3)


def test_train_seed_changes_order():
    assert _seeded_losses(3) != _seeded_losses(4)


def test_divergence_detected():
    X, y = _data()
    m = ToyAdapter().classifier(3, "full", 1, 16)
    r = train_epochs(m, X * 1e35, y, Recipe(1e6, 0.0, 50, 8), 50, "cpu")
    assert r.diverged is True
    assert len(r.losses) < 50
    assert np.isnan(r.losses[-1])


def test_no_eval_api():
    assert not hasattr(tor.train, "evaluate")
    assert not hasattr(tor.train, "accuracy")


def test_grad_ckpt_unsupported_raises():
    with pytest.raises(ValueError):
        ToyAdapter().classifier(3, "full", 1, 16, grad_ckpt=True)


# ---------------------------------------------------------------- accumulation (OOM recovery)

class _PlainNet(torch.nn.Module):
    """No dropout/BN: the accumulated and full-batch gradients are directly comparable."""

    def __init__(self, n_classes):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(16, 8), torch.nn.ReLU(), torch.nn.Linear(8, n_classes)
        )

    def forward(self, x):
        return self.net(x)

    def accum_stages(self):
        return [(self.net, True)]


class _NoSplitNet(torch.nn.Module):
    """Exposes no accum_stages() split: the recovery must refuse it, not change the recipe."""

    def __init__(self, n_classes):
        super().__init__()
        self.net = torch.nn.Linear(16, n_classes)

    def forward(self, x):
        return self.net(x)


class _BnHeadNet(torch.nn.Module):
    """Chunkable deterministic backbone + BatchNorm head (UniShape's `fc` shape)."""

    def __init__(self, n_classes):
        super().__init__()
        self.backbone = torch.nn.Sequential(
            torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 8)
        )
        self.head = torch.nn.Sequential(
            torch.nn.Linear(8, 16), torch.nn.BatchNorm1d(16), torch.nn.ReLU(),
            torch.nn.Linear(16, n_classes),
        )

    def forward(self, x):
        return self.head(self.backbone(x))

    def accum_stages(self):
        return [(self.backbone, True), (self.head, False)]


class _MidBnNet(torch.nn.Module):
    """A model with BatchNorm in a MIDDLE stage: the stage is marked full-batch, so
    micro-batching the per-row stages around it changes no batch statistic or gradient
    (generic regression: no current signal2 adapter has mid-batch BatchNorm, but the
    split mechanism must keep one exact if a future adapter does)."""

    def __init__(self, n_classes):
        super().__init__()
        self.embed = torch.nn.Linear(16, 32)
        self.mid = torch.nn.Sequential(
            torch.nn.Linear(32, 32), torch.nn.BatchNorm1d(32), torch.nn.ReLU()
        )
        self.tail = torch.nn.Sequential(torch.nn.Linear(32, 8), torch.nn.Tanh())
        self.head = torch.nn.Sequential(
            torch.nn.Linear(8, 16), torch.nn.BatchNorm1d(16), torch.nn.Linear(16, n_classes)
        )

    def forward(self, x):
        return self.head(self.tail(self.mid(self.embed(x))))

    def accum_stages(self):
        return [(self.embed, True), (self.mid, False), (self.tail, True),
                (self.head, False)]


def _grads(model):
    return torch.cat([p.grad.reshape(-1).detach().clone() for p in model.parameters()])


def _plain_grads(X, y, micro):
    torch.manual_seed(0)
    model = _PlainNet(3)
    model.zero_grad(set_to_none=True)
    _batch_backward(model, X, y, torch.nn.CrossEntropyLoss(), micro)
    return _grads(model)


def test_accumulated_gradient_matches_full_batch():
    X, y = _data(16)
    full = _plain_grads(X, y, micro=len(X))
    accumulated = _plain_grads(X, y, micro=4)
    assert full.shape == accumulated.shape
    assert (full - accumulated).abs().max() < 1e-5
    assert full.abs().sum() > 0  # a real, non-trivial gradient


def test_accumulated_gradient_matches_full_batch_with_uneven_tail():
    X, y = _data(10)
    full = _plain_grads(X, y, micro=len(X))
    accumulated = _plain_grads(X, y, micro=4)  # chunks 4, 4, 2
    assert (full - accumulated).abs().max() < 1e-5


def _one_step(model, X, y, micro=None):
    """One training step; returns the mean loss. Full-batch when micro is None."""
    model.zero_grad(set_to_none=True)
    loss_fn = torch.nn.CrossEntropyLoss()
    if micro is None:
        loss = loss_fn(model(X).float(), y)
        assert torch.isfinite(loss)
        loss.backward()
        return loss.item()
    mean, ok = _batch_backward(model, X, y, loss_fn, micro)
    assert ok
    return mean


def _assert_step_matches_full_batch(full, recovered, tol=1e-5):
    for (name, p), (rec_name, q) in zip(full.named_parameters(), recovered.named_parameters()):
        assert name == rec_name
        assert p.grad is not None and q.grad is not None, name
        assert (p.grad - q.grad).abs().max() < tol, name
    pairs = zip(full.named_modules(), recovered.named_modules())
    for (name, m), (rec_name, n) in pairs:
        assert name == rec_name
        if isinstance(m, torch.nn.BatchNorm1d):
            assert (m.running_mean - n.running_mean).abs().max() < tol, name
            assert (m.running_var - n.running_var).abs().max() < tol, name


@pytest.mark.parametrize("micro", [4, 5, 7])  # even chunks and uneven tails
def test_recovered_step_gradients_and_bn_running_stats_equal_full_batch(micro):
    """The OOM-recovery requirement: with BatchNorm in the head, the recovered step's
    gradients and BN running statistics equal the full-batch step's."""
    X, y = _data(24)
    torch.manual_seed(0)
    full = _BnHeadNet(3).train()
    torch.manual_seed(0)
    recovered = _BnHeadNet(3).train()

    full_loss = _one_step(full, X, y)
    recovered_loss = _one_step(recovered, X, y, micro=micro)

    assert abs(full_loss - recovered_loss) < 1e-5
    _assert_step_matches_full_batch(full, recovered)


@pytest.mark.parametrize("micro", [4, 5, 7])
def test_recovered_step_keeps_mid_and_head_bn_full_batch(micro):
    """Regression (UniShape topology): BatchNorm inside a middle stage is marked
    full-batch, so micro-batching the per-row stages around it changes no statistic."""
    X, y = _data(24)
    torch.manual_seed(0)
    full = _MidBnNet(3).train()
    torch.manual_seed(0)
    recovered = _MidBnNet(3).train()

    full_loss = _one_step(full, X, y)
    recovered_loss = _one_step(recovered, X, y, micro=micro)

    assert abs(full_loss - recovered_loss) < 1e-5
    _assert_step_matches_full_batch(full, recovered)


def test_accumulation_refuses_models_without_a_split():
    X, y = _data(8)
    with pytest.raises(ValueError, match="accum_stages"):
        train_epochs(_NoSplitNet(3), X, y, Recipe(1e-3, 0.0, 1, 4), 1, "cpu",
                     accum_steps=2, micro_batch=2)
    # Defaults never need the split: the historical path runs unchanged.
    result = train_epochs(_NoSplitNet(3), X, y, Recipe(1e-3, 0.0, 1, 8), 1, "cpu")
    assert result.losses and not result.diverged


def test_accumulation_keeps_optimizer_steps_and_schedule():
    X, y = _data(20)
    recipe = Recipe(1e-2, 0.0, 2, 8, warmup_frac=0.1, schedule="warmup_cosine")
    torch.manual_seed(0)
    plain = _PlainNet(3)
    torch.manual_seed(0)
    accum = _PlainNet(3)

    ref = train_epochs(plain, X, y, recipe, 2, "cpu", seed=0)
    got = train_epochs(accum, X, y, recipe, 2, "cpu", seed=0, accum_steps=2, micro_batch=4)

    steps = 2 * -(-len(X) // recipe.batch_size)
    assert len(ref.lrs) == len(got.lrs) == steps
    assert ref.lrs == got.lrs  # same lr at every optimizer step
    assert np.allclose(ref.losses, got.losses, rtol=1e-5, atol=1e-6)
    assert np.allclose(
        torch.cat([p.reshape(-1) for p in plain.parameters()]).detach().numpy(),
        torch.cat([p.reshape(-1) for p in accum.parameters()]).detach().numpy(),
        rtol=1e-5, atol=1e-6,
    )


def test_accumulation_defaults_reproduce_the_plain_path():
    X, y = _data(20)
    recipe = Recipe(1e-2, 0.0, 2, 8, warmup_frac=0.1, schedule="warmup_cosine")
    torch.manual_seed(0)
    ref = train_epochs(_PlainNet(3), X, y, recipe, 2, "cpu", seed=0)
    torch.manual_seed(0)
    same = train_epochs(_PlainNet(3), X, y, recipe, 2, "cpu", seed=0, accum_steps=1)
    assert ref.losses == same.losses and ref.lrs == same.lrs


def test_accumulation_rejects_invalid_factors():
    X, y = _data(8)
    m = _PlainNet(3)
    with pytest.raises(ValueError):
        train_epochs(m, X, y, Recipe(1e-3, 0.0, 1, 8), 1, "cpu", accum_steps=0)
    with pytest.raises(ValueError):
        train_epochs(m, X, y, Recipe(1e-3, 0.0, 1, 8), 1, "cpu", accum_steps=2,
                     micro_batch=0)


def test_head_mode_keeps_frozen_encoder_fixed():
    X, y = _data()
    m = ToyAdapter().classifier(3, "head", 1, 16)
    bn = m.encoder[1]
    stats = bn.running_mean.clone(), bn.running_var.clone()
    m.eval()
    ref = m.encoder(X[:4]).clone()
    train_epochs(m, X, y, Recipe(1e-2, 0.0, 1, 8), 1, "cpu")
    assert torch.equal(bn.running_mean, stats[0]) and torch.equal(bn.running_var, stats[1])
    m.eval()
    assert torch.equal(m.encoder(X[:4]), ref)


def test_registry_duplicate_and_unavailable(monkeypatch):
    import tor.models as M

    class Dup(ToyAdapter):
        name = "inceptiontime"

    M.available_adapters()
    with pytest.raises(ValueError):
        M.register(Dup)

    class Gone(ToyAdapter):
        name = "gone"

        @classmethod
        def is_available(cls):
            return False, "no dep"

    monkeypatch.setitem(M.REGISTRY, "gone", Gone)
    assert "gone" not in M.available_adapters()
