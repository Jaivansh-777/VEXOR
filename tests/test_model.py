"""CPU unit tests for VexorConfig and Vexor model."""

import pytest
import torch

from vexor.config import VexorConfig
from vexor.model import Vexor


def test_default_param_count() -> None:
    """Default config has ~62M +/- 3M parameters with tied embeddings counted once."""
    model = Vexor(VexorConfig())
    n_params = model.num_params(exclude_embeddings=False)
    assert 59_000_000 <= n_params <= 65_000_000


def test_forward_shapes_and_loss() -> None:
    """Forward returns (B, T, vocab) logits and a scalar loss when targets are given."""
    cfg = VexorConfig.tiny()
    model = Vexor(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))

    logits, loss = model(idx, targets)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None
    assert loss.ndim == 0

    logits_only, none_loss = model(idx)
    assert logits_only.shape == (2, 16, cfg.vocab_size)
    assert none_loss is None


def test_causality() -> None:
    """Changing a token at position t must not change logits before position t."""
    torch.manual_seed(0)
    cfg = VexorConfig.tiny()
    model = Vexor(cfg)
    model.eval()

    idx1 = torch.randint(0, cfg.vocab_size, (1, 16))
    idx2 = idx1.clone()
    t = 8
    idx2[0, t] = (idx1[0, t] + 1) % cfg.vocab_size

    with torch.no_grad():
        logits1, _ = model(idx1)
        logits2, _ = model(idx2)

    assert torch.allclose(logits1[:, :t, :], logits2[:, :t, :], atol=1e-6)
    assert not torch.allclose(logits1[:, t:, :], logits2[:, t:, :])


def test_gqa_head_divisibility_asserted() -> None:
    """Config asserts that n_heads is divisible by n_kv_heads."""
    with pytest.raises(AssertionError):
        VexorConfig(n_heads=6, n_kv_heads=4)


def test_overfit_single_batch() -> None:
    """Tiny model overfits a fixed batch, dropping loss by >50% in 100 AdamW steps."""
    torch.manual_seed(42)
    cfg = VexorConfig.tiny()
    model = Vexor(cfg)
    model.train()
    optimizer = model.configure_optimizer(weight_decay=0.0, lr=1e-2, betas=(0.9, 0.95), device_type="cpu")

    x = torch.randint(0, cfg.vocab_size, (4, 32))
    y = torch.randint(0, cfg.vocab_size, (4, 32))

    initial_loss = 0.0
    final_loss = 0.0
    for step in range(100):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        assert loss is not None
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()

    assert final_loss < initial_loss * 0.5


def test_generate_length() -> None:
    """Generate returns tensor of length prompt_len + max_new_tokens."""
    cfg = VexorConfig.tiny()
    model = Vexor(cfg)
    model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (2, 10))
    out = model.generate(prompt, max_new_tokens=15, temperature=1.0, top_k=10)
    assert out.shape == (2, 25)
    assert torch.equal(out[:, :10], prompt)
