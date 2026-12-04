import pytest
import torch

from src.model import BigramModel, Head, MultiHeadAttention, FeedForward, Block


def test_logits_shape():
    model = BigramModel(65)
    idx = torch.tensor([[1, 2, 3, 4],
                        [4, 5, 6, 7],
                        [8, 9, 10, 11]])

    logits, _ = model(idx)
    assert logits.shape == (3, 4, 65)


def test_loss_none_without_targets():
    model = BigramModel(65)
    idx = torch.tensor([[1, 2, 3, 4],
                        [4, 5, 6, 7],
                        [8, 9, 10, 11]])

    _, loss = model(idx)
    assert loss is None


def test_loss_scalar_with_targets():
    model = BigramModel(65)
    idx = torch.tensor([[1, 2, 3, 4],
                        [4, 5, 6, 7],
                        [8, 9, 10, 11]])
    targets = torch.tensor([[2, 3, 4, 5],
                            [5, 6, 7, 8],
                            [9, 10, 11, 12]])

    _, loss = model(idx, targets)
    assert loss.shape == ()


def test_generate_output_shape():
    model = BigramModel(65)
    idx = torch.tensor([[0],
                        [0],
                        [0],
                        [0]])
    g = torch.Generator()
    g.manual_seed(0)

    out = model.generate(idx, 9, g)
    assert out.shape == (4, 10)


def test_generate_keeps_prompt():
    model = BigramModel(65)
    idx = torch.tensor([[0],
                        [1],
                        [2],
                        [3]])
    g = torch.Generator()
    g.manual_seed(0)

    out = model.generate(idx, 9, g)
    assert torch.equal(idx[:, 0], out[:, 0])


def test_head_output_shape():
    torch.manual_seed(0)
    model = Head(16, 8, 8)
    x = torch.randn(2, 8, 16)
    assert model(x).shape == (2, 8, 8)


def test_head_fewer_tokens():
    torch.manual_seed(0)
    model = Head(16, 8, 8)
    x = torch.randn(2, 5, 16)
    assert model(x).shape == (2, 5, 8)


def test_head_masking_causality():
    torch.manual_seed(0)
    model = Head(16, 8, 8)
    x = torch.randn(2, 8, 16)
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(2, 16)

    out = model(x)
    out2 = model(x2)
    assert torch.allclose(out[:, :-1], out2[:, :-1])
    assert not torch.allclose(out[:, -1], out2[:, -1])


def test_first_position():
    torch.manual_seed(0)
    model = Head(16, 8, 8)
    x = torch.randn(2, 8, 16)
    out = model(x)
    assert torch.allclose(out[:, 0], model.value(x)[:, 0])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_head_device():
    torch.manual_seed(0)
    model = Head(16, 8, 8).to("mps")
    x = torch.randn(2, 8, 16).to("mps")
    assert model(x).shape == (2, 8, 8)


def test_multihead_shape():
    torch.manual_seed(0)
    model = MultiHeadAttention(16, 4, 8)
    x = torch.randn(2, 8, 16)
    assert model(x).shape == (2, 8, 16)


def test_multihead_masking_causality():
    # `proj` acts on each position separately,
    # so it can't move information between positions
    torch.manual_seed(0)
    model = MultiHeadAttention(16, 4, 8)
    x = torch.randn(2, 8, 16)
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(2, 16)

    output = model(x)
    output2 = model(x2)
    assert torch.allclose(output[:, :-1], output2[:, :-1])
    assert not torch.allclose(output[:, -1], output2[:, -1])


def test_multihead_bad_split():
    with pytest.raises(ValueError):
        MultiHeadAttention(16, 3, 8)


def test_multihead_param_ct():
    torch.manual_seed(0)
    model = MultiHeadAttention(16, 4, 8)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 1024


def test_feedforward_shape():
    torch.manual_seed(0)
    model = FeedForward(16)
    x = torch.randn(2, 8, 16)
    assert model(x).shape == (2, 8, 16)


def test_block_shape():
    torch.manual_seed(0)
    model = Block(16, 4, 8)
    x = torch.randn(2, 8, 16)
    assert model(x).shape == (2, 8, 16)


def test_block_fewer_tokens():
    torch.manual_seed(0)
    model = Block(16, 4, 8)
    x = torch.randn(2, 5, 16)
    assert model(x).shape == (2, 5, 16)


def test_block_masking_causality():
    # norm, FeedForward, and residual act on positions separately,
    # so only attention (which is causal) mixes positions.
    torch.manual_seed(0)
    model = Block(16, 4, 8)
    x = torch.randn(2, 8, 16)
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(2, 16)

    output = model(x)
    output2 = model(x2)
    assert torch.allclose(output[:, :-1], output2[:, :-1])
    assert not torch.allclose(output[:, -1], output2[:, -1])


def test_feedforward_per_position():
    torch.manual_seed(0)
    model = FeedForward(16)
    x = torch.randn(2, 8, 16)

    assert torch.allclose(model(x)[:, 3], model(x[:, 3]))


def test_feedforward_param_ct():
    torch.manual_seed(0)
    model = FeedForward(16)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 2128


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_block_device():
    torch.manual_seed(0)
    model = Block(16, 4, 8).to("mps")
    x = torch.randn(2, 8, 16).to("mps")
    assert model(x).shape == (2, 8, 16)
