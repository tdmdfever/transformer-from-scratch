import torch

from src.model import BigramModel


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
    targets = torch.tensor([[[2, 3, 4, 5],
                            [5, 6, 7, 8],
                            [9, 10, 11, 12]]])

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
