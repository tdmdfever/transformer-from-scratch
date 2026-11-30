import torch

from src.data import build_vocab, encode, decode, split_ids, get_batch


def test_round_trip():
    s = "test string"
    stoi, itos = build_vocab(s)
    assert decode(encode(s, stoi), itos) == s


def test_sorted_encoding_decoding():
    stoi, itos = build_vocab("abc")
    assert decode([2, 0, 1], itos) == "cab"
    assert decode(torch.tensor([2, 0, 1]), itos) == "cab"
    assert torch.equal(encode("cab", stoi), torch.tensor([2, 0, 1]))


def test_split_prop_and_span():
    ids = torch.arange(100)
    ids_train, ids_val = split_ids(ids)
    assert len(ids_train) == (len(ids) * 0.9) and len(ids_val) == (len(ids) * 0.1)
    assert torch.equal(torch.cat([ids_train, ids_val]), ids)


def test_batch_shapes_types():
    ids = torch.tensor([3, 1, 4, 1, 5, 9], dtype=torch.long)
    block_size = 3
    batch_size = 4
    g = torch.Generator()
    g.manual_seed(0)

    x, y = get_batch(ids, block_size, batch_size, g)
    assert x.shape == (4, 3) and y.shape == (4, 3)
    assert x.dtype == torch.long and y.dtype == torch.long

def test_target_shift():
    ids = torch.arange(100)
    block_size = 42
    batch_size = 20
    g = torch.Generator()
    g.manual_seed(0)

    x, y = get_batch(ids, block_size, batch_size, g)
    assert torch.equal(y, x + 1)


def test_batch_indexing():
    ids = torch.arange(100)
    block_size = 99
    batch_size = 1
    g = torch.Generator()
    g.manual_seed(0)
    windows = []
    targets = []

    for _ in range(500):
        x, y = get_batch(ids, block_size, batch_size, g)
        windows.append(x)
        targets.append(y)
    assert all(torch.equal(ids[:99], x[0]) for x in windows)
    assert all(torch.equal(ids[1:], y[0]) for y in targets)


def test_batch_reproducibility():
    ids = torch.arange(100)
    block_size = 42
    batch_size = 20

    g = torch.Generator()
    g.manual_seed(0)
    x_first, y_first = get_batch(ids, block_size, batch_size, g)
    g.manual_seed(0)
    x_again, y_again = get_batch(ids, block_size, batch_size, g)
    x_other, y_other = get_batch(ids, block_size, batch_size, g)

    assert torch.equal(x_first, x_again) and torch.equal(y_first, y_again)
    assert not torch.equal(x_first, x_other) and not torch.equal(y_first, y_other)
