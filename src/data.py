import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def load_text():
    """Load data/input.txt into a string."""
    with open(DATA_DIR / "input.txt", "r", encoding="utf-8") as f:
        text = f.read()
    return text


def build_vocab(text):
    """Map each distinct character in `text` to an integer id.

    Return string to id and id to string maps as dictionaries."""
    chars = sorted(set(text))
    stoi = {char: i for i, char in enumerate(chars)}
    itos = {i: char for i, char in enumerate(chars)}
    return stoi, itos


def encode(s, stoi):
    """Encode the given string into a tensor of ids using the given map."""
    ids = torch.tensor([stoi[char] for char in s], dtype=torch.long)
    return ids


def decode(ids, itos):
    """Decode the given tensor of ids into a string using the given map."""
    if torch.is_tensor(ids):
        ids = ids.tolist()
    s = "".join([itos[i] for i in ids])
    return s


def split_ids(ids, prop_val=0.1):
    """Split the given tensor of ids into training and validation."""
    split_point = math.floor(len(ids) * (1 - prop_val))
    ids_train = ids[:split_point]
    ids_val = ids[split_point:]
    return ids_train, ids_val


def get_batch(data, block_size, batch_size, generator):
    """Return random windows of characters and their corresponding targets.
    x and y are (batch_size, block_size)."""
    starts = torch.randint(0, len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x, y
