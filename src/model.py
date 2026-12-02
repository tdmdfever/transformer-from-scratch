import math

import torch
import torch.nn.functional as F
from torch import nn


class BigramModel(nn.Module):
    """A bigram language model."""
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        """Return logits and loss after one forward pass through the given ids.

        Return None for loss if targets are not given.
        """
        logits = self.table(idx)
        B, T, V = logits.shape
        loss = None

        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

        return logits, loss

    def generate(self, idx, max_new_tokens, generator):
        """Generate and append characters for each sequence in idx.

        Generates `max_new_tokens` tokens.
        Generator should be created on same device as model and idx.
        Model left in eval mode -- call model.train() after generate.
        """
        self.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits, _ = self(idx)
                last_pos = logits[:, -1, :]
                P = F.softmax(last_pos, dim=1)
                nxt = torch.multinomial(P, num_samples=1, generator=generator)
                idx = torch.cat([idx, nxt], dim=1)

        return idx


class Head(nn.Module):
    """A causal attention head."""
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("mask",
                             torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        """Return causal self-attention output for each position in x.

        Each position attends to itself and earlier positions. Its
        output is a weighted sum of their value vectors, with weights
        from scaled dot-product scores.
        Input (B, T, n_embd), output (B, T, head_size), T <= block_size.
        """
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        B, T, head_size = k.shape

        scores = q @ k.transpose(-2, -1) / math.sqrt(head_size)
        masked = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        weights = F.softmax(masked, dim=-1)
        return weights @ v


class MultiHeadAttention(nn.Module):
    """Several attention heads run in parallel."""
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x):
        """Return context-enriched vectors for each position in x.

        Each head runs on the input; outputs are concatenated
        and passed through the output projection.
        Input (B, T, n_embd), output (B, T, n_embd), T <= block_size.
        """
        outs = torch.cat([head(x) for head in self.heads], dim=-1)
        output = self.proj(outs)
        return output
