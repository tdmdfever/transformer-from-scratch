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


class FeedForward(nn.Module):
    """A small MLP that runs on each token's vector separately."""
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd),
                                 nn.ReLU(),
                                 nn.Linear(4 * n_embd, n_embd))

    def forward(self, x):
        """Return vectors after processing collected context.

        Each vector passes through a sequential widen-ReLU-shrink net,
        using the same weights at each position.
        Input (B, T, n_embd), output (B, T, n_embd)
        """
        return self.net(x)


class Block(nn.Module):
    """An attention layer followed by a feed-forward layer."""
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.attn = MultiHeadAttention(n_embd, n_head, block_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        """Return vectors after attention and feed forward.

        Each vector is normalized before a sublayer adds a correction
        to keep inputs standard. Each sublayer reads a layer-normalized
        copy of x and adds its output back to x (pre-norm residual)
        Input (B, T, n_embd), output (B, T, n_embd), T <= block_size.
        """
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    """A generative pre-trained transformer model."""
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        layers = [Block(n_embd, n_head, block_size) for _ in range(n_layer)]
        self.blocks = nn.Sequential(*layers)
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        """Return vectors after embedding, block layers, and normalization.

        Input (B, T), output (B, T, vocab_size), T <= block_size.
        Raises `ValueError` if T > block_size.
        """
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError("Window length cannot be larger than block_size.")
        v = self.tok_emb(idx)
        p = self.pos_emb(torch.arange(T, device=idx.device))
        x = v + p
        x = self.blocks(x)
        logits = self.lm_head(self.ln_f(x))
        V = logits.shape[-1]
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
                logits, _ = self(idx[:, -self.block_size:])
                last_pos = logits[:, -1, :]
                P = F.softmax(last_pos, dim=1)
                nxt = torch.multinomial(P, num_samples=1, generator=generator)
                idx = torch.cat([idx, nxt], dim=1)

        return idx
