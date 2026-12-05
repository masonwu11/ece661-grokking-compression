"""1-layer transformer for modular addition, following Nanda et al. (2023).

No LayerNorm and no dropout. Every weight is a plain named parameter (embed,
pos_embed, attn.W_Q, attn.W_K, attn.W_V, attn.W_O, mlp.W_in, mlp.W_out,
unembed), so later experiments can prune, quantize or truncate one matrix at a
time by name.
"""

import math

import torch
from torch import nn

N_POSITIONS = 3     # every input is the three tokens [a, b, =]


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        d_all_heads = cfg.n_heads * cfg.d_head

        # Each head owns d_head consecutive rows of W_Q, W_K and W_V
        # (and the matching d_head consecutive columns of W_O).
        self.W_Q = nn.Parameter(torch.empty(d_all_heads, cfg.d_model))
        self.W_K = nn.Parameter(torch.empty(d_all_heads, cfg.d_model))
        self.W_V = nn.Parameter(torch.empty(d_all_heads, cfg.d_model))
        self.W_O = nn.Parameter(torch.empty(cfg.d_model, d_all_heads))

        # A position may only attend to itself and earlier positions.
        # Not saved in checkpoints, so those hold weights only.
        causal_mask = torch.tril(torch.ones(N_POSITIONS, N_POSITIONS, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def split_heads(self, x):
        """[N, pos, heads * d_head] -> [N, heads, pos, d_head]"""
        n, n_pos, _ = x.shape
        return x.view(n, n_pos, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x):                                           # [N, pos, d_model]
        q = self.split_heads(x @ self.W_Q.T)                        # [N, heads, pos, d_head]
        k = self.split_heads(x @ self.W_K.T)
        v = self.split_heads(x @ self.W_V.T)

        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)   # [N, heads, query pos, key pos]
        scores = scores.masked_fill(~self.causal_mask, float("-inf"))
        pattern = scores.softmax(dim=-1)

        z = pattern @ v                                             # [N, heads, pos, d_head]
        z = z.transpose(1, 2).flatten(start_dim=2)                  # [N, pos, heads * d_head]
        return z @ self.W_O.T                                       # [N, pos, d_model]


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.W_in = nn.Parameter(torch.empty(cfg.d_mlp, cfg.d_model))
        self.b_in = nn.Parameter(torch.empty(cfg.d_mlp))
        self.W_out = nn.Parameter(torch.empty(cfg.d_model, cfg.d_mlp))
        self.b_out = nn.Parameter(torch.empty(cfg.d_model))

    def forward(self, x):                                           # [N, pos, d_model]
        hidden = torch.relu(x @ self.W_in.T + self.b_in)            # [N, pos, d_mlp]
        return hidden @ self.W_out.T + self.b_out                   # [N, pos, d_model]


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        n_tokens = cfg.p + 1                                        # the numbers 0..p-1 plus "="
        self.embed = nn.Parameter(torch.empty(n_tokens, cfg.d_model))
        self.pos_embed = nn.Parameter(torch.empty(N_POSITIONS, cfg.d_model))
        self.attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.unembed = nn.Parameter(torch.empty(cfg.p, cfg.d_model))    # separate from embed, no bias
        init_weights(self, cfg.seed)

    def forward(self, tokens):                                      # [N, 3]
        x = self.embed[tokens] + self.pos_embed                     # [N, 3, d_model]
        x = x + self.attn(x)
        x = x + self.mlp(x)
        answer_position = x[:, -1]                                  # [N, d_model], read at the "=" token
        return answer_position @ self.unembed.T                     # [N, p] logits

    def weight_matrices(self):
        """Every 2D weight matrix by name. These are the live parameters, not copies."""
        matrices = {}
        for name, param in self.named_parameters():
            if param.ndim == 2:
                matrices[name] = param
        return matrices


def init_weights(model, seed):
    """Initialise the weights the way Nanda et al.'s released code does.

    Source: transformers.py in
    github.com/mechanistic-interpretability-grokking/progress-measures-paper

    Every weight matrix is N(0, 1) / sqrt(d_model), the unembedding is
    N(0, 1) / sqrt(d_vocab) with d_vocab = p + 1, and biases are zero.
    PyTorch's own defaults are not used: they are much larger for embeddings,
    and the size of the init changes how long the model takes to grok.
    """
    # Its own CPU generator: the init depends only on the seed, not on the
    # device or on any other random call.
    generator = torch.Generator().manual_seed(seed)
    d_vocab, d_model = model.embed.shape

    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == 1:
                param.zero_()
                continue
            fan = d_vocab if name == "unembed" else d_model
            noise = torch.randn(param.shape, generator=generator)
            param.copy_(noise / math.sqrt(fan))
