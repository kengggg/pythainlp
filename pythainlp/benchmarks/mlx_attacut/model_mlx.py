# SPDX-FileCopyrightText: 2016-2026 PyThaiNLP Project
# SPDX-FileType: SOURCE
# SPDX-License-Identifier: Apache-2.0
"""MLX implementation of attacut-c (seq_ch_conv).

Mirrors the PyTorch forward pass exactly:
    PyTorch  Conv1d input: [B, C, T]
    MLX      Conv1d input: [B, T, C]   (channels-last)

We expose the helper in PyTorch-layout NCT for ease of test parity; it
transposes internally.
"""

from __future__ import annotations

import mlx.core as mx


def conv1d_same(
    x_nct: mx.array,   # [B, C_in, T]   (PyTorch layout, for test parity)
    weight: mx.array,  # [C_out, C_in, K]
    bias: mx.array,    # [C_out]
    dilation: int,
) -> mx.array:
    """Conv1d with PyTorch-equivalent symmetric padding. Returns [B, C_out, T]."""
    k = weight.shape[2]
    pad = (k // 2) + (k // 2) * (dilation - 1)

    # MLX conv1d expects channels-last: [B, T, C_in] with weight [C_out, K, C_in].
    x_btc = mx.transpose(x_nct, (0, 2, 1))                # [B, T, C_in]
    w_mlx = mx.transpose(weight, (0, 2, 1))               # [C_out, K, C_in]

    y_btc = mx.conv1d(x_btc, w_mlx, padding=pad, dilation=dilation)
    y_btc = y_btc + bias                                  # broadcast on last dim
    return mx.transpose(y_btc, (0, 2, 1))                 # back to [B, C_out, T]


from pathlib import Path

import numpy as np


class AttacutCMLX:
    """MLX forward-only port of attacut-c (seq_ch_conv.Model)."""

    def __init__(
        self,
        embedding: mx.array,
        conv1_w: mx.array, conv1_b: mx.array,
        conv2_w: mx.array, conv2_b: mx.array,
        conv3_w: mx.array, conv3_b: mx.array,
        l1_w: mx.array, l1_b: mx.array,
        l2_w: mx.array, l2_b: mx.array,
    ) -> None:
        self.embedding = embedding
        self.conv1_w, self.conv1_b = conv1_w, conv1_b
        self.conv2_w, self.conv2_b = conv2_w, conv2_b
        self.conv3_w, self.conv3_b = conv3_w, conv3_b
        self.l1_w, self.l1_b = l1_w, l1_b
        self.l2_w, self.l2_b = l2_w, l2_b

    @classmethod
    def from_npz(cls, path: Path) -> "AttacutCMLX":
        a = np.load(path)
        as_mx = lambda k: mx.array(a[k])
        return cls(
            embedding=as_mx("embeddings.weight"),
            conv1_w=as_mx("conv1.conv.weight"),
            conv1_b=as_mx("conv1.conv.bias"),
            conv2_w=as_mx("conv2.conv.weight"),
            conv2_b=as_mx("conv2.conv.bias"),
            conv3_w=as_mx("conv3.conv.weight"),
            conv3_b=as_mx("conv3.conv.bias"),
            l1_w=as_mx("linear1.weight"),
            l1_b=as_mx("linear1.bias"),
            l2_w=as_mx("linear2.weight"),
            l2_b=as_mx("linear2.bias"),
        )

    def _forward_mx(self, x_ids: mx.array) -> mx.array:
        """x_ids: [B, T] int32. Returns flat [B*T] float logits."""
        # Embedding lookup: [B, T, 48]
        e = self.embedding[x_ids]
        # PyTorch path: permute to [B, 48, T] then Conv1d
        e_nct = mx.transpose(e, (0, 2, 1))

        c1 = conv1d_same(e_nct, self.conv1_w, self.conv1_b, dilation=1)
        c2 = conv1d_same(e_nct, self.conv2_w, self.conv2_b, dilation=3)
        c3 = conv1d_same(e_nct, self.conv3_w, self.conv3_b, dilation=2)

        # Back to [B, T, 196] for each, then stack on last and max-pool.
        c1 = mx.transpose(c1, (0, 2, 1))
        c2 = mx.transpose(c2, (0, 2, 1))
        c3 = mx.transpose(c3, (0, 2, 1))
        stacked = mx.stack([c1, c2, c3], axis=-1)         # [B, T, 196, 3]
        pooled = mx.max(stacked, axis=-1)                 # [B, T, 196]

        # Linear(196, 32) — MLX matmul; PyTorch Linear weight is [out, in]
        h = pooled @ mx.transpose(self.l1_w, (1, 0)) + self.l1_b
        h = mx.maximum(h, 0)                              # ReLU
        y = h @ mx.transpose(self.l2_w, (1, 0)) + self.l2_b   # [B, T, 1]
        return mx.reshape(y, (-1,))

    def forward(self, x_ids: np.ndarray) -> np.ndarray:
        """numpy in, numpy out."""
        out_mx = self._forward_mx(mx.array(x_ids))
        mx.eval(out_mx)
        return np.asarray(out_mx)
