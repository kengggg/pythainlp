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
