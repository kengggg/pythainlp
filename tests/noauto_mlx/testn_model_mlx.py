# SPDX-FileCopyrightText: 2016-2026 PyThaiNLP Project
# SPDX-FileType: SOURCE
# SPDX-License-Identifier: Apache-2.0
"""Parity tests: MLX layers vs PyTorch reference on synthetic weights."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
import torch
import torch.nn as nn


def _ref_conv1d(
    weight: np.ndarray,  # [out, in, k]
    bias: np.ndarray,    # [out]
    x: np.ndarray,       # [B, in, T]
    dilation: int,
) -> np.ndarray:
    k = weight.shape[2]
    pad = (k // 2) + (k // 2) * (dilation - 1)
    conv = nn.Conv1d(
        in_channels=weight.shape[1],
        out_channels=weight.shape[0],
        kernel_size=k,
        dilation=dilation,
        padding=pad,
        bias=True,
    )
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(weight))
        conv.bias.copy_(torch.from_numpy(bias))
        return conv(torch.from_numpy(x)).numpy()


def test_mlx_conv1d_matches_torch_k3_d1() -> None:
    from pythainlp.benchmarks.mlx_attacut.model_mlx import conv1d_same

    rng = np.random.default_rng(0)
    w = rng.standard_normal((196, 48, 3)).astype(np.float32)
    b = rng.standard_normal((196,)).astype(np.float32)
    x = rng.standard_normal((1, 48, 17)).astype(np.float32)  # T=17

    expected = _ref_conv1d(w, b, x, dilation=1)
    got = np.asarray(conv1d_same(mx.array(x), mx.array(w), mx.array(b), dilation=1))

    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)


def test_mlx_conv1d_matches_torch_k5_d3() -> None:
    from pythainlp.benchmarks.mlx_attacut.model_mlx import conv1d_same

    rng = np.random.default_rng(1)
    w = rng.standard_normal((196, 48, 5)).astype(np.float32)
    b = rng.standard_normal((196,)).astype(np.float32)
    x = rng.standard_normal((1, 48, 21)).astype(np.float32)

    expected = _ref_conv1d(w, b, x, dilation=3)
    got = np.asarray(conv1d_same(mx.array(x), mx.array(w), mx.array(b), dilation=3))

    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)


def test_mlx_conv1d_matches_torch_k9_d2() -> None:
    from pythainlp.benchmarks.mlx_attacut.model_mlx import conv1d_same

    rng = np.random.default_rng(2)
    w = rng.standard_normal((196, 48, 9)).astype(np.float32)
    b = rng.standard_normal((196,)).astype(np.float32)
    x = rng.standard_normal((1, 48, 33)).astype(np.float32)

    expected = _ref_conv1d(w, b, x, dilation=2)
    got = np.asarray(conv1d_same(mx.array(x), mx.array(w), mx.array(b), dilation=2))

    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)


def test_full_forward_matches_attacut_pytorch() -> None:
    """Run a real attacut-c forward and the MLX port on the same input. Outputs
    must match to single-precision tolerance."""
    import numpy as np
    import torch

    from attacut import Tokenizer

    from pythainlp.benchmarks.mlx_attacut.convert_weights import convert, DEFAULT_OUT
    from pythainlp.benchmarks.mlx_attacut.model_mlx import AttacutCMLX

    if not DEFAULT_OUT.exists():
        convert(model_name="attacut-c", out_path=DEFAULT_OUT)

    tk = Tokenizer(model="attacut-c")
    txt = "สวัสดีครับ ผมชื่อแมว เรารักภาษาไทย"

    # make_feature returns (characters, (feature_tensor [1, T] int64, seq_lengths [1])).
    # The model forward unpacks (x, seq_lengths) but only uses x.
    _, (feat, seq_lengths) = tk.dataset.make_feature(txt)
    with torch.no_grad():
        ref_logits = tk.model((feat, seq_lengths)).cpu().numpy()   # [T]

    mlx_model = AttacutCMLX.from_npz(DEFAULT_OUT)
    x_np = feat.cpu().numpy().astype("int32")                       # [1, T]
    got_logits = mlx_model.forward(x_np)                            # numpy [T]

    np.testing.assert_allclose(got_logits, ref_logits, rtol=1e-3, atol=5e-4)
