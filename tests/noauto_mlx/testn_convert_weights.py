# SPDX-FileCopyrightText: 2016-2026 PyThaiNLP Project
# SPDX-FileType: SOURCE
# SPDX-License-Identifier: Apache-2.0
"""Test PyTorch → npz weight conversion for attacut-c."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def test_convert_writes_all_expected_keys(tmp_path: Path) -> None:
    from pythainlp.benchmarks.mlx_attacut.convert_weights import convert

    out_path = tmp_path / "weights.npz"
    convert(model_name="attacut-c", out_path=out_path)

    assert out_path.exists()
    archive = np.load(out_path)
    expected_keys = {
        "embeddings.weight",
        "conv1.conv.weight",
        "conv1.conv.bias",
        "conv2.conv.weight",
        "conv2.conv.bias",
        "conv3.conv.weight",
        "conv3.conv.bias",
        "linear1.weight",
        "linear1.bias",
        "linear2.weight",
        "linear2.bias",
    }
    assert set(archive.files) == expected_keys


def test_convert_shapes_match_spec(tmp_path: Path) -> None:
    from pythainlp.benchmarks.mlx_attacut.convert_weights import convert

    out_path = tmp_path / "weights.npz"
    convert(model_name="attacut-c", out_path=out_path)
    a = np.load(out_path)

    # Embedding: [no_chars, 48] — packaged attacut-c uses emb=48 (config:
    # emb:48|conv:196|l1:32 in artifacts/attacut-c/params.yml), not the
    # in-source default emb=32 from seq_ch_conv.Model.
    assert a["embeddings.weight"].ndim == 2
    assert a["embeddings.weight"].shape[1] == 48

    # Conv1d weights: [out_channels, in_channels, kernel]
    assert a["conv1.conv.weight"].shape == (196, 48, 3)
    assert a["conv2.conv.weight"].shape == (196, 48, 5)
    assert a["conv3.conv.weight"].shape == (196, 48, 9)
    for k in ("conv1.conv.bias", "conv2.conv.bias", "conv3.conv.bias"):
        assert a[k].shape == (196,)

    assert a["linear1.weight"].shape == (32, 196)
    assert a["linear1.bias"].shape == (32,)
    assert a["linear2.weight"].shape == (1, 32)
    assert a["linear2.bias"].shape == (1,)
