# SPDX-FileCopyrightText: 2016-2026 PyThaiNLP Project
# SPDX-FileType: SOURCE
# SPDX-License-Identifier: Apache-2.0
"""End-to-end test: MLX tokenizer matches the PyTorch attacut-c output."""

from __future__ import annotations

import pytest


SAMPLES = [
    "สวัสดีครับ",
    "ผมชื่อแมว",
    "เรารักภาษาไทย",
    "ฉันไปตลาดเมื่อวานนี้และซื้อมะม่วงสามผล",
    "GitHub Actions รองรับ Apple Silicon แล้ว",
]


def test_mlx_tokenizer_matches_attacut_per_sample() -> None:
    from attacut import Tokenizer
    from pythainlp.benchmarks.mlx_attacut.tokenizer_mlx import MLXAttacutTokenizer

    cpu_tk = Tokenizer(model="attacut-c")
    mlx_tk = MLXAttacutTokenizer()

    for s in SAMPLES:
        assert mlx_tk.tokenize(s) == cpu_tk.tokenize(s, device="cpu"), (
            f"mismatch on: {s!r}"
        )


def test_mlx_tokenizer_empty_and_none_inputs() -> None:
    from pythainlp.benchmarks.mlx_attacut.tokenizer_mlx import MLXAttacutTokenizer

    tk = MLXAttacutTokenizer()
    assert tk.tokenize("") == [""]
    assert tk.tokenize(None) == []  # type: ignore[arg-type]
