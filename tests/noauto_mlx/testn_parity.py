# SPDX-FileCopyrightText: 2016-2026 PyThaiNLP Project
# SPDX-FileType: SOURCE
# SPDX-License-Identifier: Apache-2.0
"""Corpus-level parity: MLX outputs identical token streams to CPU on real text."""

from __future__ import annotations


def test_parity_token_exact_match_on_synthetic_corpus() -> None:
    from pythainlp.benchmarks.mlx_attacut.parity import run_parity

    result = run_parity(num_lines=200, seed=7)
    # We require *exact* token-stream equality across the whole corpus.
    # f32 numerical drift is tiny vs the 0.5 threshold for this model.
    assert result.mismatched_lines == 0, (
        f"got {result.mismatched_lines}/{result.total_lines} lines diverging; "
        f"first divergence: {result.first_diff!r}"
    )
