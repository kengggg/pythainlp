# SPDX-FileCopyrightText: 2016-2026 PyThaiNLP Project
# SPDX-FileType: SOURCE
# SPDX-License-Identifier: Apache-2.0
"""Corpus-level CPU-vs-MLX parity check for attacut-c."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from importlib.resources import files
from typing import Optional

from attacut import Tokenizer

from .tokenizer_mlx import MLXAttacutTokenizer


@dataclass
class ParityResult:
    total_lines: int
    mismatched_lines: int
    first_diff: Optional[tuple[str, list[str], list[str]]]  # (input, cpu, mlx)


def _sample_corpus(num_lines: int, seed: int) -> list[str]:
    """Build N short synthetic Thai lines by stitching frequent words.

    Uses pythainlp.corpus.tnc_freq.txt (already in the repo) — each entry is
    'word\\tfrequency'. We sample words weighted by frequency and concatenate
    (no spaces — attacut-c is character-level)."""
    rng = random.Random(seed)
    freq_path = files("pythainlp.corpus").joinpath("tnc_freq.txt")
    with freq_path.open("r", encoding="utf-8") as f:
        entries = []
        for line in f:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            w, c = line.split("\t", 1)
            try:
                entries.append((w, int(c)))
            except ValueError:
                continue
    # weighted sample per line
    words, weights = zip(*entries)
    lines: list[str] = []
    for _ in range(num_lines):
        n = rng.randint(5, 25)
        chosen = rng.choices(words, weights=weights, k=n)
        lines.append("".join(chosen))
    return lines


def run_parity(num_lines: int = 200, seed: int = 0) -> ParityResult:
    cpu = Tokenizer(model="attacut-c")
    mlx = MLXAttacutTokenizer()

    lines = _sample_corpus(num_lines, seed)
    mismatched = 0
    first_diff: Optional[tuple[str, list[str], list[str]]] = None
    for line in lines:
        c = cpu.tokenize(line, device="cpu")
        m = mlx.tokenize(line)
        if c != m:
            mismatched += 1
            if first_diff is None:
                first_diff = (line, c, m)
    return ParityResult(
        total_lines=len(lines),
        mismatched_lines=mismatched,
        first_diff=first_diff,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-lines", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    r = run_parity(num_lines=args.num_lines, seed=args.seed)
    print(f"lines: {r.total_lines}, mismatched: {r.mismatched_lines}")
    if r.first_diff is not None:
        line, cpu, mlx = r.first_diff
        print("first divergence:")
        print(f"  input: {line!r}")
        print(f"  cpu  : {cpu}")
        print(f"  mlx  : {mlx}")


if __name__ == "__main__":
    main()
