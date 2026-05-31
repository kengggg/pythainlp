# SPDX-FileCopyrightText: 2016-2026 PyThaiNLP Project
# SPDX-FileType: SOURCE
# SPDX-License-Identifier: Apache-2.0
"""CPU vs MLX benchmark for attacut-c.

Metrics:
- throughput: tokens/sec (total tokens produced / wall time on a corpus)
- latency:    per-call p50 / p95 / p99 (ms)
- memory:     peak RSS delta (MiB), measured via psutil

Writes results to RESULTS.md next to this file and prints a summary table.
"""

from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import quantiles
from typing import Callable

import psutil

from attacut import Tokenizer

from .parity import _sample_corpus
from .tokenizer_mlx import MLXAttacutTokenizer

HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE / "RESULTS.md"

CORPUS_SIZE = 1000   # lines for throughput
LATENCY_CALLS = 500  # single-call samples
WARMUP_CALLS = 20


@dataclass
class BackendResult:
    name: str
    tokens_per_sec: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    peak_rss_delta_mib: float


def _measure_rss_delta_mib(fn: Callable[[], None]) -> float:
    proc = psutil.Process(os.getpid())
    gc.collect()
    before = proc.memory_info().rss
    peak = before

    def step() -> None:
        nonlocal peak
        cur = proc.memory_info().rss
        if cur > peak:
            peak = cur

    fn()
    step()
    return (peak - before) / (1024 * 1024)


def bench_backend(name: str, tokenize_fn: Callable[[str], list[str]],
                  corpus: list[str], single_call_text: str) -> BackendResult:
    # Warmup
    for _ in range(WARMUP_CALLS):
        tokenize_fn(single_call_text)

    # Throughput
    t0 = time.perf_counter()
    total_tokens = 0
    for line in corpus:
        total_tokens += len(tokenize_fn(line))
    t1 = time.perf_counter()
    tps = total_tokens / (t1 - t0)

    # Latency
    samples_ms: list[float] = []
    for _ in range(LATENCY_CALLS):
        s = time.perf_counter_ns()
        tokenize_fn(single_call_text)
        e = time.perf_counter_ns()
        samples_ms.append((e - s) / 1e6)
    samples_ms.sort()
    p50 = samples_ms[len(samples_ms) // 2]
    qs = quantiles(samples_ms, n=100)  # percentiles 1..99
    p95 = qs[94]
    p99 = qs[98]

    # Memory: measure rss delta during a fresh full pass
    def _full_pass() -> None:
        for line in corpus[:200]:
            tokenize_fn(line)
    rss_delta = _measure_rss_delta_mib(_full_pass)

    return BackendResult(
        name=name,
        tokens_per_sec=tps,
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        peak_rss_delta_mib=rss_delta,
    )


def main() -> None:
    print("[bench] building corpus...")
    corpus = _sample_corpus(num_lines=CORPUS_SIZE, seed=42)
    single = "ฉันไปตลาดเมื่อวานนี้และซื้อมะม่วงสามผลกับมะละกอหนึ่งลูก"

    print("[bench] CPU (attacut-c PyTorch)...")
    cpu_tk = Tokenizer(model="attacut-c")
    cpu_res = bench_backend(
        "cpu_torch",
        lambda s: cpu_tk.tokenize(s, device="cpu"),
        corpus,
        single,
    )

    print("[bench] MLX (port)...")
    mlx_tk = MLXAttacutTokenizer()
    mlx_res = bench_backend(
        "mlx",
        lambda s: mlx_tk.tokenize(s),
        corpus,
        single,
    )

    rows = [cpu_res, mlx_res]
    summary_lines = [
        "# attacut-c CPU vs MLX benchmark results",
        "",
        f"- corpus: {CORPUS_SIZE} synthetic lines (seed=42)",
        f"- latency samples: {LATENCY_CALLS} (warmup {WARMUP_CALLS})",
        f"- single-call input: {single!r}",
        "",
        "| backend | tokens/sec | p50 ms | p95 ms | p99 ms | ΔRSS MiB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        summary_lines.append(
            f"| {r.name} | {r.tokens_per_sec:,.0f} | "
            f"{r.p50_ms:.2f} | {r.p95_ms:.2f} | {r.p99_ms:.2f} | "
            f"{r.peak_rss_delta_mib:.1f} |"
        )

    summary = "\n".join(summary_lines)
    RESULTS_PATH.write_text(summary + "\n", encoding="utf-8")
    print()
    print(summary)
    print()
    print(f"[bench] wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
