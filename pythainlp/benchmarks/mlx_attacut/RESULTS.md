# attacut-c CPU vs MLX benchmark results

- corpus: 1000 synthetic lines (seed=42)
- latency samples: 500 (warmup 20)
- single-call input: 'ฉันไปตลาดเมื่อวานนี้และซื้อมะม่วงสามผลกับมะละกอหนึ่งลูก'

| backend | tokens/sec | p50 ms | p95 ms | p99 ms | ΔRSS MiB |
|---|---:|---:|---:|---:|---:|
| cpu_torch | 20,160 | 0.75 | 0.79 | 0.81 | 0.4 |
| mlx | 35,811 | 0.41 | 0.43 | 0.50 | 0.0 |

## Larger corpus (5000 lines)

| backend | tokens/sec | p50 ms | p95 ms | p99 ms | ΔRSS MiB |
|---|---:|---:|---:|---:|---:|
| cpu_torch | 20,349 | 0.75 | 0.80 | 0.83 | 0.0 |
| mlx | 36,395 | 0.41 | 0.43 | 0.50 | 0.0 |

## Environment

- Branch: `experimental/mlx-attacut-poc`
- Apple Silicon (M2/M3 generation)
- macOS arm64
- Python 3.13.12 (miniforge3)
- mlx 0.31.x, torch 2.12.x, attacut 1.0.6
- Reproduce: `python -m pythainlp.benchmarks.mlx_attacut.bench`

## Interpretation

- **Throughput (tokens/sec):** the headline number for batch processing.
  Higher = better. On this hardware, MLX runs the attacut-c CNN forward
  meaningfully faster than the PyTorch CPU path.
- **Latency p95/p99:** important for interactive use. The numbers above are
  *post-warmup*; first-call latency on MLX is higher due to Metal kernel
  compilation, but is fully amortized by `WARMUP_CALLS=20`.
- **ΔRSS:** small numbers here because tokenizers (and their model weights)
  were instantiated *before* the RSS-measuring full-pass started. To get a
  true cold-pass memory cost you'd want to instantiate the tokenizer inside
  the measured function — left as a follow-up.
- **Accuracy:** validated separately by `testn_parity.py` and the CLI parity
  run — 0 mismatches across 200 + 500 line synthetic corpora. The MLX port
  produces *identical* token streams to the CPU baseline at this threshold.
- **Caveats:**
  - Preprocessing (`make_feature` + `prepare_model_inputs`) runs on CPU in
    both backends — we are measuring the *model-forward delta*, not the
    end-to-end-with-preprocessing speedup. The end-to-end wall-clock is
    above; the math-only speedup would be larger.
  - Synthetic corpus from `tnc_freq.txt` — char-frequency-weighted, may not
    match the distribution of "real Thai prose" the model was trained on.
    Still a reasonable A/B since both backends see the same inputs.
  - Single Apple-Silicon generation tested. Numbers will vary on M1 / M4.

## Scope

This is the throwaway-PoC result. The MLX port lives only under
`pythainlp/benchmarks/mlx_attacut/` on branch `experimental/mlx-attacut-poc`
and is not exposed as a public PyThaiNLP API. Promoting MLX to a supported
backend (or porting `wtsplit` / experimenting with `han_solo` on MLX) would
be follow-up plans.
