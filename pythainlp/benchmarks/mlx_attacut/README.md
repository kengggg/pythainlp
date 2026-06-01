# attacut-c on Apple MLX — proof of concept

Port of the [attacut-c](https://github.com/PyThaiNLP/attacut) Thai word
tokenizer's CNN forward pass to [Apple MLX](https://github.com/ml-explore/mlx),
with a CPU-vs-MLX benchmark on Apple Silicon.

**Headline result** (Apple Silicon, M2/M3 class, post-warmup):

| backend                       | tokens/sec | p50 latency | speedup  |
| ----------------------------- | ---------: | ----------: | -------: |
| attacut-c on CPU (PyTorch)    |    ~20,200 |     0.75 ms |        — |
| attacut-c on MLX (this port)  |    ~36,000 |     0.41 ms | **~1.8×** |

Token output is **identical** to the CPU baseline across 700+ lines of
synthetic Thai (0 mismatches over 200 + 500 line corpora) plus 5 hand-crafted
samples — token-stream equality, not just logit closeness.

Full numbers and methodology in [`RESULTS.md`](./RESULTS.md). Architecture
reference in [`architecture.md`](./architecture.md).

> **Status:** Throwaway proof of concept on branch `experimental/mlx-attacut-poc`.
> Not part of PyThaiNLP's public API. The port runs only on Apple Silicon
> (`mlx` requires `darwin + arm64`).

## What this is

A minimal port of attacut-c's neural-net forward pass from PyTorch (CPU) to
Apple MLX (Metal / unified memory). The character featurization and the
word-boundary post-processor stay on CPU, reusing attacut's own preprocessing
1:1 — only the math backend changes. The result is a token-exact A/B
comparison: same inputs, same post-processing, different backend.

## What this is NOT

- **Not** a fork of attacut. The packaged `attacut==1.0.6` PyPI weights are
  reused as-is.
- **Not** a public PyThaiNLP API. Everything is gated under
  `pythainlp/benchmarks/mlx_attacut/`, tests in `tests/noauto_mlx/`.
- **Not** a port of `attacut-sc`, `wtsplit`, or `han_solo`. See
  [Follow-ups](#follow-ups).
- **Not** measured for energy or power use. Skipped intentionally.

## Why

PyThaiNLP has no MLX backend. attacut-c is the lightest ML-based Thai
tokenizer in the library (a ~700 KB CNN), making it a clean first target for
a "how much does MLX actually help on Apple Silicon?" experiment.

## Design approach

1. **Forward pass only.** The model is `Embedding → 3 parallel dilated Conv1d
   branches → max-pool → Linear → ReLU → Linear → sigmoid`. Everything else
   (char-to-id featurization, the word-stitching post-processor) stays on CPU
   using attacut's existing code paths. This keeps the diff between the two
   backends as small as possible — preprocessing can't drift between runs.

2. **Weight extraction once, then load.** `convert_weights.py` reads the
   upstream PyTorch checkpoint, dumps its `state_dict` to a numpy `.npz`
   archive, and the MLX model loads from that. No PyTorch dependency at
   inference time once the npz is in place.

3. **Layout conversion at the boundaries.** PyTorch's `Conv1d` is
   channels-first `[B, C, T]`; MLX's `conv1d` is channels-last `[B, T, C]`.
   `model_mlx.conv1d_same` transposes at the input + output, so the MLX
   forward stays a near line-for-line port of
   `attacut/models/seq_ch_conv.py::Model.forward`.

4. **Shapes verified empirically.** The in-source default config is
   `emb:32|conv:48|l1:16`. The *packaged* attacut-c weights actually use
   `emb:48|conv:196|l1:32` — a larger model. The first TDD shape assertion
   caught the mismatch against the in-source defaults; `architecture.md` and
   the tests now reflect the real shipped artifact.

5. **TDD throughout.** Each layer / component lands with a parity test
   against PyTorch (synthetic weights for conv, real attacut-c weights for
   the full forward, real CPU tokenizer for the wrapper). Full-pass logit
   parity vs PyTorch: max abs diff ≈ 2.3e-5 against an `atol=5e-4` budget
   (~75× margin).

## Files

| Path | Role |
| ---- | ---- |
| [`architecture.md`](./architecture.md) | Frozen reference: layers, state_dict keys, padding math, forward pass |
| [`convert_weights.py`](./convert_weights.py) | One-shot PyTorch → npz weight extractor (CLI) |
| [`model_mlx.py`](./model_mlx.py) | MLX `conv1d_same` helper + `AttacutCMLX` forward class |
| [`tokenizer_mlx.py`](./tokenizer_mlx.py) | `MLXAttacutTokenizer` matching `attacut.Tokenizer.tokenize()` |
| [`parity.py`](./parity.py) | Corpus-level CPU-vs-MLX parity check (CLI) |
| [`bench.py`](./bench.py) | Throughput / latency / memory benchmark (CLI) |
| [`RESULTS.md`](./RESULTS.md) | Committed benchmark output + interpretation |
| `../../../tests/noauto_mlx/testn_*.py` | TDD test suite (9 tests, gated on the `mlx-bench` extra) |

## Install

Apple Silicon required for MLX. On other platforms the `mlx>=0.18` requirement
is skipped via PEP 508 marker, so install still succeeds — but `bench.py` and
`parity.py` won't run because they import `mlx`.

```bash
pip install -e ".[mlx-bench]"
```

This pulls in `mlx`, `attacut`, `torch`, `numpy`, and `psutil`.

## Reproduce

```bash
# 1. Extract weights from the upstream attacut-c artifact (one-time, ~700KB)
python -m pythainlp.benchmarks.mlx_attacut.convert_weights

# 2. Run the benchmark — writes RESULTS.md next to this README
python -m pythainlp.benchmarks.mlx_attacut.bench

# 3. Spot-check accuracy parity on 500 synthetic Thai lines
python -m pythainlp.benchmarks.mlx_attacut.parity --num-lines 500
```

Expected output of step 3: `lines: 500, mismatched: 0`.

## Verify parity (run the tests)

The repo's other heavyweight-dep test groups (`noauto_torch`, `noauto_onnx`)
use a `testn_*.py` naming convention, which is *not* in the default
`pytest` discovery pattern. To run the MLX tests:

```bash
# Via pytest (explicit file paths)
pytest tests/noauto_mlx/testn_convert_weights.py \
       tests/noauto_mlx/testn_model_mlx.py \
       tests/noauto_mlx/testn_tokenizer_mlx.py \
       tests/noauto_mlx/testn_parity.py -v

# Or via the project's unittest entry point
python -m unittest tests.noauto_mlx
```

Nine tests should pass:

- 2 — `testn_convert_weights.py`: npz keys + shape contract
- 3 — `testn_model_mlx.py`: Conv1d parity vs torch (k=3/5/9 with d=1/3/2)
- 1 — `testn_model_mlx.py`: full-pass logit parity vs the real attacut-c model
- 2 — `testn_tokenizer_mlx.py`: per-sample token-stream equality + empty/None
- 1 — `testn_parity.py`: 200-line corpus token-stream equality

## Limitations & caveats

- **Hardware coverage.** Tested on a single Apple Silicon class (M2/M3
  family). Numbers will differ on M1 or M4. The relative MLX-vs-CPU speedup
  is chip-bound.
- **Measures the math delta, not end-to-end.** Both backends share the same
  CPU preprocessing path, so the per-call wall-clock here understates the
  MLX advantage on the actual neural-net forward. A future end-to-end
  benchmark including preprocessing time would give the user-facing number.
- **Synthetic corpus.** Built by frequency-weighted sampling from
  `pythainlp/corpus/tnc_freq.txt`. Real Thai prose may have different
  boundary distributions; that's fine for an A/B but not for absolute
  accuracy claims.
- **ΔRSS is near-zero post-warmup.** Tokenizers (and their model weights)
  are instantiated before the RSS-measuring full pass starts. A true
  cold-start memory measurement would require instantiating the tokenizer
  inside the measured loop.
- **Benign overflow warning.** `tokenizer_mlx.py` uses
  `1 / (1 + exp(-logits))`, which warns on large negative logits but
  saturates correctly to 0. A numerically-stable sigmoid kills the warning.

## Follow-ups

If this PoC is worth continuing:

- **Port `attacut-sc`** — same model family, but adds a syllable-embedding
  path and BatchNorm. Bigger; more accurate.
- **Port `wtsplit`** (CANINE / BERT-mini transformer for sentence
  segmentation). Much larger model, more interesting MLX target.
- **`han_solo` CRF-on-MLX experiment** — the model is a CRF, not a neural
  net; MLX probably won't help, but the negative result is informative.
- **Promote to a real backend.** Move `MLXAttacutTokenizer` into
  `pythainlp/tokenize/` behind a backend selector, rename `mlx-bench` to
  `mlx`, and add a macOS-arm64 CI job that runs `noauto_mlx`.
- **End-to-end benchmark.** Include preprocessing time in throughput to
  match what an end user actually feels.
- **Numerically-stable sigmoid.** One-line fix to silence the overflow
  warning.

## Provenance

| | |
| --- | --- |
| attacut version           | 1.0.6 (PyPI) |
| Packaged model config     | `emb:48 \| conv:196 \| l1:32` (`artifacts/attacut-c/params.yml`) |
| Source reference          | `PyThaiNLP/attacut@main` — `attacut/models/seq_ch_conv.py` |
| mlx version               | 0.31.x at time of measurement |
| torch version             | 2.12.x at time of measurement |
| Python                    | 3.13.12 (miniforge3) |
| Branch                    | `experimental/mlx-attacut-poc` |
| Bench seed                | 42 (corpus), 500 latency samples, 20 warmup |
