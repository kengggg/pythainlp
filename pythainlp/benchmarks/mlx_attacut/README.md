# attacut-c MLX PoC

Throwaway port of `attacut-c` (Thai word tokenizer) to Apple MLX for a CPU-vs-MLX
benchmark on Apple Silicon. **Not part of PyThaiNLP's public API.**

## Install

```bash
pip install -e ".[mlx-bench]"
```

(Requires Apple Silicon for `mlx`. On other platforms `mlx` is skipped.)

## Run

```bash
# 1. Extract weights from the upstream attacut-c model
python -m pythainlp.benchmarks.mlx_attacut.convert_weights

# 2. Run the benchmark (writes RESULTS.md next to this README)
python -m pythainlp.benchmarks.mlx_attacut.bench

# 3. Run the accuracy-parity check
python -m pythainlp.benchmarks.mlx_attacut.parity
```

## Tests

```bash
pytest tests/noauto_mlx -v
```
