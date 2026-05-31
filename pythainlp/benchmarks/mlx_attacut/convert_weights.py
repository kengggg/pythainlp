# SPDX-FileCopyrightText: 2016-2026 PyThaiNLP Project
# SPDX-FileType: SOURCE
# SPDX-License-Identifier: Apache-2.0
"""Extract attacut-c PyTorch weights into an .npz archive for MLX.

Usage:
    python -m pythainlp.benchmarks.mlx_attacut.convert_weights
    python -m pythainlp.benchmarks.mlx_attacut.convert_weights --out custom.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from attacut import artifacts, utils
from attacut.dataloaders import CharacterSeqDataset
from attacut.models import get_model

EXPECTED_KEYS = (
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
)

DEFAULT_OUT = Path(__file__).resolve().parent / "weights_attacut_c.npz"


def convert(model_name: str = "attacut-c", out_path: Path | None = None) -> Path:
    """Load attacut's PyTorch checkpoint and write an npz archive.

    Returns the path the archive was written to.
    """
    out_path = Path(out_path) if out_path is not None else DEFAULT_OUT

    model_path = artifacts.get_path(model_name)
    params = utils.load_training_params(model_path)

    dataset = CharacterSeqDataset()
    data_config = dataset.setup_featurizer(model_path)

    model_cls = get_model(params.name)
    model = model_cls.load(
        model_path, data_config, params.params, with_eval=True
    )

    state = model.state_dict()
    missing = [k for k in EXPECTED_KEYS if k not in state]
    if missing:
        raise KeyError(
            f"attacut state_dict missing expected keys: {missing}. "
            f"Got: {sorted(state)}"
        )

    arrays = {k: state[k].detach().cpu().numpy() for k in EXPECTED_KEYS}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="attacut-c")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    out = convert(model_name=args.model, out_path=args.out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
