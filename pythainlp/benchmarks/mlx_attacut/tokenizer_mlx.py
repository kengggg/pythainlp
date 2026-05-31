# SPDX-FileCopyrightText: 2016-2026 PyThaiNLP Project
# SPDX-FileType: SOURCE
# SPDX-License-Identifier: Apache-2.0
"""MLX-backed drop-in for attacut-c's tokenize() — for benchmarking only."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from attacut import artifacts, preprocessing
from attacut.dataloaders import CharacterSeqDataset

from .convert_weights import DEFAULT_OUT, convert
from .model_mlx import AttacutCMLX


class MLXAttacutTokenizer:
    """Same outputs as `attacut.Tokenizer(model='attacut-c').tokenize()`,
    but the model forward runs on MLX."""

    def __init__(self, weights_path: Path | None = None) -> None:
        path = Path(weights_path) if weights_path is not None else DEFAULT_OUT
        if not path.exists():
            convert(model_name="attacut-c", out_path=path)

        self._model = AttacutCMLX.from_npz(path)

        # We reuse attacut's preprocessing exactly so featurization can't drift.
        self._dataset = CharacterSeqDataset()
        model_path = artifacts.get_path("attacut-c")
        self._dataset.setup_featurizer(model_path)

    def tokenize(self, txt, pred_threshold: float = 0.5):
        if txt == "":
            return [""]
        if not txt or not isinstance(txt, str):
            return []

        tokens, (feat, _seq_lengths) = self._dataset.make_feature(txt)
        x_ids = feat.cpu().numpy().astype(np.int32)               # [1, T]

        logits = self._model.forward(x_ids)
        probs = 1.0 / (1.0 + np.exp(-logits))
        preds = probs > pred_threshold
        return preprocessing.find_words_from_preds(tokens, preds)
