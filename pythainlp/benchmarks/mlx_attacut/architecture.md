# attacut-c model architecture (frozen reference)

Source: `PyThaiNLP/attacut/attacut/models/seq_ch_conv.py` @ main.
Default model config string: `emb:32|conv:48|l1:16|do:0.1`.

## Layers and PyTorch state_dict keys

| Layer            | Shape                      | state_dict key        |
| ---------------- | -------------------------- | --------------------- |
| Char embedding   | `[no_chars, 32]`           | `embeddings.weight`   |
| Conv1d k=3 d=1   | weight `[48, 32, 3]`, bias `[48]` | `conv1.conv.weight`, `conv1.conv.bias` |
| Conv1d k=5 d=3   | weight `[48, 32, 5]`, bias `[48]` | `conv2.conv.weight`, `conv2.conv.bias` |
| Conv1d k=9 d=2   | weight `[48, 32, 9]`, bias `[48]` | `conv3.conv.weight`, `conv3.conv.bias` |
| Linear 48→16     | weight `[16, 48]`, bias `[16]`    | `linear1.weight`, `linear1.bias`       |
| Linear 16→1      | weight `[1, 16]`, bias `[1]`      | `linear2.weight`, `linear2.bias`       |

`no_chars` is read from the upstream artifact's `characters.json` length + 1
(padding idx 0). For attacut-c the count is small (~180 chars).

## Padding

For each branch: `padding = (k // 2) + (k // 2) * (d - 1)`. With odd kernels:

- k=3 d=1 → pad 1
- k=5 d=3 → pad 6
- k=9 d=2 → pad 8

This is "same"-style left+right symmetric padding; output length equals input
length, so we can write per-character logits 1:1.

## Forward (NCT = batch, channels, time)

```
x   [B, T]                int64
e = Embed(x)              [B, T, 32]
e = e.permute(0,2,1)      [B, 32, T]
c1 = Conv1(e).permute(0,2,1)   [B, T, 48]
c2 = Conv2(e).permute(0,2,1)   [B, T, 48]
c3 = Conv3(e).permute(0,2,1)   [B, T, 48]
m = max(stack([c1,c2,c3], dim=3), dim=3)   [B, T, 48]
# dropout p=0.1 — inactive in eval
h = relu(Linear1(m))      [B, T, 16]
y = Linear2(h).reshape(-1)  [B*T]
p = sigmoid(y) > 0.5      [B*T]
```

For decoding back to words, hand `(tokens, p)` to
`attacut.preprocessing.find_words_from_preds`. We do not need to reimplement
the post-processor.

## Why we only port the forward pass

`CharacterSeqDataset.make_feature(txt)` and `prepare_model_inputs(...)` are
pure-Python preprocessing (tokenisation, char-id lookup, padding to batch). On
the inputs we test (a few KB of Thai text), this cost is small relative to the
PyTorch CNN forward pass. Moving only the forward pass to MLX gives the
cleanest A/B comparison: identical inputs, identical post-processing,
different math backend.
