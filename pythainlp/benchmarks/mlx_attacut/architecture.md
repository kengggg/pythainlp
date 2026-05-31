# attacut-c model architecture (frozen reference)

Source: `PyThaiNLP/attacut/attacut/models/seq_ch_conv.py` @ main.
Architecture follows the `seq_ch_conv.Model` class; the **dimensions below are
from the packaged `attacut-c` artifact** (`artifacts/attacut-c/params.yml`:
`emb:48|conv:196|l1:32`), which is larger than the in-source default
`emb:32|conv:48|l1:16|do:0.1` shown in the module docstring.

## Layers and PyTorch state_dict keys

| Layer            | Shape                              | state_dict key        |
| ---------------- | ---------------------------------- | --------------------- |
| Char embedding   | `[no_chars, 48]`                   | `embeddings.weight`   |
| Conv1d k=3 d=1   | weight `[196, 48, 3]`, bias `[196]`  | `conv1.conv.weight`, `conv1.conv.bias` |
| Conv1d k=5 d=3   | weight `[196, 48, 5]`, bias `[196]`  | `conv2.conv.weight`, `conv2.conv.bias` |
| Conv1d k=9 d=2   | weight `[196, 48, 9]`, bias `[196]`  | `conv3.conv.weight`, `conv3.conv.bias` |
| Linear 196→32    | weight `[32, 196]`, bias `[32]`    | `linear1.weight`, `linear1.bias`       |
| Linear 32→1      | weight `[1, 32]`, bias `[1]`       | `linear2.weight`, `linear2.bias`       |

`no_chars` is the size of the upstream artifact's `characters.json` vocab; for
the shipped attacut-c, the embedding is `[139, 48]`.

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
e = Embed(x)              [B, T, 48]
e = e.permute(0,2,1)      [B, 48, T]
c1 = Conv1(e).permute(0,2,1)   [B, T, 196]
c2 = Conv2(e).permute(0,2,1)   [B, T, 196]
c3 = Conv3(e).permute(0,2,1)   [B, T, 196]
m = max(stack([c1,c2,c3], dim=3), dim=3)   [B, T, 196]
# dropout — inactive in eval
h = relu(Linear1(m))      [B, T, 32]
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
