---
description: "Use LewaTorch built-in models: the byte tokenizer, language models, text generation, KV caches, vision models, evaluation, Zoo presets, and pretrained weight packs."
---

# Models

`LewaTorch.Models` contains ready-made model definitions, a byte tokenizer, size presets, and a registry for saved weight packs.

- `Models.ByteTokenizer` turns text into numbers (tokens) and back.
- `Models.Language` has three language models: `Bert`, `LstmLm`, and `NanoGPT`.
- `Models.Vision` has three image models: `SimpleCNN`, `ConvAutoencoder`, and `ViT`.
- `Models.Zoo` gives ready-made size settings for every model family.
- `Models.Pretrained` loads saved weights and checks that the weights did not change.

:::info[Script setup]

Every example on this page assumes this line at the top of your script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

This page assumes you know what a tensor is. If you do not, read [Tensors](./tensors.md) first. You do not need to know about language models or image models before reading this page.

## Start here: the words used on this page

### What is a token?

A **token** is one small piece of text that a language model can read. In LewaTorch, one token is one byte of text. A byte is one unit of computer data; a plain English letter such as `A` is one byte. So the word `cat` is three tokens.

A **token ID** is the number that stands for a token. In LewaTorch, token IDs start at `1`. The byte for `a` has value `97`, so the token ID for `a` is `98`. The `ByteTokenizer` does this conversion for you.

### What is a tokenizer?

A **tokenizer** converts text to token IDs and token IDs back to text. Think of it as a translator between words and numbers. Models only read numbers, so text must pass through a tokenizer first.

### What is a language model?

A **language model** reads a row of token IDs and guesses the next token ID. After training, the model gives a high score to likely next tokens.

The model returns two things:

- **logits**: a grid of raw scores, one score for every token in the vocabulary. Higher score means "more likely". The shape is `[batch, time, vocab_size]`. `batch` is the number of sequences in the call. `time` is the number of positions in each sequence. `vocab_size` is the number of possible tokens.
- **loss**: one number that says how wrong the predictions are. Loss only appears when you pass `targets`. Lower is better. Loss is the number the model learns from.

### What is a vision model?

A **vision model** reads an image tensor with shape `[N, C, H, W]`:

- `N` is the number of images in the call (the batch size).
- `C` is the number of channels. A grayscale image has `1` channel. A color image has `3` channels (red, green, blue).
- `H` and `W` are the height and width in pixels.

Most vision models return one score row per image, with shape `[N, num_classes]`. The highest score is the guessed class.

### What is a KV cache?

A language model that generates text one token at a time would normally re-read the whole prompt at every step. A **KV cache** stores the intermediate values (keys and values) for the tokens it already read, so the next step only processes the new token. This makes long generation faster. The cache is tied to one model and one batch size.

### What is a pretrained pack?

A **pretrained pack** is a table of saved weights for a model. It also stores the model type, the size settings, and a hash (a short fingerprint of the numbers). Loading a pack builds the model and fills its weights. LewaTorch ships six small "toy" packs. They are for demos and tests, not trained models.

## Shared model conventions

All models are modules. They inherit the base module behavior explained in [Modules](./modules.md). You can:

- Call `model(input)` or `model:forward(input)` to run the model.
- Call `model:parameters()` to get the tensors that an optimizer updates.
- Call `model:train()` and `model:eval()` to switch modes.
- Call `model:state_dict()` to get named tensors for saving.

Language model input is a 2-D tensor of token IDs with shape `[B, T]`. `B` is the batch size and `T` is the sequence length. Token IDs are 1-based numbers, and `Int64` is a good dtype for them.

Vision model input is a 4-D tensor with shape `[N, C, H, W]`.

## ByteTokenizer

`LewaTorch.Models.ByteTokenizer` is a table of functions and constants. It maps each byte of a string to one token ID.

### Models.ByteTokenizer

**Use case:** Read the tokenizer constants and choose a vocabulary size for a model.

The tokenizer has two constants:

- `VocabSize = 256`: the byte token IDs are `1..256`.
- `MaskId = 257`: a reserved ID for a masked token in BERT-style models.

```text
Models.ByteTokenizer.VocabSize -> 256
Models.ByteTokenizer.MaskId -> 257
```

```lua
local tokenizer = LewaTorch.Models.ByteTokenizer

print(tokenizer.VocabSize) -- 256
print(tokenizer.MaskId)    -- 257
```

:::warning[Gotchas]

- A model that uses `MaskId` needs `vocab_size` of at least `257`. A plain byte model uses `vocab_size = 256`.
- Token ID `0` is never a byte token. Do not use `0` as a real prompt token.

:::

### ByteTokenizer.Encode(text)

**Use case:** Convert a piece of text into a token tensor for a language model.

`Encode` turns each byte of `text` into a token ID. The ID is the byte value plus `1`. It returns an `Int64` tensor with shape `{1, T}`, where `T` is the number of bytes in the text.

```text
Models.ByteTokenizer.Encode(text: string) -> Tensor
```

```lua
local tokenizer = LewaTorch.Models.ByteTokenizer
local ids = tokenizer.Encode("ab")

print(table.concat(ids.shape, " "), ids.dtype) -- 1 2 LewaTorch.DType.Int64
print(ids:get({ 1, 1 }))                       -- 98
```

:::warning[Gotchas]

- `text` must be a Lua string. Any other type raises `ByteTokenizer.Encode expects a string`.
- An empty string raises `ByteTokenizer.Encode needs at least one byte`.

:::

:::note[Note]

- The result always has rank 2, even for a single character. That first dimension of size `1` is the batch size.

:::

### ByteTokenizer.Decode(tokens)

**Use case:** Turn model output or a saved token tensor back into text.

`Decode` accepts a token tensor with shape `{1, T}` or `{T}`. It converts each value to an integer, turns valid IDs from `1` to `256` back into bytes, and joins them into a string.

```text
Models.ByteTokenizer.Decode(tokens: Tensor) -> string
```

```lua
local tokenizer = LewaTorch.Models.ByteTokenizer
local ids = LewaTorch.tensor({ { 98, 99 } }, { 1, 2 }, false, LewaTorch.Enums.DType.Int64)

print(tokenizer.Decode(ids)) -- ab
```

:::warning[Gotchas]

- Any rank other than 1 or 2 raises `ByteTokenizer.Decode expects [1, T] or [T] tokens`. A 2-D input must have batch size `1`.
- Values are rounded with `math.floor(value + 0.5)`. IDs outside `1..256` are skipped, so `MaskId = 257` produces no character.

:::

:::note[Note]

- One byte is one token. A multi-byte character takes more than one token position. Use `ids.shape[2]` to count tokens in a `{1, T}` tensor.

:::

## Language models

All language models here share these rules:

- `idx` is a 2-D `[B, T]` tensor of token IDs in `1..vocab_size`.
- `forward` returns a table with `logits` of shape `[B, T, vocab_size]`.
- `loss` is a scalar tensor when you pass `targets`, and `nil` when you do not.
- `targets` must be a 2-D tensor with the same `[B, T]` shape as `idx`, and must use an integer dtype such as `Int64`.

`Bert` is bidirectional: every position can see the full sequence. `LstmLm` and `NanoGPT` are autoregressive: each position can only see positions up to itself.

### Bert.new(vocab_size, block_size, n_layer, n_head, n_embd, dropout?, useBias?)

**Use case:** Create a bidirectional encoder for classification, masked-token tasks, or embeddings of a whole sequence.

`Bert` has token and position embeddings, a stack of transformer encoder blocks, a final layer norm, and an output head. The output head shares its weight with the token embedding table. Attention is not causal, so positions can see later positions too.

```text
Models.Language.Bert.new(vocab_size, block_size, n_layer, n_head, n_embd, dropout?, useBias?) -> Bert
```

```lua
local Bert = LewaTorch.Models.Language.Bert
local model = Bert.new(16, 8, 1, 2, 8)

print(model.vocab_size, model.block_size, model.n_layer) -- 16 8 1
```

:::tip[Tip]

- To use `ByteTokenizer.MaskId` (`257`) as an input token, pass `vocab_size = 257`.

:::

:::warning[Gotchas]

- `vocab_size`, `block_size`, `n_layer`, `n_head`, and `n_embd` must be positive integers.
- `n_embd` must divide evenly by `n_head`.
- `dropout` defaults to `0`. It must be at least `0` and less than `1`.

:::

:::note[Note]

- `useBias` defaults to `false`. It controls the bias of the output head.

:::

### Bert:forward(idx, targets?)

**Use case:** Run the encoder on a batch of token IDs and get scores for every position.

`forward` returns `{ logits, loss }`. `logits` has shape `[B, T, vocab_size]`. When you pass `targets`, it also returns the mean cross-entropy loss over all `B * T` positions.

```text
Bert:forward(idx: Tensor, targets?: Tensor) -> { logits: Tensor, loss: Tensor? }
```

```lua
local Bert = LewaTorch.Models.Language.Bert
local model = Bert.new(16, 8, 1, 2, 8)
local idx = LewaTorch.tensor({ { 1, 2, 3 } }, { 1, 3 }, false, LewaTorch.Enums.DType.Int64)
local targets = LewaTorch.tensor({ { 2, 3, 4 } }, { 1, 3 }, false, LewaTorch.Enums.DType.Int64)

local out = model:forward(idx, targets)
print(table.concat(out.logits.shape, " ")) -- 1 3 16
print(out.loss ~= nil)                     -- true
```

:::warning[Gotchas]

- `idx` must have rank 2. A 1-D tensor raises `Bert needs 2D [B,T] idx`.
- The sequence length `T` must be from `1` to `block_size`. A longer input raises `Bert sequence length exceeds block_size`.
- `targets` must match the `idx` shape, or the call raises `Bert targets must match idx shape`.

:::

:::note[Note]

- The loss ignores no positions by default. There is no `ignore_index` field on `Bert`.

:::

### Bert:evaluate(idx, targets)

**Use case:** Measure loss, accuracy, and perplexity on one batch without recording gradients.

`evaluate` runs the model with gradients turned off, computes the mean cross-entropy loss, token accuracy, and perplexity (`exp(loss)`), and returns a stats table. It also builds a one-line report string and prints that line. It switches the model to eval mode first and restores the previous mode after.

```text
Bert:evaluate(idx: Tensor, targets: Tensor) -> { loss: number, accuracy: number, perplexity: number, report: string }
```

```lua
local Bert = LewaTorch.Models.Language.Bert
local model = Bert.new(16, 8, 1, 2, 8)
local idx = LewaTorch.tensor({ { 1, 2, 3 } }, { 1, 3 }, false, LewaTorch.Enums.DType.Int64)
local targets = LewaTorch.tensor({ { 2, 3, 4 } }, { 1, 3 }, false, LewaTorch.Enums.DType.Int64)

local stats = model:evaluate(idx, targets)
print(stats.loss >= 0, stats.accuracy >= 0 and stats.accuracy <= 1) -- true true
```

:::warning[Gotchas]

- `targets` is required. Omitting it raises `Bert:evaluate needs targets`.
- `accuracy` is a fraction from `0` to `1`, not a percent.

:::

:::note[Notes]

- The function prints the report line itself. `stats.report` is always a string.
- The previous training mode is restored, even when the model starts in a mixed state.

:::

### Bert:eval_epoch(loader)

**Use case:** Average loss and accuracy over many batches, such as a whole validation set.

`eval_epoch` accepts two forms of `loader`:

- A function that returns the next `{ inputs, targets }` batch, or `nil` when there are no more batches.
- An object with a `batches()` method, such as a `DataLoader`, that returns such a function.

It runs each batch with gradients off, weights loss and accuracy by the number of positions, and returns the averages. It prints one report line and restores the previous training mode after.

```text
Bert:eval_epoch(loader) -> { loss: number, accuracy: number, perplexity: number, batches: number, report: string }
```

```lua
local Bert = LewaTorch.Models.Language.Bert
local model = Bert.new(16, 8, 1, 2, 8)
local sent = false
local function loader()
    if sent then
        return nil
    end
    sent = true
    return {
        inputs = LewaTorch.tensor({ { 1, 2 } }, { 1, 2 }, false, LewaTorch.Enums.DType.Int64),
        targets = LewaTorch.tensor({ { 2, 3 } }, { 1, 2 }, false, LewaTorch.Enums.DType.Int64),
    }
end

local stats = model:eval_epoch(loader)
print(stats.batches) -- 1
```

:::warning[Gotchas]

- A loader that is not a function and has no `batches` method raises `Bert:eval_epoch needs a DataLoader or a batch-iterator function`.
- Each batch must contain `inputs` and `targets`.
- If the loader yields no batches, the call raises `Bert:eval_epoch found no targets`.

:::

:::note[Note]

- `eval_epoch` prints the report line itself.

:::

### LstmLm.new(vocab_size, n_embd, n_hidden, n_layer?, dropout?)

**Use case:** Create a small recurrent language model that keeps a hidden state as it reads a sequence.

`LstmLm` has a token embedding, a stack of LSTM layers, dropout, and a linear output head. When `n_embd == n_hidden`, the head shares its weight with the token embedding. Otherwise the head has its own weight. It has no KV cache.

```text
Models.Language.LstmLm.new(vocab_size, n_embd, n_hidden, n_layer?, dropout?) -> LstmLm
```

```lua
local LstmLm = LewaTorch.Models.Language.LstmLm
local model = LstmLm.new(16, 8, 8)

print(model.vocab_size, model.n_embd, model.n_hidden, model.n_layer) -- 16 8 8 1
```

:::tip[Tip]

- Set `n_embd = n_hidden` to tie the output head to the embedding, which saves parameters.

:::

:::warning[Gotchas]

- `vocab_size`, `n_embd`, and `n_hidden` must be positive integers.
- `n_layer` defaults to `1`. `dropout` defaults to `0` and must be in `[0, 1)`.

:::

:::note[Note]

- The model has no context-length limit like `block_size`. Long inputs cost more time.

:::

### LstmLm:forward(idx, targets?)

**Use case:** Run the recurrent model over a batch of sequences and get next-token scores.

`forward` returns `{ logits, loss }` with `logits` of shape `[B, T, vocab_size]`. When you pass `targets`, it also returns the mean cross-entropy loss over all positions.

```text
LstmLm:forward(idx: Tensor, targets?: Tensor) -> { logits: Tensor, loss: Tensor? }
```

```lua
local LstmLm = LewaTorch.Models.Language.LstmLm
local model = LstmLm.new(16, 8, 8)
local idx = LewaTorch.tensor({ { 1, 2 } }, { 1, 2 }, false, LewaTorch.Enums.DType.Int64)

local out = model:forward(idx)
print(table.concat(out.logits.shape, " ")) -- 1 2 16
print(out.loss == nil)                     -- true
```

:::warning[Gotchas]

- `idx` must be 2-D `[B, T]` with `T >= 1`. A 1-D tensor raises `LstmLm needs 2D [B,T] idx`.
- Passing `targets` adds `loss`. The target shape must equal the `idx` shape, or it raises `LstmLm targets must match idx shape`.

:::

:::note[Note]

- The last position does not predict an extra token. You get one prediction per input position.

:::

### LstmLm:generate(idx, maxNew, opts?)

**Use case:** Extend a prompt with new tokens sampled one at a time.

`generate` feeds the prompt one token at a time and carries the hidden state between steps. It returns a `[B, T + maxNew]` tensor with the prompt first, or a slightly shorter tensor when `stopId` stops early.

Options in `opts`:

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `temperature` | number | `1` | Divide scores before sampling. Must be `> 0`. |
| `topK` | integer | `nil` | Keep only the `k` best tokens. Clamped to `vocab_size`. |
| `topP` | number | `nil` | Keep the smallest set of tokens with total probability at least `topP`. Must be in `(0, 1]`. |
| `rng` | function | `math.random` | Function that returns a number in `[0, 1)`. |
| `stopId` | integer | `nil` | Stop when this token is picked. Must be in `1..vocab_size`. |

```text
LstmLm:generate(idx: Tensor, maxNew: number, opts?) -> Tensor, {number}?
```

```lua
local LstmLm = LewaTorch.Models.Language.LstmLm
local model = LstmLm.new(16, 8, 8)
local prompt = LewaTorch.tensor({ { 1, 2 } }, { 1, 2 }, false, LewaTorch.Enums.DType.Int64)

local seq = model:generate(prompt, 3)
print(table.concat(seq.shape, " ")) -- 1 5
```

:::tip[Tip]

- When you pass `stopId`, the call returns two values: the sequence and a table of lengths. Capture both if you need the exact length of each row.

:::

:::warning[Gotchas]

- `idx` must be 2-D `[B, T]` with at least one prompt token. A 1-D prompt is rejected.
- Unknown option names raise, for example `generate: unknown option 'topk' (allowed: temperature, topK, topP, rng, stopId)`. Option names are case-sensitive.
- LstmLm does not switch to eval mode during generation. If `dropout > 0`, call `model:eval()` before `generate` for stable sampling.

:::

:::note[Note]

- `maxNew = 0` returns the prompt unchanged. The prompt still goes through the model.

:::

### LstmLm:greedyTokens(idx, maxNew)

**Use case:** Pick the single most likely next token at every step, with no randomness.

`greedyTokens` calls `generate` with `topK = 1`. The output has the same shape rules as `generate`.

```text
LstmLm:greedyTokens(idx: Tensor, maxNew: number) -> Tensor
```

```lua
local LstmLm = LewaTorch.Models.Language.LstmLm
local model = LstmLm.new(16, 8, 8)
local prompt = LewaTorch.tensor({ { 1, 2 } }, { 1, 2 }, false, LewaTorch.Enums.DType.Int64)

local seq = model:greedyTokens(prompt, 3)
print(table.concat(seq.shape, " ")) -- 1 5
```

:::warning[Gotcha]

- It takes only `idx` and `maxNew`. It does not accept a temperature or a stop token.

:::

:::note[Note]

- Greedy decoding is repeatable for a fixed model, because no random draw is made.

:::

### NanoGPT.new(vocab_size, block_size, n_layer, n_head, n_embd, dropout?, useBias?, checkpointEvery?, rng?)

**Use case:** Create an autoregressive transformer language model, the main model for text generation.

`NanoGPT` has token and position embeddings, causal transformer blocks (`GPTBlock`), a final layer norm, and an output head tied to the token embedding. "Causal" means each position can only see earlier positions, so the model can predict the next token.

```text
Models.Language.NanoGPT.new(vocab_size, block_size, n_layer, n_head, n_embd, dropout?, useBias?, checkpointEvery?, rng?) -> NanoGPT
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 1, 2, 8)

print(gpt.vocab_size, gpt.block_size, gpt.n_layer, gpt.checkpoint_every) -- 16 8 1 2
```

:::warning[Gotchas]

- `vocab_size`, `block_size`, `n_layer`, `n_head`, and `n_embd` must be positive integers. `n_embd` must divide evenly by `n_head`.
- `dropout` defaults to `0` and must be in `[0, 1)`.
- `checkpointEvery` defaults to `2`, and `0` turns checkpointing off. It must be a non-negative integer. When it is `k > 0`, every k-th block uses gradient checkpointing during a forward pass without a cache while gradients are on. Checkpointing trades extra compute for less memory.
- `rng` is an optional function that returns a number in `[0, 1)`. It controls the random starting weights. An invalid value raises during construction.

:::

:::note[Notes]

- `block_size` is the longest sequence the model can see at once, including cached positions.
- `useBias` defaults to `false`. It controls the bias of the output head.

:::

### NanoGPT:forward(idx, targets?, cache?)

**Use case:** Run the transformer on a token batch and get next-token scores, with optional cache reuse.

`forward` returns `{ logits, loss }`. `logits` has shape `[B, T, vocab_size]`. When you pass `targets`, it also returns the mean cross-entropy loss.

```text
NanoGPT:forward(idx: Tensor, targets?: Tensor, cache?: KVCache) -> { logits: Tensor, loss: Tensor? }
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 1, 2, 8)
local idx = LewaTorch.tensor({ { 1, 2, 3 } }, { 1, 3 }, false, LewaTorch.Enums.DType.Int64)
local targets = LewaTorch.tensor({ { 2, 3, 4 } }, { 1, 3 }, false, LewaTorch.Enums.DType.Int64)

local out = gpt:forward(idx, targets)
print(table.concat(out.logits.shape, " ")) -- 1 3 16
print(out.loss ~= nil)                     -- true
```

:::warning[Gotchas]

- `idx` must be a 2-D `[B, T]` tensor. A wrong type raises `NanoGPT: idx must be a Tensor, got <type>`; a wrong rank raises `NanoGPT needs 2D [B,T] idx, got ndim <n>`.
- `T` must be at least `1`, and without a cache `T` must be at most `block_size`. Otherwise the call raises `NanoGPT sequence length exceeds block_size`.
- With a cache, `cache.len + T` must be at most `block_size`. The forward pass continues positions at `cache.len + 1` and updates `cache.len` to `cache.len + T`.
- A cache built for another model raises `NanoGPT cache belongs to a different model`. A cache with another batch size raises `NanoGPT cache batch mismatch: ...`.
- Changing the architecture (for example, adding a block) without rebuilding the cache raises a layer count, shape, or `maxLen` error. Caches are tied to the model build.
- `checkpointEvery` checkpointing only applies when no cache is passed and gradients are on.

:::

:::note[Note]

- If you set `gpt.ignore_index`, the loss skips targets equal to that ID.

:::

### NanoGPT:generate(idx, maxNew, opts?)

**Use case:** Extend a prompt with sampled text, with control over randomness and speed.

`idx` can be 1-D `[T]` or 2-D `[B, T]`. The output keeps the same rank: a 1-D prompt gives a 1-D `[T + maxNew]` result, and a 2-D prompt gives a 2-D `[B, T + maxNew]` result. The result includes the prompt, followed by the new tokens. Generation switches the model to eval mode for the run and restores the previous mode afterward.

Options in `opts`:

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `temperature` | number | `1` | Divide scores before sampling. Must be `> 0`. Lower means less random. |
| `topK` | integer | `nil` | Keep only the `k` best tokens. Must be `>= 1`; clamped to `vocab_size`. |
| `topP` | number | `nil` | Keep the smallest set of tokens with total probability at least `topP`. Must be in `(0, 1]`. With `topK`, it works inside the top-k set. |
| `rng` | function | `math.random` | Function that returns a number in `[0, 1)`. |
| `stopId` | integer | `nil` | Stop when this token is picked. Must be `>= 1`. |
| `useCache` | boolean | `false` | Use a KV cache while generating. |
| `rollingWindow` | integer | `nil` | Approximate sliding window in `[1, block_size - 1]`. Requires `useCache = true`. |
| `cacheFingerprint` | boolean | `false` | Add a freshness check to the internal cache. |
| `padId` | integer | `nil` | Strip leading and trailing padding from a ragged prompt batch. |

```text
NanoGPT:generate(idx: Tensor, maxNew: number, opts?) -> Tensor, {number}?
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 1, 2, 8)
local prompt = LewaTorch.tensor({ 1, 2 }, { 2 }, false, LewaTorch.Enums.DType.Int64)

local tokens = gpt:generate(prompt, 3, { temperature = 0.8, topK = 4 })
print(table.concat(tokens.shape, " ")) -- 5
```

:::tip[Tip]

- When you pass `stopId` or `padId`, the call returns two values: the sequence and a table of per-row lengths. Capture both if you need the lengths.

:::

:::warning[Gotchas]

- `maxNew` must be a non-negative integer. `0` returns the prompt unchanged.
- Unknown option names raise, for example `generate: unknown option 'topk' (allowed: temperature, topK, topP, rng, stopId, useCache, rollingWindow, cacheFingerprint, padId)`. Option names are case-sensitive.
- With `padId`, each row must contain at least one non-padding token. Otherwise the call raises `generate padId: row <b> has no real prompt token`.
- `padId` with `useCache = true` needs equal true prompt lengths across rows. An uneven batch raises `generate padId with useCache needs equal true prompt lengths across rows`.
- `rollingWindow` is approximate: retained keys carry position embeddings that restart at `1`, so output can differ from plain generation.
- `cacheFingerprint = true` costs extra time each step. Use it when you might change weights while reusing a cache.
- Prompt length may exceed `block_size` during generation; the model then uses a cropped window. `useCache` needs the prompt to fit in `block_size`.

:::

### NanoGPT:greedyTokens(idx, maxNew)

**Use case:** Generate the single most likely continuation at each step, with no randomness.

`greedyTokens` calls `generate` with `temperature = 1` and `topK = 1`. It accepts a 1-D or 2-D prompt, like `generate`.

```text
NanoGPT:greedyTokens(idx: Tensor, maxNew: number) -> Tensor
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 1, 2, 8)
local prompt = LewaTorch.tensor({ 1, 2 }, { 2 }, false, LewaTorch.Enums.DType.Int64)

local tokens = gpt:greedyTokens(prompt, 3)
print(table.concat(tokens.shape, " ")) -- 5
```

:::warning[Gotcha]

- It takes only `idx` and `maxNew`. It does not accept stop tokens, a temperature, or cache options.

:::

:::note[Note]

- For a fixed model, greedy output is repeatable.

:::

### NanoGPT:newKVCache(batch?, maxBytes?, opts?)

**Use case:** Allocate a KV cache so repeated forward passes or generation do not re-read old tokens.

`newKVCache` allocates one entry per live `GPTBlock`. Each entry has a key buffer and a value buffer with shape `[batch * n_head, block_size, head_dim]`. `head_dim` is `n_embd // n_head`.

```text
NanoGPT:newKVCache(batch?: number, maxBytes?: number, opts?: { fingerprint?: boolean, fingerprintPerTensor?: number }) -> KVCache
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 2, 2, 8)
local cache = gpt:newKVCache(1)

print(cache.len, #cache.layers, cache.batch)          -- 0 2 1
print(table.concat(cache.layers[1].k.shape, " "))     -- 2 8 4
```

:::warning[Gotchas]

- `batch` defaults to `1` and must be a positive integer.
- Allocation is eager and the cache counts against memory. The default limit is `1 GiB` (`1024 * 1024 * 1024` bytes). A larger request raises `newKVCache would need ... MB, over the ... MB limit; pass maxBytes to override`. Pass `maxBytes` to allow more.
- `opts.fingerprint = true` records `model:fingerprint()` in the cache. A later forward with changed weights raises `NanoGPT cache is stale: parameters or buffers changed since it was primed`.
- A cache works only with the model and batch size it was built for. Rebuild it after any architecture change, not only after loading new weights.

:::

:::note[Notes]

- `opts.fingerprintPerTensor` sets how many values per tensor the fingerprint samples. The default is `8`. More samples catch more weight changes and cost more time.
- The cache does not grow on its own. Its limit is `block_size` positions per layer.

:::

### NanoGPT:resetKVCache(cache)

**Use case:** Reuse a cache for a new sequence without allocating new buffers.

`resetKVCache` sets the cache length and each layer length back to `0`, and returns the same cache. The allocated buffers stay in place.

```text
NanoGPT:resetKVCache(cache: KVCache) -> KVCache
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 2, 2, 8)
local cache = gpt:newKVCache(1)
cache.len = 3
cache.layers[1].len = 3

cache = gpt:resetKVCache(cache)
print(cache.len, cache.layers[1].len) -- 0 0
```

:::warning[Gotchas]

- A value that is not a cache table with `layers` raises `resetKVCache expects a cache from newKVCache`.
- The fingerprint in a cache with `fingerprint = true` is not changed by `resetKVCache`. The next forward still checks it.
- Use one reset between separate sequences. It does not shrink memory.

:::

### NanoGPT:fingerprint(perTensor?)

**Use case:** Get a quick freshness check for model weights and buffers.

`fingerprint` adds up a bounded sample of every parameter and buffer from `model:state_dict()`. It returns one number. It is a heuristic, not a full hash: a small weight change could be missed.

```text
NanoGPT:fingerprint(perTensor?: number) -> number
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 1, 2, 8)
local first = gpt:fingerprint(16)

print(first == gpt:fingerprint(16)) -- true
```

:::warning[Gotcha]

- A fingerprint is not a security hash. Use `Pretrained.HashOf` when you need a full content hash.

:::

:::note[Notes]

- `perTensor` is the maximum number of values sampled from each tensor. The default is `8`.
- Same weights give the same number. Changing a sampled value changes the number.

:::

### NanoGPT:training_scheduler(optimizer, totalSteps)

**Use case:** Create a ready-made learning-rate schedule for training a NanoGPT model.

`training_scheduler` returns a `WarmupCosineLR` scheduler from `NN.Optimizers`. Warmup is `5%` of `totalSteps`, rounded to the nearest integer with a minimum of `1` and a maximum of `totalSteps`. The lowest rate (`eta_min`) is `10%` of the learning rate read from the optimizer at construction.

```text
NanoGPT:training_scheduler(optimizer, totalSteps: number) -> Scheduler
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 1, 2, 8)
local optimizer = LewaTorch.NN.Optimizers.SGD(gpt:parameters(), { lr = 0.1 })
local scheduler = gpt:training_scheduler(optimizer, 100)

print(type(scheduler.step) == "function") -- true
```

:::warning[Gotchas]

- `optimizer` must have a `get_lr` method. A missing method raises `NanoGPT:training_scheduler needs an optimizer with get_lr`.
- `totalSteps` must be a positive integer. Otherwise the call raises `NanoGPT:training_scheduler needs total_steps as a positive integer`.
- The schedule uses the learning rate that is set when you call `training_scheduler`. Set the optimizer learning rate first.

:::

:::note[Note]

- For `100` steps, warmup is `5` steps and `eta_min` is `10%` of the optimizer rate at construction.

:::

### NanoGPT:train_step(idx, targets, optimizer, scheduler)

**Use case:** Run one full training step for NanoGPT with the correct call order.

`train_step` runs these phases in order:

1. `optimizer:zero_grad()`
2. `forward(idx, targets)` to get the loss
3. `loss:backward()`
4. `optimizer:step()`
5. `scheduler:step()`

Then it returns the forward output table `{ logits, loss }`.

```text
NanoGPT:train_step(idx: Tensor, targets: Tensor, optimizer, scheduler) -> { logits: Tensor, loss: Tensor }
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 1, 2, 8)
local optimizer = LewaTorch.NN.Optimizers.SGD(gpt:parameters(), { lr = 0.1 })
local scheduler = gpt:training_scheduler(optimizer, 10)
local inputs = LewaTorch.tensor({ { 1, 2, 3 } }, { 1, 3 }, false, LewaTorch.Enums.DType.Int64)
local targets = LewaTorch.tensor({ { 2, 3, 4 } }, { 1, 3 }, false, LewaTorch.Enums.DType.Int64)

local out = gpt:train_step(inputs, targets, optimizer, scheduler)
print(table.concat(out.logits.shape, " ")) -- 1 3 16
print(out.loss ~= nil)                     -- true
```

:::tip[Tip]

- `training_scheduler` is the usual way to make the scheduler. Any table with a `step` method also works.

:::

:::warning[Gotchas]

- `optimizer` needs `zero_grad` and `step`. `scheduler` needs `step`. Missing methods raise clear errors.
- `targets` is required. The loss must exist after the forward pass.
- `train_step` does not clip gradients. For clipping, run the forward and backward passes yourself, call `clip_grad_norm_`, then call `optimizer:step()` and `scheduler:step()`.
- The step function does not switch the model to train mode. Call `gpt:train()` first when you train.

:::

### NanoGPT:evaluate(idx, targets)

**Use case:** Measure loss, token accuracy, and perplexity on one batch without recording gradients.

`evaluate` runs the forward pass with gradients off, computes loss, accuracy, and perplexity (`exp(loss)`), prints a one-line report, and returns a stats table. It puts the model in eval mode during the call and restores the previous mode after. Positions equal to `model.ignore_index` count as zero weight.

```text
NanoGPT:evaluate(idx: Tensor, targets: Tensor) -> { loss: number, accuracy: number, perplexity: number, report: string }
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 1, 2, 8)
local idx = LewaTorch.tensor({ { 1, 2, 3 } }, { 1, 3 }, false, LewaTorch.Enums.DType.Int64)
local targets = LewaTorch.tensor({ { 2, 3, 4 } }, { 1, 3 }, false, LewaTorch.Enums.DType.Int64)

local stats = gpt:evaluate(idx, targets)
print(stats.loss >= 0, stats.perplexity >= 1) -- true true
```

:::warning[Gotchas]

- `targets` is required. Omitting it raises `NanoGPT:evaluate needs targets`.
- If every target equals `model.ignore_index`, the call returns zero loss, zero accuracy, and predicts no positions. It does not raise for one batch.

:::

:::note[Notes]

- `evaluate` prints the report line itself.
- Mode changes are restored even if the evaluation raises.

:::

### NanoGPT:eval_epoch(loader)

**Use case:** Average loss and accuracy across many batches, such as a whole validation or test loader.

`eval_epoch` accepts a function that returns the next `{ inputs, targets }` batch (or `nil` at the end) or an object with a `batches()` method such as a `DataLoader`. It weights loss and accuracy by the number of non-ignored targets and prints one report line. It restores the previous training mode after the run.

```text
NanoGPT:eval_epoch(loader) -> { loss: number, accuracy: number, perplexity: number, batches: number, report: string }
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 1, 2, 8)
local sent = false
local function loader()
    if sent then
        return nil
    end
    sent = true
    return {
        inputs = LewaTorch.tensor({ { 1, 2 } }, { 1, 2 }, false, LewaTorch.Enums.DType.Int64),
        targets = LewaTorch.tensor({ { 2, 3 } }, { 1, 2 }, false, LewaTorch.Enums.DType.Int64),
    }
end

local stats = gpt:eval_epoch(loader)
print(stats.batches) -- 1
```

:::warning[Gotchas]

- A loader without `batches` raises `NanoGPT:eval_epoch needs a DataLoader or a batch-iterator function`.
- If no batch contains a non-ignored target, the call raises `NanoGPT:eval_epoch found no non-ignored targets`.
- Each batch must have `inputs` and `targets` fields.

:::

:::note[Note]

- `eval_epoch` prints the report line itself.

:::

### NanoGPT.ignore_index

**Use case:** Skip padding positions when a batch has sequences of different lengths.

`ignore_index` is a field on the model, not a function. Its default is `nil`, which means every target counts. Set it to a token ID that never appears as a real target. Cross-entropy then gives zero loss and zero gradient to positions whose target equals that ID. `evaluate` and `eval_epoch` also drop those positions from the accuracy weight.

```text
gpt.ignore_index: number? = nil
```

```lua
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local gpt = NanoGPT.new(16, 8, 1, 2, 8)
gpt.ignore_index = 0

print(gpt.ignore_index) -- 0
```

:::tip[Tip]

- `0` is outside the byte token range `1..256`, so it is a safe padding ID for byte models. In general, use an ID that is not a real target class.

:::

:::warning[Gotcha]

- Do not set `ignore_index` to a token ID you want the model to learn. That position would add no loss and no gradient.

:::

:::note[Note]

- `Bert` has no `ignore_index` field. This field applies to `NanoGPT` only.

:::

## Vision models

All vision models take a 4-D tensor with shape `[N, C, H, W]`. The channel count and image size must match the constructor values.

### SimpleCNN.new(in_chans, img_size, num_classes, hidden?)

**Use case:** Create a small image classifier for square images.

`SimpleCNN` runs two 3x3 convolutions with padding, a ReLU after each, two 2x2 max pools, then two linear layers. Two pools divide the image height and width by `4`.

```text
Models.Vision.SimpleCNN.new(in_chans: number, img_size: number, num_classes: number, hidden?: number) -> SimpleCNN
```

```lua
local SimpleCNN = LewaTorch.Models.Vision.SimpleCNN
local model = SimpleCNN.new(1, 16, 4)

print(model.in_chans, model.img_size, model.num_classes) -- 1 16 4
```

:::warning[Gotcha]

- `img_size` must be at least `4` and a multiple of `4`. Otherwise it raises `SimpleCNN img_size must be a multiple of 4`.

:::

:::note[Notes]

- `hidden` is the width of the first linear layer. The default is `64`.
- The first convolution always has `8` output channels and the second has `16`. These channel counts are fixed.

:::

### SimpleCNN:forward(input)

**Use case:** Classify a batch of square images.

`forward` returns a score tensor with shape `[N, num_classes]`. Each row holds the scores for one image.

```text
SimpleCNN:forward(input: Tensor) -> Tensor
```

```lua
local SimpleCNN = LewaTorch.Models.Vision.SimpleCNN
local model = SimpleCNN.new(1, 16, 4)
local images = LewaTorch.zeros({ 2, 1, 16, 16 })

local logits = model:forward(images)
print(table.concat(logits.shape, " ")) -- 2 4
```

:::warning[Gotchas]

- The input must be 4-D `[N, C, H, W]`, or it raises `SimpleCNN needs 4D [B,C,H,W] input`.
- The channel count must match `in_chans`. The height and width must both match `img_size`. Wrong sizes raise `SimpleCNN channel mismatch` or `SimpleCNN image size mismatch`.
- The output holds raw scores, not probabilities. Apply `softmax` if you need probabilities.

:::

### ConvAutoencoder.new(in_chans, img_size, width1?, width2?)

**Use case:** Create a model that compresses an image and rebuilds it, for tasks such as denoising or compression practice.

`ConvAutoencoder` has a stride-2 convolution encoder that reduces height and width to one quarter, and a transpose-convolution decoder that restores the original size. It learns without labels: the input is also the target.

```text
Models.Vision.ConvAutoencoder.new(in_chans: number, img_size: number, width1?: number, width2?: number) -> ConvAutoencoder
```

```lua
local ConvAutoencoder = LewaTorch.Models.Vision.ConvAutoencoder
local model = ConvAutoencoder.new(1, 16)

print(model.in_chans, model.img_size, model.width1, model.width2) -- 1 16 8 16
```

:::warning[Gotchas]

- `img_size` must be at least `4` and a multiple of `4`. Otherwise it raises `ConvAutoencoder img_size must be a multiple of 4`.
- `width1` defaults to `8` and `width2` defaults to `16`. Both are channel counts and must be positive integers.

:::

:::note[Note]

- The decoder uses `dec*_weight` and `dec*_bias` parameters instead of `ConvTranspose2d` modules.

:::

### ConvAutoencoder:forward(input)

**Use case:** Rebuild a batch of images and get the reconstruction loss at the same time.

`forward` returns `{ recon, loss }`. `recon` has the same shape as the input. `loss` is the mean squared error between `recon` and the input.

```text
ConvAutoencoder:forward(input: Tensor) -> { recon: Tensor, loss: Tensor }
```

```lua
local ConvAutoencoder = LewaTorch.Models.Vision.ConvAutoencoder
local model = ConvAutoencoder.new(1, 16)
local images = LewaTorch.zeros({ 1, 1, 16, 16 })

local out = model:forward(images)
print(table.concat(out.recon.shape, " ")) -- 1 1 16 16
print(out.loss:item() >= 0)               -- true
```

:::tip[Tip]

- Call `out.loss:backward()` to train on the reconstruction error. `out.recon` is for looking at the rebuilt image.

:::

:::warning[Gotcha]

- The input must be 4-D and match `in_chans` and `img_size`. Wrong values raise `ConvAutoencoder needs 4D [B,C,H,W] input`, `ConvAutoencoder channel mismatch`, or `ConvAutoencoder image size mismatch`.

:::

:::note[Note]

- You do not pass targets. The loss compares `recon` with `input`.

:::

### ViT.new(img_size, patch_size, in_chans, num_classes, embed_dim, depth, nhead, mlp_dim?, dropout?)

**Use case:** Create a vision transformer, which splits an image into patches and runs attention over the patches.

`ViT` makes non-overlapping patches with a strided convolution, adds a learnable class token and a position embedding, runs transformer encoder blocks with GELU, and puts the class-token output through a linear head.

```text
Models.Vision.ViT.new(img_size, patch_size, in_chans, num_classes, embed_dim, depth, nhead, mlp_dim?, dropout?) -> ViT
```

```lua
local ViT = LewaTorch.Models.Vision.ViT
local model = ViT.new(8, 4, 1, 4, 8, 1, 2)

print(model.num_patches, model.embed_dim) -- 4 8
```

:::warning[Gotchas]

- All numeric arguments must be positive integers.
- `img_size` must divide evenly by `patch_size`. Otherwise it raises `ViT img_size must be divisible by patch_size`.
- `embed_dim` must divide evenly by `nhead`. Otherwise it raises `ViT embed_dim must split evenly across nhead`.
- `mlp_dim` defaults to `4 * embed_dim`. `dropout` defaults to `0` and must be in `[0, 1)`.

:::

:::note[Note]

- `num_patches` on the model is `(img_size // patch_size) ^ 2`. The position embedding covers `num_patches + 1` positions because of the class token.

:::

### ViT:forward(input)

**Use case:** Classify a batch of images with the vision transformer.

`forward` returns a score tensor with shape `[N, num_classes]`, one row per image.

```text
ViT:forward(input: Tensor) -> Tensor
```

```lua
local ViT = LewaTorch.Models.Vision.ViT
local model = ViT.new(8, 4, 1, 4, 8, 1, 2)
local images = LewaTorch.zeros({ 2, 1, 8, 8 })

local logits = model:forward(images)
print(table.concat(logits.shape, " ")) -- 2 4
```

:::warning[Gotchas]

- A non-tensor argument raises `ViT: input must be a Tensor, got <type>`. A wrong rank raises `ViT needs 4D [B,C,H,W] input, got ndim <n>`.
- The channel count, height, and width must match the constructor. Wrong values raise `ViT channel mismatch` or `ViT image size mismatch`.
- The output holds raw scores. Apply `softmax` if you need probabilities.

:::

## Zoo presets

`LewaTorch.Models.Zoo` gives size presets for the six model families. A preset is a plain table of constructor arguments. Sizes are `"500K"`, `"1M"`, `"3M"`, `"5M"`, and `"10M"`. Each family-size pair has a pack name in the form `family-toy-size`.

### Zoo.Sizes

**Use case:** Loop over every supported size preset.

`Zoo.Sizes` is an array of size names.

```text
Models.Zoo.Sizes -> { "500K", "1M", "3M", "5M", "10M" }
```

```lua
local Zoo = LewaTorch.Models.Zoo
print(table.concat(Zoo.Sizes, ", ")) -- 500K, 1M, 3M, 5M, 10M
```

:::warning[Gotcha]

- The table is shared. Do not change it. Copy it if you need to edit the list.

:::

### Zoo.Kinds()

**Use case:** See which model families have presets.

`Kinds` returns a new array of family names: `nanogpt`, `bert`, `lstmlm`, `vit`, `simplecnn`, and `convae`.

```text
Models.Zoo.Kinds() -> {string}
```

```lua
local Zoo = LewaTorch.Models.Zoo
print(table.concat(Zoo.Kinds(), ", ")) -- nanogpt, bert, lstmlm, vit, simplecnn, convae
```

:::warning[Gotcha]

- The list uses `simplecnn`, not the alias `cnn`. Lookup functions accept `"cnn"` and map it to `"simplecnn"`, but `Kinds` and `AllNames` return `simplecnn`.

:::

:::note[Note]

- `AllNames` always has `6 * 5 = 30` entries.

:::

### Zoo.Get(kind, size)

**Use case:** Get the constructor settings for one model family and size.

`Get` returns a fresh copy of the preset table. Pass the fields to the matching model constructor.

```text
Models.Zoo.Get(kind: string, size: string) -> Preset
```

```lua
local Zoo = LewaTorch.Models.Zoo
local cfg = Zoo.Get("nanogpt", "500K")

print(cfg.vocab_size, cfg.block_size, cfg.n_layer, cfg.n_embd) -- 256 256 2 128
```

:::warning[Gotcha]

- An unknown family raises `Zoo.Get: unknown model family '<kind>'`. An unknown size raises `Zoo.Get: unknown size '<size>' for <family>`.

:::

:::note[Notes]

- `kind = "cnn"` is accepted and maps to `simplecnn`.
- `Get` returns a copy. Changing the copy does not change later calls.
- Language presets use a byte vocabulary: `vocab_size = 256` for NanoGPT and LSTM, and `257` for BERT so `MaskId` fits.
- Vision presets use `32x32` single-channel images and `10` classes. ViT presets use `4x4` patches, so `32 / 4 = 8` gives `64` patches plus the class token.

:::

### Zoo.PackName(kind, size)

**Use case:** Get the pack name for a preset so you can load saved weights.

`PackName` returns a string in the form `<family>-toy-<size>`. The alias `cnn` becomes `simplecnn`.

```text
Models.Zoo.PackName(kind: string, size: string) -> string
```

```lua
local Zoo = LewaTorch.Models.Zoo
print(Zoo.PackName("cnn", "1M"))     -- simplecnn-toy-1M
print(Zoo.PackName("nanogpt", "500K")) -- nanogpt-toy-500K
```

:::warning[Gotchas]

- An unknown family raises `Zoo.PackName: unknown model family '<kind>'`. An unknown size raises `Zoo.PackName: unknown size '<size>' for <family>`.
- A pack name is not proof that the pack exists. `Models.Pretrained.List()` returns the names that can be loaded.

:::

### Zoo.AllNames()

**Use case:** List every preset pack name in one call.

`AllNames` returns all `30` names, family by family in `Zoo.Kinds()` order and size by size in `Zoo.Sizes` order.

```text
Models.Zoo.AllNames() -> {string}
```

```lua
local Zoo = LewaTorch.Models.Zoo
local names = Zoo.AllNames()
print(#names, names[1], names[30]) -- 30 nanogpt-toy-500K convae-toy-10M
```

:::note[Notes]

- `AllNames` is not the same as `Models.Pretrained.List()`. `AllNames` lists the 30 preset names in `Zoo`. `Pretrained.List()` lists the pack modules that exist in the folder plus registered packs.
- Six toy packs ship with the library, one per family, for example `nanogpt-toy` and `cnn-toy`.

:::

### Zoo.ParamCount(kind, cfg)

**Use case:** Count the parameters of a preset or any config table before you build the model.

`ParamCount` computes the exact parameter count for a `kind` and a config table in the preset format. It checks the formula that matches the model constructors.

```text
Models.Zoo.ParamCount(kind: string, cfg: Preset) -> number
```

```lua
local Zoo = LewaTorch.Models.Zoo
local cfg = Zoo.Get("nanogpt", "500K")
print(Zoo.ParamCount("nanogpt", cfg) > 400000) -- true
```

:::warning[Gotchas]

- An unknown family raises `Zoo.ParamCount: unknown model family '<kind>'`.
- The count is a formula over `cfg`. Missing required fields can cause a nil arithmetic error. Start from `Zoo.Get` and edit the copy.

:::

:::note[Notes]

- The `cnn` alias works here too.
- The count depends on weight tying. For BERT and NanoGPT, the head is tied to the token embedding, so its weight is not counted twice. For LSTM, the head is counted only when `n_embd` is not equal to `n_hidden`.

:::

## Pretrained packs

`LewaTorch.Models.Pretrained` loads model weights from pack tables. Packs are stored as `ModuleScript` children of `Models.PretrainedPacks` (the default folder), or registered in memory.

A `PackSpec` is a table with these fields:

| Field | Type | Purpose |
| --- | --- | --- |
| `kind` | string | Model family: `nanogpt`, `bert`, `lstmlm`, `vit`, `simplecnn`, or `convae`. |
| `config` | table | Constructor settings for the model. |
| `hash` | string | Hash of the weights. |
| `weights` | table? | Direct weight data `{ [name] = { shape, data } }`. Used by plain packs. |
| `description` | string? | Short text that describes the pack. |
| `quant` | string? | Quantization format for compact packs (`"int8rows"`). |
| `tensors` | table? | Tensor list for compact packs. |
| `chunks` | table? | Base64 payload pieces for compact packs. |

A pack is either a plain pack with `weights` or a compact pack with `quant`, `tensors`, and `chunks`.

Six toy packs ship in the default folder. They are small demo packs, not trained models:

| Pack name | Kind | Config summary |
| --- | --- | --- |
| `bert-toy` | `bert` | vocab `16`, block `8`, `1` layer, `2` heads, `8` wide. |
| `cnn-toy` | `simplecnn` | `8x8` image, `1` channel, `4` classes, hidden `16`. |
| `convae-toy` | `convae` | `8x8` image, `1` channel, default widths. |
| `lstmlm-toy` | `lstmlm` | vocab `16`, embedding `8`, hidden `8`, `1` layer. |
| `nanogpt-toy` | `nanogpt` | vocab `16`, block `8`, `1` layer, `2` heads, `8` wide. |
| `vit-toy` | `vit` | `8x8` image, patch `4`, `1` channel, `4` classes, depth `1`. |

### Pretrained.HashStateDict(named)

**Use case:** Compute the content hash that packs use to detect changed weights.

`HashStateDict` takes a table that maps names to tensors. It sorts the names, writes each name, shape, and value, and hashes the text with FNV-1a. The result starts with `fnv1a:`.

```text
Models.Pretrained.HashStateDict(named: {[string]: Tensor}) -> string
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
local named = { w = LewaTorch.tensor({ 1, 2 }) }

print(string.sub(Pretrained.HashStateDict(named), 1, 6)) -- fnv1a:
```

:::warning[Gotchas]

- Every tensor must be `Float32`. Another dtype raises `Pretrained hash needs F32 params, '<name>' is <dtype>`.
- Values are formatted with `%.9g`, so tiny changes below that precision can hash the same.

:::

:::note[Note]

- Names are hashed in sorted order, so table order does not matter.

:::

### Pretrained.HashOf(model)

**Use case:** Compute a pack hash for all weights and buffers of a model.

`HashOf` calls `HashStateDict` on `model:state_dict()`.

```text
Models.Pretrained.HashOf(model: Module) -> string
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
local model = LewaTorch.Models.Vision.SimpleCNN.new(1, 8, 4)

print(string.sub(Pretrained.HashOf(model), 1, 6)) -- fnv1a:
```

:::warning[Gotcha]

- The model state must be all `Float32`.

:::

:::note[Note]

- The hash changes when any saved weight or buffer changes. New random weights give a new hash.

:::

### Pretrained.Verify(model, expectedHash)

**Use case:** Check whether a model still matches a known hash.

`Verify` returns `true` when `Pretrained.HashOf(model) == expectedHash`, and `false` otherwise.

```text
Models.Pretrained.Verify(model: Module, expectedHash: string) -> boolean
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
local model = LewaTorch.Models.Vision.SimpleCNN.new(1, 8, 4)
local hash = Pretrained.HashOf(model)

print(Pretrained.Verify(model, hash)) -- true
```

:::note[Notes]

- `Verify` returns a boolean. `Load` raises an error on a mismatch instead.
- A different string, including one with the wrong case, returns `false`.

:::

### Pretrained.SaveSpec(model, kind, config, description?)

**Use case:** Copy a model's weights and settings into a new pack spec that you can register or save.

`SaveSpec` reads `model:state_dict()`, stores every tensor as a shape and a flat value list, hashes the state, and returns a `PackSpec` with empty `hash` filled after hashing.

```text
Models.Pretrained.SaveSpec(model: Module, kind: string, config: {[string]: number}, description?: string) -> PackSpec
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
local model = LewaTorch.Models.Vision.SimpleCNN.new(1, 8, 4)
local spec = Pretrained.SaveSpec(model, "simplecnn", {
    in_chans = 1,
    img_size = 8,
    num_classes = 4,
    hidden = 64,
}, "My CNN")

print(spec.kind, spec.description, spec.weights ~= nil) -- simplecnn My CNN true
```

:::warning[Gotchas]

- `kind` must be one of the six families. Another name raises `Pretrained: unknown kind '<kind>'`.
- All state tensors must be `Float32`. Another dtype raises `Pretrained packs are F32-only, '<name>' is <dtype>`.
- `config` must match the constructor arguments of `kind` closely enough for `Load` to rebuild the same model. Include every field the constructor needs, such as `hidden` for `SimpleCNN`.

:::

:::note[Note]

- The spec holds direct `weights` data, not a quantized payload.

:::

### Pretrained.Load(name)

**Use case:** Build a model and fill it with saved weights from a pack.

`Load` finds the pack, checks its fields, builds a fresh model with random starting values skipped, fills every tensor from the pack, and checks every name, shape, and the final hash. It returns the new model. Each call returns a new model instance.

```text
Models.Pretrained.Load(name: string) -> Module
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
local model = Pretrained.Load("cnn-toy")

print(model.img_size, model.num_classes) -- 8 4
```

:::warning[Gotchas]

- An unknown name raises `Pretrained: unknown pack '<name>'`.
- A pack with no `weights` and no `chunks`/`tensors` raises `Pretrained: pack '<name>' needs weights or quantized chunks/tensors`.
- A changed weight data set, unknown key, or shape mismatch raises an error, for example `Pretrained: hash mismatch for '<name>' (pack tampered?)` or `Pretrained: shape mismatch on '<key>'`.
- Compact packs decode in bulk. They support only `quant = "int8rows"` and `Float32` models.

:::

:::note[Note]

- `Load` reads from registered packs first, then the active folder.

:::

### Pretrained.Spec(name)

**Use case:** Inspect a pack's kind, config, description, and weights without building the model.

`Spec` returns the validated `PackSpec` for a pack. The result is cached, so later calls for the same name are fast.

```text
Models.Pretrained.Spec(name: string) -> PackSpec
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
local spec = Pretrained.Spec("nanogpt-toy")

print(spec.kind, spec.config.vocab_size) -- nanogpt 16
```

:::warning[Gotchas]

- An unknown name raises `Pretrained: unknown pack '<name>'`.
- Do not edit the returned table. It is the cached spec, and edits can break later loads.
- A pack that is missing `kind`, `config`, or `hash` raises `Pretrained: pack '<name>' missing kind/config/hash`.

:::

### Pretrained.List()

**Use case:** See which packs can be loaded right now.

`List` returns a sorted array of names. It includes every `ModuleScript` child of the active folder and every name in the in-memory registry.

```text
Models.Pretrained.List() -> {string}
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
print(table.concat(Pretrained.List(), ", ")) -- bert-toy, cnn-toy, convae-toy, lstmlm-toy, nanogpt-toy, vit-toy
```

:::note[Notes]

- The result is sorted alphabetically.
- Registered custom packs appear in the list too.
- The list shows folder children whether or not their pack table is valid. A bad pack fails later, in `Spec` or `Load`.

:::

### Pretrained.Register(name, spec)

**Use case:** Add a pack that you built in memory so you can load it by name.

`Register` stores `spec` under `name` and clears any cached spec for that name. Later `Load(name)` builds the model from `spec.kind` and `spec.config` and fills it from the pack.

```text
Models.Pretrained.Register(name: string, spec: PackSpec) -> ()
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
local model = LewaTorch.Models.Vision.SimpleCNN.new(1, 8, 4)
local spec = Pretrained.SaveSpec(model, "simplecnn", {
    in_chans = 1,
    img_size = 8,
    num_classes = 4,
    hidden = 64,
})
Pretrained.Register("my-cnn", spec)

print(Pretrained.Spec("my-cnn").kind) -- simplecnn
```

:::tip[Tip]

- The registration lives in memory for the session only. Call `Pretrained.Unregister("my-cnn")` when you are done.

:::

:::warning[Gotchas]

- `name` must be a non-empty string. Otherwise it raises `Pretrained: bad pack name`.
- The spec must have `kind`, `config`, `hash`, and either `weights` or `chunks` and `tensors`. A bad spec fails in `Register`.
- Registering the same name again replaces the old spec.

:::

### Pretrained.Unregister(name)

**Use case:** Remove a pack that you registered in memory.

`Unregister` drops the registered pack and its cached spec. Packs in the folder are not touched.

```text
Models.Pretrained.Unregister(name: string) -> ()
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
local model = LewaTorch.Models.Vision.SimpleCNN.new(1, 8, 4)
local spec = Pretrained.SaveSpec(model, "simplecnn", {
    in_chans = 1,
    img_size = 8,
    num_classes = 4,
    hidden = 64,
})
Pretrained.Register("my-cnn", spec)
Pretrained.Unregister("my-cnn")

print(table.find(Pretrained.List(), "my-cnn") == nil) -- true
```

:::warning[Gotcha]

- After `Unregister`, `Load(name)` fails with `Pretrained: unknown pack '<name>'` unless the folder has a pack with that name.

:::

:::note[Notes]

- Removing a name that is not registered does nothing and does not raise.
- Models you already loaded stay valid. `Unregister` affects only later lookups.

:::

### Pretrained.SetPretrainedFolder(folder?)

**Use case:** Load packs from a different `Folder` of pack `ModuleScript`s.

`SetPretrainedFolder` sets the active folder and clears the spec cache. Pass `nil` to go back to the default `Models.PretrainedPacks` folder. Registered packs stay registered.

```text
Models.Pretrained.SetPretrainedFolder(folder: Instance?) -> ()
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
local folder = Instance.new("Folder")
Pretrained.SetPretrainedFolder(folder)
print(#Pretrained.List()) -- 0
Pretrained.SetPretrainedFolder(nil)
```

:::warning[Gotchas]

- `folder` must be an `Instance` or `nil`. Another type raises `Pretrained: folder must be an Instance`.
- While a custom folder is active, the built-in toy packs are not found. Call `SetPretrainedFolder(nil)` to restore them.
- The folder must have child `ModuleScript`s that return valid pack tables.

:::

:::note[Note]

- The spec cache is cleared. The next lookup reads the pack table again.

:::

### Pretrained.Clear()

**Use case:** Drop cached pack specs so the next lookup reads the pack tables again.

`Clear` empties the spec cache only. Registered packs and folder packs stay in place.

```text
Models.Pretrained.Clear() -> ()
```

```lua
local Pretrained = LewaTorch.Models.Pretrained
local first = Pretrained.Load("cnn-toy")
Pretrained.Clear()
local second = Pretrained.Load("cnn-toy")

print(first.img_size, second.img_size) -- 8 8
```

:::warning[Gotcha]

- `Clear` does not unregister packs and does not delete weights.

:::

:::note[Notes]

- The next `Spec` or `Load` reads the pack table from the active folder or registry again.
- Every `Load` already builds a new model. `Clear` does not change that.

:::

## Combine the methods

The examples in this section mix methods from the page. The sections above showed each method by itself.

### Recipe: tokenize text, run NanoGPT, and read the loss

```lua
local tokenizer = LewaTorch.Models.ByteTokenizer
local NanoGPT = LewaTorch.Models.Language.NanoGPT

LewaTorch.seed(42)
local gpt = NanoGPT.new(256, 16, 1, 2, 16)
local ids = tokenizer.Encode("lewa")
local inputs = ids:narrow(2, 1, ids.shape[2] - 1)
local targets = ids:narrow(2, 2, ids.shape[2] - 1)

local out = gpt:forward(inputs, targets)
print(table.concat(out.logits.shape, " ")) -- 1 3 256
print(out.loss ~= nil)                     -- true
```

### Recipe: generate text with a KV cache

```lua
local tokenizer = LewaTorch.Models.ByteTokenizer
local NanoGPT = LewaTorch.Models.Language.NanoGPT

LewaTorch.seed(42)
local gpt = NanoGPT.new(256, 16, 1, 2, 16)
local prompt = tokenizer.Encode("The ")
local tokens = gpt:generate(prompt, 4, {
    temperature = 0.8,
    topK = 8,
    useCache = true,
})

print(table.concat(prompt.shape, " ")) -- 1 4
print(table.concat(tokens.shape, " ")) -- 1 8
print(tokenizer.Decode(tokens))
```

### Recipe: train a tiny NanoGPT for a few steps

```lua
local tokenizer = LewaTorch.Models.ByteTokenizer
local NanoGPT = LewaTorch.Models.Language.NanoGPT
local Optimizers = LewaTorch.NN.Optimizers

LewaTorch.seed(42)
local gpt = NanoGPT.new(256, 16, 1, 2, 16)
local optimizer = Optimizers.AdamW(gpt:parameters(), { lr = 1e-3 })
local scheduler = gpt:training_scheduler(optimizer, 5)

local ids = tokenizer.Encode("hello world")
local inputs = ids:narrow(2, 1, ids.shape[2] - 1)
local targets = ids:narrow(2, 2, ids.shape[2] - 1)
gpt:train()

for step = 1, 5 do
    local out = gpt:train_step(inputs, targets, optimizer, scheduler)
    if step == 1 or step == 5 then
        print("step", step, "loss", out.loss:item())
    end
end
```

### Recipe: run a vision model and check its input shape

```lua
local Vision = LewaTorch.Models.Vision

local cnn = Vision.SimpleCNN.new(1, 32, 10)
local images = LewaTorch.randn({ 4, 1, 32, 32 })
local logits = cnn(images)

print(table.concat(images.shape, " ")) -- 4 1 32 32
print(table.concat(logits.shape, " ")) -- 4 10
```

### Recipe: save a model as a pack and load it again

```lua
local Vision = LewaTorch.Models.Vision
local Pretrained = LewaTorch.Models.Pretrained

local model = Vision.SimpleCNN.new(1, 8, 4)
local spec = Pretrained.SaveSpec(model, "simplecnn", {
    in_chans = 1,
    img_size = 8,
    num_classes = 4,
    hidden = 64,
}, "Demo CNN")

Pretrained.Register("demo-cnn", spec)
local loaded = Pretrained.Load("demo-cnn")
print(Pretrained.Verify(loaded, spec.hash)) -- true
Pretrained.Unregister("demo-cnn")
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ByteTokenizer.Encode expects a string` | Input is not a string. | Pass a Lua string. |
| `ByteTokenizer.Encode needs at least one byte` | The string is empty. | Provide at least one character. |
| `ByteTokenizer.Decode expects [1, T] or [T] tokens` | Input has rank 3, or a 2-D input has batch size not equal to `1`. | Pass `{T}` or `{1, T}`. |
| `Bert needs 2D [B,T] idx` | Input is 1-D. | Wrap the token row in a batch: shape `{1, T}`. |
| `Bert sequence length exceeds block_size` | `T` is larger than `block_size`. | Shorten the sequence or build a model with a larger `block_size`. |
| `LstmLm needs 2D [B,T] idx` | A 1-D prompt was passed to `forward` or `generate`. | Use shape `{1, T}`. |
| `NanoGPT sequence length exceeds block_size` | `T`, or `cache.len + T`, is larger than `block_size`. | Shorten the input or reset the cache. |
| `NanoGPT cache belongs to a different model` | Cache came from another model instance. | Call `newKVCache` on the model that runs the forward pass. |
| `NanoGPT cache is stale: ...` | Weights changed after a fingerprinted cache was built. | Call `resetKVCache`, rebuild the cache, or leave out `fingerprint = true`. |
| `generate: unknown option 'topk'` | Wrong option case or spelling. | Use `topK`, `topP`, `stopId`, `useCache`, and the other exact names. |
| `generate padId: row <b> has no real prompt token` | A prompt row contains only `padId` values. | Give every row at least one real token. |
| `newKVCache would need ... MB, over the ... MB limit` | The requested cache is larger than 1 GiB. | Pass a bigger `maxBytes`, use a smaller batch, or use a smaller `block_size`. |
| `Bert:evaluate needs targets` | Targets were omitted. | Pass a target tensor with shape `[B, T]`. |
| `Bert:eval_epoch found no targets` | The loader yielded no batches. | Check the loader returns batches before it returns `nil`. |
| `NanoGPT:eval_epoch found no non-ignored targets` | Every target equals `ignore_index`. | Pass real target IDs, or do not set `ignore_index` to a real class ID. |
| `SimpleCNN img_size must be a multiple of 4` | Image size is not divisible by 4. | Choose an image size that is a multiple of 4. |
| `ConvAutoencoder img_size must be a multiple of 4` | Image size is not divisible by 4. | Choose an image size that is a multiple of 4. |
| `ViT img_size must be divisible by patch_size` | Patches do not tile the image. | Change `img_size` or `patch_size`. |
| `SimpleCNN image size mismatch` | Input size differs from the constructor `img_size`. | Use images that match the model, or build a model for that size. |
| `Pretrained: unknown pack '<name>'` | The name is not in the folder or registry. | Check `Pretrained.List()` and the spelling. |
| `Pretrained: hash mismatch for '<name>' (pack tampered?)` | Pack weights and hash do not match. | Rebuild the pack with `SaveSpec`, or fix the pack data. |
| `Pretrained: pack '<name>' needs weights or quantized chunks/tensors` | Pack has neither plain weights nor quantized data. | Add `weights`, or add `chunks` and `tensors` with `quant`. |

## Next steps

- [Modules](./modules.md): the base module behavior that every model inherits.
- [Layer classes](./modules-layers.md) and [convolution and sequence layers](./modules-conv-sequence.md): the building blocks inside these models.
- [Data](./data.md): make batches for language and vision training.
- [Optimizers](./optimizers.md): update model parameters and schedule the learning rate.
- [I/O and Serialization](./io.md): save and load model state.
- [Reference](./reference.md): model signatures and `PackSpec` fields.
