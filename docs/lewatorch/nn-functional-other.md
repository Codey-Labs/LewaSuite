---
description: "Use the remaining stateless NN.Functional helpers: attention, dropout, matrix and vector math, random fills, and sequence padding and packing."
---

# Functional Operations: Attention, Dropout, Matrix, Random, and Sequence Helpers

`LewaTorch.NN.Functional` holds stateless functions. A stateless function has no saved state between calls. You give it inputs, and it returns a new tensor. This page covers the `NN.Functional` helpers that are not activations, normalization, losses, linear or embedding lookups, convolution or pooling, or vision helpers.

Read [Neural Network Functions](./nn.md) first if terms such as tensor, shape, or dimension are new to you.

:::info[Script setup]

Every example on this page assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

Each example also sets `local F = LewaTorch.NN.Functional`. Inputs are made with plain table literals in `LewaTorch.tensor({ ... })`. Results are shown with fields such as `.shape` or display helpers such as `to_table()` and `item()`.

:::note[Coverage note]

These sibling pages document the other `NN.Functional` functions:

- [Activations](./nn-activations.md): `relu`, `gelu`, `softmax`, `softmin`, `threshold`, and the other pointwise and gated activations.
- [Normalization](./nn-normalization.md): `layer_norm`, `batch_norm`, `normalize`, and the other normalization functions.
- [Losses](./nn-losses.md): `cross_entropy`, `mse_loss`, and the other loss functions.
- [Linear, convolution, pooling, and padding](./nn-functional-conv-pool.md): `linear`, `bilinear`, `embedding`, `embedding_bag`, `conv1d`, `max_pool2d`, `pad`, and the pooling and padding families.
- [Vision helpers](./nn-functional-vision.md): `interpolate`, `grid_sample`, `pixel_shuffle`, `unfold`, and related functions.

:::

## Label helpers

The linear and embedding lookup functions (`linear`, `bilinear`, `embedding`, and `embedding_bag`) are documented with the other layer-style operations on [Linear, convolution, pooling, and padding](./nn-functional-conv-pool.md).

### one_hot(indices, numClasses)

**Use case:** Turn class numbers into a grid of zeros and ones for tasks with a fixed number of classes.

`indices` is a tensor of class numbers. Labels are 1-based, so the valid range is `1` to `numClasses`. The output adds one new last dimension of size `numClasses`. At each position, the result has `1` at the label and `0` everywhere else. The output keeps the dtype of `indices`.

```text
Functional.one_hot(indices: Tensor, numClasses: number) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local D = LewaTorch.Enums.DType
local labels = LewaTorch.tensor({ 1, 3 }, { 2 }, nil, D.Int64)
local out = F.one_hot(labels, 3)
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 1 0 0 0 0 1
```

:::warning[Gotchas]

- The label `0` raises `one_hot: label 0 out of range 1..<numClasses>`. The API is 1-based.
- `numClasses` must be a positive whole number.
- The result keeps the integer dtype of the labels. Cast it to a float dtype before an operation that mixes it with floating weights.

:::

## Attention helpers

### scaled_dot_product_attention(query, key, value, attnMask?, dropoutP?, isCausal?)

**Use case:** Let a set of query vectors look at key vectors and average the value vectors.

This is the core step of an attention layer. Use 2-D inputs: `query` has shape `{L, E}`, `key` has shape `{S, E}`, and `value` has shape `{S, Ev}`. The function multiplies `query` by the transpose of `key` and divides by the square root of `E`. Then it applies `softmax` to each row, applies dropout when `dropoutP` is above `0`, and multiplies by `value`. The result has shape `{L, Ev}`. `attnMask` is an optional tensor added to the scores before softmax. `isCausal = true` hides positions to the right of the current position, so a position can only see itself and earlier positions. `dropoutP` defaults to `0` and `isCausal` defaults to `false`.

```text
Functional.scaled_dot_product_attention(query: Tensor, key: Tensor, value: Tensor,
    attnMask: Tensor?, dropoutP: number?, isCausal: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local query = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local key = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local value = LewaTorch.tensor({ { 10, 20 }, { 30, 40 } })
local out = F.scaled_dot_product_attention(query, key, value, nil, 0, true)
print(table.concat(out.shape, " ")) -- 2 2
```

:::tip[Tip]

- Use `Modules.MultiheadAttention` when you want stored projection weights and a cache.

:::

:::warning[Gotchas]

- Use 2-D inputs in this release. The inner matrix multiply steps currently handle only 2-D operands.
- There is no separate causal mask argument. Set `isCausal = true` instead.
- `attnMask` is added to the scores, so it must have a shape that broadcasts to `{L, S}`. Use large negative numbers such as `-1e30` to hide positions.
- When `dropoutP` is greater than `0`, dropout runs in training mode. Set `dropoutP` to `0` in evaluation.

:::

:::note[Note]

- The scale factor is `1 / sqrt(E)`, where `E` is the last dimension of `key`.

:::

### multi_head_attention(query, key, value, numHeads, inProjectionWeight?, inProjectionBias?, outProjectionWeight?, outProjectionBias?, dropout?, training?)

**Use case:** Run several attention heads side by side and join their results.

The inputs must be 2-D tensors with shape `{L, E}`. `numHeads` must divide `E` with no remainder. The feature dimension `E` is split into `numHeads` parts of size `E / numHeads`. Each head runs scaled dot-product attention with no mask and no causal rule. The head results are placed back side by side, which gives a tensor with shape `{L, E}`.

Optional projections make this the full attention block. `inProjectionWeight` has shape `{3E, E}`. The first `E` rows project the query, the next `E` rows project the key, and the last `E` rows project the value. `inProjectionBias` has `3E` values. `outProjectionWeight` has shape `{E, out_features}` and `outProjectionBias` has `out_features` values. Most models set `out_features` to `E`.

```text
Functional.multi_head_attention(query: Tensor, key: Tensor, value: Tensor,
    numHeads: number, inProjectionWeight: Tensor?, inProjectionBias: Tensor?,
    outProjectionWeight: Tensor?, outProjectionBias: Tensor?, dropout: number?,
    training: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local query = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local key = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local value = LewaTorch.tensor({ { 10, 20 }, { 30, 40 } })
local out = F.multi_head_attention(query, key, value, 1)
print(table.concat(out.shape, " ")) -- 2 2
```

:::warning[Gotchas]

- All three inputs must be 2-D. A higher rank raises `multi_head_attention needs 2D [L,E] inputs`.
- `query`, `key`, and `value` must have the same feature size `E`, and `E` must divide by `numHeads`.
- `inProjectionWeight` has shape `{3E, E}`, not `{E, 3E}`. The bias has `3E` values.
- The `training` argument is accepted but is not forwarded to the dropout step. When `dropout` is greater than `0`, dropout runs even if `training` is `false`. Pass `nil` or `0` for `dropout` during evaluation.
- This function has no causal mask option. Use `scaled_dot_product_attention` with `isCausal = true` for causal attention.

:::

### alibi(attentionScores, slopes)

**Use case:** Add a position bias to attention scores so nearer tokens get more weight.

ALiBi adds a fixed linear penalty for distance. `attentionScores` has shape `{..., H, L, S}`, where the last two dimensions are query length `L` and key length `S`, and `H` is the head count at dimension `ndim - 2`. `slopes` is a 1-D tensor with `H` values (one per head) or one value shared by all heads. For row `i` and column `j`, the bias is `slope[h] * (j - i)`. The function returns the scores plus that bias. It does not apply softmax.

```text
Functional.alibi(attentionScores: Tensor, slopes: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local scores = LewaTorch.tensor({ { { 1, 2 }, { 3, 4 } } })
local slopes = LewaTorch.tensor({ 0.5 })
local out = F.alibi(scores, slopes)
print(table.concat(out:to_table(), " ")) -- 1 2.5 2.5 4
```

:::warning[Gotchas]

- `attentionScores` must have at least 3 dimensions.
- `slopes` must have `H` values or one value. `H` is `attentionScores.shape[ndim - 2]`.
- The bias is added, not subtracted. Positions later in the sequence get a smaller score when `slope` is positive.

:::

### rotary_embedding(x, sin, cos, dim?)

**Use case:** Rotate pairs of features by an angle that depends on position, so a model knows token order.

This applies rotary position embedding. `x` has shape `{..., D}`, where the size of dimension `dim` must be even. `sin` and `cos` have the same rank as `x`. For the chosen dimension, each has half its size. Every other dimension must match `x`. For each pair of values `(a, b)` at positions `2k - 1` and `2k`, the result is `(a * cos - b * sin, a * sin + b * cos)`. The row index `k` selects the matching entry of `sin` and `cos`. `dim` defaults to the last dimension.

```text
Functional.rotary_embedding(x: Tensor, sin: Tensor, cos: Tensor, dim: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, 0, 0, 1 } })
local sin = LewaTorch.tensor({ { 0, 1 } })
local cos = LewaTorch.tensor({ { 1, 0 } })
local out = F.rotary_embedding(x, sin, cos)
print(table.concat(out.shape, " ")) -- 1 4
print(table.concat(out:to_table(), " ")) -- 1 0 -1 0
```

:::warning[Gotchas]

- The size of `dim` must be even.
- `sin` and `cos` must have the same number of dimensions as `x`, with half the size along `dim`.
- The function reads the tables you pass. It does not compute them from positions for you.

:::

### rope(x, sin, cos, dim?)

**Use case:** Call rotary position embedding with its shorter alias name.

`rope` is an alias for `rotary_embedding`. It takes the same arguments and returns the same result: `rope(x, sin, cos, dim?)` is the same as `rotary_embedding(x, sin, cos, dim?)`.

```text
Functional.rope(x: Tensor, sin: Tensor, cos: Tensor, dim: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, 0, 0, 1 } })
local sin = LewaTorch.tensor({ { 0, 1 } })
local cos = LewaTorch.tensor({ { 1, 0 } })
local out = F.rope(x, sin, cos)
print(table.concat(out:to_table(), " ")) -- 1 0 -1 0
```

:::tip[Tip]

- Prefer one name in a project. `rope` and `rotary_embedding` call the same code, so they behave the same.

:::

## Dropout helpers

### dropout(x, p?, training?, rng?)

**Use case:** Randomly set some values to zero during training so a model does not rely on any single value.

`p` is the probability that a value is dropped. The default is `0.5`. `training` defaults to `true`. When training is on, each value is kept with probability `1 - p` and then multiplied by `1 / (1 - p)`, so the average size of the tensor stays the same. When `training` is `false` or `p` is `0`, the function returns `x` itself, not a copy. `p = 1` returns all zeros.

```text
Functional.dropout(x: Tensor, p: number?, training: boolean?, rng: (() -> number)?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = F.dropout(x, 0.5, false)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- The default random stream is the LewaTorch random stream. Pass `rng`, a function that returns a number in `[0, 1)`, when you need your own source of randomness.

:::

:::warning[Gotchas]

- Turn dropout off for evaluation: pass `training = false`. Leaving it out means dropout is on.
- `p` must be in `[0, 1]`. Any other value raises `Dropout probability must be in [0, 1]`.
- When dropout is off, the result is the same tensor object as `x`. Do not change the result in place if other code still reads `x`.

:::

:::note[Note]

- This function drops single values. `dropout1d`, `dropout2d`, and `dropout3d` drop whole channels.

:::

### dropout1d(input, p?, training?, inplace?)

**Use case:** Drop whole channels along dimension 2 of a 3-D tensor, or drop single values of a 2-D tensor.

For a 3-D input with shape `{N, C, L}`, the function picks one mask value per channel `c`. Every value in channel `c` is either kept or dropped together. Kept channels are scaled by `1 / (1 - p)`. For a 2-D input, every value is dropped by itself, like `dropout`. For other ranks, the call raises `dropout1d: expected 2-D or 3-D input`. `p` defaults to `0.5` and `training` defaults to `true`.

```text
Functional.dropout1d(input: Tensor, p: number?, training: boolean?, inplace: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = F.dropout1d(x, 0.5, false)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- Random draws use the global `math.random` stream. Call `LewaTorch.seed(n)` before the call for repeatable results, and do not rely on other code leaving the stream unchanged.

:::

:::warning[Gotchas]

- `p` defaults to `0.5`, and dropout is on unless `training = false`.
- The `inplace` argument is accepted but ignored. The function returns a new tensor or `x` itself, not an in-place write.

:::

### dropout2d(input, p?, training?, inplace?)

**Use case:** Drop whole channels of an image-like tensor during training.

`input` must be 3-D or 4-D. For a 4-D `{N, C, H, W}` input, one mask value is chosen for each `(n, c)` pair, so a whole channel of one image is kept or dropped together. For a 3-D `{C, H, W}` input, one mask value is chosen for each channel `c`. Kept channels are scaled by `1 / (1 - p)`. Other ranks raise `dropout2d: expected 3-D or 4-D input`.

```text
Functional.dropout2d(input: Tensor, p: number?, training: boolean?, inplace: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { 1, 2 }, { 3, 4 } } })
local out = F.dropout2d(x, 1, true)
print(table.concat(out.shape, " ")) -- 1 2 2
print(table.concat(out:to_table(), " ")) -- 0 0 0 0
```

:::tip[Tips]

- Turn dropout off for evaluation with `training = false`.
- Randomness comes from `math.random`. Seed with `LewaTorch.seed(n)` for repeatable runs.

:::

:::warning[Gotcha]

- The `inplace` argument is accepted but ignored.

:::

:::note[Note]

- With `p = 1`, every channel is dropped and the result is all zeros.

:::

### dropout3d(input, p?, training?, inplace?)

**Use case:** Drop whole channels of a 3-D volume tensor during training.

`input` must be 4-D or 5-D. For a 5-D `{N, C, D, H, W}` input, one mask value is chosen for each `(n, c)` pair. For a 4-D `{C, D, H, W}` input, one mask value is chosen for each channel. Kept channels are scaled by `1 / (1 - p)`. Other ranks raise `dropout3d: expected 4-D or 5-D input`.

```text
Functional.dropout3d(input: Tensor, p: number?, training: boolean?, inplace: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 1, 2 } } } })
local out = F.dropout3d(x, 0.5, false)
print(table.concat(out.shape, " ")) -- 1 1 1 2
print(table.concat(out:to_table(), " ")) -- 1 2
```

:::tip[Tip]

- Use `training = false` in evaluation code.

:::

:::warning[Gotchas]

- A 3-D input raises `dropout3d: expected 4-D or 5-D input`.
- The `inplace` argument is accepted but ignored.

:::

### alpha_dropout(x, p?, training?)

**Use case:** Drop values while keeping the mean and variance of normalized inputs, for self-normalizing networks.

This is alpha dropout. `p` is the drop probability (default `0.5`) and `training` defaults to `true`. When active, dropped values are not set to zero. Instead, the function applies an affine change, `x * mask + bias`, built from the SELU saturation constants. For input with mean near `0` and variance near `1`, the output keeps that mean and variance. `p = 1` returns all zeros. When `training` is `false` or `p` is `0`, the function returns `x` itself.

```text
Functional.alpha_dropout(x: Tensor, p: number?, training: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, -1 }, { 2, -2 } })
local out = F.alpha_dropout(x, 0.5, false)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 -1 2 -2
```

:::tip[Tip]

- Use it with SELU-style normalized inputs. For other outputs, plain `dropout` is simpler.

:::

:::warning[Gotchas]

- `p` must be in `[0, 1]`. A bad value raises `Alpha dropout probability must be in [0, 1]`.
- `training` defaults to `true`. Pass `training = false` for evaluation.
- There is no `rng` argument. The noise comes from the LewaTorch random stream, so `LewaTorch.seed(n)` makes runs repeatable.

:::

### feature_alpha_dropout(x, p?, training?)

**Use case:** Call the feature form of alpha dropout.

In this release, `feature_alpha_dropout` calls `alpha_dropout` with the same arguments. It does not build a separate mask per feature; it drops single values, exactly like `alpha_dropout`. The `p` and `training` rules are the same.

```text
Functional.feature_alpha_dropout(x: Tensor, p: number?, training: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, -1 }, { 2, -2 } })
local out = F.feature_alpha_dropout(x, 0.5, false)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 -1 2 -2
```

:::tip[Tip]

- If you need per-channel dropout, use `dropout2d` or `dropout3d`.

:::

:::warning[Gotcha]

- It behaves the same as `alpha_dropout` in this release. There is no per-channel mask.

:::

## Matrix and vector helpers

### matmul(input, other)

**Use case:** Multiply matrices, a matrix and a vector, or two vectors.

`matmul` follows the usual matrix product rule: the inner dimensions must match. With 2-D inputs `{N, K}` and `{K, M}`, the result has shape `{N, M}`. A 2-D matrix times a 1-D vector gives a 1-D result. Two 1-D vectors give one value in a tensor of shape `{1}`. It calls the same work as `Tensor:matmul`.

```text
Functional.matmul(input: Tensor, other: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 5, 6 }, { 7, 8 } })
local out = F.matmul(a, b)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 19 22 43 50
```

:::tip[Tips]

- Use `bmm` for batches of matrices. This helper handles up to 2-D operands.
- For a plain elementwise product, use `hadamard` or `input * other`.

:::

:::warning[Gotchas]

- The inner sizes must match. `{2, 3}` times `{2, 3}` fails; use `{2, 3}` times `{3, 2}`.
- Both operands should have the same floating dtype.

:::

### mm(input, other)

**Use case:** Multiply two matrices with a shorter name.

`Functional.mm` calls `matmul(input, other)`. It does not add a 2-D check, so it accepts the same input ranks as `matmul`. See [matmul](#matmulinput-other) for the shape rules.

```text
Functional.mm(input: Tensor, other: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 5, 6 }, { 7, 8 } })
local out = F.mm(a, b)
print(table.concat(out:to_table(), " ")) -- 19 22 43 50
```

:::warning[Gotcha]

- `Functional.mm` does not reject 1-D inputs. The `Tensor:mm` method does require 2-D operands, so the two names differ on bad shapes.

:::

### bmm(input, other)

**Use case:** Multiply a batch of matrices all at once.

`input` has shape `{B, N, K}` and `other` has shape `{B, K, M}`. Each of the `B` matrices in `input` is multiplied by the matching matrix in `other`. The result has shape `{B, N, M}`. Both inputs must be 3-D with the same batch count `B`.

```text
Functional.bmm(input: Tensor, other: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local a = LewaTorch.tensor({ { { 1, 0 }, { 0, 1 } } })
local b = LewaTorch.tensor({ { { 1, 2 }, { 3, 4 } } })
local out = F.bmm(a, b)
print(table.concat(out.shape, " ")) -- 1 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotchas]

- Both inputs must be 3-D. A 2-D input raises `bmm needs 3D inputs`.
- The batch sizes must match. The last dimension of `input` must equal the second dimension of `other`.

:::

### mv(input, vector)

**Use case:** Multiply one matrix by one vector.

`input` has shape `{N, K}` and `vector` has shape `{K}`. The result has shape `{N}` and holds the dot product of each row with the vector.

```text
Functional.mv(input: Tensor, vector: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local matrix = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local vector = LewaTorch.tensor({ 5, 6 })
local out = F.mv(matrix, vector)
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 17 39
```

:::tip[Tip]

- For one row, `{1, K}` times `{K, 1}` stays 2-D. Use `matmul` when you need that layout.

:::

:::warning[Gotcha]

- The length of `vector` must match the number of columns of `input`.

:::

### dot(input, other)

**Use case:** Multiply two tensors value by value and add all results into one number.

`Functional.dot` multiplies the two tensors element by element and sums the result. For two 1-D tensors of the same length, this is the inner product. Because it uses normal broadcasting before the sum, it also accepts tensors that broadcast together.

```text
Functional.dot(input: Tensor, other: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ 1, 2, 3 })
local y = LewaTorch.tensor({ 4, 5, 6 })
local out = F.dot(x, y)
print(out:item()) -- 32
```

:::note[Notes]

- The result is a tensor with one element. Read it with `item()`.
- The sum runs over every element after elementwise multiplication. It is not limited to 1-D inputs.

:::

### vdot(input, other)

**Use case:** Call the vector dot product helper.

`Functional.vdot` runs the same code as `dot`: multiply element by element and sum. For real numbers this gives the ordinary dot product. It does not conjugate complex values in this release.

```text
Functional.vdot(input: Tensor, other: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ 1, 2, 3 })
local y = LewaTorch.tensor({ 4, 5, 6 })
local out = F.vdot(x, y)
print(out:item()) -- 32
```

:::note[Note]

- `vdot` does not take the complex conjugate. It is the same as `dot` here.

:::

### outer(input, other)

**Use case:** Build a table of every pairwise product of two vectors.

For two 1-D vectors of lengths `N` and `M`, `outer` returns a 2-D tensor with shape `{N, M}`. Entry `{i, j}` is `input[i] * other[j]`.

```text
Functional.outer(input: Tensor, other: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ 1, 2 })
local y = LewaTorch.tensor({ 3, 4 })
local out = F.outer(x, y)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 3 4 6 8
```

:::tip[Tip]

- Use 1-D inputs. The helper builds the result with reshaped matrix multiplication, which expects vectors here.

:::

:::note[Note]

- The two vectors can have different lengths.

:::

### hadamard(input, other)

**Use case:** Multiply two tensors value by value, with broadcasting.

`hadamard` multiplies matching elements. It is the same as the `*` operator. A scalar or a smaller tensor can broadcast to a larger shape.

```text
Functional.hadamard(input: Tensor, other: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 10, 20 }, { 30, 40 } })
local out = F.hadamard(a, b)
print(table.concat(out:to_table(), " ")) -- 10 40 90 160
```

:::warning[Gotcha]

- This is not a matrix product. Use `matmul` for rows-times-columns.

:::

### addmm(input, mat1, mat2, beta?, alpha?)

**Use case:** Multiply two matrices and add a third tensor, in one call.

`addmm` computes `beta * input + alpha * (mat1 @ mat2)`. `beta` and `alpha` default to `1`. The `input` tensor must be broadcastable to the shape of `mat1 @ mat2`.

```text
Functional.addmm(input: Tensor, mat1: Tensor, mat2: Tensor, beta: number?, alpha: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local bias = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local a = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local b = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = F.addmm(bias, a, b, 1, 1)
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- To ignore `input`, pass `beta = 0`.

:::

:::warning[Gotcha]

- The argument order is `input, mat1, mat2, beta, alpha`. `beta` comes before `alpha`.

:::

The `bilinear` function is documented with the other linear layers on [Linear, convolution, pooling, and padding](./nn-functional-conv-pool.md).

### diag(input, offset?)

**Use case:** Build a diagonal matrix from a vector, or read the diagonal of a matrix.

For a 1-D input of length `n`, `diag` returns an `{n, n}` matrix with the input on the main diagonal and zeros elsewhere. For a 2-D input, it returns a 1-D tensor that holds the chosen diagonal. `offset` shifts the diagonal: `0` is the main diagonal, positive moves up and right, and negative moves down and left. The default is `0`.

```text
Functional.diag(input: Tensor, offset: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ 1, 2, 3 })
local out = F.diag(x)
print(table.concat(out.shape, " ")) -- 3 3
print(table.concat(out:to_table(), " ")) -- 1 0 0 0 2 0 0 0 3
```

:::warning[Gotcha]

- The input must be 1-D or 2-D. Other ranks raise `diag expects 1D or 2D tensor`.

:::

:::note[Notes]

- For a non-square matrix, the diagonal length stops at the shorter side.
- This function returns a new tensor. It is not a view.

:::

### diagonal(input, offset?, dim1?, dim2?)

**Use case:** Read a diagonal from any two dimensions of a tensor.

`dim1` and `dim2` pick the two dimensions to scan. They default to `1` and `2`. `offset` shifts the diagonal and defaults to `0`. The selected two dimensions are removed, and the diagonal length is added as a new last dimension. The result is a new tensor, not a view.

```text
Functional.diagonal(input: Tensor, offset: number?, dim1: number?, dim2: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = F.diagonal(m)
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 1 4
```

:::warning[Gotchas]

- `dim1` and `dim2` must be different and in range. A bad pair raises `diagonal dims invalid`.
- When no diagonal entry fits, the call raises `diagonal empty`.

:::

### triu(input, diagonal?)

**Use case:** Keep the upper triangle of a matrix and set the rest to zero.

`input` has at least two dimensions. Values on and above the chosen diagonal stay; values below it become `0`. `diagonal` defaults to `0`. A positive value keeps a higher diagonal, and a negative value keeps a lower one.

```text
Functional.triu(input: Tensor, diagonal: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = F.triu(m)
print(table.concat(out:to_table(), " ")) -- 1 2 0 4
```

:::warning[Gotcha]

- The input must have at least two dimensions. A 1-D input raises `triu needs at least 2D tensor`.

:::

### tril(input, diagonal?)

**Use case:** Keep the lower triangle of a matrix and set the rest to zero.

`input` has at least two dimensions. Values on and below the chosen diagonal stay; values above it become `0`. `diagonal` defaults to `0`.

```text
Functional.tril(input: Tensor, diagonal: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = F.tril(m)
print(table.concat(out:to_table(), " ")) -- 1 0 3 4
```

:::warning[Gotcha]

- A 1-D input raises `tril needs at least 2D tensor`.

:::

### trace(input)

**Use case:** Sum the main diagonal of a square matrix.

`trace` adds the values on the main diagonal (top left to bottom right) and returns the sum as a tensor.

```text
Functional.trace(input: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = F.trace(m)
print(out:item()) -- 5
```

:::tip[Tip]

- Only the main diagonal is used. Use `diagonal` to pick another diagonal.

:::

:::note[Note]

- The result is a tensor with one element. Read it with `item()`.

:::

### cross(input, other, dim?)

**Use case:** Compute the cross product of two 3-element vectors.

`cross` returns the vector perpendicular to both inputs. Both tensors must have the same shape, and the last dimension must be `3`. `dim` is optional. When given, it must equal the number of dimensions, because only the last dimension is supported.

```text
Functional.cross(input: Tensor, other: Tensor, dim: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local a = LewaTorch.tensor({ 1, 0, 0 })
local b = LewaTorch.tensor({ 0, 1, 0 })
local out = F.cross(a, b)
print(table.concat(out.shape, " ")) -- 3
print(table.concat(out:to_table(), " ")) -- 0 0 1
```

:::warning[Gotchas]

- The last dimension must be `3`. Any other size raises an error.
- Any `dim` other than the last one raises `cross only supports the last dimension`.

:::

### kron(input, other)

**Use case:** Scale one matrix by each value of another matrix to build a larger block matrix.

`kron` computes the Kronecker product. Each value of `input` multiplies a whole copy of `other`. Both inputs must be 2-D, and they must have the same dtype. The result has shape `{input.shape[1] * other.shape[1], input.shape[2] * other.shape[2]}`.

```text
Functional.kron(input: Tensor, other: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local a = LewaTorch.tensor({ { 1, 2 } })
local b = LewaTorch.tensor({ { 3, 4 } })
local out = F.kron(a, b)
print(table.concat(out.shape, " ")) -- 1 4
print(table.concat(out:to_table(), " ")) -- 3 4 6 8
```

:::warning[Gotchas]

- Both inputs must be 2-D. A 1-D input raises `kron v1 expects 2D tensors`.
- The two inputs must have the same dtype.

:::

### cdist(x1, x2, p?)

**Use case:** Measure the distance between every row of one matrix and every row of another matrix.

`x1` has shape `{M, D}` and `x2` has shape `{N, D}`, where `D` is a shared feature count. The result has shape `{M, N}`. Entry `{i, j}` is the distance between row `i` of `x1` and row `j` of `x2`. `p` picks the norm order and defaults to `2`, the straight-line distance. `p` must be a positive finite number.

```text
Functional.cdist(x1: Tensor, x2: Tensor, p: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x1 = LewaTorch.tensor({ { 0, 0 }, { 1, 0 } })
local x2 = LewaTorch.tensor({ { 0, 0 }, { 1, 0 } })
local out = F.cdist(x1, x2)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 0 1 1 0
```

:::warning[Gotchas]

- Both inputs must be 2-D and have the same number of columns.
- `p` must be positive and finite, such as `1`, `2`, or `math.huge`. A zero or negative value raises `cdist p must be > 0`.

:::

### pdist(x, p?)

**Use case:** Measure the distance between every pair of rows in one matrix.

`x` has shape `{N, D}`. The result is a 1-D tensor with `N * (N - 1) / 2` distances, one for each pair of different rows. `p` picks the norm order and defaults to `2`. `p` must be a positive finite number.

```text
Functional.pdist(x: Tensor, p: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 0, 0 }, { 1, 0 } })
local out = F.pdist(x)
print(table.concat(out.shape, " ")) -- 1
print(out:item()) -- 1
```

:::warning[Gotcha]

- The input must be 2-D. A different rank raises `pdist v1 expects a 2D tensor`.

:::

:::note[Note]

- With `N` rows, the result has `N * (N - 1) / 2` entries.

:::

### logsumexp(x, dim?, keepDim?)

**Use case:** Compute the log of the sum of exponentials without overflow.

`logsumexp` computes `log(sum(exp(x)))` along one dimension. It subtracts the largest value first, so large inputs do not overflow. `dim` defaults to the last dimension. `keepDim` defaults to `false`. When `keepDim` is `false`, the reduced dimension is removed; when it is `true`, the dimension stays with size `1`. Note the capital `D` in the parameter name in this namespace.

```text
Functional.logsumexp(x: Tensor, dim: number?, keepDim: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local out = F.logsumexp(x, 2)
local flat = out:to_table()
print(table.concat(out.shape, " ")) -- 2
print(string.format("%.4f %.4f", flat[1], flat[2])) -- 0.6931 0.6931
```

:::tip[Tip]

- Use positive dimension numbers in `1 .. x.ndim`.

:::

:::warning[Gotchas]

- The parameter is spelled `keepDim` with a capital `D`, unlike some Tensor methods that use `keepdim`.

:::

:::note[Note]

- With an input of all zeros and `dim = 2`, each row gives `log(2)`, about `0.6931`.

:::

## Random fills and samples

### bernoulli(input, rng?)

**Use case:** Fill a tensor with `0` or `1`, where each entry uses the matching entry of `input` as its probability.

`bernoulli` reads `input` as probabilities. For each entry, it returns `1` with probability equal to that entry and `0` otherwise. The result has the same shape and dtype as `input`. Input values of `0` always give `0`, and values of `1` always give `1`. `rng` is optional. It must be a function that returns a number in `[0, 1)`.

```text
Functional.bernoulli(input: Tensor, rng: (() -> number)?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local probabilities = LewaTorch.tensor({ { 0, 1 }, { 1, 0 } })
local out = F.bernoulli(probabilities)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 0 1 1 0
```

:::tip[Tip]

- Without `rng`, random draws use `math.random`. Call `LewaTorch.seed(n)` first for repeatable results.

:::

:::warning[Gotchas]

- Entries of `input` must be probabilities in `[0, 1]`.
- The result keeps the dtype of `input`. Pass a floating-point tensor when you want `0` and `1` as floats.

:::

### uniform(input, from?, to?, rng?)

**Use case:** Make a new tensor with random values spread evenly between two limits.

The function returns a new tensor with the same shape and dtype as `input`. It ignores the values inside `input`; only the shape and dtype are used. `from` and `to` set the range. `from` defaults to `0` and `to` defaults to `1`. Each value is at least `from` and below `to`. `rng` is optional and must return a number in `[0, 1)`.

```text
Functional.uniform(input: Tensor, from: number?, to: number?, rng: (() -> number)?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local template = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local out = F.uniform(template, 5, 5)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 5 5 5 5
```

:::warning[Gotchas]

- `from` must be less than or equal to `to`. A larger `from` raises `uniform from must be <= to`.
- Use a floating-point template. An integer template gives integer results.

:::

:::note[Note]

- With `from == to`, every entry equals that value.

:::

### normal(input, mean?, std?, rng?)

**Use case:** Make a new tensor with random values from a bell-shaped normal distribution.

The function returns a new tensor with the same shape and dtype as `input`. The values inside `input` are ignored; only the shape and dtype are used. `mean` defaults to `0`, and `std` (the spread) defaults to `1`. `std` must be a finite number greater than `0`. `rng` is optional and must return a number in `[0, 1)`.

```text
Functional.normal(input: Tensor, mean: number?, std: number?, rng: (() -> number)?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local template = LewaTorch.tensor({ 0 })
local fixed = function() return 0.5 end
local out = F.normal(template, 10, 2, fixed)
print(string.format("%.4f", out:item())) -- 7.6452
```

:::tip[Tip]

- Use a floating-point template so fractional values are kept.

:::

:::warning[Gotcha]

- `std` must be greater than `0`. A value of `0` or less raises `normal std must be > 0`.

:::

:::note[Note]

- A custom `rng` makes a single output repeatable. Without `rng`, the result changes on each call.

:::

### multinomial(input, numSamples, replacement?, rng?)

**Use case:** Pick random class numbers, with weights that set how likely each class is.

`input` holds non-negative weights. A weight of `0` means that class is never drawn. A 1-D tensor of length `C` gives samples in `1 .. C`. A 2-D tensor of shape `{B, C}` gives one row of samples for each row of weights. The result is an `Int64` tensor with shape `{numSamples}` or `{B, numSamples}`. Each value is a 1-based class number. `replacement` defaults to `false`; when it is `false`, the same class cannot be picked twice.

```text
Functional.multinomial(input: Tensor, numSamples: number, replacement: boolean?, rng: (() -> number)?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local weights = LewaTorch.tensor({ 1, 0, 0 })
local out = F.multinomial(weights, 1)
print(table.concat(out.shape, " ")) -- 1
print(out:item()) -- 1
```

:::warning[Gotchas]

- Weights must be non-negative, and each row must add up to more than `0`.
- Without replacement, `numSamples` must not exceed the number of classes with a positive weight. Otherwise the call raises an error.
- `numSamples` must be a positive whole number.

:::

:::note[Notes]

- The output holds 1-based class numbers with dtype `Int64`.
- Without `rng`, draws use `math.random`.

:::

### gumbel_softmax(logits, tau?, hard?, dim?)

**Use case:** Sample a soft class vector from scores in a way that allows gradients to flow through it.

`logits` holds raw scores. The function adds random Gumbel noise, divides by `tau`, and applies `softmax` along `dim`. `tau` (temperature) defaults to `1` and must be greater than `0`. A smaller `tau` gives sharper, more one-hot results. `dim` defaults to the last dimension. With `hard = true`, the forward result is a one-hot vector while gradients still follow the soft version.

```text
Functional.gumbel_softmax(logits: Tensor, tau: number?, hard: boolean?, dim: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local logits = LewaTorch.tensor({ { 1, 2, 3 } })
local out = F.gumbel_softmax(logits)
print(table.concat(out.shape, " ")) -- 1 3
```

:::tip[Tip]

- The values are random. Set `LewaTorch.seed(n)` before the call for repeatable runs.

:::

:::warning[Gotchas]

- `tau` must be greater than `0`. A zero or negative value raises `gumbel_softmax: tau must be positive`.
- `dim` must be in range. A bad dimension raises `gumbel_softmax: dim out of range`.

:::

:::note[Note]

- The result has a floating dtype. Integer logits are converted to `Float32`.

:::

## Sequence helpers

### pad_sequence(sequences, batchFirst?, paddingValue?)

**Use case:** Put lists of different lengths into one rectangular tensor by filling the short ones.

`sequences` is an array of tensors. Each has shape `{L_i, ...}`, where `L_i` is the length of that sequence along dimension 1. All sequences must have the same number of dimensions, the same dtype, and the same trailing sizes. The output length is the longest `L_i`. Extra positions are filled with `paddingValue`, which defaults to `0`. With `batchFirst` false or omitted, the output has shape `{maxLen, B, ...}`. With `batchFirst = true`, it has shape `{B, maxLen, ...}`.

```text
Functional.pad_sequence(sequences: {Tensor}, batchFirst: boolean?, paddingValue: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local first = LewaTorch.tensor({ 1, 2 })
local second = LewaTorch.tensor({ 3, 4, 5 })
local out = F.pad_sequence({ first, second })
print(table.concat(out.shape, " ")) -- 3 2
print(table.concat(out:to_table(), " ")) -- 1 3 2 4 0 5
```

:::warning[Gotchas]

- All sequences must have the same dtype. Mixed dtypes raise `pad_sequence: mixed dtypes`.
- All sequences must have the same rank and the same trailing dimensions.
- `paddingValue` must fit the sequence dtype.

:::

:::note[Note]

- This function only pads. To remove the padding, see `pack_padded_sequence` and `pad_packed_sequence`.

:::

### pack_padded_sequence(input, lengths, batchFirst?, enforceSorted?)

**Use case:** Turn a padded batch into one flat list that holds only the real values.

`input` is a padded tensor. By default it has shape `{T, B, ...}`, where `T` is the padded length and `B` is the batch count. With `batchFirst = true`, it has shape `{B, T, ...}`. `lengths` is a 1-D tensor with `B` entries: the real length of each batch item. The result is a flat tensor with shape `{sum(lengths), ...}`. It lists whole time steps in order, longest batch item first. When `enforceSorted = true`, the lengths must already be in non-increasing order, and the call raises if they are not. By default the call sorts the batch for you.

```text
Functional.pack_padded_sequence(input: Tensor, lengths: Tensor, batchFirst: boolean?, enforceSorted: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local D = LewaTorch.Enums.DType
local padded = LewaTorch.tensor({ { 1, 3 }, { 2, 4 }, { 0, 5 } })
local lengths = LewaTorch.tensor({ 2, 3 }, { 2 }, nil, D.Int64)
local out = F.pack_padded_sequence(padded, lengths)
print(table.concat(out.shape, " ")) -- 5
print(table.concat(out:to_table(), " ")) -- 3 1 4 2 5
```

:::warning[Gotchas]

- `lengths` must have one entry per batch item. A mismatch raises `pack_padded_sequence lengths mismatch`.
- With `batchFirst = true`, dimension 2 is time, not dimension 1.
- The result is only the flat data. It has no `batch_sizes` field.
- With `enforceSorted = true`, unsorted lengths raise `pack_padded_sequence expects sorted lengths`.

:::

### pad_packed_sequence(input, batchFirst?, paddingValue?)

**Use case:** Call the inverse of sequence packing.

In this release, `pad_packed_sequence` returns `input` unchanged. The signature has no `lengths` argument, so the function does not have the information it needs to put the sequences back into padded form. `batchFirst` and `paddingValue` are accepted but have no effect.

```text
Functional.pad_packed_sequence(input: Tensor, batchFirst: boolean?, paddingValue: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local packed = LewaTorch.tensor({ 3, 1, 4, 2, 5 })
local out = F.pad_packed_sequence(packed)
print(table.concat(out.shape, " ")) -- 5
print(table.concat(out:to_table(), " ")) -- 3 1 4 2 5
```

:::warning[Gotchas]

- The input comes back unchanged. Do not use this function to undo `pack_padded_sequence` in this release.
- This function is a placeholder. Check again in a later release before relying on it.

:::

## Combine the methods

These recipes mix several `NN.Functional` helpers. This is the place to see them work together.

### A small layer: linear, ReLU, and dropout

This recipe mixes helpers from three pages. `linear` is documented on [Linear, convolution, pooling, and padding](./nn-functional-conv-pool.md), `relu` is documented on [Activations](./nn-activations.md), and `dropout` is documented above.

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local weight = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local bias = LewaTorch.tensor({ 1, -1 })
local hidden = F.relu(F.linear(x, weight, bias))
local out = F.dropout(hidden, 0.5, false)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 2 1 4 3
```

### Pad a batch, then pack it

```lua
local F = LewaTorch.NN.Functional
local D = LewaTorch.Enums.DType
local first = LewaTorch.tensor({ 1, 2 })
local second = LewaTorch.tensor({ 3, 4, 5 })
local padded = F.pad_sequence({ first, second })
print(table.concat(padded.shape, " ")) -- 3 2
local lengths = LewaTorch.tensor({ 2, 3 }, { 2 }, nil, D.Int64)
local packed = F.pack_padded_sequence(padded, lengths)
print(table.concat(packed.shape, " ")) -- 5
print(table.concat(packed:to_table(), " ")) -- 3 1 4 2 5
```

### Causal attention on two positions

```lua
local F = LewaTorch.NN.Functional
local query = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local key = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local value = LewaTorch.tensor({ { 10, 20 }, { 30, 40 } })
local out = F.scaled_dot_product_attention(query, key, value, nil, 0, true)
print(table.concat(out.shape, " ")) -- 2 2
```

The first position can only see itself, so its output row is `10 20`. The second position sees both values.

### Distance matrix and pairwise distances

```lua
local F = LewaTorch.NN.Functional
local points = LewaTorch.tensor({ { 0, 0 }, { 1, 0 } })
local matrix = F.cdist(points, points)
print(table.concat(matrix.shape, " ")) -- 2 2
print(table.concat(matrix:to_table(), " ")) -- 0 1 1 0
local pairs = F.pdist(points)
print(pairs:item()) -- 1
```

### Fill a tensor and draw a class

```lua
local F = LewaTorch.NN.Functional
local template = LewaTorch.tensor({ 0 })
local noise = F.uniform(template, 5, 5, function() return 0.25 end)
print(noise:item()) -- 5
local weights = LewaTorch.tensor({ 1, 0, 0 })
local pick = F.multinomial(weights, 1)
print(pick:item()) -- 1
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `index_select indices must be integer dtype` | An `embedding` index tensor has a float dtype. | Build index tensors with `Int64`: `tensor(ids, shape, nil, D.Int64)`. |
| An indexing error in `embedding` | Index `0` or an index past the last row. | Use 1-based row numbers from `1` to `num_embeddings`. |
| `linear` output has the wrong shape | Weight was passed as `{out_features, in_features}`. | Give `weight` the shape `{in_features, out_features}`. |
| `one_hot: label 0 out of range` | A 0-based class number was passed. | Use labels from `1` to `numClasses`. |
| Dropout changes values during evaluation | `training` was left out, and it defaults to `true`. | Pass `training = false`. |
| `dropout2d` or `dropout3d` left the input unchanged after an in-place request | The `inplace` argument is ignored in this release. | Assign the return value: `x = F.dropout2d(x, p, true)`. |
| `kron v1 expects 2D tensors` | A 1-D tensor was passed to `kron`. | Wrap the data as `{ { ... } }` so each input is 2-D. |
| `cdist p must be > 0` | `p` was `0` or negative. | Pass a positive value such as `2`. |
| `multinomial needs replacement for numSamples > classes` | Too many draws without replacement. | Raise the number of classes or pass `replacement = true`. |
| A packed-sequence shape is unchanged | `pad_packed_sequence` is a pass-through in this release. | Keep the padded tensor and the lengths yourself. |

## Next steps

- [Neural Network Functions](./nn.md): the overview of `LewaTorch.NN`.
- [Activations](./nn-activations.md): `relu`, `softmax`, and the other activations used with these helpers.
- [Losses](./nn-losses.md): pick a loss for training.
- [Modules](./modules-layers.md): layer classes that store weights for you.
- [Tensors](./tensors.md): tensor creation, shapes, and math.
