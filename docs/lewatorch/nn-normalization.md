---
description: "Use LewaTorch normalization functions: layer_norm, rms_norm, group_norm, batch_norm, instance_norm, normalize, and local_response_norm, one at a time."
---

# Normalization Functions

This page covers the normalization functions in `LewaTorch.NN`. You do not need any earlier knowledge of machine learning. Each function gets its own section with a plain explanation, a small example, and the limits to know about.

:::info[Script setup]

Every example on this page assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Start here: what normalization means

A tensor often holds numbers of very different sizes. One value can be `0.001` and the next can be `500`. Normalization rescales the numbers so they sit around a similar size and around zero.

Four words come up again and again:

- **Mean**: the average of a group of numbers. The mean of `{ 1, 2, 3 }` is `2`.
- **Variance**: how far the numbers spread from the mean. The variance of `{ 1, 2, 3 }` is `((1 - 2)^2 + (2 - 2)^2 + (3 - 2)^2) / 3 = 0.667`.
- **Standard deviation**: the square root of the variance. For `{ 1, 2, 3 }`, it is about `0.816`.
- **Epsilon**: a very small number added to the variance before the square root. It stops a division by zero when every value is the same.

The basic normalization step is: subtract the mean, then divide by the standard deviation (plus epsilon). The result has a mean near `0` and a standard deviation near `1`. Many functions here add an optional `weight` (a multiply step) and `bias` (an add step) so a model can learn to undo or change the scaling.

### Where each function lives

- `layer_norm`, `rms_norm`, and `group_norm` live in `LewaTorch.NN.Norm` and also in `LewaTorch.NN.Functional`. Both names call the same function.
- `batch_norm`, `instance_norm`, `normalize`, and `local_response_norm` live in `LewaTorch.NN.Functional` only.
- Every function on this page works on plain `Tensor` values and on `FlowTensor` values.

### Which normalization should I use?

| Function | Use it when |
| --- | --- |
| [`layer_norm`](#layer_normx-normalizedshape-weight-bias-eps) | You want to normalize the last dimensions of each sample. This is common in transformer models and plain networks. |
| [`rms_norm`](#rms_normx-normalizedshape-weight-eps) | You want the same idea as `layer_norm`, but cheaper: no mean subtraction and no bias. Modern language models use it. |
| [`group_norm`](#group_normx-numgroups-weight-bias-eps) | You have channels (for example an image tensor) and want to split them into groups. Useful when the batch is small. |
| [`batch_norm`](#batch_norminput-running_mean-running_var-weight-bias-training-momentum-eps) | You have channels, a batch of samples, and you want to track running statistics for later use. Common in image networks. |
| [`instance_norm`](#instance_norminput-running_mean-running_var-weight-bias-use_input_stats-momentum-eps) | You want to normalize each sample in each channel on its own. Common in style transfer. |
| [`normalize`](#normalizeinput-p-dim-eps) | You only want to scale vectors to length `1` along one dimension. It learns nothing and keeps no statistics. |
| [`local_response_norm`](#local_response_norminput-size-alpha-beta-k) | You want each channel to be damped by the energy of its nearby channels. Used in older image networks. |

## Layer normalization

### layer_norm(x, normalizedShape, weight?, bias?, eps?)

**Use case:** Normalize the last dimensions of each sample so they have mean `0` and variance `1`, then optionally multiply by a weight and add a bias.

This is the most common normalization in modern networks, such as transformers. For each sample, it takes the dimensions named by `normalizedShape`, subtracts their mean, divides by their standard deviation, then applies `weight` and `bias` when you pass them.

`normalizedShape` is a table of sizes for the trailing dimensions of `x`. It must not be empty. Its length must not be larger than the number of dimensions of `x`. Each size must equal the matching trailing size of `x`. For an input of shape `{ 2, 3 }` and `normalizedShape = { 3 }`, each row is normalized on its own. For an input of shape `{ 2, 3, 4 }` and `normalizedShape = { 3, 4 }`, each `3 x 4` slice is normalized on its own.

`eps` defaults to `1e-5`. The variance is computed by dividing by the number of normalized elements (it is not the unbiased estimate).

```text
NN.Norm.layer_norm(x: Tensor, normalizedShape: Shape, weight?: Tensor, bias?: Tensor, eps?: number) -> Tensor
NN.Functional.layer_norm(x, normalizedShape, weight?, bias?, eps?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local y = LewaTorch.NN.Norm.layer_norm(x, { 3 })

local vals = y:to_table()
print(table.concat(y.shape, " ")) -- 2 3
print(string.format("%.4f", vals[1]), string.format("%.4f", vals[2]), string.format("%.4f", vals[3])) -- -1.2247 0.0000 1.2247
```

With a weight and a bias, the output is multiplied and shifted after normalization. The weight and bias are ordinary tensors. They must broadcast to the input shape, so a weight of shape `{ 3 }` works for an input of shape `{ 2, 3 }`:

```lua
local x = LewaTorch.tensor({ { 1, 2, 3 } })
local weight = LewaTorch.tensor({ 1, 1, 1 })
local bias = LewaTorch.tensor({ 1, 1, 1 })
local y = LewaTorch.NN.Norm.layer_norm(x, { 3 }, weight, bias)
local vals = y:to_table()
print(string.format("%.4f", vals[1]), string.format("%.4f", vals[2])) -- -0.2247 1.0000
```

:::warning[Gotchas]

- `normalizedShape` must match the trailing sizes exactly. The error `normalizedShape does not match input shape` means the table and the last dimensions of `x` differ.
- `weight` and `bias` are not created for you. Pass them only when you have them, or use the `LayerNorm` layer in [Normalization layers](./modules-layers.md), which creates and registers them.
- `weight` and `bias` are applied with broadcasting exactly as you pass them. For 3-D or 4-D inputs, a flat `{ C }` weight may not broadcast over trailing spatial dimensions. Use a shape such as `{ 1, C, 1 }` when needed.
- `eps` must be greater than `0`. Otherwise the call raises `LayerNorm epsilon must be > 0`.

:::

### rms_norm(x, normalizedShape, weight?, eps?)

**Use case:** Normalize the last dimensions of each sample without subtracting the mean. Use it when you want the simpler, faster scaling used by many modern language models.

`rms_norm` computes the root of the mean square (the root mean square, or RMS) of the trailing dimensions, adds `eps`, takes the square root, and divides `x` by it. Unlike `layer_norm`, it does not subtract the mean, so the output mean is not forced to zero. It has no bias argument. It optionally multiplies by `weight`.

`normalizedShape` follows the same rules as in `layer_norm`. `eps` defaults to `1e-5`.

```text
NN.Norm.rms_norm(x: Tensor, normalizedShape: Shape, weight?: Tensor, eps?: number) -> Tensor
NN.Functional.rms_norm(x, normalizedShape, weight?, eps?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ { 3, 4 } })
local y = LewaTorch.NN.Norm.rms_norm(x, { 2 })

local vals = y:to_table()
print(string.format("%.4f", vals[1]), string.format("%.4f", vals[2])) -- 0.8485 1.1314
```

:::tip[Tip]

- For a learnable weight, use the `RMSNorm` layer in [Normalization layers](./modules-layers.md).

:::

:::warning[Gotchas]

- The result is not centered. If all values are positive, all results stay positive.
- `eps` must be greater than `0`. Otherwise the call raises `RMSNorm epsilon must be > 0`.

:::

:::note[Note]

- `weight` broadcasts to the input shape in the same way as in `layer_norm`.

:::

### group_norm(x, numGroups, weight?, bias?, eps?)

**Use case:** Normalize channel groups in a tensor, for example the feature channels of an image or a sequence. Use it when you want normalization that does not depend on the batch size.

The channel dimension is dimension `2` of `x`. `numGroups` must be a positive whole number and the channel count must divide by it. The function splits the channels into `numGroups` groups and normalizes each group on its own: it subtracts the group mean and divides by the group standard deviation. Then it optionally multiplies by `weight` and adds `bias`.

`x` must have at least 2 dimensions. `eps` defaults to `1e-5`.

```text
NN.Norm.group_norm(x: Tensor, numGroups: number, weight?: Tensor, bias?: Tensor, eps?: number) -> Tensor
NN.Functional.group_norm(x, numGroups, weight?, bias?, eps?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ { 1, 2, 3, 4, 5, 6 } })
local y = LewaTorch.NN.Norm.group_norm(x, 2)

local vals = y:to_table()
print(table.concat(y.shape, " ")) -- 1 6
print(string.format("%.4f", vals[1]), string.format("%.4f", vals[2]), string.format("%.4f", vals[6])) -- -1.2247 0.0000 1.2247
```

:::warning[Gotchas]

- The mean and variance are taken over the channels inside each group only. When `x` has more than 2 dimensions, the spatial positions are not pooled together. Each position is normalized across the channels of its group. This differs from some other libraries, so check your values if you compare results.
- `weight` and `bias` must broadcast to the input shape. For image-like shapes such as `{ N, C, H, W }`, pass shapes such as `{ 1, C, 1, 1 }`.
- `channels % numGroups == 0` must hold. Otherwise the call raises `Channels must be divisible by numGroups`.
- `x` must have at least 2 dimensions. Otherwise the call raises `GroupNorm requires at least 2 dimensions`.

:::

## Batch and instance normalization

### batch_norm(input, running_mean?, running_var?, weight?, bias?, training?, momentum?, eps?)

**Use case:** Normalize each channel across a batch of samples and optional spatial positions. Use it in image networks, and keep running statistics so evaluation can reuse them.

The input must have 2 to 5 dimensions. Dimension `1` is the batch size `N` and dimension `2` is the channel count `C`. Remaining dimensions are spatial positions. The function computes one mean and one variance per channel.

- If `training == true`, or if `running_mean` or `running_var` is `nil`, the function uses the statistics of the current input batch.
- If `training` is not `true` and both buffers are passed, the function uses `running_mean` and `running_var`.
- If `training == true` and both buffers are passed, the function also updates the buffers in place with `momentum`: `new = (1 - momentum) * old + momentum * statistic`. The variance update uses the unbiased factor `count / (count - 1)` when `count > 1`.
- `weight` and `bias`, when passed, must each have exactly `C` elements and are reshaped to act per channel.

`training` defaults to `false`. `momentum` defaults to `0.1`. `eps` defaults to `1e-5`. The variance used for normalization divides by the number of counted elements.

```text
NN.Functional.batch_norm(input: Tensor, running_mean?: Tensor, running_var?: Tensor, weight?: Tensor, bias?: Tensor, training?: boolean, momentum?: number, eps?: number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local y = LewaTorch.NN.Functional.batch_norm(x)

local vals = y:to_table()
print(table.concat(y.shape, " ")) -- 2 2
print(string.format("%.4f", vals[1]), string.format("%.4f", vals[4])) -- -1.0000 1.0000
```

With running buffers and `training = true`, the buffers change during the call:

```lua
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local runningMean = LewaTorch.tensor({ 0, 0 })
local runningVar = LewaTorch.tensor({ 1, 1 })
local y = LewaTorch.NN.Functional.batch_norm(x, runningMean, runningVar, nil, nil, true)

print(string.format("%.4f", runningMean:to_table()[1])) -- 0.2000
print(string.format("%.4f", runningVar:to_table()[1]))  -- 1.1000
print(string.format("%.4f", y:to_table()[1]))           -- -1.0000
```

:::warning[Gotchas]

- The default `training` is `false`. With no buffers, the call still uses the current batch because the buffers are missing. With buffers and no `training = true`, the call uses the stored statistics and does not update them.
- The running buffers change in place during training. Keep the same tensors between steps, as a `BatchNorm` layer does. See [Normalization layers](./modules-layers.md).
- `running_mean` and `running_var` must each have `C` elements, or the call raises `batch_norm: running_mean/running_var must have C elements`.
- The input must have 2 to 5 dimensions. A 1-D tensor raises `batch_norm: expected 2-D to 5-D input`.
- `weight` and `bias` must each have `C` elements. Their shape is not checked directly; the element count is checked.

:::

:::note[Note]

- When the batch has one counted value per channel, the variance is `0` and `eps` keeps the division safe.

:::

### instance_norm(input, running_mean?, running_var?, weight?, bias?, use_input_stats?, momentum?, eps?)

**Use case:** Normalize each sample and each channel on its own. Use it for tasks such as style transfer, where one sample should not affect another.

The input must have 3 to 5 dimensions. Dimension `1` is the batch size `N`, dimension `2` is the channel count `C`, and all later dimensions are spatial positions. For each sample and each channel, the function computes a mean and a variance over the spatial positions and normalizes them.

- `use_input_stats` defaults to `true`. With `true`, the function uses the statistics of each sample and channel.
- With `use_input_stats = false`, the function uses `running_mean` and `running_var`. Both must be passed, and each must have `C` elements.
- When `use_input_stats` is `true`, both buffers are passed, and `momentum` is also passed, the function updates the buffers in place with that momentum. The variance update uses the factor `S / (S - 1)` when the spatial size `S > 1`.
- `weight` and `bias`, when passed, must each have `C` elements.
- `eps` defaults to `1e-5`.

```text
NN.Functional.instance_norm(input: Tensor, running_mean?: Tensor, running_var?: Tensor, weight?: Tensor, bias?: Tensor, use_input_stats?: boolean, momentum?: number, eps?: number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ { { 1, 3 }, { 2, 4 } } })
local y = LewaTorch.NN.Functional.instance_norm(x)

local vals = y:to_table()
print(table.concat(y.shape, " ")) -- 1 2 2
print(string.format("%.4f", vals[1]), string.format("%.4f", vals[2])) -- -1.0000 1.0000
```

:::warning[Gotchas]

- `use_input_stats = false` requires both `running_mean` and `running_var`. Otherwise the call raises `instance_norm: use_input_stats=false needs running_mean and running_var`.
- Unlike `batch_norm`, there is no default momentum. Running buffers update only when you pass `momentum` explicitly.
- The input must have 3 to 5 dimensions. A 2-D tensor raises `instance_norm: expected 3-D to 5-D input`.
- Running statistics have one value per channel (`C` elements), not one value per sample.

:::

## Scaling and local response

### normalize(input, p?, dim?, eps?)

**Use case:** Scale vectors so that their length (their p-norm) is `1`. Use it when direction matters and size should not. It learns nothing and keeps no statistics.

The function computes the norm of `input` along `dim`: `(sum(|x|^p))^(1/p)`. It raises the norm to a minimum of `eps`, then divides every element by the norm.

- `p` defaults to `2`. It must be positive. `p = 1` sums absolute values, and `p = 2` is the usual straight-line length.
- `dim` defaults to the last dimension (`input.ndim`). Negative values count from the end.
- `eps` defaults to `1e-12`.

```text
NN.Functional.normalize(input: Tensor, p?: number, dim?: number, eps?: number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 3, 4 })
local y = LewaTorch.NN.Functional.normalize(x)

local vals = y:to_table()
print(string.format("%.4f", vals[1]), string.format("%.4f", vals[2])) -- 0.6000 0.8000
```

:::warning[Gotchas]

- `p` must be positive. Otherwise the call raises `normalize: p must be positive`.
- A dimension outside `1 .. input.ndim` raises `normalize: dim out of range`.

:::

:::note[Notes]

- A row of all zeros stays zero because the divisor is clamped to `eps`. You do not get NaN.
- The call is per slice along `dim`. For a 2-D input, the default `dim` normalizes each row.

:::

### local_response_norm(input, size, alpha?, beta?, k?)

**Use case:** Dampen each value with the energy of its nearby channels. Use it in image networks that want one channel to reduce the response of its neighbors (lateral inhibition).

The input must have at least 3 dimensions. Dimension `1` is the batch size, dimension `2` is the channel count `C`, and later dimensions are spatial positions. For each position, the function sums the squares of the values in a window of `size` channels around the current channel. The window starts at `channel - half`, where `half = floor((size - 1) / 2)`, and is clamped to the valid channel range. Then it divides the value by `(k + (alpha / size) * sumSquares)^beta`.

- `size` must be a positive whole number.
- `alpha` defaults to `1e-4`.
- `beta` defaults to `0.75`.
- `k` defaults to `1.0`.

```text
NN.Functional.local_response_norm(input: Tensor, size: number, alpha?: number, beta?: number, k?: number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ { { 3 } } })
local y = LewaTorch.NN.Functional.local_response_norm(x, 1, 1, 1, 1)

print(string.format("%.4f", y:to_table()[1])) -- 0.3000
```

:::warning[Gotchas]

- The input must have at least 3 dimensions. Otherwise the call raises `local_response_norm: expected at least 3-D input`.
- `size` must be a positive integer. Otherwise the call raises `local_response_norm: size must be a positive integer`.

:::

:::note[Notes]

- The window is clamped at the channel edges, so channels near the first and last values sum only the channels that exist.
- The sum uses the original input values and the same spatial position. Other positions do not affect the result.

:::

## Combine the methods

These recipes mix the functions on this page. Use them after you understand each function on its own.

### Normalize then scale to unit length

```lua
local x = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local centered = LewaTorch.NN.Norm.layer_norm(x, { 3 })
local scaled = LewaTorch.NN.Functional.normalize(centered)

print(table.concat(scaled.shape, " ")) -- 2 3
```

### Train with batch statistics, then evaluate with saved statistics

```lua
local F = LewaTorch.NN.Functional
local runningMean = LewaTorch.tensor({ 0, 0 })
local runningVar = LewaTorch.tensor({ 1, 1 })

local trainBatch = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
F.batch_norm(trainBatch, runningMean, runningVar, nil, nil, true)

local evalBatch = LewaTorch.tensor({ { 2, 3 } })
local out = F.batch_norm(evalBatch, runningMean, runningVar, nil, nil, false)
print(table.concat(out.shape, " ")) -- 1 2
```

### Normalize each image and damp nearby channels

```lua
local F = LewaTorch.NN.Functional
local image = LewaTorch.tensor({ { { 1, 3 }, { 2, 4 } } })
local normed = F.instance_norm(image)
local smoothed = F.local_response_norm(normed, 2)

print(table.concat(smoothed.shape, " ")) -- 1 2 2
```

### Normalize rows with a learned scale

```lua
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local weight = LewaTorch.tensor({ 1, 2 })
local y = LewaTorch.NN.Norm.rms_norm(x, { 2 }, weight)

print(table.concat(y.shape, " ")) -- 2 2
print(string.format("%.4f", y:to_table()[2])) -- 2.5298
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `normalizedShape does not match input shape` | The table does not equal the trailing sizes of `x`. | Pass the exact trailing sizes, for example `{ 3 }` for input shape `{ 2, 3 }`. |
| `normalizedShape has too many dimensions` | The table has more entries than `x` has dimensions. | Use no more entries than `x.ndim`. |
| `batch_norm: expected 2-D to 5-D input` | A 1-D input was passed. | Use shape `{ N, C }` or higher. |
| `instance_norm: use_input_stats=false needs running_mean and running_var` | `use_input_stats` was `false` without buffers. | Pass both buffers, or keep the default `true`. |
| Running statistics never change | `training = true` was not passed to `batch_norm`. | Pass `true` as the sixth argument. |
| `batch_norm: running_mean/running_var must have C elements` | Buffer length differs from the channel count. | Make each buffer have exactly `C` elements. |
| A `{ C }` weight fails to broadcast on a 3-D input in `layer_norm` | The weight is applied by broadcasting, not aligned to the channel axis. | Pass a shape such as `{ 1, C, 1 }`. |
| `eps` error | A value of `0` or less was passed to `layer_norm` or `rms_norm`. | Pass a positive number, or omit it for the default `1e-5`. |

## Next steps

- [Neural Network Functions](./nn.md): the overview of all `LewaTorch.NN` tables.
- [Activations](./nn-activations.md): functions such as `relu`, `sigmoid`, and `softmax`.
- [Losses](./nn-losses.md): functions that measure how wrong a prediction is.
- [Normalization layers](./modules-layers.md): the module classes that create and store `weight`, `bias`, and running statistics for you.
