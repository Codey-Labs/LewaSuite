---
description: "Use LewaTorch layer modules: core layers, activation modules, dropout layers, and normalization layers, each with its own use case, example, and tips."
---

# Layers: Core, Activations, Dropout, and Normalization

This page documents the layer classes in `LewaTorch.Modules` that hold weights, apply simple rules, or normalize numbers: core layers, activation layers, dropout layers, and normalization layers. Every class here builds on the base `Module` class. For parameters, buffers, training mode, hooks, state dicts, and containers, see [Modules](./modules.md). For convolution, pooling, resampling, padding, recurrent, transformer, and lazy layers, see [Convolution and Sequence Layers](./modules-conv-sequence.md).

:::info[Script setup]

Every example on this page assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## What a layer is

A layer is a small object that holds a rule and, in some cases, numbers it learns. You build it with `Layer.new(...)`, then call it like a function: `local out = layer(input)`. The call runs the layer's `forward` method. A layer can hold:

- **Parameters**: tensors the optimizer updates during training, such as `weight` and `bias`. They start with `requires_grad = true`.
- **Buffers**: tensors saved with the layer but not updated by gradients, such as running averages.
- **Options**: plain numbers such as `eps`, `p`, or `dim`.

Calling a layer returns a new tensor. Layers without learnable numbers, such as `ReLU` or `Dropout`, still work inside `Sequential` and checkpoints because they share the same base class.

Most layers start with random numbers. Call `LewaTorch.seed(seed)` before you build the layers when you need the same starting values on every run. A layer example in this page never prints exact random values; it prints shapes or exact fixed results.

Some layers behave differently while training and while checking results. Call `model:eval()` before validation and `model:train()` before training. See [Training mode](./modules.md).

## Which layer should I use?

| Goal | Layer | Details |
| --- | --- | --- |
| Apply a learned linear rule to a vector or batch | `Linear` | [Linear](#linear) |
| Combine two inputs with a learned interaction | `Bilinear` | [Bilinear](#bilinear) |
| Apply a `Linear` layer to each step of a 3-D batch | `Linear3d.Apply` | [Linear3d](#linear3d) |
| Turn whole-number IDs into learned vectors | `Embedding` | [Embedding](#embedding) |
| Average or sum several embeddings into one vector | `EmbeddingBag` | [EmbeddingBag](#embeddingbag) |
| Clamp negative values to zero | `ReLU` | [ReLU](#relu) |
| Scale numbers into a smooth range for a probability or gate | `Sigmoid`, `Softmax`, `LogSoftmax` | [Sigmoid](#sigmoid), [Softmax](#softmax) |
| Reduce overfitting while training | `Dropout` and its variants | [Dropout](#dropout) |
| Normalize the last dimensions of one sample | `LayerNorm`, `RMSNorm` | [LayerNorm](#layernorm) |
| Normalize a batch of feature maps | `BatchNorm1d`, `BatchNorm2d`, `BatchNorm3d` | [BatchNorm1d](#batchnorm1d) |
| Normalize each sample's map separately | `InstanceNorm1d`, `InstanceNorm2d`, `InstanceNorm3d` | [InstanceNorm1d](#instancenorm1d) |
| Normalize channels in small groups | `GroupNorm` | [GroupNorm](#groupnorm) |
| Normalize across nearby channels | `LocalResponseNorm` | [LocalResponseNorm](#localresponsenorm) |

## Core layers

### Linear

**Use case:** Apply a learned linear rule, `input @ weight^T + bias`, to a vector or a batch of vectors. This is the main building block of most models.

`Linear` stores `weight` with shape `{out_features, in_features}` and, when enabled, `bias` with shape `{out_features}`. The weight starts with random uniform values around zero (scaled like Xavier uniform), and the bias starts at zero. Both are registered parameters, so an optimizer can update them.

```text
Modules.Linear.new(in_features, out_features, useBias?, rng?) -> Linear
linear:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Linear.new(4, 2)
local input = LewaTorch.tensor(1, { 8, 4 })
local out = layer(input)
print(table.concat(out.shape, " ")) -- 8 2
print(table.concat(layer.weight.shape, " ")) -- 2 4
```

:::tip[Tips]

- `rng` is an optional function that returns a number in `[0, 1)`. Use it to control weight start values without changing the global random stream.
- To apply the same layer to a 3-D `{B, T, E}` tensor, use [Linear3d](#linear3d).

:::

:::warning[Gotchas]

- `useBias` defaults to `true`. Pass `false` to omit the bias parameter. Any value other than a boolean or `nil` raises an error.
- The input has shape `{in_features}` (1-D) or `{batch, in_features}` (2-D). Any other rank raises `Linear:forward only supports 1D or 2D input`.
- The stateless function form is `NN.Functional.linear(input, weight, bias?)`. Note that its weight shape is `{in_features, out_features}`, the reverse of the module weight shape. See [Other functional operations](./nn-functional-other.md).

:::

### Bilinear

**Use case:** Combine two related inputs with a learned interaction, such as a question vector and a context vector, to produce one output vector.

`Bilinear` stores `weight` with shape `{out_features, in1_features, in2_features}` and an optional `bias` with shape `{out_features}`. Its output combines each row of `input1`, the weight, and the matching row of `input2`, then adds the bias. Weight values start random and the bias starts at zero.

```text
Modules.Bilinear.new(in1_features, in2_features, out_features, useBias?) -> Bilinear
bilinear:forward(input1, input2) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Bilinear.new(3, 4, 5)
local a = LewaTorch.tensor(1, { 2, 3 })
local b = LewaTorch.tensor(1, { 2, 4 })
local out = layer(a, b)
print(table.concat(out.shape, " ")) -- 2 5
```

:::tip[Tips]

- `useBias` defaults to `true`. Pass `false` to omit the bias.
- For a stateless call with explicit weights, use `NN.Functional.bilinear`. See [Other functional operations](./nn-functional-other.md).

:::

:::warning[Gotcha]

- Both inputs must be 2-D, `{batch, in1_features}` and `{batch, in2_features}`, and the batch sizes must match.

:::

### Linear3d

**Use case:** Apply a `Linear` layer to the last dimension of a 3-D `{B, T, E}` tensor without reshaping it yourself.

`Linear3d` is a helper table, not a layer class. `Linear3d.Apply(linear, x)` reshapes `x` to 2-D, runs the given `Linear` layer through its `forward` method, and reshapes the result back to 3-D. The output has shape `{B, T, out_features}`.

```text
Modules.Linear3d.Apply(linear, x) -> Tensor
```

```lua
local projection = LewaTorch.Modules.Linear.new(4, 6)
local x = LewaTorch.tensor(1, { 2, 3, 4 })
local y = LewaTorch.Modules.Linear3d.Apply(projection, x)
print(table.concat(y.shape, " ")) -- 2 3 6
```

:::warning[Gotchas]

- The input must be 3-D. A 2-D or 4-D input raises `Linear3d.Apply needs 3D [B,T,E] input`.
- `Apply` calls the layer's `forward` method directly. Forward hooks registered on the `Linear` layer do not run.
- The hidden size must match the last dimension of `x`, just as with `Linear`.

:::

### Embedding

**Use case:** Turn whole-number IDs, such as word or token IDs, into learned vectors. Use it as the first layer of a text model.

`Embedding` stores a lookup table `weight` with shape `{num_embeddings, embedding_dim}`. Weight values start with small random numbers around zero. On a forward call, each ID `i` selects row `i` of `weight`. IDs are **1-based**, so the valid range is `1` to `num_embeddings`.

```text
Modules.Embedding.new(num_embeddings, embedding_dim, rng?) -> Embedding
embedding:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Embedding.new(10, 4)
local ids = LewaTorch.tensor({ 1, 4, 9 }, { 3 }, nil, LewaTorch.Enums.DType.Int64)
local vectors = layer(ids)
print(table.concat(vectors.shape, " ")) -- 3 4
```

:::warning[Gotchas]

- IDs must be whole numbers in `1..num_embeddings`. An ID outside that range raises `Embedding index out of range`. If your data counts from `0`, add `1` first.
- The input can be 1-D `{N}` or 2-D `{B, T}`. The output has shape `{N, embedding_dim}` or `{B, T, embedding_dim}`. Other ranks raise an error.

:::

:::note[Notes]

- `Int64` is the intended ID dtype, but any numeric tensor whose values are whole numbers in range also works. The layer converts the IDs to `Int64` internally.
- The layer caches the converted flat ID list for the last input tensor. Editing the input in place makes the next call convert it again, so you always get fresh IDs.
- Repeated IDs select the same row, and during backward the gradient adds up on that row.
- `rng` is an optional random function in `[0, 1)` for weight setup.

:::

### EmbeddingBag

**Use case:** Summarize a bag of token IDs into one vector by averaging, summing, or taking the maximum of their embeddings. Use it for bag-of-words text or variable-length history features.

`EmbeddingBag` stores `weight` with shape `{num_embeddings, embedding_dim}`. Weight values start small and random. A forward call looks up the embeddings and reduces each bag with the selected `mode`: `"mean"` (default), `"sum"`, or `"max"`.

```text
Modules.EmbeddingBag.new(num_embeddings, embedding_dim, mode?, include_last_offset?, padding_idx?) -> EmbeddingBag
embeddingBag:forward(input, offsets?, per_sample_weights?) -> Tensor
```

```lua
local layer = LewaTorch.Modules.EmbeddingBag.new(6, 4)
local ids = LewaTorch.tensor({ 1, 2, 1, 4, 5 }, { 5 }, nil, LewaTorch.Enums.DType.Int64)
local out = layer(ids, { 0, 2 })
print(table.concat(out.shape, " ")) -- 2 4
```

:::warning[Gotchas]

- IDs are 1-based in `1..num_embeddings`. Offsets are **0-based** start positions into the flat ID list, which matches common checkpoint formats. This mix of bases is easy to get wrong.
- With `include_last_offset = true`, the last offset is the end marker, so the output has `#offsets - 1` bags.
- A 2-D input `{bags, length}` treats each row as one bag and ignores `offsets`. Every row must contain valid IDs.
- `padding_idx` is accepted for source compatibility but is not used in this build.
- The module default `mode` is `"mean"`. The stateless function `NN.Functional.embedding_bag` defaults to `"sum"`. See [Convolution and Pooling](./nn-functional-conv-pool.md).
- `mode` must be exactly `"mean"`, `"sum"`, or `"max"`. Other strings raise an error.

:::

:::note[Notes]

- With a 1-D input and no `offsets`, all IDs form one bag. The output always has shape `{numberOfBags, embedding_dim}`.
- `per_sample_weights` is optional. It multiplies each looked-up vector before the reduction. For 1-D input it has one value per token; for 2-D input it matches the input shape.

:::

## Activation layers

Activation layers wrap the stateless activation functions in `NN.Activations` and `NN.Functional`. They have no parameters or buffers. Their value is convenient use inside `Sequential`, saved model descriptions, and checkpoints. Each layer returns a new tensor with the same shape as the input. For formulas, selection advice, and function forms, see [Activations](./nn-activations.md).

:::warning[Gotcha for all activation layers]

Several constructors accept an `inplace` argument for compatibility. In this build, none of these modules changes the input tensor in place. Do not rely on `inplace = true` to save memory.

:::

### ReLU

**Use case:** Replace negative numbers with `0` and keep positive numbers. This is the default choice for many hidden layers.

`ReLU` computes `max(x, 0)` for every element.

```text
Modules.ReLU.new() -> ReLU
relu:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.ReLU.new()
local x = LewaTorch.tensor({ -2, 0, 2 })
print(table.concat(layer(x):to_table(), " ")) -- 0 0 2
```

### ReLU6

**Use case:** Limit a ReLU output to the range `0` to `6`, common in small vision models.

`ReLU6` clamps every element to `[0, 6]`. It accepts an `inplace` argument but ignores it.

```text
Modules.ReLU6.new(inplace?) -> ReLU6
relu6:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.ReLU6.new()
local x = LewaTorch.tensor({ -2, 3, 8 })
print(table.concat(layer(x):to_table(), " ")) -- 0 3 6
```

### Gelu

**Use case:** Use a smooth zero-to-identity curve instead of the sharp corner of ReLU. Common in transformer models.

`Gelu` scales each value by a smooth gate. The layer uses the tanh approximation.

```text
Modules.Gelu.new() -> Gelu
gelu:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Gelu.new()
local x = LewaTorch.tensor({ 0 })
print(table.concat(layer(x):to_table(), " ")) -- 0
```

:::warning[Gotcha]

- `gelu_exact` exists in `NN.Activations`, but in this build its behavior matches `gelu` because Luau has no `math.erf`. See [Activations](./nn-activations.md).

:::

### Sigmoid

**Use case:** Turn each number into a value between `0` and `1`, such as an independent probability.

`Sigmoid` computes `1 / (1 + exp(-x))` for every element.

```text
Modules.Sigmoid.new() -> Sigmoid
sigmoid:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Sigmoid.new()
local x = LewaTorch.tensor({ 0 })
print(table.concat(layer(x):to_table(), " ")) -- 0.5
```

### Tanh

**Use case:** Squash values into `-1` to `1`, useful for gates and small control values.

`Tanh` computes the hyperbolic tangent of every element.

```text
Modules.Tanh.new() -> Tanh
tanh:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Tanh.new()
local x = LewaTorch.tensor({ 0 })
print(table.concat(layer(x):to_table(), " ")) -- 0
```

### SiLU

**Use case:** Use a smooth activation that stays close to zero for negative values and grows for positive values. Common in modern language models.

`SiLU` computes `x * sigmoid(x)`.

```text
Modules.SiLU.new() -> SiLU
silu:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.SiLU.new()
local x = LewaTorch.tensor({ 0 })
print(table.concat(layer(x):to_table(), " ")) -- 0
```

### LeakyReLU

**Use case:** Keep a small slope for negative values so those values still pass a gradient.

`LeakyReLU` returns `x` for positive values and `slope * x` for negative values. The slope defaults to `0.01`.

```text
Modules.LeakyReLU.new(negativeSlope?) -> LeakyReLU
leakyReLU:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.LeakyReLU.new(0.5)
local x = LewaTorch.tensor({ -2, 2 })
print(table.concat(layer(x):to_table(), " ")) -- -1 2
```

### ELU

**Use case:** Use a smooth curve for negative values that approaches `-alpha`.

`ELU` returns `x` for positive values and `alpha * (exp(x) - 1)` for negative values. `alpha` defaults to `1`.

```text
Modules.ELU.new(alpha?) -> ELU
elu:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.ELU.new()
local x = LewaTorch.tensor({ 0, 1 })
print(table.concat(layer(x):to_table(), " ")) -- 0 1
```

### CELU

**Use case:** Use a smoothly changing ELU so the curve has a continuous slope at zero.

`CELU` uses `alpha * (exp(x / alpha) - 1)` for negative values and `x` for positive values. `alpha` defaults to `1`.

```text
Modules.CELU.new(alpha?, inplace?) -> CELU
celu:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.CELU.new()
local x = LewaTorch.tensor({ 0 })
print(table.concat(layer(x):to_table(), " ")) -- 0
```

### SELU

**Use case:** Use a self-normalizing activation that keeps a stable mean and variance in deep stacks.

`SELU` scales ELU with fixed constants chosen for self-normalization.

```text
Modules.SELU.new(inplace?) -> SELU
selu:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.SELU.new()
local x = LewaTorch.tensor({ 0 })
print(table.concat(layer(x):to_table(), " ")) -- 0
```

### PReLU

**Use case:** Let the network learn the slope for negative values instead of fixing it.

`PReLU` stores a learnable `weight` parameter with `num_parameters` entries. Negative inputs are multiplied by the matching weight. Positive inputs pass unchanged. `num_parameters` defaults to `1`, and each weight starts at `init` (default `0.25`).

```text
Modules.PReLU.new(num_parameters?, init?) -> PReLU
prelu:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.PReLU.new()
local x = LewaTorch.tensor({ -2, 0, 2 })
print(table.concat(layer(x):to_table(), " ")) -- -0.5 0 2
```

:::warning[Gotchas]

- With `num_parameters = 1`, the single weight applies to every element. A larger weight must broadcast correctly to the input.
- `init` sets the starting slope; the default `0.25` is not the same as `LeakyReLU`'s `0.01`.

:::

:::note[Note]

- The weight is a parameter, so an optimizer updates it during training.

:::

### RReLU

**Use case:** Use a leaky slope that changes randomly during training as a regularizer.

`RReLU` picks a random slope in `[lower, upper]` for negative values during training. In eval mode it uses a fixed slope. `lower` defaults to `1/8` and `upper` defaults to `1/3`. The random choice uses `math.random`, so `LewaTorch.seed` controls it.

```text
Modules.RReLU.new(lower?, upper?, inplace?) -> RReLU
rrelu:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.RReLU.new()
local x = LewaTorch.tensor({ -2, 0, 2 })
print(table.concat(layer(x).shape, " ")) -- 3
```

:::tip[Tip]

- Call `model:eval()` before validation so the slope no longer changes at random.

:::

:::warning[Gotcha]

- The `inplace` argument is stored but not used.

:::

### Softplus

**Use case:** Use a smooth version of ReLU that never becomes exactly zero.

`Softplus` computes `log(1 + exp(beta * x)) / beta`. When `beta * x` passes `threshold`, it returns `x` to avoid overflow. `beta` defaults to `1` and `threshold` defaults to `20`.

```text
Modules.Softplus.new(beta?, threshold?) -> Softplus
softplus:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Softplus.new()
local x = LewaTorch.tensor({ 25 })
print(table.concat(layer(x):to_table(), " ")) -- 25
```

:::warning[Gotcha]

- `beta` must be positive.

:::

:::note[Notes]

- Large positive inputs return the input unchanged once `beta * x > threshold`.
- Large negative inputs return `exp(beta * x) / beta` to avoid overflow.

:::

### Softsign

**Use case:** Use a smooth curve with `-1` and `1` limits, as a cheaper alternative to `Tanh`.

`Softsign` computes `x / (1 + abs(x))`.

```text
Modules.Softsign.new() -> Softsign
softsign:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Softsign.new()
local x = LewaTorch.tensor({ -1, 0, 1 })
print(table.concat(layer(x):to_table(), " ")) -- -0.5 0 0.5
```

### LogSigmoid

**Use case:** Get the log of the sigmoid of each value in a numerically stable way. Pair it with `NLLLoss`.

`LogSigmoid` computes `log(sigmoid(x))` without underflow for very negative values.

```text
Modules.LogSigmoid.new() -> LogSigmoid
logSigmoid:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.LogSigmoid.new()
local x = LewaTorch.tensor({ 0, 1 })
print(table.concat(layer(x).shape, " ")) -- 2
```

### Hardtanh

**Use case:** Clamp values into a fixed range, such as `-1` to `1`, common in small recurrent models.

`Hardtanh` clamps every element to `[min_val, max_val]`. `min_val` defaults to `-1` and `max_val` defaults to `1`.

```text
Modules.Hardtanh.new(min_val?, max_val?, inplace?) -> Hardtanh
hardtanh:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Hardtanh.new()
local x = LewaTorch.tensor({ -2, 0, 2 })
print(table.concat(layer(x):to_table(), " ")) -- -1 0 1
```

:::warning[Gotchas]

- The `inplace` argument is stored but not used.
- Values outside the range have zero gradient, so keep the range wide enough for your data.

:::

### Hardsigmoid

**Use case:** Use a cheap piecewise-linear approximation of sigmoid on limited hardware.

`Hardsigmoid` computes `clamp(x + 3, 0, 6) / 6`.

```text
Modules.Hardsigmoid.new(inplace?) -> Hardsigmoid
hardsigmoid:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Hardsigmoid.new()
local x = LewaTorch.tensor({ -3, 0, 3 })
print(table.concat(layer(x):to_table(), " ")) -- 0 0.5 1
```

:::warning[Gotcha]

- The `inplace` argument is stored but not used.

:::

:::note[Note]

- Inputs at or below `-3` return `0`. Inputs at or above `3` return `1`.

:::

### Hardswish

**Use case:** Use a cheap approximation of SiLU, common in mobile vision models.

`Hardswish` computes `x * clamp(x + 3, 0, 6) / 6`.

```text
Modules.Hardswish.new(inplace?) -> Hardswish
hardswish:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Hardswish.new()
local x = LewaTorch.tensor({ -3, 0, 3 })
print(table.concat(layer(x):to_table(), " ")) -- 0 0 3
```

:::warning[Gotcha]

- The `inplace` argument is stored but not used.

:::

### Mish

**Use case:** Use a smooth activation similar to SiLU with a slightly heavier negative tail.

`Mish` computes `x * tanh(softplus(x))`.

```text
Modules.Mish.new(inplace?) -> Mish
mish:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Mish.new()
local x = LewaTorch.tensor({ 0 })
print(table.concat(layer(x):to_table(), " ")) -- 0
```

:::warning[Gotcha]

- The `inplace` argument is stored but not used.

:::

### GLU

**Use case:** Let one half of the last dimension control a gate over the other half in a gated network.

`GLU` splits the chosen dimension into two equal halves, applies `sigmoid` to the second half, and multiplies the first half by it. `dim` defaults to the last dimension. The chosen dimension must have an even size, and the output has half that size.

```text
Modules.GLU.new(dim?) -> GLU
glu:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.GLU.new()
local x = LewaTorch.tensor({ { 1, 2, 3, 4 } })
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 2
```

:::warning[Gotchas]

- `dim` must be a non-zero integer or `nil`. Negative values such as `-1` are mapped to a dimension from the end.
- The dimension size must be even. An odd size raises an error.

:::

:::note[Note]

- `GLU` multiplies the first half by `sigmoid(second half)`. The variants `reglu`, `geglu`, and `swiglu` in `NN.Activations` apply other gates; see [Activations](./nn-activations.md).

:::

### Softmax

**Use case:** Turn one line of numbers into probabilities that add to `1`. Use it on the class dimension for classifications.

`Softmax` applies softmax along `dim`. With no `dim`, it uses the last dimension.

```text
Modules.Softmax.new(dim?) -> Softmax
softmax:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Softmax.new(1)
local x = LewaTorch.tensor({ 0, 0 })
print(table.concat(layer(x):to_table(), " ")) -- 0.5 0.5
```

:::warning[Gotchas]

- `dim` must be a non-zero integer or `nil`. `0`, a fraction, or another type raises an error.
- Prefer positive dimension numbers. Negative dimension mapping is not consistent across all activation functions.
- Use raw scores (logits) with `CrossEntropyLoss`, and use `LogSoftmax` output with `NLLLoss`. Do not apply `Softmax` before either loss. See [Losses](./nn-losses.md).

:::

### Softmax2d

**Use case:** Apply softmax over dimension `2` of a 3-D or 4-D tensor, such as one score map per class.

`Softmax2d` always calls softmax along dimension `2`.

```text
Modules.Softmax2d.new() -> Softmax2d
softmax2d:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Softmax2d.new()
local x = LewaTorch.tensor({ { { 0, 0 }, { 0, 0 } } })
print(table.concat(layer(x):to_table(), " ")) -- 0.5 0.5 0.5 0.5
```

:::warning[Gotcha]

- Dimension `2` must exist. A 1-D input fails.

:::

:::note[Note]

- Every slice along dimension `2` sums to `1`.

:::

### LogSoftmax

**Use case:** Get log probabilities along one dimension in a stable way. Pair it with `NLLLoss`.

`LogSoftmax` computes `log(softmax(x))` along `dim`. `dim` defaults to `-1`, which this layer maps to the last dimension.

```text
Modules.LogSoftmax.new(dim?) -> LogSoftmax
logSoftmax:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.LogSoftmax.new()
local x = LewaTorch.tensor({ 0, 0 })
print(table.concat(layer(x).shape, " ")) -- 2
```

:::tip[Tip]

- Use `LogSoftmax` with `NLLLoss`; use raw logits with `CrossEntropyLoss`.

:::

:::warning[Gotcha]

- `dim` must be a non-zero integer or `nil`.

:::

:::note[Note]

- The layer accepts negative `dim` values and maps them from the end.

:::

### Softmin

**Use case:** Apply a softmax to the negative of the input, so smaller numbers get larger probabilities.

`Softmin` computes `softmax(-x)` along `dim`.

```text
Modules.Softmin.new(dim?) -> Softmin
softmin:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Softmin.new()
local x = LewaTorch.tensor({ 0, 0 })
print(table.concat(layer(x):to_table(), " ")) -- 0.5 0.5
```

:::warning[Gotcha]

- The layer does not validate `dim` at construction. Pass a dimension that exists in your input.

:::

:::note[Note]

- `dim` is optional and goes directly to `NN.Functional.softmin`.

:::

### Threshold

**Use case:** Keep values above a cutoff and replace all other values with a fixed number.

`Threshold` keeps `x` when `x > threshold`. For any other value it returns `value`. Both `threshold` and `value` are required numbers.

```text
Modules.Threshold.new(threshold, value) -> Threshold
threshold:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Threshold.new(0, -5)
local x = LewaTorch.tensor({ -1, 0, 2 })
print(table.concat(layer(x):to_table(), " ")) -- -5 -5 2
```

:::warning[Gotcha]

- The test is strict: a value equal to `threshold` is replaced by `value`.

:::

:::note[Note]

- The gradient is zero where the replacement happens.

:::

### Hardshrink

**Use case:** Set small values near zero to exactly zero and keep larger values unchanged.

`Hardshrink` returns `0` when `abs(x) <= lambd`, and `x` otherwise. `lambd` defaults to `0.5`.

```text
Modules.Hardshrink.new(lambd?) -> Hardshrink
hardshrink:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Hardshrink.new()
local x = LewaTorch.tensor({ -1, 0, 1 })
print(table.concat(layer(x):to_table(), " ")) -- -1 0 1
```

:::warning[Gotcha]

- `lambd` must be non-negative.

:::

:::note[Note]

- Values with `abs(x) == lambd` become `0`.

:::

### Softshrink

**Use case:** Shrink values toward zero by a fixed amount and set the middle range to zero.

`Softshrink` subtracts `lambd` from values above `lambd`, adds `lambd` to values below `-lambd`, and returns `0` in the middle. `lambd` defaults to `0.5`.

```text
Modules.Softshrink.new(lambd?) -> Softshrink
softshrink:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Softshrink.new()
local x = LewaTorch.tensor({ -1, 0, 1 })
print(table.concat(layer(x):to_table(), " ")) -- -0.5 0 0.5
```

:::warning[Gotcha]

- `lambd` must be non-negative.

:::

:::note[Note]

- The output shrinks by `lambd` so gradients stay continuous.

:::

### Tanhshrink

**Use case:** Subtract the hyperbolic tangent from the value, `x - tanh(x)`, for examples where small values should be pulled toward zero.

```text
Modules.Tanhshrink.new() -> Tanhshrink
tanhshrink:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Tanhshrink.new()
local x = LewaTorch.tensor({ 0 })
print(table.concat(layer(x):to_table(), " ")) -- 0
```

## Dropout layers

Dropout sets a random part of the input to zero during training and scales the rest so the expected size stays the same. In eval mode, dropout returns the input unchanged. Always switch between `model:train()` and `model:eval()` when you change modes. See [Modules](./modules.md).

### Dropout

**Use case:** Reduce overfitting in dense networks by dropping single elements at random.

`Dropout` zeroes each element with probability `p` during training and multiplies the kept elements by `1 / (1 - p)`. During eval mode it returns the input unchanged. `p` defaults to `0.5`.

```text
Modules.Dropout.new(p?, rng?) -> Dropout
dropout:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Dropout.new(0.5)
local x = LewaTorch.tensor(1, { 2, 3 })
local out = layer(x)
print(table.concat(out.shape, " ")) -- 2 3
```

:::warning[Gotcha]

- `p` must be a number in `[0, 1]`. Values outside that range raise `Dropout p must be a number in [0, 1]`.

:::

:::note[Notes]

- `p = 0` always returns the input. `p = 1` zeroes the whole input.
- `rng` is an optional function that returns numbers in `[0, 1)`. It replaces `math.random` for the mask, which makes the mask repeatable with your own random source.
- The mask is created once and reused during backward.

:::

### Dropout1d

**Use case:** Drop whole channels of a 1-D sequence during training, so the model does not depend on one feature channel.

`Dropout1d` picks one keep-or-drop decision for each channel and applies it to all positions in that channel. `p` defaults to `0.5`.

```text
Modules.Dropout1d.new(p?) -> Dropout1d
dropout1d:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Dropout1d.new()
local x = LewaTorch.tensor(1, { 2, 3, 2 })
local out = layer(x)
print(table.concat(out.shape, " ")) -- 2 3 2
```

:::warning[Gotchas]

- `p` must be in `[0, 1]`.
- The layer does not accept a custom `rng`; it uses `math.random`, controlled by `LewaTorch.seed`.

:::

:::note[Note]

- For tensors with at least 3 dimensions, the channel axis is dimension `2`. For 2-D or 1-D input, the last axis is treated as channels.

:::

### Dropout2d

**Use case:** Drop whole feature maps in a convolution network so the model does not depend on one map.

`Dropout2d` picks one keep-or-drop decision for each channel and applies it across the spatial positions of that channel and sample. `p` defaults to `0.5`.

```text
Modules.Dropout2d.new(p?) -> Dropout2d
dropout2d:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Dropout2d.new()
local x = LewaTorch.tensor(1, { 1, 2, 2, 2 })
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 2 2 2
```

:::warning[Gotchas]

- `p` must be in `[0, 1]`.
- The layer uses `math.random`, not a custom `rng`.

:::

:::note[Note]

- Input is normally 4-D `{N, C, H, W}`. The channel axis is dimension `2`.

:::

### Dropout3d

**Use case:** Drop whole channels of 3-D feature maps during training.

`Dropout3d` works like `Dropout2d` on 5-D input `{N, C, D, H, W}`. `p` defaults to `0.5`.

```text
Modules.Dropout3d.new(p?) -> Dropout3d
dropout3d:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Dropout3d.new()
local x = LewaTorch.tensor(1, { 1, 1, 2, 2, 2 })
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 2 2 2
```

:::warning[Gotchas]

- `p` must be in `[0, 1]`.
- The layer uses `math.random`, not a custom `rng`.

:::

:::note[Note]

- The channel axis is dimension `2`.

:::

## Normalization layers

Normalization rescales numbers so they sit around a stable center and spread. Each normalization layer has a constructor option for `eps`, a tiny number added to avoid division by zero (default `1e-5`), and layers with learnable affine terms (`weight` and `bias`) start with weight `1` and bias `0`. The stateless functions are documented on [Normalization](./nn-normalization.md).

### LayerNorm

**Use case:** Normalize the last dimensions of each sample. Common in transformer blocks and networks whose batch size changes.

`LayerNorm` subtracts the mean and divides by the standard deviation over the trailing dimensions that match `normalizedShape`. It then scales by a learnable `weight` and adds a learnable `bias`, both with shape `normalizedShape`.

```text
Modules.LayerNorm.new(normalizedShape, eps?) -> LayerNorm
layerNorm:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.LayerNorm.new(2)
local x = LewaTorch.tensor({ { 1, 3 }, { 2, 4 } })
print(table.concat(layer(x).shape, " ")) -- 2 2
```

:::warning[Gotchas]

- `normalizedShape` can be a positive integer or a non-empty table of positive integers. Other values raise an error.
- `eps` defaults to `1e-5`. It must be a finite number `>= 0`.
- The trailing dimensions of the input must match `normalizedShape`.

:::

:::note[Note]

- `LayerNorm` keeps no running statistics, so `train()` and `eval()` behave the same.

:::

### RMSNorm

**Use case:** Normalize the last dimensions without subtracting the mean. It is cheaper than `LayerNorm` and common in modern language models.

`RMSNorm` divides each group by the root of the mean square, then multiplies by a learnable `weight` with shape `normalizedShape`. There is no bias.

```text
Modules.RMSNorm.new(normalizedShape, eps?) -> RMSNorm
rmsNorm:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.RMSNorm.new(2)
local x = LewaTorch.tensor({ { 1, 3 }, { 2, 4 } })
print(table.concat(layer(x).shape, " ")) -- 2 2
```

:::note[Notes]

- `normalizedShape` can be a positive integer or a shape table. A scalar value is converted to a one-entry shape.
- The layer registers only `weight`, so checkpoints have no bias tensor for it.
- `eps` defaults to `1e-5`.

:::

### GroupNorm

**Use case:** Normalize a small group of channels at a time. Use it when batch sizes are too small for BatchNorm.

`GroupNorm` splits the channel axis into `num_groups` equal groups and normalizes each group. It has optional learnable `weight` and `bias` with shape `{num_channels}`.

```text
Modules.GroupNorm.new(num_groups, num_channels, eps?, affine?) -> GroupNorm
groupNorm:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.GroupNorm.new(2, 4)
local x = LewaTorch.tensor(1, { 1, 4, 2 })
print(table.concat(layer(x).shape, " ")) -- 1 4 2
```

:::tip[Tip]

- `affine` defaults to `true`. Pass `false` to omit the learnable `weight` and `bias`.

:::

:::warning[Gotchas]

- `num_channels` must divide evenly by `num_groups`. Otherwise the constructor raises `GroupNorm: channels must be divisible by num_groups`.
- The input must have at least 2 dimensions, and dimension `2` must have `num_channels` entries.

:::

:::note[Note]

- `eps` defaults to `1e-5`. GroupNorm keeps no running statistics.

:::

### BatchNorm1d

**Use case:** Normalize a batch of feature vectors or short sequences during training, then reuse the stored averages in eval mode.

`BatchNorm1d` normalizes each channel over the batch. With 2-D input `{N, C}` it averages over dimension `1`. With 3-D input `{N, C, L}` it averages over dimensions `1` and `3`. It registers `running_mean`, `running_var`, and `num_batches_tracked` buffers when running statistics are tracked.

```text
Modules.BatchNorm1d.new(num_features, eps?, momentum?, affine?, track_running_stats?) -> BatchNorm1d
batchNorm1d:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.BatchNorm1d.new(2)
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
print(table.concat(layer(x).shape, " ")) -- 2 2
```

:::warning[Gotcha]

- The input must be 2-D or 3-D. Other ranks raise `BatchNorm1d expects 2-D or 3-D input`.

:::

:::note[Notes]

- `affine` defaults to `true` and registers a learnable `weight` and `bias` per feature.
- `track_running_stats` defaults to `true`. `eps` defaults to `1e-5` and `momentum` defaults to `0.1`.
- During training, the layer updates the running buffers and uses batch statistics. During eval, it uses the stored running buffers.
- `num_batches_tracked` counts training calls.

:::

### BatchNorm2d

**Use case:** Normalize each channel of an image batch over the batch and spatial positions.

`BatchNorm2d` expects 4-D input `{N, C, H, W}` and averages over dimensions `1`, `3`, and `4`. The channel count must equal `num_features`.

```text
Modules.BatchNorm2d.new(num_features, eps?, momentum?, affine?, track_running_stats?) -> BatchNorm2d
batchNorm2d:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.BatchNorm2d.new(2)
local x = LewaTorch.tensor(1, { 1, 2, 2, 2 })
print(table.concat(layer(x).shape, " ")) -- 1 2 2 2
```

:::tip[Tip]

- Call `model:eval()` before validation so the layer uses the stored averages.

:::

:::warning[Gotcha]

- Any other input rank raises `BatchNorm2d expects 4-D input [N,C,H,W]`.

:::

:::note[Notes]

- `affine` defaults to `true`, and `track_running_stats` defaults to `true`.
- `eps` defaults to `1e-5` and `momentum` defaults to `0.1`.

:::

### BatchNorm3d

**Use case:** Normalize each channel of a 3-D batch, such as video frames or volume scans.

`BatchNorm3d` expects 5-D input `{N, C, D, H, W}`.

```text
Modules.BatchNorm3d.new(num_features, eps?, momentum?, affine?, track_running_stats?) -> BatchNorm3d
batchNorm3d:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.BatchNorm3d.new(2)
local x = LewaTorch.tensor(1, { 1, 2, 2, 2, 2 })
print(table.concat(layer(x).shape, " ")) -- 1 2 2 2 2
```

:::warning[Gotcha]

- Any other input rank raises `BatchNorm3d expects 5-D input [N,C,D,H,W]`.

:::

:::note[Notes]

- `affine` defaults to `true`, and `track_running_stats` defaults to `true`.
- The layer uses `NN.Functional.batch_norm` internally; see [Normalization](./nn-normalization.md).

:::

### SyncBatchNorm

**Use case:** Use a BatchNorm layer in multi-workplace code that was written for synchronized batch statistics.

`SyncBatchNorm` has the same constructor options as BatchNorm plus `process_group` and `group_size`. It accepts input from 2-D to 5-D.

```text
Modules.SyncBatchNorm.new(num_features, eps?, momentum?, affine?, track_running_stats?, process_group?, group_size?) -> SyncBatchNorm
syncBatchNorm:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.SyncBatchNorm.new(2)
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
print(table.concat(layer(x).shape, " ")) -- 2 2
```

:::warning[Gotchas]

- In this build, `process_group` and `group_size` are stored but not used. Forward runs the same single-device batch normalization as BatchNorm. Do not expect values to be shared across processes.
- The input must have 2 to 5 dimensions. Other ranks raise `SyncBatchNorm expects 2-D to 5-D input`.

:::

:::note[Note]

- `affine` defaults to `true`, and `track_running_stats` defaults to `true`.

:::

### InstanceNorm1d

**Use case:** Normalize each sample and channel of a sequence separately, useful for style transfer or small batches.

`InstanceNorm1d` normalizes each channel for each sample, so each sample keeps its own statistics. It expects 2-D or 3-D input.

```text
Modules.InstanceNorm1d.new(num_features, eps?, momentum?, affine?, track_running_stats?) -> InstanceNorm1d
instanceNorm1d:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.InstanceNorm1d.new(2)
local x = LewaTorch.tensor(1, { 1, 2, 3 })
print(table.concat(layer(x).shape, " ")) -- 1 2 3
```

:::warning[Gotchas]

- `track_running_stats` defaults to `false`, so the layer has no running buffers by default and uses each instance's own statistics.
- Inputs other than 2-D or 3-D raise `InstanceNorm1d expects 2-D or 3-D input`.

:::

:::note[Notes]

- `affine` defaults to `true`, and registers a learnable `weight` and `bias` per feature.
- A 2-D input is handled like a 3-D input with one extra position dimension, then squeezed back.

:::

### InstanceNorm2d

**Use case:** Normalize each image and channel in an image batch separately.

`InstanceNorm2d` expects 4-D input `{N, C, H, W}` and normalizes each channel of each image on its own.

```text
Modules.InstanceNorm2d.new(num_features, eps?, momentum?, affine?, track_running_stats?) -> InstanceNorm2d
instanceNorm2d:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.InstanceNorm2d.new(2)
local x = LewaTorch.tensor(1, { 1, 2, 2, 2 })
print(table.concat(layer(x).shape, " ")) -- 1 2 2 2
```

:::tip[Tip]

- `track_running_stats` defaults to `false`. Pass `true` only when you want running buffers.

:::

:::warning[Gotchas]

- Any other input rank raises `InstanceNorm2d expects 4-D input [N,C,H,W]`.
- Unlike the other InstanceNorm classes, `InstanceNorm2d` defaults `affine` to `false` when you leave it as `nil` and `track_running_stats` is not `true`. Pass `affine = true` to get the learnable `weight` and `bias`.

:::

:::note[Note]

- `eps` defaults to `1e-5`.

:::

### InstanceNorm3d

**Use case:** Normalize each 3-D volume and channel separately.

`InstanceNorm3d` expects 5-D input `{N, C, D, H, W}`.

```text
Modules.InstanceNorm3d.new(num_features, eps?, momentum?, affine?, track_running_stats?) -> InstanceNorm3d
instanceNorm3d:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.InstanceNorm3d.new(2)
local x = LewaTorch.tensor(1, { 1, 2, 2, 2, 2 })
print(table.concat(layer(x).shape, " ")) -- 1 2 2 2 2
```

:::warning[Gotchas]

- Any other input rank raises `InstanceNorm3d expects 5-D input [N,C,D,H,W]`.
- `track_running_stats` defaults to `false`.

:::

:::note[Note]

- `affine` defaults to `true`, and `eps` defaults to `1e-5`.

:::

### LocalResponseNorm

**Use case:** Normalize each channel using the energy of nearby channels, as in early image-classification models.

`LocalResponseNorm` divides each value by a power of the sum of squares of its neighbors along the channel dimension. It expects input with at least 3 dimensions.

```text
Modules.LocalResponseNorm.new(size, alpha?, beta?, k?) -> LocalResponseNorm
localResponseNorm:forward(input) -> Tensor
```

```lua
local layer = LewaTorch.Modules.LocalResponseNorm.new(3)
local x = LewaTorch.tensor(1, { 1, 4, 2 })
print(table.concat(layer(x).shape, " ")) -- 1 4 2
```

:::warning[Gotchas]

- `size` is the number of neighboring channels and must be a positive integer.
- The input must have at least 3 dimensions. The channel axis is dimension `2`.

:::

:::note[Notes]

- Defaults: `alpha = 1e-4`, `beta = 0.75`, `k = 1.0`.
- The layer keeps no parameters and no running statistics.

:::

## Combine the methods

These recipes mix the layers after you know each one on its own.

### Stack layers into a small model

```lua
local Modules = LewaTorch.Modules
local model = Modules.Sequential.new({
    Modules.Linear.new(4, 8),
    Modules.ReLU.new(),
    Modules.Dropout.new(0.1),
    Modules.Linear.new(8, 2),
})
model:eval()
local x = LewaTorch.tensor({ { 1, 2, 3, 4 }, { 5, 6, 7, 8 } })
print(table.concat(model(x).shape, " ")) -- 2 2
```

`eval()` makes `Dropout` return its input unchanged, so the example focuses on shapes.

### Embed IDs, then project each step

```lua
local Modules = LewaTorch.Modules
local embed = Modules.Embedding.new(10, 4)
local project = Modules.Linear.new(4, 6)
local ids = LewaTorch.tensor(
    { { 1, 2, 3 }, { 4, 5, 6 } },
    { 2, 3 },
    nil,
    LewaTorch.Enums.DType.Int64
)
local vectors = embed(ids)
local out = Modules.Linear3d.Apply(project, vectors)
print(table.concat(out.shape, " ")) -- 2 3 6
```

### Normalize then project

```lua
local Modules = LewaTorch.Modules
local norm = Modules.LayerNorm.new(4)
local project = Modules.Linear.new(4, 3)
local x = LewaTorch.tensor({ { 1, 2, 3, 4 }, { 5, 6, 7, 8 } })
local y = project(norm(x))
print(table.concat(y.shape, " ")) -- 2 3
```

### Build a gated block

```lua
local Modules = LewaTorch.Modules
local layers = Modules.Sequential.new({
    Modules.Linear.new(4, 8),
    Modules.GLU.new(),
    Modules.Linear.new(4, 3),
})
local x = LewaTorch.tensor({ { 1, 2, 3, 4 }, { 5, 6, 7, 8 } })
print(table.concat(layers(x).shape, " ")) -- 2 3
```

`GLU` cuts the `8`-wide output to `4`, which matches the next `Linear` input size.

## Loss modules

A loss module is a small wrapper around a loss function (a number that says how wrong a prediction is). It lives in `LewaTorch.Modules`, is created with `.new(options)`, and you call it as `criterion(prediction, target)`. The constructor options for each class, its matching function form, and examples are in [Losses](./nn-losses.md). Loss modules are still `Module` objects, so they have the same base behavior as the layers on this page: `train()`, `eval()`, `to()` (cast the dtype with `set_dtype` or `to` as described in [Modules](./modules.md)), parameter and buffer access, and no trainable parameters of their own.

| Module class | Use it for | Full guide |
| --- | --- | --- |
| `MSELoss` | Mean squared error, with `mean`, `sum`, or `none` reduction. | [`mse_loss`](./nn-losses.md#mse_lossprediction-target) |
| `L1Loss` | Mean absolute error. | [`l1_loss`](./nn-losses.md#l1_lossprediction-target) |
| `SmoothL1Loss` | Smooth absolute error that behaves like L1 for small gaps and L2 for large gaps. | [`smooth_l1_loss`](./nn-losses.md#smooth_l1_lossprediction-target-beta) |
| `HuberLoss` | Huber error, a smooth blend of L1 and L2. | [`huber_loss`](./nn-losses.md#huber_lossprediction-target-delta) |
| `BCEWithLogitsLoss` | Binary cross entropy that takes raw scores (logits) and applies the sigmoid itself. | [`binary_cross_entropy_with_logits`](./nn-losses.md#binary_cross_entropy_with_logitslogits-target) |
| `BCELoss` | Binary cross entropy that takes probabilities in `[0, 1]`. | [`binary_cross_entropy`](./nn-losses.md#binary_cross_entropyprediction-target) |
| `CrossEntropyLoss` | Multi-class classification from raw scores, with optional class weights and `ignore_index`. | [`cross_entropy`](./nn-losses.md#cross_entropyprediction-target-opts) |
| `NLLLoss` | Negative log likelihood from log probabilities (for example the output of `LogSoftmax`). | [`nll_loss`](./nn-losses.md#nll_lossprediction-target-opts) |
| `CTCLoss` | Connectionist temporal classification for sequences whose alignment is unknown. | [`ctc_loss`](./nn-losses.md#ctc_losslogprobabilities-targets-inputlengths-targetlengths-blank-reduction) |
| `KLDivLoss` | Kullback-Leibler divergence between two distributions. | [`kl_div`](./nn-losses.md#kl_divinput-target) |
| `PoissonNLLLoss` | Negative log likelihood for Poisson count data. | [`poisson_nll_loss`](./nn-losses.md#poisson_nll_lossinput-target-loginput-full-eps) |
| `GaussianNLLLoss` | Negative log likelihood for a Gaussian with a given variance. | [`gaussian_nll_loss`](./nn-losses.md#gaussian_nll_lossinput-target-variance-full-eps) |
| `MarginRankingLoss` | Rank one input above another by a margin. | [`margin_ranking_loss`](./nn-losses.md#margin_ranking_lossinput1-input2-target-margin) |
| `HingeEmbeddingLoss` | Hinge loss for pairs of embeddings. | [`hinge_embedding_loss`](./nn-losses.md#hinge_embedding_lossinput-target-margin) |
| `TripletMarginLoss` | Push an anchor closer to a positive than to a negative by a margin. | [`triplet_margin_loss`](./nn-losses.md#triplet_margin_lossanchor-positive-negative-margin-p) |
| `CosineEmbeddingLoss` | Learn similar or different directions for pairs of inputs. | [`cosine_embedding_loss`](./nn-losses.md#cosine_embedding_lossx1-x2-target-margin) |
| `MultiMarginLoss` | Multi-class margin loss. | [`multi_margin_loss`](./nn-losses.md#multi_margin_lossinput-target-p-margin-weight-reduction) |
| `SoftMarginLoss` | Two-class logistic loss between scores and `-1` or `1` targets. | [`soft_margin_loss`](./nn-losses.md#soft_margin_lossinput-target-reduction) |
| `MultiLabelMarginLoss` | Margin loss for multi-label classification. | [`multi_label_margin_loss`](./nn-losses.md#multi_label_margin_lossinput-target-reduction) |
| `MultiLabelSoftMarginLoss` | Soft margin loss for multi-label classification with `0`/`1` targets. It has no plain function form. | [`MultiLabelSoftMarginLoss`](./nn-losses.md#multilabelsoftmarginlossnewweight-reduction) |

Each of these classes is exported from `LewaTorch.Modules` (for example `LewaTorch.Modules.CrossEntropyLoss.new({ reduction = "sum" })`). See [Modules](./modules.md) for the base methods that every loss module also supports.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Linear:forward only supports 1D or 2D input` | A 3-D tensor went to `Linear`. | Use `Linear3d.Apply(layer, x)` or reshape the input. |
| `Embedding index out of range` | An ID is `0`, negative, a fraction, or above `num_embeddings`. | Use whole numbers in `1..num_embeddings`. |
| `EmbeddingBag: ... token ids must be integers in 1..N` | A token ID is outside the table. | Check the IDs, not the offsets. |
| `EmbeddingBag: offsets must be integers` | An offset is a fraction, `NaN`, or not a number. | Use 0-based integer start positions. |
| `Dropout p must be a number in [0, 1]` | `p` is outside `[0, 1]`. | Pass a value such as `0.1` or `0.5`. |
| Dropout still drops values in validation | The model is still in training mode. | Call `model:eval()` before validation. |
| `Softmax dim must be a non-zero integer or nil` | `0`, a fraction, or a non-number was passed. | Pass a positive dimension number or `nil`. |
| `GroupNorm: channels must be divisible by num_groups` | `num_channels` is not a multiple of `num_groups`. | Choose a group count that divides the channel count. |
| `BatchNorm2d expects 4-D input [N,C,H,W]` | The input rank does not match the BatchNorm class. | Pick `BatchNorm1d`, `BatchNorm2d`, or `BatchNorm3d` for the rank you have. |
| `LayerNorm normalized shape must be ...` | `normalizedShape` is empty, zero, negative, or not a shape. | Pass a positive integer or a table of positive integers. |
| `normalization: num_features must be a positive integer` | `num_features` is zero, negative, or a fraction. | Pass the number of features as a positive integer. |
| `inplace` option does nothing | Activation modules ignore `inplace` in this build. | Do not depend on in-place activation writes. |

## Next steps

- [Modules](./modules.md): base `Module` methods, parameters, buffers, hooks, state dicts, and containers.
- [Convolution and sequence layers](./modules-conv-sequence.md): convolution, pooling, padding, recurrent, attention, transformer, and lazy layers.
- [Activations](./nn-activations.md): the stateless function forms and how to choose one.
- [Normalization](./nn-normalization.md): the stateless normalization functions.
- [Losses](./nn-losses.md): loss functions and their matching module classes.
- [Tensors](./tensors.md): creation, shapes, and math for the inputs and outputs on this page.
- [Reference](./reference.md): the full module class index.
