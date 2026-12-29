---
description: "Learn each LewaTorch activation function one at a time: what it does to a number, when to use it, a short example, and its tips and gotchas."
---

# Activation Functions

An activation function is a rule that changes each number in a tensor. Neural networks use these rules between layers so the network can learn curved patterns, not only straight lines.

LewaTorch keeps these functions in `LewaTorch.NN.Activations`. All 26 functions there also exist in `LewaTorch.NN.Functional` with the same arguments. Five more activation helpers (`softmin`, `threshold`, `hardshrink`, `softshrink`, and `tanhshrink`) exist only in `LewaTorch.NN.Functional`. This page covers all 31, one at a time.

You do not need to know neural networks to read this page. A tensor is a grid of numbers; see [Tensors](./tensors.md) if that word is new.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

The examples use `local A = LewaTorch.NN.Activations` (or `local F = LewaTorch.NN.Functional` for the five Functional-only helpers) and `to_table()` only to show the output numbers.

:::warning[Reading the examples]

Do not copy the `--` comments into a number; they show the expected printed text.

:::

## Start here: plain words

### What is an activation function?

A neural network is a chain of layers. Each layer takes a tensor of numbers and produces another tensor. An activation function sits between layers and applies one simple rule to each number. For example, `relu` turns every negative number into `0` and keeps positive numbers as they are.

Most activation functions in this page work on one number at a time and keep the shape of the input. So a tensor with shape `{ 2, 3 }` still has shape `{ 2, 3 }` after `relu`. Two groups behave differently:

- The **gated** functions (`glu`, `reglu`, `geglu`, `swiglu`) split one dimension in half. Their output has half the size on that dimension.
- The **softmax** family reads across a whole dimension and produces numbers that add up to `1` along that dimension.

Activation functions return a new tensor. They do not change the input tensor.

### Logits and probabilities

A **logit** is a raw score. It can be any number: negative, zero, or large positive. A **probability** is a chance between `0` and `1`. Softmax and its family turn scores into probabilities or log probabilities:

- `softmax` returns probabilities that add up to `1` along one dimension.
- `log_softmax` returns the natural logarithm of those probabilities. This is more accurate than taking the log of `softmax` yourself.
- Softmax is not tied to one number. It compares all numbers in one dimension, such as all class scores for one example.

### How to read the examples

Every example creates its input from a plain table, calls one function, and prints the result. `to_table()` returns the values in row-major order as a plain Lua table, and `shape` reports the size of each dimension. The default dtype is `Float32`, so printed decimals are rounded to 4 digits with `string.format("%.4f", value)` in many examples.

## Basic activations

### relu(x)

**Use case:** Replace negative numbers with `0` and keep positive numbers. This is a common default for hidden layers.

`relu` means "rectified linear unit". The rule is `max(x, 0)`. Positive values pass through unchanged. Negative values and zero become `0`. The output has the same shape as the input.

```text
relu(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -2, 0, 2 })
local y = A.relu(x)
print(table.concat(y:to_table(), " ")) -- 0 0 2
```

:::tip[Tip]

- `relu` returns a new tensor. To change a tensor in place, use the matching tensor method in [Math misc](./tensors-math-misc.md).

:::

:::warning[Gotcha]

- The derivative is `1` for numbers above `0` and `0` otherwise. A unit whose values stay negative gets no gradient and stops learning. This is sometimes called a "dead" unit.

:::

### relu6(x)

**Use case:** Like `relu`, but cap the output at `6`. It limits very large activations and appears in small vision models.

`relu6` clamps every value to the range `[0, 6]`: values below `0` become `0`, values above `6` become `6`, and values inside the range stay as they are.

```text
relu6(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 3, 8 })
local y = A.relu6(x)
print(table.concat(y:to_table(), " ")) -- 0 3 6
```

:::note[Note]

- The derivative is `1` only for values strictly between `0` and `6`. Values at or outside those bounds get derivative `0`.

:::

### leaky_relu(x, negativeSlope?)

**Use case:** Like `relu`, but keep a small slope for negative numbers so those units can still learn.

`leaky_relu` returns `x` for non-negative values and `negativeSlope * x` for negative values. The default `negativeSlope` is `0.01`.

```text
leaky_relu(x: Tensor, negativeSlope: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -2, 0, 2 })
local y = A.leaky_relu(x, 0.5)
print(table.concat(y:to_table(), " ")) -- -1 0 2
```

:::tip[Tip]

- The slope is fixed. If you want the slope to learn, use `prelu`, or a trained `Modules.PReLU` layer.

:::

:::warning[Gotcha]

- `negativeSlope` must be a finite number. `NaN`, `math.huge`, or `-math.huge` raises an error.

:::

### rrelu(x, lower?, upper?, training?)

**Use case:** Randomized Leaky ReLU. Pick a random negative slope during training, then use the average slope during evaluation.

`rrelu` keeps non-negative values. For negative values it multiplies by a slope. In training, each negative element gets its own random slope between `lower` and `upper`. When `training = false`, every negative element uses the average slope `(lower + upper) / 2`.

```text
rrelu(x: Tensor, lower: number?, upper: number?, training: boolean?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -2, 0, 2 })
local y = A.rrelu(x, 0.25, 0.75, false)
print(table.concat(y:to_table(), " ")) -- -1 0 2
```

:::tip[Tip]

- Training mode draws random slopes from `math.random`. Call `LewaTorch.seed(n)` before the call when you need repeatable results.

:::

:::warning[Gotcha]

- `lower` must be at least `0`. `upper` must be at least `lower`. Other values raise an error.

:::

:::note[Note]

- `lower` defaults to `1 / 8`. `upper` defaults to `1 / 3`. `training` defaults to `true`.

:::

### elu(x, alpha?)

**Use case:** A smooth alternative to `relu` that allows negative outputs close to `-alpha`.

`elu` means "exponential linear unit". Non-negative values stay unchanged. For a negative value `v`, the output is `alpha * (exp(v) - 1)`. The default `alpha` is `1`, so negative values approach `-1` as `v` gets very negative.

```text
elu(x: Tensor, alpha: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 0, 2 })
local vals = A.elu(x):to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- -0.6321 0.0000 2.0000
```

:::warning[Gotcha]

- `alpha` must be a finite number. `NaN` and infinities raise an error.

:::

:::note[Note]

- The curve is smooth at `0`, unlike `relu`, whose slope jumps there.

:::

### celu(x, alpha?)

**Use case:** A smooth exponential activation like `elu`, with a different formula for negative values.

`celu` means "continuously differentiable exponential linear unit". Non-negative values stay unchanged. For a negative value `v`, the output is `alpha * (exp(v / alpha) - 1)`. The default `alpha` is `1`, where `celu` matches `elu`.

```text
celu(x: Tensor, alpha: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 0, 2 })
local vals = A.celu(x, 2):to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- -0.7869 0.0000 2.0000
```

:::warning[Gotcha]

- `alpha` must be a finite number greater than `0`. `0` or a negative number raises an error.

:::

:::note[Note]

- With `alpha = 1`, the result matches `elu(x, 1)` for every input.

:::

### selu(x)

**Use case:** Scaled exponential linear unit. It scales positive values and curves negative values smoothly, which helps keep activation sizes stable across layers.

`selu` uses two fixed constants: `scale = 1.0507009873554805` and `alpha = 1.6732632423543772`. For `v >= 0`, the output is `scale * v`. For `v < 0`, the output is `scale * alpha * (exp(v) - 1)`.

```text
selu(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 0, 1 })
local vals = A.selu(x):to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- -1.1113 0.0000 1.0507
```

:::tip[Tip]

- It is designed for networks that also use a matching weight initialization. Use `selu` only when that setup fits your model.

:::

:::note[Note]

- `selu` takes no options. The constants are fixed in the source.

:::

## Smooth and bounded activations

### sigmoid(x)

**Use case:** Squash each number into the range `(0, 1)`. Use it for probabilities in binary classification or for gates in a network.

`sigmoid` computes `1 / (1 + exp(-x))`. Large positive numbers get close to `1`, large negative numbers get close to `0`, and `0` maps to `0.5`. The implementation picks a stable branch for positive and negative inputs to avoid overflow.

```text
sigmoid(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 0, 1 })
local vals = A.sigmoid(x):to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- 0.2689 0.5000 0.7311
```

:::warning[Gotchas]

- The formula gives values between `0` and `1`. In floating point, very large inputs can round to `1` and very small inputs can round to `0`.
- Very large or very small inputs get a gradient close to `0`. This is called saturation.

:::

### tanh(x)

**Use case:** Squash each number into the range `(-1, 1)` with `0` mapped to `0`.

`tanh` is the hyperbolic tangent. It turns a number into `(exp(x) - exp(-x)) / (exp(x) + exp(-x))`. The output is centered at zero, unlike `sigmoid`.

```text
tanh(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ 0, 1 })
local vals = A.tanh(x):to_table()
print(vals[1], string.format("%.4f", vals[2])) -- 0 0.7616
```

:::warning[Gotcha]

- `tanh` also saturates: the gradient gets small when the input is far from `0`.

:::

:::note[Note]

- The implementation uses the analytic derivative `1 - tanh(x) * tanh(x)`.

:::

### hardtanh(x, minValue?, maxValue?)

**Use case:** Clamp every number to a fixed range with a cheap piecewise-linear rule.

`hardtanh` clamps each value to `[minValue, maxValue]`. Values below `minValue` become `minValue`, values above `maxValue` become `maxValue`, and values inside stay unchanged. The defaults are `-1` and `1`.

```text
hardtanh(x: Tensor, minValue: number?, maxValue: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -2, 0.5, 2 })
local y = A.hardtanh(x)
print(table.concat(y:to_table(), " ")) -- -1 0.5 1
```

:::warning[Gotcha]

- `minValue` must be less than or equal to `maxValue`. Other pairs raise `hardtanh minValue must be <= maxValue`.

:::

:::note[Notes]

- The gradient is `1` strictly inside the range and `0` at or outside the bounds.
- With `minValue = 0` and `maxValue = 6`, it matches `relu6`.

:::

### hardsigmoid(x)

**Use case:** A cheap version of `sigmoid` that uses only clamping and division.

`hardsigmoid` computes `clamp(x + 3, 0, 6) / 6`. It returns `0` for inputs at or below `-3`, `1` for inputs at or above `3`, and a straight line in between. At `0` the output is `0.5`.

```text
hardsigmoid(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -4, 0, 4 })
local y = A.hardsigmoid(x)
print(table.concat(y:to_table(), " ")) -- 0 0.5 1
```

:::tip[Tip]

- Use it when you want the shape of `sigmoid` without exponential math. Its rounded corners change the result slightly.

:::

:::note[Note]

- The gradient is `1 / 6` strictly between `-3` and `3`, and `0` at or outside those bounds.

:::

### hardswish(x)

**Use case:** A cheap activation from the "hard swish" family. It multiplies the input by a clamped gate.

`hardswish` computes `x * hardsigmoid(x)`. It returns `0` at or below `-3`, returns `x` at or above `3`, and bends smoothly in between.

```text
hardswish(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 3, 8 })
local vals = A.hardswish(x):to_table()
print(string.format("%.4f", vals[1]), vals[2], vals[3]) -- -0.3333 3 8
```

:::warning[Gotcha]

- `hardswish` is not the same as `softmax` or `swish`: it uses the hard sigmoid gate, not the exponential sigmoid.

:::

:::note[Note]

- The derivative is `0` at or below `-3`, `1` at or above `3`, and `(2 * x + 3) / 6` in between.

:::

### gelu(x)

**Use case:** Gaussian Error Linear Unit. A smooth activation often used in transformer models.

This `gelu` uses the common tanh approximation: `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`. Small negative values get slightly negative outputs instead of being cut to zero at once.

```text
gelu(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 0, 1 })
local vals = A.gelu(x):to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- -0.1588 0.0000 0.8412
```

:::note[Notes]

- The implementation uses the tanh approximation, not the error-function form.
- The backward pass uses the analytic derivative of the same approximation, so gradients match the forward output.

:::

### gelu_exact(x)

**Use case:** A name for the error-function form of GELU. In this version of LewaTorch it returns the same values as `gelu`.

The Luau runtime in Roblox has no `math.erf` function. For that reason, `gelu_exact` currently calls `gelu` and returns the same output. The function exists as a separate name so an exact error-function version can replace it later.

```text
gelu_exact(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ 1 })
local vals = A.gelu_exact(x):to_table()
print(string.format("%.4f", vals[1])) -- 0.8412
```

:::warning[Gotcha]

- This is an alias of `gelu` in this version. Do not expect a different output.

:::

:::note[Note]

- Code that switches between `gelu` and `gelu_exact` will get the same numbers.

:::

### silu(x)

**Use case:** Sigmoid Linear Unit, also called Swish. A smooth activation that often works well in deep networks.

`silu` multiplies the input by its sigmoid: `x * sigmoid(x)`. Small negative values get a small negative output, and large positive values pass through almost unchanged.

```text
silu(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -2, 0, 2 })
local vals = A.silu(x):to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- -0.2384 0.0000 1.7616
```

:::warning[Gotcha]

- It is not bounded on the positive side: large positive inputs stay large.

:::

:::note[Note]

- `silu` is the activation used inside `swiglu` and, with a tanh softplus form, inside `mish`.

:::

### mish(x)

**Use case:** A smooth activation that is close to `silu` near zero and grows smoothly for large inputs.

`mish` computes `x * tanh(softplus(x))`, where `softplus(x) = log(1 + exp(x))`. The implementation uses a stable softplus for very large and very small inputs.

```text
mish(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 0, 1 })
local vals = A.mish(x):to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- -0.3034 0.0000 0.8651
```

:::warning[Gotcha]

- `mish` also has no upper bound on the positive side.

:::

:::note[Note]

- Its backward pass uses the analytic derivative in one pass, not finite differences.

:::

### softplus(x, beta?, threshold?)

**Use case:** A smooth version of `relu`. Use it when you want positive outputs without a hard corner at zero.

`softplus` computes `log(1 + exp(beta * x)) / beta`. The default `beta` is `1`, where the output at `0` is `log(2)`, about `0.6931`. For very large inputs, the formula switches to `x`; for very negative inputs, it switches to `exp(beta * x) / beta`. This keeps the values finite.

```text
softplus(x: Tensor, beta: number?, threshold: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ 0, 1 })
local vals = A.softplus(x):to_table()
print(string.format("%.4f %.4f", vals[1], vals[2])) -- 0.6931 1.3133
```

:::warning[Gotchas]

- `beta` must be a finite number greater than `0`. Zero or a negative value raises an error.
- `threshold` must be a finite number. It defaults to `20` and controls when the large-input shortcut starts.

:::

:::note[Note]

- The derivative is the sigmoid of `beta * x`.

:::

### softsign(x)

**Use case:** Squash numbers into the range `(-1, 1)` without exponential math.

`softsign` computes `x / (1 + abs(x))`. It is similar to `tanh` but uses absolute value and division instead of exponentials.

```text
softsign(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 0, 2 })
local vals = A.softsign(x):to_table()
print(vals[1], vals[2], string.format("%.4f", vals[3])) -- -0.5 0 0.6667
```

:::note[Notes]

- The derivative is `1 / (1 + abs(x))^2`.
- Values get close to `-1` or `1` slowly as the input grows.

:::

### logsigmoid(x)

**Use case:** Compute `log(sigmoid(x))` in a stable way. Use it for log probabilities in binary classification.

`logsigmoid` returns `log(1 / (1 + exp(-x)))` without overflow. The result is always negative or zero. It never returns `-math.huge` for a normal input, unlike `log(sigmoid(x))` when `sigmoid(x)` underflows to `0`.

```text
logsigmoid(x: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 0, 1 })
local vals = A.logsigmoid(x):to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- -1.3133 -0.6931 -0.3133
```

:::warning[Gotcha]

- The output is a log probability, not a probability. Do not add these values as if they were chances.

:::

:::note[Note]

- The backward pass returns the sigmoid value directly.

:::

## Parametrized and gated activations

### prelu(x, weight)

**Use case:** Parametric ReLU. Each negative value is multiplied by a weight that can be learned during training.

`prelu` returns `x` where `x >= 0`, and `weight * x` where `x < 0`. The `weight` tensor broadcasts to the shape of `x`. If `x` has 3 or 4 dimensions and `weight` is 1-D with a length equal to the channel dimension (`x.shape[2]`), LewaTorch reshapes `weight` to line up with that channel dimension.

```text
prelu(x: Tensor, weight: Tensor) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -2, 0, 2 })
local weight = LewaTorch.tensor({ 0.25 })
local y = A.prelu(x, weight)
print(table.concat(y:to_table(), " ")) -- -0.5 0 2
```

:::tip[Tip]

- Gradients flow to `weight` too, so an optimizer can learn the slope. For a ready-made layer, use `Modules.PReLU` (see [Modules](./modules-layers.md)).

:::

:::warning[Gotcha]

- Both `x` and `weight` must be tensors. A non-tensor argument raises `prelu needs input and weight tensors`.

:::

:::note[Note]

- On a 3-D or higher input, dimension `2` is the channel dimension. A 1-D weight with a length equal to `x.shape[2]` gives one slope per channel.

:::

### glu(x, dim?)

**Use case:** Gated Linear Unit. Split a dimension in half and use one half to gate the other half.

`glu` splits dimension `dim` into two equal halves: the first half `a` and the second half `b`. It returns `a * sigmoid(b)`. The output size on `dim` is half the input size. `dim` defaults to the last dimension and must have an even size.

```text
glu(x: Tensor, dim: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ { 1, 2, 0, 0 } })
local y = A.glu(x)
print(table.concat(y.shape, " ")) -- 1 2
print(table.concat(y:to_table(), " ")) -- 0.5 1
```

:::tip[Tip]

- For tensors shaped `[batch, time, features]`, pass `dim = 3` (the feature axis) when you want to gate features.

:::

:::warning[Gotchas]

- The size on `dim` must be even. An odd size raises `Tensor dimension must be divisible by 2`.
- Pass a positive dimension number from `1` to the number of dimensions. A default (`nil`) uses the last dimension.

:::

:::note[Note]

- The first half is the value half. The second half goes through sigmoid and becomes the gate.

:::

### reglu(x, dim?)

**Use case:** ReLU-gated linear unit. Split a dimension in half, apply `relu` to the first half, then multiply by the second half.

`reglu` splits dimension `dim` into two equal halves `a` and `b`, then returns `relu(a) * b`. The output size on `dim` is half the input size.

```text
reglu(x: Tensor, dim: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ { -1, 2, 3, 4 } })
local y = A.reglu(x)
print(table.concat(y:to_table(), " ")) -- 0 8
```

:::warning[Gotchas]

- Here the activation goes on the first half and the second half is the gate. This is the opposite half order from `glu`.
- The size on `dim` must be even. An odd size raises `Tensor dimension must be divisible by 2`.

:::

### geglu(x, dim?)

**Use case:** GELU-gated linear unit. Split a dimension in half, apply `gelu` to the first half, then multiply by the second half.

`geglu` splits dimension `dim` into halves `a` and `b`, then returns `gelu(a) * b`. The output size on `dim` is half the input size.

```text
geglu(x: Tensor, dim: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ { 0, 1, 1, 2 } })
local vals = A.geglu(x):to_table()
print(string.format("%.4f %.4f", vals[1], vals[2])) -- 0.0000 1.6824
```

:::warning[Gotcha]

- The size on `dim` must be even. An odd size raises `Tensor dimension must be divisible by 2`.

:::

:::note[Note]

- `geglu` uses the same tanh-approximation `gelu` as above.

:::

### swiglu(x, dim?)

**Use case:** SiLU-gated linear unit, used in modern transformer feed-forward blocks. Split a dimension in half, apply `silu` to the first half, then multiply by the second half.

`swiglu` splits dimension `dim` into halves `a` and `b`, then returns `silu(a) * b`. The output size on `dim` is half the input size.

```text
swiglu(x: Tensor, dim: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ { 0, 1, 1, 2 } })
local vals = A.swiglu(x):to_table()
print(string.format("%.4f %.4f", vals[1], vals[2])) -- 0.0000 1.4621
```

:::warning[Gotcha]

- The size on `dim` must be even. An odd size raises `Tensor dimension must be divisible by 2`.

:::

:::note[Note]

- `swiglu` applies `silu` to the first half and uses the second half as the gate.

:::

## Probability activations

### softmax(x, dim?)

**Use case:** Turn raw scores into probabilities that add up to `1` along one dimension. Use it for classification outputs given as class probabilities, or to make a probability distribution over classes.

`softmax` computes `exp(x - max) / sum(exp(x - max))` along dimension `dim`. Subtracting the largest value first keeps the exponentials small and stable. The default `dim` is the last dimension. Every slice along `dim` gets values in `(0, 1)` that sum to `1`.

```text
softmax(x: Tensor, dim: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ { 1, 1 }, { 1, 3 } })
local vals = A.softmax(x, 2):to_table()
print(string.format("%.4f %.4f %.4f %.4f", vals[1], vals[2], vals[3], vals[4])) -- 0.5000 0.5000 0.1192 0.8808
```

:::tip[Tip]

- `softmax` output is a probability. For a loss function that expects log probabilities, use `log_softmax`, or pass raw logits to `cross_entropy`.

:::

:::warning[Gotcha]

- The dimension is 1-based. Pass a positive number from `1` to the number of dimensions. `dim = 0` raises `Dimension out of range`.

:::

:::note[Notes]

- The result has the same shape as the input.
- `softmax` returns a new tensor and supports autograd when the input needs gradients.

:::

### log_softmax(x, dim?)

**Use case:** Get log probabilities for a distribution without taking the log of small numbers by hand. Pair it with `nll_loss`.

`log_softmax` returns `x - max - log(sum(exp(x - max)))` along dimension `dim`. It is `log(softmax(x))` computed in a stable way. The output values are negative (or `0` for a probability of `1`) and their exponentials sum to `1` along `dim`.

```text
log_softmax(x: Tensor, dim: number?) -> Tensor
```

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ { 1, 1 }, { 1, 3 } })
local vals = A.log_softmax(x, 2):to_table()
print(string.format("%.4f %.4f %.4f %.4f", vals[1], vals[2], vals[3], vals[4])) -- -0.6931 -0.6931 -2.1269 -0.1269
```

:::warning[Gotchas]

- Do not pass `log_softmax` output to `cross_entropy`; `cross_entropy` expects raw logits and applies log softmax itself.
- Do not pass raw logits to `nll_loss`; it expects log probabilities such as this output.
- The dimension is 1-based. The default is the last dimension.

:::

### softmin(input, dim?)

**Use case:** Like `softmax`, but smaller inputs get larger probabilities. Use it when you want a probability distribution that favors low scores.

`softmin` exists in `LewaTorch.NN.Functional`, not in `NN.Activations`. It computes `softmax(-input, dim)`. The default `dim` is the last dimension. Along `dim`, the smallest input gets the largest probability, and the probabilities add up to `1`.

```text
Functional.softmin(input: Tensor, dim: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, 2 } })
local vals = F.softmin(x, 2):to_table()
print(string.format("%.4f %.4f", vals[1], vals[2])) -- 0.7311 0.2689
```

:::warning[Gotchas]

- Call it as `LewaTorch.NN.Functional.softmin`. There is no `NN.Activations.softmin`.
- `dim = 0` raises `softmin: dim out of range`. A non-tensor input raises `softmin: expected a Tensor`.

:::

:::note[Note]

- The result has the same shape as the input.

:::

## Threshold and shrink activations

### threshold(input, threshold, value)

**Use case:** Keep numbers above a cutoff and replace the rest with a fixed value. Use it for simple step-like clipping.

`threshold` exists in `LewaTorch.NN.Functional`, not in `NN.Activations`. For each element `v`: if `v > threshold`, keep `v`; otherwise use `value`. The comparison is strict, so a value equal to `threshold` is replaced by `value`.

```text
Functional.threshold(input: Tensor, threshold: number, value: number) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ -2, 0, 3 })
local y = F.threshold(x, 1, -1)
print(table.concat(y:to_table(), " ")) -- -1 -1 3
```

:::warning[Gotcha]

- `threshold` and `value` must both be numbers. Other types raise `threshold: threshold and value must be numbers`.

:::

:::note[Note]

- The derivative is `1` where `v > threshold` and `0` everywhere else. The point `v == threshold` gets derivative `0`.

:::

### hardshrink(input, lambd?)

**Use case:** Set numbers close to zero to `0` and keep numbers far from zero unchanged.

`hardshrink` exists in `LewaTorch.NN.Functional`, not in `NN.Activations`. Each element `v` stays `v` when `abs(v) > lambd`, and becomes `0` otherwise. The default `lambd` is `0.5`.

```text
Functional.hardshrink(input: Tensor, lambd: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ -1, 0.25, 2 })
local y = F.hardshrink(x, 0.5)
print(table.concat(y:to_table(), " ")) -- -1 0 2
```

:::warning[Gotcha]

- `lambd` must be at least `0`. A negative number raises `hardshrink: lambd must be non-negative`.

:::

:::note[Note]

- The derivative is `1` where `abs(v) > lambd` and `0` elsewhere.

:::

### softshrink(input, lambd?)

**Use case:** Shrink numbers toward zero by a fixed amount, and set numbers near zero to exactly `0`.

`softshrink` exists in `LewaTorch.NN.Functional`, not in `NN.Activations`. For each element `v`:

- If `v > lambd`, return `v - lambd`.
- If `v < -lambd`, return `v + lambd`.
- Otherwise return `0`.

The default `lambd` is `0.5`.

```text
Functional.softshrink(input: Tensor, lambd: number?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ -2, 0.25, 2 })
local y = F.softshrink(x, 0.5)
print(table.concat(y:to_table(), " ")) -- -1.5 0 1.5
```

:::warning[Gotcha]

- `lambd` must be at least `0`. A negative number raises `softshrink: lambd must be non-negative`.

:::

:::note[Note]

- `softshrink` changes large values; `hardshrink` keeps large values unchanged and only zeros small ones.

:::

### tanhshrink(input)

**Use case:** Remove the hyperbolic tangent part of a number: `x - tanh(x)`. Small numbers shrink toward zero and large numbers stay almost unchanged.

`tanhshrink` exists in `LewaTorch.NN.Functional`, not in `NN.Activations`. It subtracts `tanh(x)` from each element of the input.

```text
Functional.tanhshrink(input: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ 0, 1 })
local vals = F.tanhshrink(x):to_table()
print(vals[1], string.format("%.4f", vals[2])) -- 0 0.2384
```

:::note[Notes]

- `tanhshrink` takes no options. It uses the same `tanh` math as `NN.Activations.tanh`.
- The result keeps the sign of the input.

:::

## Which activation should I use?

| Goal | Activation | Why |
| --- | --- | --- |
| Simple default for hidden layers | [relu](#relux) | Cheap and easy to train. |
| Keep small negative gradients | [leaky_relu](#leaky_relux-negativeslope), [elu](#elux-alpha), [celu](#celux-alpha), [selu](#selux) | Negative values are not zeroed out. |
| Random negative slopes while training | [rrelu](#rrelux-lower-upper-training) | Adds noise to the negative side. |
| Limit large activations | [relu6](#relu6x), [hardtanh](#hardtanhx-minvalue-maxvalue) | Caps the output range. |
| Output between 0 and 1 | [sigmoid](#sigmoidx), [hardsigmoid](#hardsigmoidx) | Smooth or cheap gate. |
| Output between -1 and 1 | [tanh](#tanhx), [softsign](#softsignx) | Centered and bounded. |
| Smooth activation for deep transformers | [gelu](#gelux), [silu](#silux), [mish](#mishx) | Smooth curves that train well. |
| Learnable negative slope | [prelu](#prelux-weight) | The slope is a parameter. |
| Gate two halves of a feature vector | [glu](#glux-dim), [reglu](#reglux-dim), [geglu](#geglux-dim), [swiglu](#swiglux-dim) | Two values combine into one output. |
| Class probabilities from scores | [softmax](#softmaxx-dim), [log_softmax](#log_softmaxx-dim), [softmin](#softmininput-dim) | Turns scores into a distribution. |
| Clip or shrink small values | [threshold](#thresholdinput-threshold-value), [hardshrink](#hardshrinkinput-lambd), [softshrink](#softshrinkinput-lambd), [tanhshrink](#tanhshrinkinput) | Simple piecewise rules. |

## Combine the methods

The sections above use one function at a time. This section shows small recipes that combine functions. Mixed use is fine here.

### Recipe: two activations in a row

A simple hidden layer can apply one activation and then another. This example applies `relu` first, then `sigmoid`:

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -2, 0, 2 })
local hidden = A.relu(x)
local output = A.sigmoid(hidden)
local vals = output:to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- 0.5000 0.5000 0.8808
```

### Recipe: compare gelu and gelu_exact

In this version both functions return the same values. This is useful when you check that a model does not depend on the name:

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -1, 0, 1 })
local a = A.gelu(x):to_table()
local b = A.gelu_exact(x):to_table()
print(a[1] == b[1] and a[2] == b[2] and a[3] == b[3]) -- true
```

### Recipe: gate features, then turn them into probabilities

`glu` cuts the last dimension in half. Then `softmax` turns the two remaining values into probabilities that sum to `1`:

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ { 1, 2, 0, 0 } })
local gated = A.glu(x)
local probs = A.softmax(gated, 2)
local vals = probs:to_table()
print(table.concat(probs.shape, " ")) -- 1 2
print(string.format("%.4f %.4f", vals[1], vals[2])) -- 0.3775 0.6225
```

### Recipe: threshold scores, then log probabilities

`threshold` cleans small scores first, and then `log_softmax` turns the result into log probabilities:

```lua
local A = LewaTorch.NN.Activations
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ -1, 0.2, 2 })
local cleaned = F.threshold(x, 0.5, 0)
local logProbs = A.log_softmax(cleaned, 1)
local vals = logProbs:to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- -2.2395 -2.2395 -0.2395
```

### Recipe: clamp scores before softmax

`hardtanh` limits scores to `[-1, 1]`, and then `softmax` makes a probability distribution:

```lua
local A = LewaTorch.NN.Activations
local x = LewaTorch.tensor({ -2, 0, 2 })
local bounded = A.hardtanh(x)
local probs = A.softmax(bounded, 1)
local vals = probs:to_table()
print(string.format("%.4f %.4f %.4f", vals[1], vals[2], vals[3])) -- 0.0900 0.2447 0.6652
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Tensor dimension must be divisible by 2` | A gated activation got an odd size on its split dimension. | Make the size on `dim` even, or pick another dimension. |
| `Dimension out of range` | A `dim` argument is `0`, too large, or not a whole number. | Pass a whole number from `1` to the number of dimensions. |
| `relu: input must be a Tensor, got ...` | A non-tensor value was passed to an activation. | Pass a tensor from `LewaTorch.tensor(...)`. |
| `softmin` is `nil` in `NN.Activations` | `softmin`, `threshold`, `hardshrink`, `softshrink`, and `tanhshrink` live only in `NN.Functional`. | Call `LewaTorch.NN.Functional.softmin` (or the matching table). |
| Loss gives a strange large value | `log_softmax` output was passed to `cross_entropy`, or raw logits were passed to `nll_loss`. | Pass logits to `cross_entropy` and log probabilities to `nll_loss`. |
| `gelu_exact` gives the same numbers as `gelu` | This version implements `gelu_exact` with the same tanh approximation. | Expect equal values; do not treat them as two different curves. |
| Random `rrelu` output changes each run | Training mode uses `math.random` for slopes. | Call `LewaTorch.seed(n)` before the call, or pass `training = false`. |

## Next steps

- [Neural Network Functions](./nn.md): the overview of all `LewaTorch.NN` tables.
- [Functional operations](./nn.md): the index of the `NN.Functional` guides (convolution, vision, and other operations).
- [Modules](./modules-layers.md): stateful layer versions such as `Modules.ReLU` and `Modules.PReLU`.
- [Tensors](./tensors.md): create tensors and read their fields and values.
