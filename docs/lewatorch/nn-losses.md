---
description: "Use each LewaTorch loss function and loss module: what it measures, its inputs and targets, reduction options, examples, and gotchas."
---

# Losses

A loss is a single number that tells you how wrong a model's prediction is. Training tries to make this number small. This page explains each loss in `LewaTorch.NN.Losses` and its matching function in `LewaTorch.NN.Functional`. The four functions `multi_margin_loss`, `soft_margin_loss`, `multi_label_margin_loss`, and `triplet_margin_with_distance_loss` live in `NN.Functional` and are also copied onto `NN.Losses`.

You only need basic Luau to read this page.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## What a loss is

A model outputs a **prediction**: a tensor of numbers. A **target** is a tensor that says what the answer should be. A loss function compares the two and returns a tensor with one number (a scalar). `loss:item()` reads that number as a Lua value.

Some losses also have a **module** form in `LewaTorch.Modules`. A module stores options, such as a reduction mode or a class weight, and you call it like a function: `criterion(prediction, target)`. You can pass a module to code that expects a callable. The function and the module use the same math unless this page says otherwise.

### Reduction: mean, sum, and none

Some functions return the mean over all elements and take no `reduction` argument. To get another form, use the matching module (most modules accept `"mean"`, `"sum"`, or `"none"`):

- `"mean"` adds the per-element or per-sample values and divides by the count. This is the default.
- `"sum"` adds the values and does not divide.
- `"none"` returns one value per element or per sample instead of one number. Reduce it yourself before you call `backward()`.

The functions that take a reduction directly are `cross_entropy` and `nll_loss` (inside an options table) and `multi_margin_loss`, `soft_margin_loss`, `multi_label_margin_loss`, `triplet_margin_with_distance_loss`, and `ctc_loss` (as the last argument). Any other reduction name raises an error.

### Logits, probabilities, and class IDs

- A **logit** is a raw score from a model. A logit can be any number, positive or negative.
- A **probability** is a value from `0` to `1`. Probabilities that describe classes add up to `1`.
- A **log probability** is the natural logarithm of a probability. It is `0` for probability `1` and negative for smaller probabilities.
- A **class ID** is the `1`-based number of the correct class. LewaTorch class IDs start at `1`. Create target tensors for class losses with an integer dtype, usually `Int64`.

## Which loss should I use?

| Task | Use | Notes |
| --- | --- | --- |
| Predict a number | [mse_loss](#mse_lossprediction-target) | Large errors count more. |
| Predict a number, ignore outliers | [l1_loss](#l1_lossprediction-target) | Linear penalty. |
| Predict a number, smooth mix | [smooth_l1_loss](#smooth_l1_lossprediction-target-beta) or [huber_loss](#huber_lossprediction-target-delta) | Quadratic near zero, linear far away. |
| Predict yes or no | [binary_cross_entropy_with_logits](#binary_cross_entropy_with_logitslogits-target) | Use raw logits. This is the stable choice. |
| Predict yes or no from probabilities | [binary_cross_entropy](#binary_cross_entropyprediction-target) | Inputs must already be probabilities. |
| Pick one class from many | [cross_entropy](#cross_entropyprediction-target-opts) | Input is raw logits. |
| Pick one class from log probabilities | [nll_loss](#nll_lossprediction-target-opts) | Input must be log probabilities. |
| Match one probability distribution to another | [kl_div](#kl_divinput-target) | Input is log probabilities, target is probabilities. |
| Count events (Poisson data) | [poisson_nll_loss](#poisson_nll_lossinput-target-loginput-full-eps) | |
| Predict a mean and a variance | [gaussian_nll_loss](#gaussian_nll_lossinput-target-variance-full-eps) | |
| Match sequences without alignment | [ctc_loss](#ctc_losslogprobabilities-targets-inputlengths-targetlengths-blank-reduction) | Complex shapes; read the shape rules first. |
| Compare pairs or triples | [margin_ranking_loss](#margin_ranking_lossinput1-input2-target-margin), [triplet_margin_loss](#triplet_margin_lossanchor-positive-negative-margin-p), [cosine_embedding_loss](#cosine_embedding_lossx1-x2-target-margin) | For ranking and metric learning. |
| Multi-class hinge loss | [multi_margin_loss](#multi_margin_lossinput-target-p-margin-weight-reduction) | |
| Multi-label classification | [multi_label_margin_loss](#multi_label_margin_lossinput-target-reduction) or [MultiLabelSoftMarginLoss](#multilabelsoftmarginlossnewweight-reduction) | The second one is module-only. |
| Binary classification with one score per class | [soft_margin_loss](#soft_margin_lossinput-target-reduction) | |

## Regression losses

Regression losses compare two tensors of the same kind of numbers and average the difference. Their input shapes must be broadcastable under tensor subtraction rules. When the shapes differ in a way that cannot broadcast, the subtraction raises an error.

### mse_loss(prediction, target)

**Use case:** Measure the average squared difference between predicted numbers and true numbers. Use it when you predict a value, such as a price or a temperature, and large errors should be punished more than small errors.

This is the **mean squared error**. It subtracts the target from the prediction, squares every result, and takes the mean over all elements. The result is a scalar tensor with shape `{}`.

```text
mse_loss(prediction: Tensor, target: Tensor) -> Tensor
```

```lua
local prediction = LewaTorch.tensor({ 2, 3 })
local target = LewaTorch.tensor({ 1, 2 })
local loss = LewaTorch.NN.Losses.mse_loss(prediction, target)
print(loss:item()) -- 1
```

:::warning[Gotchas]

- The function always returns the mean. Use the `Modules.MSELoss` module if you need `"sum"` or `"none"` reduction.
- Shapes do not need to be identical, only broadcastable. The `sub` call inside raises when two shapes cannot broadcast together.

:::

:::note[Note]

- Squaring makes the loss grow fast when an error is large. One bad prediction can hide many good ones.

:::

The module form stores a reduction mode:

```lua
local prediction = LewaTorch.tensor({ 2, 3 })
local target = LewaTorch.tensor({ 1, 2 })
local criterion = LewaTorch.Modules.MSELoss.new("sum")
local loss = criterion(prediction, target)
print(loss:item()) -- 2
```

### l1_loss(prediction, target)

**Use case:** Measure the average absolute difference between predictions and targets. Use it when some targets are outliers, because L1 does not square large errors.

This is the **mean absolute error**. It subtracts the target from the prediction, takes the absolute value of every result, and takes the mean over all elements. The result is a scalar tensor.

```text
l1_loss(prediction: Tensor, target: Tensor) -> Tensor
```

```lua
local prediction = LewaTorch.tensor({ 1, 3 })
local target = LewaTorch.tensor({ 2, 1 })
local loss = LewaTorch.NN.Losses.l1_loss(prediction, target)
print(loss:item()) -- 1.5
```

:::warning[Gotcha]

- The function always returns the mean. Use the `Modules.L1Loss` module for `"sum"` or `"none"` reduction.

:::

:::note[Note]

- The slope of `abs` is not smooth at `0`. In practice, training still works, but the gradient jumps at the exact point where prediction equals target.

:::

```lua
local prediction = LewaTorch.tensor({ 1, 3 })
local target = LewaTorch.tensor({ 2, 1 })
local criterion = LewaTorch.Modules.L1Loss.new("none")
local loss = criterion(prediction, target)
print(table.concat(loss.shape, " ")) -- 2
```

### smooth_l1_loss(prediction, target, beta?)

**Use case:** Get the gentle start of squared error near zero and the straight growth of absolute error far from zero. Use it when you want both stability near the answer and less pull from outliers.

For each element with absolute difference `v`:

- If `v < beta`, the value is `0.5 * v * v / beta`.
- Otherwise, the value is `v - 0.5 * beta`.

Then the function takes the mean. `beta` defaults to `1`. It must be a positive number.

```text
smooth_l1_loss(prediction: Tensor, target: Tensor, beta: number?) -> Tensor
```

```lua
local prediction = LewaTorch.tensor({ 0.5 })
local target = LewaTorch.tensor({ 0 })
local loss = LewaTorch.NN.Losses.smooth_l1_loss(prediction, target)
print(string.format("%.4f", loss:item())) -- 0.1250
```

:::warning[Gotchas]

- `beta = 0` or a negative value raises `SmoothL1 beta must be > 0, got ...`.
- `smooth_l1_loss` and `huber_loss` look similar but scale the linear part differently. Compare both on your data.

:::

:::note[Note]

- The module `Modules.SmoothL1Loss.new(reduction?, beta?)` accepts a reduction string, an options table `{ reduction = ..., beta = ... }`, or a single number as `beta`. When you pass only a number, the reduction stays `"mean"`.

:::

```lua
local prediction = LewaTorch.tensor({ 0.5 })
local target = LewaTorch.tensor({ 0 })
local criterion = LewaTorch.Modules.SmoothL1Loss.new("sum", 1)
local loss = criterion(prediction, target)
print(string.format("%.4f", loss:item())) -- 0.1250
```

### huber_loss(prediction, target, delta?)

**Use case:** Use a Huber loss when you want squared error for small differences and absolute error for large ones. It is common in reinforcement learning and in noisy regression.

For each element with absolute difference `v`:

- If `v <= delta`, the value is `0.5 * v * v`.
- Otherwise, the value is `delta * (v - 0.5 * delta)`.

Then the function takes the mean. `delta` defaults to `1`. It must be a positive number.

```text
huber_loss(prediction: Tensor, target: Tensor, delta: number?) -> Tensor
```

```lua
local prediction = LewaTorch.tensor({ 2 })
local target = LewaTorch.tensor({ 0 })
local loss = LewaTorch.NN.Losses.huber_loss(prediction, target)
print(loss:item()) -- 1.5
```

:::warning[Gotcha]

- `delta = 0` or a negative value raises `Huber delta must be > 0, got ...`.

:::

:::note[Note]

- The module `Modules.HuberLoss.new(reduction?, delta?)` works like `SmoothL1Loss.new`. It also accepts an options table `{ reduction = ..., delta = ... }` or a single number as `delta`.

:::

```lua
local prediction = LewaTorch.tensor({ 2 })
local target = LewaTorch.tensor({ 0 })
local criterion = LewaTorch.Modules.HuberLoss.new("sum", 1)
local loss = criterion(prediction, target)
print(loss:item()) -- 1.5
```

## Binary classification losses

Binary classification means each answer is one of two classes. A prediction is one number per example. Targets are `0` (no) or `1` (yes).

### binary_cross_entropy(prediction, target)

**Use case:** Measure the error when your prediction is already a probability in `[0, 1]`. Use it when the model output has passed through a sigmoid.

The function clamps the prediction to `[1e-7, 1 - 1e-7]` before taking logarithms, then computes the negative log likelihood and averages over all elements. `prediction` and `target` must have the same shape.

```text
binary_cross_entropy(prediction: Tensor, target: Tensor) -> Tensor
```

```lua
local prediction = LewaTorch.tensor({ 0.8, 0.2 })
local target = LewaTorch.tensor({ 1, 0 })
local loss = LewaTorch.NN.Losses.binary_cross_entropy(prediction, target)
print(string.format("%.4f", loss:item())) -- 0.2231
```

:::warning[Gotchas]

- If the prediction is outside `[0, 1]`, it is clamped, not rejected. A raw logit such as `2` or `-3` gives a wrong or flat loss. Use `binary_cross_entropy_with_logits` for raw scores.
- Targets must be finite values in `[0, 1]`. A bad target raises `binary_cross_entropy: target values must be in [0, 1], got ...`.
- The function always returns the mean. Use the `Modules.BCELoss` module for `"sum"` or `"none"` reduction. The module checks targets the same way.

:::

```lua
local prediction = LewaTorch.tensor({ 0.8, 0.2 })
local target = LewaTorch.tensor({ 1, 0 })
local criterion = LewaTorch.Modules.BCELoss.new("sum")
local loss = criterion(prediction, target)
print(string.format("%.4f", loss:item())) -- 0.4463
```

### binary_cross_entropy_with_logits(logits, target)

**Use case:** Measure binary error from raw logits. Use this for model outputs. It is stable for large logits because it does not compute `log(0)`.

The function computes `max(x, 0) - x * y + log(1 + exp(-abs(x)))` for each element, where `x` is the logit and `y` is the target, and then takes the mean. `logits` and `target` must have the same shape.

```text
binary_cross_entropy_with_logits(logits: Tensor, target: Tensor) -> Tensor
```

```lua
local logits = LewaTorch.tensor({ 0, 0 })
local target = LewaTorch.tensor({ 1, 0 })
local loss = LewaTorch.NN.Losses.binary_cross_entropy_with_logits(logits, target)
print(string.format("%.4f", loss:item())) -- 0.6931
```

:::warning[Gotchas]

- Targets must be finite values in `[0, 1]`. They can be soft labels such as `0.7`.
- Do not apply `sigmoid` before this function. Pass raw logits.
- The function always returns the mean. The module `Modules.BCEWithLogitsLoss.new(reduction?)` supports `"sum"` and `"none"` and does the same shape and target checks.

:::

```lua
local logits = LewaTorch.tensor({ 0, 0 })
local target = LewaTorch.tensor({ 1, 0 })
local criterion = LewaTorch.Modules.BCEWithLogitsLoss.new("mean")
local loss = criterion(logits, target)
print(string.format("%.4f", loss:item())) -- 0.6931
```

## Class and sequence classification losses

These losses pick one class from a set of classes. The target is a class ID (a whole number from `1` to the number of classes), not a probability.

### cross_entropy(prediction, target, opts?)

**Use case:** Train a model that chooses one class from many, such as an image classifier or a next-token predictor, when the model outputs raw logits. `prediction` holds raw logits with shape `[N, C]` or `[B, T, C]`.

The function applies `log_softmax` along the last dimension, then takes the negative log probability of the correct class. `target` holds `1`-based class IDs. It may have the leading dimensions of `prediction` (for example `[N]` or `[B, T]`), a flat shape `[N*T]`, or a trailing size-1 dimension such as `[B, T, 1]`.

```text
cross_entropy(prediction: Tensor, target: Tensor, opts: CrossEntropyOptions?) -> Tensor
```

```lua
local prediction = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local target = LewaTorch.tensor({ 1, 2 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local loss = LewaTorch.NN.Losses.cross_entropy(prediction, target)
print(string.format("%.4f", loss:item())) -- 0.6931
```

`opts` is an optional table:

- `reduction`: `"mean"` (default), `"sum"`, or `"none"`. For `"none"`, the result has the leading shape of `prediction`, for example `{2}` for a `{2, 2}` input and `{2}` target.
- `ignore_index`: a class ID value to skip. Skipped rows count as zero loss and zero gradient. The mean divides by the remaining count. Use this for padding tokens, commonly with a value outside the class range such as `99` or `-100`.
- `label_smoothing`: a number in `[0, 1)`, default `0`. It blends the target with a uniform distribution.
- `shift`: a boolean, default `false`. With `true`, `prediction` must be `[B, T, C]` and `target` must be `[B, T]` or `[B, T, 1]`. Logits at positions `1..T-1` predict targets at positions `2..T`, and the last row is dropped. This is teacher forcing for sequences. `T` must be at least `2`.
- `weight`: not accepted here. Passing `weight` raises `cross_entropy: the weight option is not supported by functional cross_entropy; use Modules.CrossEntropyLoss`.

```lua
local prediction = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local target = LewaTorch.tensor({ 1, 99 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local loss = LewaTorch.NN.Losses.cross_entropy(prediction, target, {
    ignore_index = 99,
    reduction = "none",
})
print(table.concat(loss.shape, " ")) -- 2
print(string.format("%.4f", loss:get({ 1 }))) -- 0.6931
```

:::tip[Tip]

- If you already have log probabilities from `log_softmax`, use `nll_loss` instead.

:::

:::warning[Gotchas]

- Class IDs are 1-based. A target value of `0` is out of range. Use `1` for the first class.
- Targets can be `Float32` tensors with whole-number values, but `Int64` is the safest choice. Targets must not require gradients.
- Do not call `softmax` or `log_softmax` before `cross_entropy`. It applies `log_softmax` itself.
- A wrong reduction name raises `cross_entropy: reduction must be "mean", "sum" or "none", got ...`.
- `label_smoothing` outside `[0, 1)` raises `cross_entropy: label_smoothing must be a number in [0, 1)`.
- The module `Modules.CrossEntropyLoss.new(opts?)` adds class weights and sets `ignore_index` to `-100` by default when you do not pass one. It accepts a class weight tensor directly, or an options table with `weight`. Its `forward` does not support `shift`.

:::

```lua
local prediction = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local target = LewaTorch.tensor({ 1, 2 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local criterion = LewaTorch.Modules.CrossEntropyLoss.new({
    weight = LewaTorch.tensor({ 1, 2 }),
})
local loss = criterion(prediction, target)
print(loss.ndim) -- 0
```

### nll_loss(prediction, target, opts?)

**Use case:** Train a classifier when your model already outputs log probabilities, for example after `log_softmax`. This is the **negative log likelihood** loss.

`prediction` holds log probabilities with shape `[N, C]` or `[B, T, C]`. `target` holds `1`-based class IDs with the same shape rules as `cross_entropy`. The function picks the log probability of each correct class, negates it, and applies the reduction.

```text
nll_loss(prediction: Tensor, target: Tensor, opts: { reduction: string?, ignore_index: number? }?) -> Tensor
```

```lua
local logProbabilities = LewaTorch.tensor({ { -1, -2 }, { -3, -4 } })
local target = LewaTorch.tensor({ 1, 2 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local loss = LewaTorch.NN.Losses.nll_loss(logProbabilities, target)
print(loss:item()) -- 2.5
```

`opts` has two optional fields:

- `reduction`: `"mean"` (default), `"sum"`, or `"none"`. With `"none"`, the result has the leading shape of `prediction`.
- `ignore_index`: a target value to skip. Skipped rows contribute zero and are not counted in the mean.

```lua
local logProbabilities = LewaTorch.tensor({ { -1, -2 }, { -3, -4 } })
local target = LewaTorch.tensor({ 1, 99 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local loss = LewaTorch.NN.Losses.nll_loss(logProbabilities, target, { ignore_index = 99 })
print(loss:item()) -- 1
```

:::warning[Gotchas]

- Never pass raw logits to `nll_loss`. Raw logits can be positive, and a positive "log probability" gives a negative loss. Apply `log_softmax` first or use `cross_entropy`.
- `prediction` must have at least two dimensions. A 1-D input raises `nll_loss: input must have at least 2 dimensions [N, C], got {...}`.

:::

:::note[Notes]

- If every row is ignored, the mean path returns a zero scalar instead of dividing by zero.
- The module `Modules.NLLLoss.new(opts?)` supports class weights and defaults `ignore_index` to `-100`. It accepts a weight tensor directly or an options table with `weight`.

:::

```lua
local logProbabilities = LewaTorch.tensor({ { -1, -2 }, { -3, -4 } })
local target = LewaTorch.tensor({ 1, 2 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local criterion = LewaTorch.Modules.NLLLoss.new({ reduction = "sum" })
local loss = criterion(logProbabilities, target)
print(loss:item()) -- 5
```

### ctc_loss(logProbabilities, targets, inputLengths, targetLengths, blank?, reduction?)

**Use case:** Train a model that turns a sequence of scores into a shorter label sequence when you do not know which input step matches which label. Speech-to-text is the common example.

**Connectionist temporal classification (CTC)** sums the probabilities of every alignment between the input steps and the label sequence, then returns the negative log likelihood. The shapes are strict:

- `logProbabilities` has shape `[T, N, C]`: `T` time steps, `N` batch items, `C` classes. It must hold log probabilities.
- `targets` has shape `[N, S]`, one row of label IDs per batch item. A 1-D tensor is accepted as concatenated labels when you also pass `targetLengths`; for `N = 1` a 1-D tensor is treated as one label row.
- `inputLengths` holds `N` values. Each value is a whole number from `1` to `T`.
- `targetLengths` holds `N` values. Each value is a whole number from `0` to `S`.
- Labels and `blank` are 1-based class IDs in `1..C`. `blank` defaults to `1`.
- Length tensors can have shape `[N]`, `[N, 1]`, or `[1, N]`.

```text
ctc_loss(logProbabilities: Tensor, targets: Tensor, inputLengths: Tensor, targetLengths: Tensor, blank: number?, reduction: string?) -> Tensor
```

```lua
local logProbabilities = LewaTorch.tensor({
    { { -0.1, -2.3 } },
    { { -2.3, -0.1 } },
})
local targets = LewaTorch.tensor({ { 2 } }, { 1, 1 }, false, LewaTorch.Enums.DType.Int64)
local inputLengths = LewaTorch.tensor({ 2 }, { 1 }, false, LewaTorch.Enums.DType.Int64)
local targetLengths = LewaTorch.tensor({ 1 }, { 1 }, false, LewaTorch.Enums.DType.Int64)
local loss = LewaTorch.NN.Losses.ctc_loss(
    logProbabilities,
    targets,
    inputLengths,
    targetLengths
)
print(loss.ndim) -- 0
```

`reduction` defaults to `"mean"` and also accepts `"sum"` or `"none"`. Any other value raises `ctc_loss: reduction must be 'none', 'sum', or 'mean', got ...`.

:::warning[Gotchas]

- The batch size `N` is dimension 2 of `logProbabilities`, not dimension 1. Length tensors must have `N` values.
- The target labels must be whole numbers. `ctc_loss: targets must be an integer class id in 1..C` means a label is out of range or not a whole number.
- For 1-D `targets`, the sum of `targetLengths` must equal the number of labels. A mismatch raises `ctc_loss: 1-D targets has ... value(s) but target_lengths sums to ...`.
- This loss is heavier than the other losses. Use it only for sequence alignment tasks.

:::

:::note[Note]

- The module `Modules.CTCLoss.new(blank?, reduction?, zero_infinity?)` accepts an options table `{ blank = ..., reduction = ..., zero_infinity = ... }`. With `zero_infinity = true`, non-finite per-sample values become `0` before the reduction. Its `forward` takes the same four tensors: `(logProbabilities, targets, inputLengths, targetLengths)`.

:::

```lua
local logProbabilities = LewaTorch.tensor({
    { { -0.1, -2.3 } },
    { { -2.3, -0.1 } },
})
local targets = LewaTorch.tensor({ { 2 } }, { 1, 1 }, false, LewaTorch.Enums.DType.Int64)
local inputLengths = LewaTorch.tensor({ 2 }, { 1 }, false, LewaTorch.Enums.DType.Int64)
local targetLengths = LewaTorch.tensor({ 1 }, { 1 }, false, LewaTorch.Enums.DType.Int64)
local criterion = LewaTorch.Modules.CTCLoss.new({ blank = 1, zero_infinity = true })
local loss = criterion(logProbabilities, targets, inputLengths, targetLengths)
print(loss.ndim) -- 0
```

## Probability and distribution losses

### kl_div(input, target)

**Use case:** Measure how much one probability distribution differs from another. Use it for distillation or for a model that should output a known distribution.

`input` holds log probabilities. `target` holds probabilities. For each element the function computes `target * (log(target) - input)`, treating zero targets as zero contribution, then takes the mean over all elements.

```text
kl_div(input: Tensor, target: Tensor) -> Tensor
```

```lua
local input = LewaTorch.tensor({ 0, 0 })
local target = LewaTorch.tensor({ 1, 0 })
local loss = LewaTorch.NN.Losses.kl_div(input, target)
print(loss:item()) -- 0
```

:::warning[Gotchas]

- A non-finite target raises `kl_div: target contains non-finite value ...; target probabilities must be finite and >= 0`.
- A negative target raises `kl_div: target probabilities must be >= 0, got ...`.
- `input` and `target` shapes must be broadcastable under subtraction rules.

:::

:::note[Notes]

- The function returns the mean over every element, including elements where the target is zero. The result is not zero-sum normalized like the KL formula for full distributions.
- The module `Modules.KLDivLoss.new(reduction?)` supports `"mean"`, `"sum"`, and `"none"`.

:::

```lua
local input = LewaTorch.tensor({ 0, 0 })
local target = LewaTorch.tensor({ 1, 0 })
local criterion = LewaTorch.Modules.KLDivLoss.new("sum")
local loss = criterion(input, target)
print(loss.ndim) -- 0
```

### poisson_nll_loss(input, target, logInput?, full?, eps?)

**Use case:** Count events that happen a certain number of times in a fixed time, such as visits or defects. The target holds non-negative counts.

- When `logInput` is `true` (the default), `input` holds the logarithm of the expected count, and the loss is `exp(input) - target * input`.
- When `logInput` is `false`, `input` holds the expected count, and the loss is `input - target * log(input + eps)`.
- When `full` is `true` (default `false`), the function adds the Stirling term for `target` values greater than `1`.
- `eps` is used only when `logInput` is `false`. It defaults to `1e-8` and must be positive.

The loss averages over all elements.

```text
poisson_nll_loss(input: Tensor, target: Tensor, logInput: boolean?, full: boolean?, eps: number?) -> Tensor
```

```lua
local input = LewaTorch.tensor({ 0, 0 })
local target = LewaTorch.tensor({ 1, 2 })
local loss = LewaTorch.NN.Losses.poisson_nll_loss(input, target)
print(loss:item()) -- 1
```

:::warning[Gotchas]

- `logInput` and `full` must be booleans when you pass them. A wrong type raises `poisson_nll_loss: log_input must be a boolean, got ...` or `poisson_nll_loss: full must be a boolean, got ...`.
- `eps <= 0` raises `Poisson NLL eps must be > 0, got ...`.
- The function always averages. The module supports `"sum"` and `"none"`.

:::

:::note[Note]

- The module `Modules.PoissonNLLLoss.new(log_input?, full?, eps?, reduction?)` accepts an options table `{ log_input = ..., full = ..., eps = ..., reduction = ... }`. Its default is `log_input = true`.

:::

```lua
local input = LewaTorch.tensor({ 0, 0 })
local target = LewaTorch.tensor({ 1, 2 })
local criterion = LewaTorch.Modules.PoissonNLLLoss.new({ reduction = "sum" })
print(criterion(input, target):item()) -- 2
```

### gaussian_nll_loss(input, target, variance, full?, eps?)

**Use case:** Predict a value and a matching uncertainty. `input` is the predicted mean and `variance` is the predicted variance, one value per prediction.

For each element the function computes `0.5 * (input - target)^2 / variance + 0.5 * log(variance)`. Variance values below `eps` are treated as `eps` so the math stays finite. When `full` is `true`, it adds `0.5 * log(2 * pi)` before averaging. `eps` defaults to `1e-6` and must be positive. The result is the mean over all elements.

```text
gaussian_nll_loss(input: Tensor, target: Tensor, variance: Tensor, full: boolean?, eps: number?) -> Tensor
```

```lua
local input = LewaTorch.tensor({ 1 })
local target = LewaTorch.tensor({ 0 })
local variance = LewaTorch.tensor({ 1 })
local loss = LewaTorch.NN.Losses.gaussian_nll_loss(input, target, variance)
print(loss:item()) -- 0.5
```

:::warning[Gotchas]

- `variance`, `input`, and `target` must be broadcastable to the same shape.
- `full` must be a boolean when you pass it. A wrong type raises `gaussian_nll_loss: full must be a boolean, got ...`.
- `eps <= 0` raises `Gaussian NLL eps must be > 0, got ...`.
- The function always averages. The module supports `"sum"` and `"none"`.

:::

:::note[Notes]

- A variance of `0` does not divide by zero. It is replaced by `eps`.
- The module `Modules.GaussianNLLLoss.new(var?, eps?, reduction?, full?)` accepts an options table `{ var = ..., eps = ..., reduction = ..., full = ... }`. Its `forward(input, target, variance?)` uses the `variance` argument when you pass it, or the stored `var` otherwise. With neither, it raises `GaussianNLLLoss: variance must be given`.

:::

```lua
local input = LewaTorch.tensor({ 1 })
local target = LewaTorch.tensor({ 0 })
local variance = LewaTorch.tensor({ 1 })
local criterion = LewaTorch.Modules.GaussianNLLLoss.new({ var = variance })
local loss = criterion(input, target)
print(loss:item()) -- 0.5
```

## Ranking, margin, and embedding losses

These losses compare examples with each other. They do not map one input to one class label. Many take an optional `margin`, which is a minimum gap that the loss asks for.

### margin_ranking_loss(input1, input2, target, margin?)

**Use case:** Learn that one score should be higher than another score. Use it when you rank search results, recommendations, or pairs.

The function computes `max(0, -target * (input1 - input2) + margin)` for each element and takes the mean. `target` holds `1` when `input1` should be larger, and `-1` when `input1` should be smaller. `margin` defaults to `0`.

```text
margin_ranking_loss(input1: Tensor, input2: Tensor, target: Tensor, margin: number?) -> Tensor
```

```lua
local input1 = LewaTorch.tensor({ 0.5 })
local input2 = LewaTorch.tensor({ 0 })
local target = LewaTorch.tensor({ 1 })
local loss = LewaTorch.NN.Losses.margin_ranking_loss(input1, input2, target, 1)
print(loss:item()) -- 0.5
```

:::warning[Gotchas]

- The function always averages over all elements. Only the module can change the reduction.
- `target` values other than `1` and `-1` scale the margin in between. Keep targets at `1` or `-1`.

:::

:::note[Note]

- The module `Modules.MarginRankingLoss.new(margin?, reduction?)` defaults to `margin = 0` and `reduction = "mean"`.

:::

```lua
local input1 = LewaTorch.tensor({ 0.5 })
local input2 = LewaTorch.tensor({ 0 })
local target = LewaTorch.tensor({ 1 })
local criterion = LewaTorch.Modules.MarginRankingLoss.new(1, "mean")
local loss = criterion(input1, input2, target)
print(loss:item()) -- 0.5
```

### hinge_embedding_loss(input, target, margin?)

**Use case:** Learn embeddings where pairs with target `1` should have a small distance and pairs with target `-1` should be separated by at least `margin`.

- For each element with `target > 0`, the value is `input` itself.
- For each element with `target < 0`, the value is `max(0, margin - input)`.
- For each element with `target == 0`, the value is `0`.

Then the function takes the mean over all elements. `margin` defaults to `1`.

```text
hinge_embedding_loss(input: Tensor, target: Tensor, margin: number?) -> Tensor
```

```lua
local input = LewaTorch.tensor({ 0.5, 0.2 })
local target = LewaTorch.tensor({ 1, -1 })
local loss = LewaTorch.NN.Losses.hinge_embedding_loss(input, target, 1)
print(string.format("%.2f", loss:item())) -- 0.65
```

:::warning[Gotchas]

- For `target > 0`, the input value is added with no clamp. A negative input lowers the loss, so pass distances or positive values.
- The function always averages. The module `Modules.HingeEmbeddingLoss.new(margin?, reduction?)` defaults to `margin = 1` and supports all three reductions.

:::

```lua
local input = LewaTorch.tensor({ 0.5, 0.2 })
local target = LewaTorch.tensor({ 1, -1 })
local criterion = LewaTorch.Modules.HingeEmbeddingLoss.new(1, "mean")
local loss = criterion(input, target)
print(string.format("%.2f", loss:item())) -- 0.65
```

### triplet_margin_loss(anchor, positive, negative, margin?, p?)

**Use case:** Learn embeddings where an **anchor** example is closer to a similar **positive** example than to a different **negative** example by at least a margin. This is common for face matching and image retrieval.

The function computes the distance from the anchor to the positive example and from the anchor to the negative example, then returns `max(0, positiveDistance - negativeDistance + margin)` averaged over the batch. Distances use the last dimension of the tensors. `margin` defaults to `1`. `p` is the norm order, defaults to `2`, and must be positive.

```text
triplet_margin_loss(anchor: Tensor, positive: Tensor, negative: Tensor, margin: number?, p: number?) -> Tensor
```

```lua
local anchor = LewaTorch.tensor({ { 0, 0 } })
local positive = LewaTorch.tensor({ { 0, 2 } })
local negative = LewaTorch.tensor({ { 0, 1 } })
local loss = LewaTorch.NN.Losses.triplet_margin_loss(anchor, positive, negative, 1)
print(string.format("%.2f", loss:item())) -- 2.00
```

:::warning[Gotchas]

- `margin <= 0` raises `Triplet margin must be > 0, got ...`. `p <= 0` raises `Triplet p must be > 0, got ...`.
- The shapes of `anchor`, `positive`, and `negative` must be broadcastable for subtraction. They are usually the same shape.
- The function always averages. The module `Modules.TripletMarginLoss.new(margin?, p?, reduction?, eps?, swap?)` accepts an options table `{ margin = ..., p = ..., reduction = ..., eps = ..., swap = ... }`. Its defaults are `margin = 1`, `p = 2`, `eps = 1e-6`, `swap = false`. With `swap = true`, it also measures the distance from the positive to the negative and uses the smaller value when scoring the negative.

:::

:::note[Note]

- The internal distance includes a tiny `eps` of `1e-6` inside the square root, so exact integer inputs can give a result a hair below the hand-computed value.

:::

```lua
local anchor = LewaTorch.tensor({ { 0, 0 } })
local positive = LewaTorch.tensor({ { 0, 2 } })
local negative = LewaTorch.tensor({ { 0, 1 } })
local criterion = LewaTorch.Modules.TripletMarginLoss.new({ margin = 1, swap = true })
local loss = criterion(anchor, positive, negative)
print(string.format("%.2f", loss:item())) -- 2.00
```

### triplet_margin_with_distance_loss(anchor, positive, negative, distanceFunction?, margin?, swap?, reduction?)

**Use case:** Use a triplet loss with your own distance function instead of the built-in Euclidean distance. Use it when the distance between two embeddings is not a plain vector norm.

By default, the distance between two tensors is the Euclidean distance over the last dimension. You can pass `distanceFunction(a, b)` that returns a tensor of one distance per sample. The function returns `max(0, margin + positiveDistance - negativeDistance)` and applies `reduction`. `margin` defaults to `1`. With `swap = true`, a closer negative-to-positive distance replaces the negative distance.

```text
triplet_margin_with_distance_loss(anchor: Tensor, positive: Tensor, negative: Tensor, distanceFunction: ((Tensor, Tensor) -> Tensor)?, margin: number?, swap: boolean?, reduction: string?) -> Tensor
```

```lua
local anchor = LewaTorch.tensor({ { 0, 0 } })
local positive = LewaTorch.tensor({ { 0, 2 } })
local negative = LewaTorch.tensor({ { 0, 1 } })
local loss = LewaTorch.NN.Losses.triplet_margin_with_distance_loss(
    anchor,
    positive,
    negative
)
print(loss:item()) -- 2
```

:::warning[Gotchas]

- A `distanceFunction` must return a tensor. A different return type raises `triplet_margin_with_distance_loss: distance_function must return a Tensor`. A non-function raises `...: distance_function must be a function`.
- Unlike `triplet_margin_loss`, this function has no matching module class. Call the function directly.
- `margin <= 0` is not rejected by this function in general, but keep it positive to get a useful gap.

:::

:::note[Notes]

- The default distance does not add `eps`, so exact inputs give exact distances.
- When you use `reduction = "none"`, the result has one value per batch item and shape `{batch}`.

:::

### cosine_embedding_loss(x1, x2, target, margin?)

**Use case:** Learn whether two embeddings point in the same direction. Use it for similarity search and for checking whether two examples are the same.

The function computes the cosine similarity of `x1` and `x2` over the last dimension. For each element with `target > 0` (same class), the value is `1 - similarity`. For each element with `target <= 0` (different classes), the value is `max(0, similarity - margin)`. Then it takes the mean. `margin` defaults to `0`.

```text
cosine_embedding_loss(x1: Tensor, x2: Tensor, target: Tensor, margin: number?) -> Tensor
```

```lua
local x1 = LewaTorch.tensor({ { 1, 0 } })
local x2 = LewaTorch.tensor({ { 0, 1 } })
local target = LewaTorch.tensor({ 1 })
local loss = LewaTorch.NN.Losses.cosine_embedding_loss(x1, x2, target)
print(loss:item()) -- 1
```

:::warning[Gotchas]

- `x1` and `x2` must have the same number of dimensions and the same shape. A mismatch raises `cosine_similarity requires tensors with the same shape`.
- The target value `1` means "similar" and `-1` means "different". Zero or other values take the different branch because only `target > 0` is tested.
- The function always averages. The module `Modules.CosineEmbeddingLoss.new(margin?, reduction?)` defaults to `margin = 0` and supports all three reductions.

:::

```lua
local x1 = LewaTorch.tensor({ { 1, 0 } })
local x2 = LewaTorch.tensor({ { 0, 1 } })
local target = LewaTorch.tensor({ 1 })
local criterion = LewaTorch.Modules.CosineEmbeddingLoss.new(0, "mean")
local loss = criterion(x1, x2, target)
print(loss:item()) -- 1
```

### multi_margin_loss(input, target, p?, margin?, weight?, reduction?)

**Use case:** Train a multi-class classifier with a hinge loss instead of cross entropy. Use it when you want a margin between the correct class score and the other class scores.

`input` has the class scores with the number of classes `C` in the last dimension. `target` holds one `1`-based class ID per sample. `p` must be `1` (default) or `2`. `margin` defaults to `1`. `weight` is an optional tensor with `C` class weights. `reduction` defaults to `"mean"`.

For each sample, the function sums `max(0, margin - score_correct + score_other)^p` over the other classes, multiplies each term by the matching class weight when a weight is given, and divides by `C`. Then it applies the reduction.

```text
multi_margin_loss(input: Tensor, target: Tensor, p: number?, margin: number?, weight: Tensor?, reduction: string?) -> Tensor
```

```lua
local input = LewaTorch.tensor({ { 0, 0 } })
local target = LewaTorch.tensor({ 1 }, { 1 }, false, LewaTorch.Enums.DType.Int64)
local loss = LewaTorch.NN.Losses.multi_margin_loss(input, target)
print(loss:item()) -- 0.5
```

:::warning[Gotchas]

- `p` must be `1` or `2`. Any other value raises `multi_margin_loss: p must be 1 or 2`.
- The number of target values must equal the number of samples. A mismatch raises `multi_margin_loss: target must have N elements`.
- A target class ID outside `1..C` raises `multi_margin_loss: target class out of range`.
- When `weight` is given, it must have `C` values. A mismatch raises `multi_margin_loss: weight must have C elements`.
- A wrong reduction raises `multi_margin_loss: reduction must be "mean", "sum" or "none"`.

:::

:::note[Notes]

- For a 1-D input, the unreduced result is a scalar; for a 2-D input, it has shape `{samples}`.
- The module `Modules.MultiMarginLoss.new(p?, margin?, weight?, reduction?)` accepts an options table `{ p = ..., margin = ..., weight = ..., reduction = ... }`.

:::

```lua
local input = LewaTorch.tensor({ { 0, 0 } })
local target = LewaTorch.tensor({ 1 }, { 1 }, false, LewaTorch.Enums.DType.Int64)
local criterion = LewaTorch.Modules.MultiMarginLoss.new({ p = 2, margin = 1 })
local loss = criterion(input, target)
print(loss:item()) -- 0.5
```

### soft_margin_loss(input, target, reduction?)

**Use case:** Train a binary classifier when each example has one score and its target is `1` or `-1`.

The function computes `softplus(-target * input)` for each element and applies `reduction`. `softplus(x)` is `log(1 + exp(x))`. Input and target must have the same number of elements, but their shapes may differ. The result shape is the shape of `input`.

```text
soft_margin_loss(input: Tensor, target: Tensor, reduction: string?) -> Tensor
```

```lua
local input = LewaTorch.tensor({ 1, -1 })
local target = LewaTorch.tensor({ 1, -1 })
local loss = LewaTorch.NN.Losses.soft_margin_loss(input, target)
print(string.format("%.4f", loss:item())) -- 0.3133
```

:::warning[Gotcha]

- A size mismatch raises `soft_margin_loss: input and target must have the same number of elements`.

:::

:::note[Notes]

- The function averages by default and also accepts `"sum"` and `"none"` directly.
- The module `Modules.SoftMarginLoss.new(reduction?)` is a thin wrapper around this function.

:::

```lua
local input = LewaTorch.tensor({ 1, -1 })
local target = LewaTorch.tensor({ 1, -1 })
local criterion = LewaTorch.Modules.SoftMarginLoss.new("sum")
local loss = criterion(input, target)
print(string.format("%.4f", loss:item())) -- 0.6265
```

### multi_label_margin_loss(input, target, reduction?)

**Use case:** Train a multi-label classifier where one example can have several correct classes at once. Use it when the output is a score for each class and the correct answer is a set of classes.

`input` must be 1-D or 2-D. The last dimension is the number of classes `C`. `target` holds `C` entries per sample. Positive entries mark the correct classes. Entries that are zero or negative are ignored. For each correct class, the function compares it with each non-correct class: it adds `max(0, 1 - score_correct + score_other)^2`. The sum is divided by `C`, then `reduction` applies (default `"mean"`).

```text
multi_label_margin_loss(input: Tensor, target: Tensor, reduction: string?) -> Tensor
```

```lua
local input = LewaTorch.tensor({ 0, 0, 0 })
local target = LewaTorch.tensor({ 1, 0, 0 })
local loss = LewaTorch.NN.Losses.multi_label_margin_loss(input, target)
print(string.format("%.4f", loss:item())) -- 0.6667
```

:::warning[Gotchas]

- An input with more than two dimensions raises `multi_label_margin_loss: input must be 1-D or 2-D`.
- Target size that is not a multiple of the sample count raises `multi_label_margin_loss: target has wrong size`.
- A positive target label that is not a whole number or is larger than `C` raises `multi_label_margin_loss: label out of range`.

:::

:::note[Notes]

- The margin is fixed at `1`. This loss has no margin argument.
- The function averages by default and accepts `"sum"` and `"none"` directly.
- The module `Modules.MultiLabelMarginLoss.new(reduction?)` wraps this function.

:::

```lua
local input = LewaTorch.tensor({ 0, 0, 0 })
local target = LewaTorch.tensor({ 1, 0, 0 })
local criterion = LewaTorch.Modules.MultiLabelMarginLoss.new("sum")
local loss = criterion(input, target)
print(string.format("%.4f", loss:item())) -- 0.6667
```

### MultiLabelSoftMarginLoss.new(weight?, reduction?)

**Use case:** Train a multi-label classifier when each class is an independent yes/no question. This loss exists only as a module class. It has no function form in `NN.Losses` or `NN.Functional`.

The module computes `max(x, 0) - x * target + log(1 + exp(-abs(x)))` for each element, where `x` is a raw logit and `target` is in `[0, 1]`. If you pass `weight`, it multiplies each element by the matching weight. Then it applies `reduction` (default `"mean"`).

```text
MultiLabelSoftMarginLoss.new(weight: Tensor?, reduction: string?) -> Module
```

```lua
local logits = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local target = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local criterion = LewaTorch.Modules.MultiLabelSoftMarginLoss.new()
local loss = criterion(logits, target)
print(string.format("%.4f", loss:item())) -- 0.6931
```

:::warning[Gotchas]

- The shape of `weight` must broadcast to the shape of `input`. No separate shape check runs for the weight.
- Target values must be in `[0, 1]`, and the target shape must match the input shape. A bad target raises `MultiLabelSoftMarginLoss: target values must be in [0, 1], ...`.
- Because there is no functional form, always call the module class for this loss.

:::

:::note[Note]

- The constructor also accepts an options table `{ weight = ..., reduction = ... }`.

:::

### pairwise_distance(x1, x2, p?, eps?)

**Use case:** Measure the distance between matching rows of two tensors. This is a helper used by triplet losses, and you can call it directly for nearest-neighbor search or embedding checks.

The function subtracts `x2` from `x1`, takes the `p`-th norm over the last dimension, and returns the distance with the last dimension removed. `p` defaults to `2` and must be positive. `eps` defaults to `1e-6` and is added inside the power to keep the gradient finite at zero.

```text
pairwise_distance(x1: Tensor, x2: Tensor, p: number?, eps: number?) -> Tensor
```

```lua
local x1 = LewaTorch.tensor({ 0, 0 })
local x2 = LewaTorch.tensor({ 3, 4 })
local distance = LewaTorch.NN.Losses.pairwise_distance(x1, x2)
print(string.format("%.4f", distance:item())) -- 5.0000
```

:::warning[Gotcha]

- `p <= 0` raises `Distance p must be > 0, got ...`.

:::

:::note[Notes]

- For 1-D inputs the result is a scalar with shape `{}`. For `{N, D}` inputs the result has shape `{N}`.
- The distance is not a mean over the batch. It returns one value per row.

:::

### cosine_similarity(x1, x2, dim?, eps?)

**Use case:** Measure how closely two tensors point in the same direction. A value near `1` means the same direction, near `0` means unrelated directions, and near `-1` means opposite directions.

The function computes the dot product of `x1` and `x2` along `dim`, divided by the product of their lengths along that dimension. The denominator is floored at `eps` to avoid division by zero. `dim` defaults to the last dimension. `eps` defaults to `1e-8` and must be positive.

```text
cosine_similarity(x1: Tensor, x2: Tensor, dim: number?, eps: number?) -> Tensor
```

```lua
local x1 = LewaTorch.tensor({ 1, 0 })
local x2 = LewaTorch.tensor({ 0, 1 })
local similarity = LewaTorch.NN.Losses.cosine_similarity(x1, x2)
print(similarity:item()) -- 0
```

:::warning[Gotchas]

- `x1` and `x2` must have the same number of dimensions and the same shape. A mismatch raises `cosine_similarity requires tensors with the same shape`.
- `eps <= 0` raises `cosine_similarity epsilon must be > 0`.

:::

:::note[Note]

- For 1-D inputs the result is a scalar. For `{N, D}` inputs with the default `dim`, the result has shape `{N}`.

:::

## Combine the methods

Now that you know each loss alone, you can mix them with the rest of LewaTorch. These examples are the only places on this page where functions are combined.

### Cross entropy from log_softmax and nll_loss

`cross_entropy` applies `log_softmax` and then `nll_loss`. You can build the same value by hand:

```lua
local prediction = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local target = LewaTorch.tensor({ 1, 2 }, { 2 }, false, LewaTorch.Enums.DType.Int64)

local logProbabilities = LewaTorch.NN.Activations.log_softmax(prediction, 2)
local lossByHand = LewaTorch.NN.Losses.nll_loss(logProbabilities, target)
local lossDirect = LewaTorch.NN.Losses.cross_entropy(prediction, target)

print(string.format("%.4f", lossByHand:item())) -- 0.6931
print(string.format("%.4f", lossDirect:item())) -- 0.6931
```

### Compare reductions on one loss

Choose the reduction mode when you want to scale the loss yourself. With two samples, `"mean"` and `"sum"` differ by a factor of two:

```lua
local input = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local target = LewaTorch.tensor({ 1, 2 }, { 2 }, false, LewaTorch.Enums.DType.Int64)

local meanLoss = LewaTorch.NN.Losses.multi_margin_loss(input, target, 1, 1, nil, "mean")
local sumLoss = LewaTorch.NN.Losses.multi_margin_loss(input, target, 1, 1, nil, "sum")
local noneLoss = LewaTorch.NN.Losses.multi_margin_loss(input, target, 1, 1, nil, "none")

print(meanLoss:item()) -- 0.5
print(sumLoss:item()) -- 1
print(table.concat(noneLoss.shape, " ")) -- 2
```

### One training step with a loss module

A loss module fits into a normal training step with a model, an optimizer, and `backward`:

```lua
LewaTorch.seed(42)

local model = LewaTorch.Modules.Linear.new(2, 1)
local criterion = LewaTorch.Modules.MSELoss.new()
local optimizer = LewaTorch.NN.Optimizers.SGD(model:parameters(), { lr = 0.05 })

local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local targets = LewaTorch.tensor({ { 1 }, { 2 } })

for _ = 1, 20 do
    optimizer:zero_grad()
    local loss = criterion(model(inputs), targets)
    loss:backward()
    optimizer:step()
end

print("done") -- done
```

See [Optimizers and Schedulers](./optimizers.md) for the full training loop and for gradient clipping.

### Binary targets from labels

You can turn class IDs into binary targets with a literal tensor. Here a single example is assigned one of two classes:

```lua
local modelScore = LewaTorch.tensor({ 0 })
local label = LewaTorch.tensor({ 1 })
local loss = LewaTorch.NN.Losses.binary_cross_entropy_with_logits(modelScore, label)
print(string.format("%.4f", loss:item())) -- 0.6931
```

## Common mistakes

| Mistake | What happens | Fix |
| --- | --- | --- |
| Pass raw logits to `nll_loss` | Loss can be negative or meaningless | Apply `log_softmax`, or use `cross_entropy`. |
| Pass probabilities to `binary_cross_entropy_with_logits` | The loss is wrong but no error is raised | Pass raw logits. |
| Use class ID `0` | Class ID error | LewaTorch class IDs start at `1`. |
| Use a `Float32` class target without whole numbers | Gather or class check raises | Use whole numbers, and prefer `Int64`. |
| Forget `ignore_index` | Padding tokens count as real class errors | Pass `ignore_index` with the padding value. |
| Expect `mse_loss` to take a reduction | No error, but it always averages | Use the `Modules.MSELoss` module. |
| Use `"none"` reduction then call `backward` | `backward` needs a scalar seed | Reduce the result to a scalar first. |
| Pass a target that requires grad | Class losses raise `loss target cannot require grad` | Detach the target or build it without gradients. |

## Next steps

- [Neural Network Functions](./nn.md): the full `NN` namespace and how it is organized.
- [Activations](./nn-activations.md): functions such as `softmax` and `sigmoid` that often come before a loss.
- [Modules](./modules-layers.md): `Linear` and the other layers that produce predictions.
- [Optimizers](./optimizers.md): update parameters from the gradients that `backward` computes.
- [Reference](./reference.md): complete lists of loss names and signatures.
