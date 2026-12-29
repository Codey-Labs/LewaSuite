---
description: "Measure model quality with LewaTorch metrics and set starting layer values with initializers, one function at a time."
---

# Metrics and Initializers

This page covers two groups of helper functions in `LewaTorch.NN`:

- `LewaTorch.NN.Metrics` measures how well a model does. Metrics give scores for logging and comparison. They do not train a model.
- `LewaTorch.NN.init` sets the first numbers inside a layer tensor before training starts.

Before you read this page, learn how to build a tensor from a table in [Tensors](./tensors.md). For what a loss is, and how it differs from a metric, see [Losses](./nn-losses.md).

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

Each example uses `:to_table()`, `:item()`, or `.shape` only to display the result.

## Metrics

### What a metric is

A metric is a score that tells you how well a model does. Accuracy, error size, and class counts are metrics. You read them, you log them, and you compare them between models.

A metric is not a loss. A loss produces gradients so an optimizer can change weights. A metric only reports a result. The metric functions here run with gradient recording off. They return plain numbers or plain tensors, even when the input tensor has `requires_grad = true`.

For classification metrics, a prediction is one of these:

- A **logits** tensor with shape `[N, C]`. It holds `N` rows, one per example, and `C` raw scores per row, one per class. A raw score is not a probability yet. The class with the largest score wins.
- A **class index** tensor with shape `[N]`. Each value is a whole class number from `1` to `C`. Class numbers are 1-based, so the first class is `1`.

A **target** is a class index tensor with shape `[N]`. Create it with an integer dtype: `LewaTorch.tensor({ 2, 1 }, { 2 }, false, LewaTorch.Enums.DType.Int64)`.

When two logits in a row have the same top score, the **lowest class index** wins. Accuracy, top-k accuracy, and the confusion matrix are stable on ties.

Empty inputs do not produce `NaN`: the scalar metrics return `0` for an empty batch. `confusion_matrix` needs at least one predicted class index to infer the class count, so pass `numClasses` if the batch can be empty.

### Which metric should I use?

| Goal | Function | Returns |
| --- | --- | --- |
| See how surprised a model is | [`perplexity`](#perplexitymeance) | number |
| Score class predictions | [`accuracy`](#accuracypred-target) | number |
| Score when any top `k` class is right | [`topk_accuracy`](#topk_accuracypred-target-k) | number |
| Score two-class predictions | [`binary_accuracy`](#binary_accuracypred-target-threshold) | number |
| Count true vs predicted classes | [`confusion_matrix`](#confusion_matrixpred-target-numclasses) | tensor |
| Per-class precision, recall, f1 | [`precision_recall_f1`](#precision_recall_f1pred-target-numclasses) | table of arrays |
| Regression squared error | [`mean_squared_error`](#mean_squared_errorpred-target) | tensor |
| Regression absolute error | [`mean_absolute_error`](#mean_absolute_errorpred-target) | tensor |
| Count values in bins | [`histogram`](#histogramvalues-bins-minvalue-maxvalue) | tensor |
| Read a percentile value | [`quantiles`](#quantilesvalues-ps) | number or array |
| Measure how many values are zero | [`sparsity`](#sparsityvalues) | number |

### perplexity(meanCE)

**Use case:** Turn a mean cross-entropy value into a more readable number. Perplexity tells you how many equally likely classes the model is still unsure between.

A cross-entropy loss reports a natural-log cost. `perplexity` applies `exp(x)` to that number. Mean cross-entropy `log(8)` gives perplexity `8`. That means the model is as unsure as if it spread its guess over 8 classes.

```text
LewaTorch.NN.Metrics.perplexity(meanCE: number) -> number
```

```lua
local M = LewaTorch.NN.Metrics
local score = M.perplexity(math.log(8))
print(string.format("%.4f", score)) -- 8.0000
```

:::warning[Gotchas]

- The input is a plain number, not a tensor. Pass the scalar from a loss, such as `loss:item()`.
- The input must use natural log, which is the form the losses return.
- A `NaN` input raises `perplexity: NaN input`.
- A negative input is accepted by `math.exp`, but it gives a meaningless perplexity. Only pass a value `>= 0`.

:::

### accuracy(pred, target)

**Use case:** Report the fraction of examples where the top-scoring class matches the target class.

For each row, `accuracy` finds the class index with the largest score. If `pred` is already a 1-D class index tensor, it compares the indices directly. The result is a number from `0` to `1`: `0.75` means 75 of 100 examples are right.

```text
LewaTorch.NN.Metrics.accuracy(pred: Tensor, target: Tensor) -> number
```

```lua
local M = LewaTorch.NN.Metrics
local pred = LewaTorch.tensor({ { 0.1, 0.9 }, { 0.8, 0.2 } })
local target = LewaTorch.tensor({ 2, 1 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
print(M.accuracy(pred, target)) -- 1
```

:::tip[Tip]

- Use `accuracy` only for classification with one right answer per example. It does not fit regression.

:::

:::warning[Gotchas]

- `pred` must have shape `[N, C]` logits or `[N]` class indices. `target` must have shape `[N]`.
- The number of rows must match, or the call raises `metrics: prediction/target length mismatch`.
- Pass class indices, not one-hot rows, as the target.

:::

:::note[Note]

- On a tie, the lowest class index wins.

:::

### topk_accuracy(pred, target, k?)

**Use case:** Report the fraction of examples where the target class is among the `k` highest-scoring classes. It is common when reports look at the top 5 guesses.

`k` defaults to `5`. For each row, the function keeps the `k` classes with the largest scores and checks whether the target class is one of them. If a class appears in the top `k`, the row counts as a hit.

```text
LewaTorch.NN.Metrics.topk_accuracy(pred: Tensor, target: Tensor, k: number?) -> number
```

```lua
local M = LewaTorch.NN.Metrics
local pred = LewaTorch.tensor({ { 0.1, 0.7, 0.2 }, { 0.6, 0.3, 0.1 } })
local target = LewaTorch.tensor({ 2, 3 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
print(M.topk_accuracy(pred, target, 2)) -- 0.5
```

:::warning[Gotchas]

- `pred` must be 2-D `[N, C]` logits. Class index predictions are not accepted. The call raises `topk_accuracy needs [N, C] logits`.
- `k` must be a whole number from `1` to `C`, or the call raises `topk_accuracy needs 1 <= k <= numClasses`.
- With `k` omitted, the default is `5`. If `C` is smaller than `5`, the default raises. Pass `k` yourself for such a model.
- `pred` and `target` must have the same number of rows, or the call raises `topk_accuracy: target mismatch`.

:::

### binary_accuracy(pred, target, threshold?)

**Use case:** Score predictions when each example has two answers, yes or no. It works like a threshold test on each value.

Each element in `pred` is turned into true or false with `pred > threshold`. Each element in `target` is turned into true or false with `target > 0.5`. The result is the fraction of elements where both sides agree. `threshold` defaults to `0.5`.

```text
LewaTorch.NN.Metrics.binary_accuracy(pred: Tensor, target: Tensor, threshold: number?) -> number
```

```lua
local M = LewaTorch.NN.Metrics
local pred = LewaTorch.tensor({ 0.9, 0.2, 0.6 })
local target = LewaTorch.tensor({ 1, 0, 0 })
print(string.format("%.4f", M.binary_accuracy(pred, target))) -- 0.6667
```

:::warning[Gotchas]

- The tensors need the same number of elements, not the same shape. The call raises `binary_accuracy: shape mismatch` when the counts differ.
- The target is compared with `0.5`, not with `1`. Use `0` and `1` targets.
- `pred` should hold probabilities in `[0, 1]` for this metric. A raw logit can be negative or larger than `1`, and the comparison then gives a wrong result. Apply an activation first, or use `pred > 0` style thresholds carefully.

:::

### confusion_matrix(pred, target, numClasses?)

**Use case:** See which classes a model mixes up. The table shows how often each true class was predicted as each class.

`confusion_matrix` returns a `[C, C]` tensor. The row is the true class. The column is the predicted class. Entry `(r, c)` counts examples whose target is `r` and whose prediction is `c`. A perfect model has numbers only on the diagonal.

If you omit `numClasses`, the size comes from the largest predicted class index. Pass `numClasses` when a class never appears in the predictions, because otherwise its row and column are missing.

```text
LewaTorch.NN.Metrics.confusion_matrix(pred: Tensor, target: Tensor, numClasses: number?) -> Tensor
```

```lua
local M = LewaTorch.NN.Metrics
local pred = LewaTorch.tensor({ 1, 1 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local target = LewaTorch.tensor({ 1, 2 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local cm = M.confusion_matrix(pred, target, 2)
print(table.concat(cm:to_table(), " ")) -- 1 0 1 0
```

:::warning[Gotchas]

- All class indices must be from `1` to `C`, or the call raises `confusion_matrix: class out of range`.
- With no `numClasses`, the size is the largest predicted index. A missing class can make the matrix too small and cause the out-of-range error.
- `numClasses` must be at least `1`, or the call raises `confusion_matrix needs numClasses >= 1`.

:::

:::note[Notes]

- Rows are true classes and columns are predicted classes. Read the row first when you check an error.
- The returned tensor is plain and has no gradient link.

:::

### precision_recall_f1(pred, target, numClasses?)

**Use case:** Get one quality score per class. Precision says how often a predicted class is right. Recall says how often a true class is found. F1 combines the two.

The function builds the confusion matrix and returns a table with three arrays of numbers:

- `precision[c]` is the share of predicted class `c` that is correct.
- `recall[c]` is the share of true class `c` that the model found.
- `f1[c]` is the harmonic mean of precision and recall.

A class with no predictions gets precision `0`. A class with no true examples gets recall `0`. A zero denominator gives `0`, never `NaN`.

```text
LewaTorch.NN.Metrics.precision_recall_f1(pred: Tensor, target: Tensor, numClasses: number?) -> { precision: {number}, recall: {number}, f1: {number} }
```

```lua
local M = LewaTorch.NN.Metrics
local pred = LewaTorch.tensor({ 1, 1 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local target = LewaTorch.tensor({ 1, 2 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local scores = M.precision_recall_f1(pred, target, 2)
print(string.format("%.4f %.4f %.4f", scores.precision[1], scores.recall[1], scores.f1[1]))
-- 0.5000 1.0000 0.6667
```

:::tip[Tips]

- Pass `numClasses` when some classes may be missing from the predictions. The same rule as `confusion_matrix` applies.
- These numbers are per class. Compute an average yourself when you need one overall score.

:::

:::note[Notes]

- The return value is a plain table of three arrays, not a tensor. Read `scores.precision`, `scores.recall`, and `scores.f1`.
- The arrays are indexed by class number, starting at `1`.

:::

### mean_squared_error(pred, target)

**Use case:** Score a regression model when large errors should count more than small errors.

The function subtracts `target` from `pred`, squares each difference, and averages all results. Squaring makes every value non-negative and makes a large error cost much more than a small one. The result is a single-value tensor.

```text
LewaTorch.NN.Metrics.mean_squared_error(pred: Tensor, target: Tensor) -> Tensor
```

```lua
local M = LewaTorch.NN.Metrics
local pred = LewaTorch.tensor({ 1, 2 })
local target = LewaTorch.tensor({ 2, 4 })
local mse = M.mean_squared_error(pred, target)
print(mse:item()) -- 2.5
```

:::warning[Gotchas]

- The tensors need the same number of elements, or the call raises `mean_squared_error: shape mismatch`.
- This is a metric, not a training loss. Use [mse_loss](./nn-losses.md#mse_lossprediction-target) when you need gradients.

:::

:::note[Notes]

- The result has no gradient link, even if `pred` has `requires_grad = true`.
- The units are squared, so the value is not in the same units as the targets.
- An empty batch returns a zero tensor with shape `{1}`.

:::

### mean_absolute_error(pred, target)

**Use case:** Score a regression model in the same units as the targets. It treats an error of `2` as twice as bad as an error of `1`.

The function subtracts `target` from `pred`, takes the absolute value of each difference, and averages all results. The result is a single-value tensor.

```text
LewaTorch.NN.Metrics.mean_absolute_error(pred: Tensor, target: Tensor) -> Tensor
```

```lua
local M = LewaTorch.NN.Metrics
local pred = LewaTorch.tensor({ 1, 2 })
local target = LewaTorch.tensor({ 2, 4 })
local mae = M.mean_absolute_error(pred, target)
print(mae:item()) -- 1.5
```

:::tip[Tip]

- Use [l1_loss](./nn-losses.md#l1_lossprediction-target) when you need a training loss with gradients.

:::

:::warning[Gotcha]

- The tensors need the same number of elements, or the call raises `mean_absolute_error: shape mismatch`.

:::

:::note[Notes]

- The result is in target units. It is easier to explain than `mean_squared_error`.
- An empty batch returns a zero tensor with shape `{1}`.

:::

### histogram(values, bins?, minValue?, maxValue?)

**Use case:** See how values spread out. A histogram counts how many numbers fall into each equal-width bin.

`bins` is the number of bins and defaults to `10`. If you omit `minValue` or `maxValue`, the function takes that bound from the smallest or largest value in `values`. When the range is given, the bins cover `[minValue, maxValue]`.

An inner bin includes its lower edge and excludes its upper edge. The last bin includes its top edge. Values outside the range are put into the first or last bin. So the counts always add up to `numel`.

```text
LewaTorch.NN.Metrics.histogram(values: Tensor, bins: number?, minValue: number?, maxValue: number?) -> Tensor
```

```lua
local M = LewaTorch.NN.Metrics
local values = LewaTorch.tensor({ 0, 1, 2, 3, 4 })
local counts = M.histogram(values, 2, 0, 4)
print(table.concat(counts:to_table(), " ")) -- 2 3
```

:::warning[Gotchas]

- Values below `minValue` count in the first bin. Values above `maxValue` count in the last bin. The counts always sum to `values.numel`. Use a wider range if you need to see outliers as a separate case.
- `bins` must be a positive whole number, or the call raises `histogram needs a positive integer bin count`.
- `minValue` must not be larger than `maxValue`, or the call raises `histogram needs min <= max`.

:::

:::note[Notes]

- When all values are the same, or `minValue == maxValue`, every value goes into the first bin.
- The result is a plain tensor with shape `{bins}`.

:::

### quantiles(values, ps)

**Use case:** Read a percentile without sorting the whole tensor by hand. For example, the median is the quantile at `0.5`.

`ps` is one probability from `0` to `1`, or a table of probabilities. The function sorts a copy of the values and takes the value at rank `ceil(p * n)`, where `n` is the number of values. That rule is called nearest-rank. It does not blend between two values. For five values, `p = 0.5` gives rank `3`, so the result is the third smallest value.

```text
LewaTorch.NN.Metrics.quantiles(values: Tensor, ps: number | {number}) -> number | {number}
```

```lua
local M = LewaTorch.NN.Metrics
local values = LewaTorch.tensor({ 1, 2, 3, 4, 5 })
local median = M.quantiles(values, 0.5)
print(median) -- 3
```

:::warning[Gotchas]

- Each probability must be from `0` to `1`, or the call raises `quantiles: p must be in [0, 1]`.
- The tensor must hold at least one value, or the call raises `quantiles needs at least one value`.

:::

:::note[Notes]

- The returned value is a plain number, or a table of numbers when `ps` is a table. It is not a tensor.
- The result is an existing value from the tensor. It never lands between two values.
- `p = 0` returns the smallest value because the rank is clamped to at least `1`.

:::

### sparsity(values)

**Use case:** Measure how many entries are zero. It is useful for pruning work and sparse data checks.

The function counts values that are exactly equal to `0` and divides by the number of elements. A tensor with half of its values equal to `0` gives `0.5`. An empty tensor gives `0`.

```text
LewaTorch.NN.Metrics.sparsity(values: Tensor) -> number
```

```lua
local M = LewaTorch.NN.Metrics
local values = LewaTorch.tensor({ 0, 2, 0, 4 })
print(M.sparsity(values)) -- 0.5
```

:::warning[Gotchas]

- Only exact zeros count. A very small value such as `1e-10` does not count.
- The result is a number from `0` to `1`, not a percentage.

:::

:::note[Note]

- An empty tensor returns `0`, never `NaN`.

:::

## Initializers

### What an initializer is

An initializer sets the first numbers of a tensor before training. A layer needs starting weights. If every weight starts as zero, many layers cannot learn. A good starting spread helps the signal move through the network.

Every initializer in `LewaTorch.NN.init` works the same way:

- It takes an existing tensor.
- It writes new values into that tensor, in place.
- It returns the same tensor.
- It runs with gradient recording off.

Most initializers also take an optional `rng` argument at the end. `rng` is a function that returns a number from `0` up to but not including `1`. When you omit `rng`, the initializer uses `math.random`. Pass your own function when you need a fixed stream of numbers. If you pass a value that is not a function, the call raises `<name>: rng must be a function returning a number in [0,1), got <type>`.

Two special names appear in the formulas:

- **fan_in** is the number of inputs that feed one output unit.
- **fan_out** is the number of outputs that one input feeds.

For a 2-D weight tensor with shape `[out, in]`:

- `fan_in = in = shape[2]`
- `fan_out = out = shape[1]`

For a tensor with 3 or more dimensions, the sizes after dimension `2` are multiplied together first. That product is the receptive area. Then `fan_in = shape[2] * area` and `fan_out = shape[1] * area`. For a 1-D tensor, both fans equal `numel`.

### Which initializer should I use?

| Layer or goal | Initializer |
| --- | --- |
| General default for `tanh` or `sigmoid` layers | [`xavier_uniform_`](#xavier_uniform_tensor-gain-rng) or [`xavier_normal_`](#xavier_normal_tensor-gain-rng) |
| Layers followed by `relu` | [`kaiming_uniform_`](#kaiming_uniform_tensor-a-mode-nonlinearity-rng) or [`kaiming_normal_`](#kaiming_normal_tensor-a-mode-nonlinearity-rng) |
| Bounded random values | [`uniform_`](#uniform_tensor-a-b-rng) or [`trunc_normal_`](#trunc_normal_tensor-mean-std-a-b-rng) |
| Random values with a bell shape | [`normal_`](#normal_tensor-mean-std-rng) |
| A fixed starting value | [`constant_`](#constant_tensor-val), [`ones_`](#ones_tensor), [`zeros_`](#zeros_tensor) |
| Start with zero weight and sparse random entries | [`sparse_`](#sparse_tensor-sparsity-std-mean-rng) |
| Keep signal scale across deep layers | [`orthogonal_`](#orthogonal_tensor-gain-rng) |
| Identity-like convolution kernels | [`dirac_`](#dirac_tensor-groups) and [`eye_`](#eye_tensor) |
| Compute the scale factor for an activation | [`calculate_gain`](#calculate_gainnonlinearity-param) |

### calculate_gain(nonlinearity, param?)

**Use case:** Get the scaling factor that keeps a signal from shrinking or growing through an activation function. Kaiming initializers use this number internally.

`nonlinearity` is a name such as `"relu"`, `"tanh"`, or `"leaky_relu"`. The name is not case-sensitive. The optional `param` is the negative slope for `"leaky_relu"`; it defaults to `0.01` when you omit it.

| Name | Gain |
| --- | --- |
| `linear`, `identity`, `sigmoid`, `conv1d`, `conv2d`, `conv3d`, `conv_transpose1d`, `conv_transpose2d`, `conv_transpose3d` | `1` |
| `tanh` | `5 / 3` |
| `relu` | `sqrt(2)` |
| `leaky_relu` | `sqrt(2 / (1 + slope^2))` |
| `selu` | `3 / 4` |

```text
LewaTorch.NN.init.calculate_gain(nonlinearity: string, param: number?) -> number
```

```lua
local init = LewaTorch.NN.init
local gain = init.calculate_gain("relu")
print(string.format("%.4f", gain)) -- 1.4142
```

:::tip[Tip]

- For `"leaky_relu"`, pass the same slope that your layer uses. The default slope here is `0.01`.

:::

:::warning[Gotchas]

- An unknown name raises `calculate_gain: unsupported nonlinearity '<name>'`.
- `kaiming_uniform_` and `kaiming_normal_` call this function with `param = a`. When `a` is omitted they pass `0`, not `0.01`. Pass `a = 0.01` yourself if your leaky ReLU uses that slope.

:::

:::note[Note]

- The result is a plain number, not a tensor.

:::

### uniform_(tensor, a?, b?, rng?)

**Use case:** Fill a tensor with numbers spread evenly between two bounds. Use it when you want a simple random start with a known range.

Each element becomes `a + (b - a) * rng()`. Both bounds are included at the edge, and each value between them is equally likely. `a` defaults to `0` and `b` defaults to `1`.

```text
LewaTorch.NN.init.uniform_(tensor: Tensor, a: number?, b: number?, rng: (() -> number)?) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local rng = function() return 0.5 end
init.uniform_(t, 0, 2, rng)
print(table.concat(t:to_table(), " ")) -- 1 1 1 1
```

:::warning[Gotchas]

- The order is `a` then `b`, and `a` must not be larger than `b`, or the call raises `uniform_: a must be <= b`.
- Use it only for floating-point tensors. Integer tensors cannot hold fractional random numbers.

:::

:::note[Notes]

- The tensor is changed in place. The returned value is the same tensor.
- With a fixed `rng`, the result is repeatable. For example, a constant `rng` fills every element with the same number.

:::

### normal_(tensor, mean?, std?, rng?)

**Use case:** Fill a tensor with numbers around a center, with most values near the center and fewer far away. Many random starts use a small positive `std`.

Each element is drawn from a normal distribution with center `mean` and spread `std`. `mean` defaults to `0` and `std` defaults to `1`. The function builds values in pairs with the Box-Muller method.

```text
LewaTorch.NN.init.normal_(tensor: Tensor, mean: number?, std: number?, rng: (() -> number)?) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ 1 })
local rng = function() return 0.5 end
init.normal_(t, 0, 1, rng)
local values = t:to_table()
print(string.format("%.4f", values[1])) -- -1.1774
```

:::warning[Gotchas]

- Values are produced in pairs from two `rng()` calls. With one constant `rng` and an even number of elements, the second value of each pair can be near `0`.
- Use it only for floating-point tensors.

:::

:::note[Notes]

- The tensor is changed in place. The returned value is the same tensor.
- A `std` of `0` gives every element equal to `mean`.

:::

### constant_(tensor, val)

**Use case:** Fill a tensor with one fixed value. Use it to set a known starting bias or a mask tensor.

Every element is set to `val`. `val` is a required number. The value must fit the tensor dtype.

```text
LewaTorch.NN.init.constant_(tensor: Tensor, val: number) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
init.constant_(t, 3)
print(table.concat(t:to_table(), " ")) -- 3 3 3 3
```

:::tip[Tip]

- For a fill of `0` or `1`, `zeros_` and `ones_` make the intent clearer.

:::

:::note[Notes]

- The tensor is changed in place. The returned value is the same tensor.
- Deep learning layers often start their bias at `0` or at a small constant.

:::

### ones_(tensor)

**Use case:** Fill a tensor with `1`. Use it for a bias that starts as an identity offset, or for a tensor of scale factors.

Every element becomes `1`. The call takes no value argument.

```text
LewaTorch.NN.init.ones_(tensor: Tensor) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ 0, 0, 0, 0 })
init.ones_(t)
print(table.concat(t:to_table(), " ")) -- 1 1 1 1
```

:::tip[Tip]

- For a matrix with ones on the diagonal only, use `eye_`.

:::

:::note[Notes]

- The tensor is changed in place. The returned value is the same tensor.
- For an integer tensor, the value `1` fits every integer dtype.

:::

### zeros_(tensor)

**Use case:** Clear a tensor to `0`. Use it for a bias that starts at zero, or to reset a buffer before training.

Every element becomes `0`. The call takes no value argument.

```text
LewaTorch.NN.init.zeros_(tensor: Tensor) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ 5, 5, 5, 5 })
init.zeros_(t)
print(table.concat(t:to_table(), " ")) -- 0 0 0 0
```

:::warning[Gotcha]

- Zero weights in a layer stop the backward signal for that unit. Use `zeros_` for biases and buffers, not for a whole weight matrix in a deep network.

:::

:::note[Notes]

- The tensor is changed in place. The returned value is the same tensor.
- Booleans store false as zero; use a `Bool` dtype tensor if you need boolean false values.

:::

### eye_(tensor)

**Use case:** Fill a matrix with `1` on its main diagonal and `0` elsewhere. An identity matrix leaves a vector unchanged when it multiplies it.

The tensor must be 2-D. The function first clears every element to `0`, then sets the diagonal entries `(1, 1)`, `(2, 2)`, and so on to `1`. For a rectangle, it sets `min(rows, cols)` entries.

```text
LewaTorch.NN.init.eye_(tensor: Tensor) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({
    { 0, 0, 0 },
    { 0, 0, 0 },
    { 0, 0, 0 },
})
init.eye_(t)
print(table.concat(t:to_table(), " ")) -- 1 0 0 0 1 0 0 0 1
```

:::warning[Gotcha]

- The tensor must be 2-D, or the call raises `eye_: expected a 2-D tensor`.

:::

:::note[Notes]

- The tensor is changed in place. The returned value is the same tensor.
- A rectangular tensor gets ones only on the shorter diagonal.

:::

### dirac_(tensor, groups?)

**Use case:** Fill a convolution kernel so it acts like an identity filter. A dirac kernel passes a channel through unchanged at first.

The tensor must have at least 3 dimensions. The function clears every element to `0`, then sets `1` at the center position of each spatial dimension for some channel pairs. `groups` defaults to `1`. With groups, the output channels and input channels are split into `groups` blocks, and each block gets its own center ones.

```text
LewaTorch.NN.init.dirac_(tensor: Tensor, groups: number?) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ { { 0, 0, 0 } } })
init.dirac_(t, 1)
print(table.concat(t:to_table(), " ")) -- 0 1 0
```

:::tip[Tip]

- Use it to start a convolution as a near-identity map, for example in image-to-image models.

:::

:::warning[Gotchas]

- The tensor must have at least 3 dimensions, or the call raises `dirac_: expected at least 3-D tensor`.
- The output channel count and the input channel count must each divide by `groups`, or the call raises `dirac_: channels must be divisible by groups`.

:::

:::note[Notes]

- The tensor is changed in place. The returned value is the same tensor.
- The center position is `size // 2 + 1` for each spatial dimension.

:::

### xavier_uniform_(tensor, gain?, rng?)

**Use case:** Start a layer with even random values scaled by the size of its input and output. It is a common choice for `tanh` and `sigmoid` layers.

The function computes

```text
std = gain * sqrt(2 / (fan_in + fan_out))
bound = sqrt(3) * std
```

and then fills the tensor with values from `-bound` to `bound`, like `uniform_`. `gain` defaults to `1`.

```text
LewaTorch.NN.init.xavier_uniform_(tensor: Tensor, gain: number?, rng: (() -> number)?) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({
    { 0, 0 },
    { 0, 0 },
    { 0, 0 },
    { 0, 0 },
})
local rng = function() return 0.25 end
init.xavier_uniform_(t, 1, rng)
local values = t:to_table()
print(string.format("%.4f", values[1])) -- -0.5000
```

:::tip[Tip]

- It uses both `fan_in` and `fan_out`. For `relu` layers, a Kaiming initializer usually works better because it uses only `fan_in`.

:::

:::note[Notes]

- For a shape `{4, 2}` weight, `fan_in = 2` and `fan_out = 4`. With `gain = 1`, the bound is `sqrt(3) * sqrt(2 / 6) = 1`.
- The tensor is changed in place. The returned value is the same tensor.
- There is no activation name argument. Call `calculate_gain` yourself and pass the number as `gain` when you want a different scale.

:::

### xavier_normal_(tensor, gain?, rng?)

**Use case:** Start a layer with bell-shaped random values scaled by the size of its input and output. It is the normal-distribution pair of `xavier_uniform_`.

The function computes

```text
std = gain * sqrt(2 / (fan_in + fan_out))
```

and fills the tensor with values from a normal distribution with center `0` and spread `std`, like `normal_`. `gain` defaults to `1`.

```text
LewaTorch.NN.init.xavier_normal_(tensor: Tensor, gain: number?, rng: (() -> number)?) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local rng = function() return 0.5 end
init.xavier_normal_(t, 1, rng)
local values = t:to_table()
print(string.format("%.4f", values[1])) -- -0.8326
```

:::warning[Gotcha]

- Values are not clipped. A rare draw can be far from zero.

:::

:::note[Notes]

- For a shape `{2, 2}` weight, the standard deviation is `sqrt(2 / (2 + 2)) = 0.7071`, so the first value with this `rng` is about `-0.83`.
- The tensor is changed in place. The returned value is the same tensor.
- Like `xavier_uniform_`, it has no activation argument. Use `calculate_gain` and pass `gain` when needed.

:::

### kaiming_uniform_(tensor, a?, mode?, nonlinearity?, rng?)

**Use case:** Start a layer that is followed by a `relu`-family activation. It scales the spread by the activation gain so signals do not vanish or explode through many layers.

The function computes:

```text
gain = calculate_gain(nonlinearity, a)
std = gain / sqrt(max(fan, 1))
bound = sqrt(3) * std
```

`fan` is `fan_in` when `mode` is `"fan_in"`, and `fan_out` when `mode` is `"fan_out"`. Then it fills the tensor with values from `-bound` to `bound`, like `uniform_`.

The defaults are `a = 0`, `mode = "fan_in"`, and `nonlinearity = "leaky_relu"`.

```text
LewaTorch.NN.init.kaiming_uniform_(tensor: Tensor, a: number?, mode: string?, nonlinearity: string?, rng: (() -> number)?) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local rng = function() return 0.25 end
init.kaiming_uniform_(t, nil, nil, nil, rng)
local values = t:to_table()
print(string.format("%.4f", values[1])) -- -0.8660
```

:::tip[Tip]

- Use it with the same activation that follows the layer. A ReLU layer and a tanh layer need different gains.

:::

:::warning[Gotchas]

- `mode` must be `"fan_in"` or `"fan_out"`. Any other text falls back to `fan_in` behavior.
- The default `nonlinearity` is `"leaky_relu"`, not `"relu"`. Pass `"relu"` for a ReLU network.
- The `a` value is the negative slope. When you omit it, the function uses `0`, while `calculate_gain("leaky_relu")` alone uses `0.01`.

:::

:::note[Notes]

- For a shape `{2, 2}` weight with defaults, `fan_in = 2` and the gain is `sqrt(2)`. The standard deviation is `1` and the bound is `sqrt(3)`. With `rng()` returning `0.25`, the first value is `-0.8660`.
- The tensor is changed in place. The returned value is the same tensor.

:::

### kaiming_normal_(tensor, a?, mode?, nonlinearity?, rng?)

**Use case:** The normal-distribution pair of `kaiming_uniform_`. Start a `relu`-family layer with bell-shaped values scaled by the activation gain.

The function computes `gain = calculate_gain(nonlinearity, a)`, then `std = gain / sqrt(max(fan, 1))`, then fills the tensor with normal values with center `0` and spread `std`. The defaults are `a = 0`, `mode = "fan_in"`, and `nonlinearity = "leaky_relu"`.

```text
LewaTorch.NN.init.kaiming_normal_(tensor: Tensor, a: number?, mode: string?, nonlinearity: string?, rng: (() -> number)?) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local rng = function() return 0.5 end
init.kaiming_normal_(t, nil, nil, nil, rng)
local values = t:to_table()
print(string.format("%.4f", values[1])) -- -1.1774
```

:::warning[Gotchas]

- `mode` must be `"fan_in"` or `"fan_out"`. Any other text falls back to `fan_in` behavior.
- The default `nonlinearity` is `"leaky_relu"`. Pass `"relu"` for a ReLU network.
- Values are not bounded. A rare draw can be far from zero.

:::

:::note[Notes]

- For a shape `{2, 2}` weight with defaults, `fan_in = 2` and the gain is `sqrt(2)`. The standard deviation is `1`, so the first value with this `rng` is `-1.1774`.
- The tensor is changed in place. The returned value is the same tensor.

:::

### orthogonal_(tensor, gain?, rng?)

**Use case:** Start a square or tall weight matrix so its rows or columns are perpendicular and have equal length. This keeps signal size stable in deep stacks and recurrent layers.

The function fills a temporary matrix with normal values, runs a reduced QR factorization, and writes the orthonormal result into the tensor, multiplied by `gain`. `gain` defaults to `1`. The tensor must have at least 2 dimensions.

```text
LewaTorch.NN.init.orthogonal_(tensor: Tensor, gain: number?, rng: (() -> number)?) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
init.orthogonal_(t)
print(table.concat(t.shape, " ")) -- 2 2
```

:::warning[Gotchas]

- The tensor must have at least 2 dimensions, or the call raises `orthogonal_: expected at least 2-D tensor`.
- The work runs a QR factorization in Float64, so it is slower than the uniform and normal initializers. Use it once at layer setup.

:::

:::note[Notes]

- For a matrix with more rows than columns, the columns are orthonormal. For more columns than rows, the rows are orthonormal.
- The tensor is changed in place. The returned value is the same tensor.

:::

### sparse_(tensor, sparsity, std?, mean?, rng?)

**Use case:** Start a weight tensor with many exact zeros and a small random value in the remaining positions. It works like a random mask for pruning experiments.

`sparsity` is the fraction of elements to set to `0`, from `0` to `1`. For example, `0.9` makes about 90 percent of the tensor zero. The zero positions are chosen at random. The other positions get normal values with center `mean` (default `0`) and spread `std` (default `0.01`).

```text
LewaTorch.NN.init.sparse_(tensor: Tensor, sparsity: number, std: number?, mean: number?, rng: (() -> number)?) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ 0, 0, 0, 0 })
init.sparse_(t, 0.5)
print(table.concat(t.shape, " ")) -- 4
```

:::tip[Tips]

- The default `std` is `0.01`, which is small. Pass a larger `std` when the layer needs larger values.
- The non-zero positions are random. Pass your own `rng` when you need a repeatable layout.

:::

:::warning[Gotcha]

- `sparsity` must be from `0` to `1`, or the call raises `sparse_: sparsity must be in [0, 1]`.

:::

:::note[Notes]

- The zero count is `floor(sparsity * numel + 0.5)`. For four elements and `sparsity = 0.5`, exactly two elements become zero.
- The tensor is changed in place. The returned value is the same tensor.

:::

### trunc_normal_(tensor, mean?, std?, a?, b?, rng?)

**Use case:** Fill a tensor with bell-shaped values, but reject values outside a range. It gives you normal-like values without extreme outliers.

The function draws normal values with center `mean` and spread `std`. It keeps a draw only when the final value is from `a` to `b`; other draws are thrown away and repeated. The defaults are `mean = 0`, `std = 1`, `a = -2`, and `b = 2`.

```text
LewaTorch.NN.init.trunc_normal_(tensor: Tensor, mean: number?, std: number?, a: number?, b: number?, rng: (() -> number)?) -> Tensor
```

```lua
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ 0 })
local rng = function() return 0.5 end
init.trunc_normal_(t, 0, 1, -2, 2, rng)
local values = t:to_table()
print(string.format("%.4f", values[1])) -- -1.1774
```

:::warning[Gotchas]

- `a` and `b` are limits on the **final value**, not on the number of standard deviations. With `mean = 5`, a range from `4` to `6` is different from a range from `-2` to `2`.
- `a` must not be larger than `b`, or the call raises `trunc_normal_: a must be <= b`.
- Set `a` smaller than `b`. When `a == b`, the loop waits for a random draw that is exactly equal to the bound, so it may never finish.
- A narrow range around `mean` causes many retries, so the call is slower.

:::

:::note[Note]

- The tensor is changed in place. The returned value is the same tensor.

:::

## Combine the methods

These recipes combine several functions from this page. This is the place where mixing is useful.

### Score a small classifier

```lua
local M = LewaTorch.NN.Metrics
local logits = LewaTorch.tensor({
    { 2.0, 0.1, -1.0 },
    { 0.2, 1.5, 0.3 },
    { -0.5, 0.1, 0.4 },
})
local target = LewaTorch.tensor({ 1, 2, 2 }, { 3 }, false, LewaTorch.Enums.DType.Int64)

print(string.format("%.4f", M.accuracy(logits, target))) -- 0.6667
print(string.format("%.4f", M.topk_accuracy(logits, target, 2))) -- 1.0000
local cm = M.confusion_matrix(logits, target, 3)
print(table.concat(cm.shape, " ")) -- 3 3
local scores = M.precision_recall_f1(logits, target, 3)
print(#scores.f1) -- 3
```

Row 1 predicts class `1` and it is right. Row 2 predicts class `2` and it is right. Row 3 predicts class `3` but the target is class `2`, so accuracy is `2 / 3`. The top two scores in row 3 include class `2`, so top-2 accuracy is `1`.

### Compare two regression metrics

```lua
local M = LewaTorch.NN.Metrics
local pred = LewaTorch.tensor({ { 2.0 }, { 4.0 }, { 6.0 } })
local target = LewaTorch.tensor({ { 1.0 }, { 4.0 }, { 9.0 } })

local mse = M.mean_squared_error(pred, target)
local mae = M.mean_absolute_error(pred, target)
print(string.format("%.4f %.4f", mse:item(), mae:item())) -- 3.3333 1.3333
```

The squared errors are `1`, `0`, and `9`, so the mean is `10 / 3 = 3.3333`. The absolute errors are `1`, `0`, and `3`, so the mean is `4 / 3 = 1.3333`.

### Initialize a layer weight

```lua
local init = LewaTorch.NN.init
local gain = init.calculate_gain("relu")
local weight = LewaTorch.tensor({
    { 0, 0, 0, 0 },
    { 0, 0, 0, 0 },
})
local rng = function() return 0.5 end
init.kaiming_normal_(weight, nil, "fan_in", "relu", rng)
print(table.concat(weight.shape, " ")) -- 2 4
print(gain > 1) -- true
```

The call passes `nil` for `a`, then `"fan_in"`, `"relu"`, and the `rng` function, in the order from the signature. `calculate_gain("relu")` returns `sqrt(2)`, which is greater than `1`.

### Inspect a sparse start

```lua
local M = LewaTorch.NN.Metrics
local init = LewaTorch.NN.init
local t = LewaTorch.tensor({ { 0, 0, 0, 0 }, { 0, 0, 0, 0 } })
init.sparse_(t, 0.5, 1, 0)
print(M.sparsity(t) > 0) -- true
print(t.numel) -- 8
```

The initializer makes some entries zero, so `sparsity` is above zero. The exact value depends on the random draw.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `metrics: target must be 1-D class indices` | A 2-D or one-hot target was passed. | Pass a 1-D integer tensor of class IDs. |
| `metrics: prediction/target length mismatch` | The row counts of predictions and targets differ. | Use one target per prediction row. |
| Accuracy is lower than expected on ties | Equal top scores pick the lowest class index. | Do not rely on a different tie order. |
| `topk_accuracy needs 1 <= k <= numClasses` | `k` is larger than the class count, or the default `5` is too large. | Pass a valid `k` for your class count. |
| `topk_accuracy needs [N, C] logits` | A 1-D class index prediction was passed. | Pass 2-D logits. |
| `perplexity: NaN input` | The loss value is `NaN`. | Check the model output and loss before you log perplexity. |
| `histogram needs a positive integer bin count` | `bins` is `0`, negative, or a fraction. | Use a whole number of at least `1`. |
| Histogram counts look larger than expected for outliers | Values outside the range are clamped into the end bins. | Set `minValue` and `maxValue` to cover the data. |
| `quantiles: p must be in [0, 1]` | A probability outside the unit range was passed. | Use a value from `0` to `1`. |
| `quantiles needs at least one value` | The tensor is empty. | Check the input length first. |
| `eye_: expected a 2-D tensor` | `eye_` was called on a 1-D or 3-D tensor. | Pass a 2-D matrix. |
| `dirac_: expected at least 3-D tensor` | `dirac_` was called on a 2-D tensor. | Pass a tensor with at least 3 dimensions. |
| `xavier_*` values look too small or too large | `gain` is not matched to the activation. | Compute `calculate_gain` for your activation and pass it as `gain`. |
| `kaiming_*` uses the wrong spread | The default `nonlinearity` is `"leaky_relu"`, or the leaky slope was not passed. | Pass `"relu"` or your activation name, and pass `a` for leaky ReLU. |
| `trunc_normal_` never finishes | `a == b`. | Set `a` smaller than `b`. |
| `sparse_: sparsity must be in [0, 1]` | The fraction is outside the unit range. | Pass a value from `0` to `1`. |
| The initialized tensor did not change | A new tensor was expected from the call. | Initializers change the tensor in place. Read that same tensor after the call. |

## Next steps

- [NN overview](./nn.md): all neural network function groups on one page.
- [Losses](./nn-losses.md): losses with gradients for training, and loss modules.
- [Modules](./modules-layers.md): layers that own weights and need initial values.
- [Optimizers](./optimizers.md): update initialized weights from gradients.
- [Reference](./reference.md): full list of metric and initializer signatures.
