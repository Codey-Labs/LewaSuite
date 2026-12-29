---
description: "Learn how to summarize a LewaTorch tensor: sums, means, extremes, variance, sorting, counts, NaN-safe statistics, and custom reductions, one method at a time."
---

# Reductions and Statistics

This page explains the methods that turn many numbers into fewer numbers. Examples are sums, averages, maximums, sorted lists, and counts. If you are new to tensors, read [Tensors](./tensors.md) first. You do not need to know machine learning or any other library.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

In examples, `to_table()` and `item()` are used only to print results. Each method has its own subsection. Each example uses only that method with a plain table input. The last section, [Combine the methods](#combine-the-methods), shows how to use several methods together.

## Reduction basics

**A reduction** is an operation that combines many elements into fewer elements. `sum` adds all elements into one number. `mean` finds the average. `max` finds the largest value. Some reductions keep one result per row or per column instead of one result for the whole tensor.

**A dimension** (also called an axis) is one direction of a tensor. A 2-D tensor has two dimensions: rows (dimension `1`) and columns (dimension `2`). Dimension numbers start at `1`. `dim = 1` means "work down the rows, one column at a time". `dim = 2` means "work across the columns, one row at a time". When a method has no `dim` (or `dim` is `nil`), it usually combines every element into one result.

**`keepdim`** controls the shape of the result. When `keepdim` is `false` (the default), the reduced dimension is removed from the shape. A shape `{ 2, 3 }` tensor reduced with `dim = 2` becomes shape `{ 2 }`. When `keepdim` is `true`, the reduced dimension stays with size `1`, so the result has shape `{ 2, 1 }`. Keeping that dimension makes the result line up with the input for later elementwise math. See [Broadcasting](./tensors-math-basic.md) for how shapes line up.

**A 0-D result** has shape `{}` and holds exactly one number. A reduction with no `dim` returns a 0-D tensor (with a few exceptions noted in their sections). Call `:item()` on it to read the number. A shape `{ 1 }` tensor has one element too, but it has one dimension. Use `:item()` on either.

**Methods that return two results** give the values first and the positions second. For example, `local values, indices = t:sort()` captures both. The positions are 1-based. The indices are stored as whole numbers (`Int64`).

**Seed and NaN.** NaN means "not a number", a special value produced by invalid math such as `0 / 0`. Normal reductions do not skip NaN. Methods whose names start with `nan` skip NaN values. `nan` methods treat NaN like a missing measurement.

## Which method should I use?

| I want to... | Use |
| --- | --- |
| Add all values | [`sum`](#sumdim-keepdim) |
| Find the average | [`mean`](#meandim-keepdim) |
| Multiply all values together | [`prod`](#proddim-keepdim) |
| Find the largest or smallest value | [`max`](#maxdim-keepdim), [`min`](#mindim-keepdim) |
| Find the position of the largest or smallest value | [`argmax`](#argmaxdim-keepdim), [`argmin`](#argmindim-keepdim), [`nanargmax`](#nanargmaxdim-keepdim), [`nanargmin`](#nanargmindim-keepdim) |
| Measure how spread out the values are | [`var`](#vardim-keepdim-unbiased), [`std`](#stddim-keepdim-unbiased), [`nanvar`](#nanvardim-unbiased-keepdim), [`nanstd`](#nanstddim-unbiased-keepdim) |
| Measure the length of a group of numbers | [`norm`](#normp-dim-keepdim) |
| Compute a stable log of a sum of exponentials | [`logsumexp`](#logsumexpdim-keepdim) |
| Get running totals, products, or extremes | [`cumsum`](#cumsumdim), [`cumprod`](#cumproddim), [`cummax`](#cummaxdim), [`cummin`](#cummindim), [`logcumsumexp`](#logcumsumexpdim) |
| Sort values, or get sort positions | [`sort`](#sortdim-descending), [`argsort`](#argsortdim-descending) |
| Keep only the `k` largest values | [`topk`](#topkk-dim-largest-sorted) |
| Find the middle or the `k`-th smallest value | [`median`](#mediandim), [`kthvalue`](#kthvaluek-dim), [`nanmedian`](#nanmediandim-keepdim) |
| Find a quantile or percentile | [`nanquantile`](#nanquantileq-dim-keepdim) |
| Get the largest value and its position | [`mode`](#modedim-keepdim) |
| Remove duplicate values | [`unique`](#uniquesorted-return_inverse-return_counts-dim), [`unique_consecutive`](#unique_consecutivereturn_inverse-return_counts-dim) |
| Find where nonzero values are | [`nonzero`](#nonzeroastuple) |
| Count integer labels | [`bincount`](#bincountminlength-weights) |
| Count values in ranges | [`histc`](#histcbins-min-max) |
| Find differences between neighbors | [`diff`](#diffn-dim-prepend-append) |
| Write your own sum rule | [`sum_expr`](#sum_exprdim-fn) |

## Sum, mean, and product

These methods combine values with addition, averaging, or multiplication. They return a new tensor and leave the input alone. With no `dim`, the result has shape `{}`.

### sum(dim, keepdim)

**Use case:** Add values together, such as the total of a list or the total of each row.

`sum` adds the numbers along one dimension, or all numbers when you omit `dim`. The result keeps the input dtype. A full sum returns a 0-D tensor, so call `:item()` to read it.

```text
t:sum(dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local total = t:sum()
print(total:item()) -- 10
```

With `dim = 1`, the method adds down each column. With `dim = 2`, it adds across each row. `keepdim = true` keeps the reduced dimension with size `1`.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local columnSums = t:sum(1)
print(table.concat(columnSums.shape, " ")) -- 2
print(table.concat(columnSums:to_table(), " ")) -- 4 6
```

:::warning[Gotchas]

- `dim` must be a whole number from `1` to `ndim`. Bad values raise an error such as `reduction dim out of range for shape [2x2]`.
- `keepdim = true` only has an effect when you also pass `dim`.
- The result keeps the input dtype. A large `Float32` sum can round small terms away. Cast to `Float64` first with `:to("f64")` when you need more precision.

:::

:::note[Note]

- `sum` records gradients when the input requires grad.

:::

### mean(dim, keepdim)

**Use case:** Find the average of a list, or the average of each row or column.

`mean` adds the values and divides by the number of values. The input must have a floating-point dtype such as `Float32` or `Float64`. Integer tensors raise an error; cast them first with `:to("f32")`.

```text
t:mean(dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local average = t:mean()
print(average:item()) -- 2.5
```

With `dim = 1`, the result holds one mean per column.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local columnMeans = t:mean(1)
print(table.concat(columnMeans.shape, " ")) -- 2
print(table.concat(columnMeans:to_table(), " ")) -- 2 3
```

:::warning[Gotchas]

- Integer inputs raise `mean: dtype ... is not floating point; cast to Float32 or Float64 first`.
- With no `dim`, the result has shape `{}` even when `keepdim` is `true`.
- An empty input divides `0` by `0` and gives NaN. Check the size before you average an empty slice.

:::

### prod(dim, keepdim)

**Use case:** Multiply values together, such as finding the product of a row.

`prod` multiplies the elements along one dimension, or all elements when you omit `dim`. The result keeps the input dtype. A full product returns a 0-D tensor.

```text
t:prod(dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local product = t:prod()
print(product:item()) -- 24
```

:::warning[Gotcha]

- Use `prod` on small values. A long product can overflow to infinity or lose precision quickly.

:::

:::note[Notes]

- With `dim = 2`, the result holds one product per row: `2` and `12` for the tensor above.
- The result keeps the input dtype.

:::

## Extremes and their positions

`max` and `min` return the largest or smallest values. `argmax` and `argmin` return the positions of those values instead. The `nan` forms ignore NaN.

### max(dim, keepdim)

**Use case:** Find the largest value in a tensor, or in each row or column.

`max` returns a tensor of values. When you omit `dim`, it returns the single largest value as a 0-D tensor. With `dim`, it returns the largest value along that dimension.

```text
t:max(dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
print(t:max():item()) -- 6
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local rowMax = t:max(2)
print(table.concat(rowMax.shape, " ")) -- 2
print(table.concat(rowMax:to_table(), " ")) -- 5 6
```

:::tip[Tip]

- When two values tie, `max` still returns the value. Use `argmax` if you need to know which position is chosen.

:::

:::warning[Gotchas]

- `max` returns only values. It does not return indices. Use `argmax` (or `nanargmax`) when you need the position.
- `keepdim = true` works only together with `dim`.

:::

### min(dim, keepdim)

**Use case:** Find the smallest value in a tensor, or in each row or column.

`min` is the partner of `max`. It returns the smallest value along one dimension, or the single smallest value as a 0-D tensor when `dim` is omitted.

```text
t:min(dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
print(t:min():item()) -- 1
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local columnMin = t:min(1)
print(table.concat(columnMin.shape, " ")) -- 3
print(table.concat(columnMin:to_table(), " ")) -- 1 2 3
```

:::tip[Tip]

- `min` works on integer tensors. Do not cast a label tensor to a float just to find its smallest value.

:::

:::warning[Gotchas]

- `min` returns only values. Use `argmin` when you need the position.
- `keepdim = true` works only together with `dim`.

:::

### argmax(dim, keepdim)

**Use case:** Find the 1-based position of the largest value.

`argmax` returns positions instead of values. With no `dim`, it returns one 0-D tensor that holds the flat row-major position of the largest element. With `dim`, it returns the position along that dimension. The result dtype is `Int64`.

```text
t:argmax(dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 3 }, { 3, 1 } })
local pos = t:argmax()
print(pos:item()) -- 2
```

The largest value `3` appears twice. The flat positions are `2` and `3`, and `argmax` returns the first one.

```lua
local t = LewaTorch.tensor({ { 1, 3 }, { 3, 1 } })
local rowPos = t:argmax(1)
print(table.concat(rowPos.shape, " ")) -- 2
print(table.concat(rowPos:to_table(), " ")) -- 2 1
```

:::warning[Gotchas]

- Positions are 1-based, and a `dim` rank is also 1-based.
- An empty tensor raises `argmax/argmin: input tensor has no elements`. A reduction dimension of size `0` also raises an error.
- `argmax` has no gradient. Do not use it inside a differentiable loss.

:::

:::note[Note]

- On a tie, the first position wins. The kernel uses a strict `>` comparison.

:::

### argmin(dim, keepdim)

**Use case:** Find the 1-based position of the smallest value.

`argmin` returns positions instead of values. With no `dim`, the single result is the flat row-major position of the smallest element. With `dim`, you get one position per slice along that dimension. The result dtype is `Int64`.

```text
t:argmin(dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 3 }, { 3, 1 } })
print(t:argmin():item()) -- 1
```

```lua
local t = LewaTorch.tensor({ { 1, 3 }, { 3, 1 } })
local rowPos = t:argmin(2)
print(table.concat(rowPos.shape, " ")) -- 2
print(table.concat(rowPos:to_table(), " ")) -- 1 2
```

:::warning[Gotcha]

- `argmin` has no gradient.

:::

:::note[Notes]

- On a tie, the first position wins.
- The result dtype is `Int64`, not the input dtype.

:::

### nanargmax(dim, keepdim)

**Use case:** Find the position of the largest real value when some values may be NaN.

`nanargmax` ignores NaN values during the search. With no `dim`, it returns a 0-D `Int64` tensor holding the flat position of the largest non-NaN value. With `dim`, it returns positions along that dimension.

```text
t:nanargmax(dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 4 })
local pos = t:nanargmax()
print(pos:item()) -- 3
```

:::warning[Gotcha]

- If every value is NaN, the method raises `nanargmax: all values are NaN` (or `nanargmax: all values are NaN along a reduction slice`).

:::

:::note[Notes]

- On a tie, the first position wins.
- NaN is a special "not a number" value, produced by math such as `0 / 0`.

:::

### nanargmin(dim, keepdim)

**Use case:** Find the position of the smallest real value when some values may be NaN.

`nanargmin` ignores NaN values during the search. With no `dim`, it returns a 0-D `Int64` tensor holding the flat position of the smallest non-NaN value. With `dim`, it returns positions along that dimension.

```text
t:nanargmin(dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 4 })
local pos = t:nanargmin()
print(pos:item()) -- 1
```

:::tip[Tip]

- Use [`isnan`](./tensors-selection.md) when you need to find the NaN entries themselves.

:::

:::warning[Gotcha]

- If every value is NaN, the method raises `nanargmin: all values are NaN` (or `nanargmin: all values are NaN along a reduction slice`).

:::

:::note[Note]

- On a tie, the first position wins.

:::

## Spread and size

These methods measure how far values are from the center, or how large a group of numbers is.

### var(dim, keepdim, unbiased)

**Use case:** Measure how spread out values are around their average.

`var` returns the variance. The variance is the average of the squared distances from the mean. It is a 0-D tensor when you omit `dim`.

```text
t:var(dim?: number, keepdim?: boolean, unbiased?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4 })
print(string.format("%.4f", t:var():item())) -- 1.2500
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local rowVar = t:var(2)
print(table.concat(rowVar:to_table(), " ")) -- 0.25 0.25
```

:::warning[Gotchas]

- The `unbiased` argument is accepted in the third position, but the current implementation ignores it. `t:var(nil, nil, true)` gives the same result as `t:var()`. Use [`nanvar`](#nanvardim-unbiased-keepdim) if you need the `N - 1` form for data with no NaN values.
- The input must have a floating-point dtype. Calling `var` on an integer tensor raises the `mean` dtype error that comes from the internal average step.
- With no `dim`, the result has shape `{}` and `keepdim` has no effect.

:::

:::note[Notes]

- This implementation computes the **population variance**: it divides by the number of elements. The result matches dividing by `N`, not `N - 1`. For `{ 1, 2, 3, 4 }`, the mean is `2.5`, the squared distances are `2.25, 0.25, 0.25, 2.25`, and `5 / 4 = 1.25`.
- `var` records gradients when the input requires grad.

:::

### std(dim, keepdim, unbiased)

**Use case:** Measure spread on the same scale as the data.

`std` returns the square root of `var`. The variance is in squared units; the standard deviation is back in the original units.

```text
t:std(dim?: number, keepdim?: boolean, unbiased?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4 })
print(string.format("%.4f", t:std():item())) -- 1.1180
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local rowStd = t:std(2)
print(table.concat(rowStd:to_table(), " ")) -- 0.5 0.5
```

:::warning[Gotchas]

- `std` uses the same population formula as [`var`](#vardim-keepdim-unbiased). The `unbiased` argument is accepted but ignored. Use [`nanstd`](#nanstddim-unbiased-keepdim) when you need the `N - 1` form and want NaN skipped.
- The input must have a floating-point dtype.

:::

:::note[Note]

- The internal backward rule treats a zero variance as a zero slope, so constant slices do not produce NaN gradients.

:::

### norm(p, dim, keepdim)

**Use case:** Measure the length of a vector or a whole tensor.

`norm` computes `(sum(x ^ p)) ^ (1 / p)` over the chosen dimension, or over all elements when `dim` is omitted. `p` defaults to `2`, which is the usual straight-line length. `p` must be greater than `0`.

```text
t:norm(p?: number, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 3, 0 }, { 0, 4 } })
print(string.format("%.4f", t:norm():item())) -- 5.0000
```

With `dim = 1`, you get one norm for each column.

```lua
local t = LewaTorch.tensor({ { 3, 0 }, { 0, 4 } })
local columnNorms = t:norm(2, 1)
print(table.concat(columnNorms.shape, " ")) -- 2
print(table.concat(columnNorms:to_table(), " ")) -- 3 4
```

:::warning[Gotchas]

- The implementation does not take absolute values before the power. For `p = 1` and negative numbers, the result is the plain sum, not the sum of magnitudes. Use `abs()` first when your data can be negative and you need the L1 length.
- Odd or fractional `p` with negative values can produce NaN or complex-style results that a real tensor cannot hold. Keep the input non-negative for those values of `p`.
- `p = 0` or a negative `p` raises `norm requires p > 0`.
- With `dim` omitted, the result is a 0-D tensor, and `keepdim` has no effect.

:::

### logsumexp(dim, keepdim)

**Use case:** Compute `log(sum(exp(x)))` without overflow for very large or very small values.

`logsumexp` subtracts the largest value first, exponentiates, sums, and adds the shift back. This keeps the result finite when plain `exp` would overflow. The default dimension is the **last** dimension, not all elements.

```text
t:logsumexp(dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local out = t:logsumexp()
print(table.concat(out.shape, " ")) -- 2
print(string.format("%.4f", out:to_table()[1])) -- 0.6931
```

:::tip[Tip]

- For a full reduction, pass `dim = 1` on a 1-D tensor or reduce again. For example, `t:logsumexp(1):logsumexp()` on a 2-D tensor gives one number.

:::

:::note[Notes]

- With no `dim`, it reduces the last dimension. For a 2-D tensor of shape `{ 2, 3 }`, the default result has shape `{ 2 }`. For a 1-D tensor, the default result is a 0-D scalar.
- `logsumexp` uses a graph of normal methods, so gradients flow through it. The gradient of the result is the softmax over the same dimension.

:::

### nanvar(dim, unbiased, keepdim)

**Use case:** Measure spread when the data may contain NaN values.

`nanvar` ignores NaN values, then computes the variance of the remaining values. Unlike [`var`](#vardim-keepdim-unbiased), the `unbiased` argument **does** work here. The default is `unbiased = true`, which divides by `count - 1`.

```text
t:nanvar(dim?: number | table, unbiased?: boolean | number | table, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3 })
print(string.format("%.4f", t:nanvar():item())) -- 2.0000
```

:::tip[Tip]

- Pass `false` as the second argument to divide by `count`: `t:nanvar(nil, false)`. To use another correction (the amount subtracted from the count), pass an options table with `correction`: `t:nanvar(nil, { correction = 2 })`.

:::

:::warning[Gotchas]

- A plain number in the second position is accepted by the type, but the current code treats it like `false`. Use `correction` in an options table when you need a custom number.
- If no non-NaN value remains, or if `count` minus the correction is zero or less, the result is NaN.
- The argument order differs from `var`: here `unbiased` comes second and `keepdim` third. For `var` the order is `dim`, `keepdim`, `unbiased`.

:::

:::note[Notes]

- The default divides by `count - 1`. With values `1` and `3`, the mean is `2`, the squared distances sum to `2`, and `2 / 1 = 2`.
- The second argument can also be an options table: `{ unbiased = ..., correction = ..., keepdim = ... }`. The first argument can be an options table with `dim`, `unbiased`, `correction`, and `keepdim` fields too.
- Non-floating inputs are read as numbers and the result dtype is `Float32`. Floating inputs keep their dtype.

:::

### nanstd(dim, unbiased, keepdim)

**Use case:** Measure spread on the original scale when the data may contain NaN values.

`nanstd` is the square root of [`nanvar`](#nanvardim-unbiased-keepdim). It ignores NaN values and uses the same `unbiased = true` default.

```text
t:nanstd(dim?: number | table, unbiased?: boolean | number | table, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3 })
print(string.format("%.4f", t:nanstd():item())) -- 1.4142
```

:::tip[Tips]

- The default divides by `count - 1`. Pass `false` as the second argument for the population form.
- Use this method when a measurement can be missing. Use `std` when every value is present.

:::

:::warning[Gotchas]

- A plain number in the second position is treated like `false` by the current code. Use an options table with `correction` for a custom number, as in [`nanvar`](#nanvardim-unbiased-keepdim).
- If no non-NaN value remains, the result is NaN.
- The argument order is `dim`, `unbiased`, `keepdim` (different from `std`).

:::

## Running totals and running extremes

These methods return a tensor with the same shape as the input. Each position holds the result for all elements up to that position along one dimension. They do not collapse a dimension.

### cumsum(dim)

**Use case:** Get running totals, such as the total so far at each step.

`cumsum` adds each element to the sum of the elements before it along `dim`. The output has the same shape and dtype as the input. You must pass `dim`; it has no default.

```text
t:cumsum(dim: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:cumsum(1)
print(table.concat(out:to_table(), " ")) -- 1 3 6
```

:::warning[Gotcha]

- `dim` is required. Omitting it is an error.

:::

:::note[Notes]

- For a 2-D tensor, `cumsum(1)` runs down each column and `cumsum(2)` runs across each row.
- The result has the same shape as the input. It is not a 0-D result.
- `cumsum` records gradients when the input requires grad.

:::

### cumprod(dim)

**Use case:** Get running products, such as compound growth at each step.

`cumprod` multiplies each element by all elements before it along `dim`. The output has the same shape and dtype as the input. You must pass `dim`.

```text
t:cumprod(dim: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:cumprod(1)
print(table.concat(out:to_table(), " ")) -- 1 2 6
```

:::warning[Gotchas]

- `dim` is required.
- Long products can overflow or lose precision.

:::

:::note[Notes]

- The output has the same shape as the input.
- `cumprod` records gradients when the input requires grad.

:::

### cummax(dim)

**Use case:** Track the largest value seen so far at each position.

`cummax` returns two tensors: the running maximum values and the 1-based position where that maximum first appeared. Both outputs have the same shape as the input. When `dim` is omitted, it uses the last dimension.

```text
t:cummax(dim?: number) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 1, 3, 2 })
local values, indices = t:cummax()
print(table.concat(values:to_table(), " ")) -- 1 3 3
print(table.concat(indices:to_table(), " ")) -- 1 2 2
```

:::warning[Gotchas]

- The index is the 1-based position along `dim` of the value that set the maximum so far.
- `dim` accepts negative numbers that count from the end, such as `-1` for the last dimension. It must be a valid dimension.

:::

:::note[Notes]

- On a tie, the earlier position stays. The comparison is strict (`>`).
- Indices have dtype `Int64`. Values keep the input dtype.

:::

### cummin(dim)

**Use case:** Track the smallest value seen so far at each position.

`cummin` returns two tensors: the running minimum values and the 1-based position where that minimum first appeared. Both outputs have the same shape as the input. When `dim` is omitted, it uses the last dimension.

```text
t:cummin(dim?: number) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 3, 1, 2 })
local values, indices = t:cummin()
print(table.concat(values:to_table(), " ")) -- 3 1 1
print(table.concat(indices:to_table(), " ")) -- 1 2 2
```

:::note[Notes]

- On a tie, the earlier position stays.
- `dim` accepts negative numbers that count from the end.
- Indices have dtype `Int64`. Values keep the input dtype.

:::

### logcumsumexp(dim)

**Use case:** Get a stable running version of `log(sum(exp(x)))`.

`logcumsumexp` holds the log of the exponential sum of all elements up to each position. It shifts by the running maximum to avoid overflow. The output has the same shape and dtype as the input. When `dim` is omitted, it uses the last dimension.

```text
t:logcumsumexp(dim?: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0 })
local out = t:logcumsumexp()
print(string.format("%.4f", out:to_table()[2])) -- 0.6931
```

:::tip[Tip]

- For one result per slice instead of a running result, use [`logsumexp`](#logsumexpdim-keepdim).

:::

:::note[Notes]

- Each position holds the log of the exponential sum of all elements up to that position. With `{ 0, 0 }`, the results are `0` and `log(2)`.
- `-math.huge` values are skipped in the running sum.
- `dim` accepts negative numbers that count from the end.

:::

## Sorting, order statistics, and quantiles

These methods reorder values or select one value by rank. The sorting methods use the last dimension when you omit `dim`.

### topk(k, dim, largest, sorted)

**Use case:** Keep only the `k` largest values, such as the top 3 scores in each row.

`topk` returns two tensors: the selected values and their 1-based positions. The output shape matches the input shape except along `dim`, where the size is `k`. By default it uses the last dimension, keeps the largest values, and sorts them in descending order.

```text
t:topk(k: number, dim?: number, largest?: boolean, sorted?: boolean) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ { 3, 1, 4 }, { 1, 5, 9 } })
local values, indices = t:topk(2)
print(table.concat(values.shape, " ")) -- 2 2
print(table.concat(values:to_table(), " ")) -- 4 3 9 5
print(table.concat(indices:to_table(), " ")) -- 3 1 3 2
```

:::tip[Tips]

- Pass `largest = false` to get the `k` smallest values.
- Pass `sorted = false` when you do not care about the order inside the selected set. The method may return the selected items in an arbitrary order, and it can skip a full sort.

:::

:::warning[Gotcha]

- `k` must be a whole number from `1` to the size of `dim`. A larger `k` raises `topk: k (<k>) > size (<n>) along dim <d>`.

:::

:::note[Notes]

- On a tie, the lower index comes first.
- Values keep the input dtype. Indices have dtype `Int64` and never carry gradients.
- The returned values carry gradients when the input requires grad.

:::

### sort(dim, descending)

**Use case:** Put values in order, such as sorting scores from low to high.

`sort` returns two tensors: the sorted values and the original 1-based positions. It sorts along `dim`, which defaults to the last dimension. The default order is ascending.

```text
t:sort(dim?: number, descending?: boolean) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 3, 1, 4 })
local values, indices = t:sort()
print(table.concat(values:to_table(), " ")) -- 1 3 4
print(table.concat(indices:to_table(), " ")) -- 2 1 3
```

:::tip[Tip]

- Pass `descending = true` to sort from largest to smallest.

:::

:::note[Notes]

- On a tie, the lower original index comes first. The order is stable.
- Values keep the input dtype. Indices have dtype `Int64`.
- The output shape matches the input shape.

:::

### argsort(dim, descending)

**Use case:** Get the order of positions without moving the values.

`argsort` returns only the 1-based indices that put the tensor in sorted order along `dim`. It has the same shape as the input and the dtype `Int64`.

```text
t:argsort(dim?: number, descending?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 3, 1, 4 })
local order = t:argsort()
print(table.concat(order:to_table(), " ")) -- 2 1 3
```

:::tip[Tip]

- Use the result with `index_select` or `gather` when you want to reorder another tensor by the same order.

:::

:::warning[Gotcha]

- The result has dtype `Int64` and no gradient.

:::

:::note[Notes]

- The default dimension is the last dimension. The default order is ascending.
- Ties keep the lower index first.

:::

### kthvalue(k, dim)

**Use case:** Find the `k`-th smallest value, such as the second smallest score.

`kthvalue` returns two tensors: the `k`-th smallest value and its 1-based position along `dim`. `k` is 1-based, so `k = 1` gives the minimum. The output keeps the dimension with size `1`. When `dim` is omitted, it uses the last dimension.

```text
t:kthvalue(k: number, dim?: number) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 3, 1, 2 })
local values, indices = t:kthvalue(2)
print(table.concat(values.shape, " ")) -- 1
print(values:item()) -- 2
print(indices:item()) -- 3
```

:::tip[Tip]

- The value and index tensors keep the reduced dimension with size `1`. Use `:item()` when there is only one result, or read with `to_table()`.

:::

:::warning[Gotcha]

- `k` must be a whole number from `1` to the size of `dim`.

:::

:::note[Notes]

- On a tie, the lower index wins.
- Indices have dtype `Int64`; values keep the input dtype.

:::

### median(dim)

**Use case:** Find the middle value of a list or of each row.

`median` returns two tensors: the median value and its 1-based position. For an even count, it picks the **lower** middle value. With `dim` omitted, it flattens the input first and returns tensors of shape `{ 1 }`. With `dim`, the output keeps that dimension with size `1`.

```text
t:median(dim?: number) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3, 4 }, { 10, 20, 30, 40 } })
local values, indices = t:median(2)
print(table.concat(values.shape, " ")) -- 2 1
print(table.concat(values:to_table(), " ")) -- 2 20
print(table.concat(indices:to_table(), " ")) -- 2 2
```

:::tip[Tip]

- Use [`nanmedian`](#nanmediandim-keepdim) when NaN values must be skipped.

:::

:::warning[Gotchas]

- For an even count, the lower middle value is used. The median of `{ 1, 4 }` is `1`, not `2.5`.
- With no `dim`, the input is flattened and the results have shape `{ 1 }`. They are not 0-D scalars.
- The median of an empty tensor is not useful; check the size first.

:::

:::note[Note]

- Indices have dtype `Int64`; values keep the input dtype.

:::

### nanmedian(dim, keepdim)

**Use case:** Find the middle value when the data may contain NaN.

`nanmedian` ignores NaN values and returns the lower middle value of the rest, with its original 1-based position. With `dim` omitted, it returns one value tensor of shape `{}` and no second value (the second result is `nil`). With `dim`, it returns a value tensor and an index tensor.

```text
t:nanmedian(dim?: number | table, keepdim?: boolean) -> (Tensor, Tensor?)
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3, 2 })
local value = t:nanmedian()
print(value:item()) -- 2
```

:::warning[Gotchas]

- For an even count, the lower middle is chosen. For `{ 1, 3, 4, 0 / 0 }`, the non-NaN values are `{ 1, 3, 4 }` and the median is `3`.
- If every value is NaN, the value is NaN.

:::

:::note[Notes]

- With `dim` omitted, only the value is returned. The second result is `nil`.
- With `dim`, the index is the original position of the selected value in that slice.
- Values use the input dtype when it is floating, and `Float32` otherwise. Indices use `Int64`.

:::

### nanquantile(q, dim, keepdim)

**Use case:** Find a percentile or quartile, such as the value below which 25% of the data falls.

`nanquantile` ignores NaN values and finds a quantile. `q` is a number from `0` to `1`: `0.25` is the first quartile, `0.5` is the median, and `0.75` is the third quartile. `q` can also be a tensor or a Lua table of probabilities. Between two sorted values, the result is linearly interpolated.

```text
t:nanquantile(q: number | Tensor | {number}, dim?: number | table, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5 })
local q1 = t:nanquantile(0.25)
print(string.format("%.4f", q1:item())) -- 2.0000
```

:::warning[Gotchas]

- `q` outside `[0, 1]` raises `nanquantile: q must be in [0, 1]`.
- If a slice has no non-NaN values, the result is NaN.

:::

:::note[Notes]

- With no `dim` and a single `q`, the result has shape `{}`. With a tensor or table of `q` values, each result gets a leading shape equal to the shape of `q`.
- With `dim`, the result has the input shape with `dim` reduced (or kept with size `1` when `keepdim = true`).
- For an odd-count list, `q = 0.5` gives the middle element. For `{ 1, 2, 3, 4, 5 }`, the middle is `3`.

:::

### mode(dim, keepdim)

**Use case:** Get the largest value in a tensor and its position, like a small `max` with an index.

`mode` returns two tensors: the selected value and its 1-based position. In this version, the method selects the **largest** value along the dimension, not the most frequent value. When `dim` is omitted, it uses the last dimension. The outputs keep the shape of the input with `dim` reduced (or kept with size `1` when `keepdim = true`).

```text
t:mode(dim?: number | table, keepdim?: boolean) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 1, 3, 3, 2 })
local value, index = t:mode()
print(value:item()) -- 3
print(index:item()) -- 2
```

:::warning[Gotcha]

- **Important:** the name suggests the most frequent value, but the current implementation returns the largest value and its first position. Do not use `mode` to find the most common value. Use [`bincount`](#bincountminlength-weights) or [`unique`](#uniquesorted-return_inverse-return_counts-dim) to count values instead.

:::

:::note[Notes]

- On a tie, the first position wins.
- With no `dim`, the method reduces the last dimension, so a 1-D input gives 0-D value and index tensors.
- Indices have dtype `Int64`; values keep the input dtype.

:::

## Unique values, counts, and differences

These methods compare values instead of summing them. They are useful for cleaning data, counting labels, and finding positions.

### unique(sorted, return_inverse, return_counts, dim)

**Use case:** Remove duplicate values, or count how many times each value appears.

`unique` returns the distinct values in the tensor. By default the values are sorted from small to large, and the result is 1-D. The first argument can be a boolean (whether to sort) or an options table with `sorted`, `return_inverse`, `return_counts`, and `dim`. Requests for extra results are returned in the order values, inverse, counts.

```text
t:unique(sorted?: boolean | table, return_inverse?: boolean, return_counts?: boolean, dim?: number) -> (Tensor, Tensor?, Tensor?)
```

```lua
local t = LewaTorch.tensor({ 3, 1, 3, 2, 1 })
local values, inverse, counts = t:unique(true, true, true)
print(table.concat(values:to_table(), " ")) -- 1 2 3
print(table.concat(inverse:to_table(), " ")) -- 3 1 3 2 1
print(table.concat(counts:to_table(), " ")) -- 2 1 2
```

:::tip[Tip]

- Pass `sorted = false` to keep values in the order they first appear. With the default `sorted = true`, the values are sorted.

:::

:::warning[Gotcha]

- NaN values are treated as equal and collapse into one unique entry.

:::

:::note[Notes]

- Values keep the input dtype. The inverse and counts tensors have dtype `Int64`.
- `inverse` tells you where each original element went in the unique list. `counts` tells you how many times each unique value appeared.
- With `dim`, whole slices along that dimension are compared instead of single elements. The output keeps the other dimensions and has the number of unique slices along `dim`.
- If you request only `return_counts` (with `return_inverse = false`), the function returns values and counts.

:::

### unique_consecutive(return_inverse, return_counts, dim)

**Use case:** Collapse only adjacent duplicates, such as repeated tokens in a sequence.

`unique_consecutive` removes a value only when it equals the value just before it. Values stay in their original order. You can request the inverse indices and the counts with the two boolean arguments.

```text
t:unique_consecutive(return_inverse?: boolean, return_counts?: boolean, dim?: number) -> (Tensor, Tensor?, Tensor?)
```

```lua
local t = LewaTorch.tensor({ 1, 1, 2, 2, 1 })
local values, inverse, counts = t:unique_consecutive(true, true)
print(table.concat(values:to_table(), " ")) -- 1 2 1
print(table.concat(inverse:to_table(), " ")) -- 1 1 2 2 3
print(table.concat(counts:to_table(), " ")) -- 2 2 1
```

:::warning[Gotcha]

- Only adjacent equal values merge. Non-adjacent duplicates stay in separate places.

:::

:::note[Notes]

- The order matches the input order. There is no sort option.
- Values keep the input dtype. The inverse and counts tensors have dtype `Int64`.
- With `dim`, adjacent equal slices along that dimension are merged.

:::

### nonzero(asTuple)

**Use case:** List the positions of all nonzero values, such as the positions of active pixels.

`nonzero` returns the 1-based coordinates of every value that is not zero. Without the option, the result is a 2-D `Int64` tensor with shape `{ count, ndim }`, one row per nonzero value and one column per dimension. With `asTuple = true`, the result is an array of `count`-length index tensors, one per dimension.

```text
t:nonzero(asTuple?: boolean | table) -> Tensor | {Tensor}
```

```lua
local t = LewaTorch.tensor({ 0, 2, 0, 5 })
local coords = t:nonzero()
print(table.concat(coords.shape, " ")) -- 2 1
print(table.concat(coords:to_table(), " ")) -- 2 4
```

:::warning[Gotcha]

- Coordinates count from `1`. The flat input `{ 0, 2, 0, 5 }` has nonzero values at positions `2` and `4`.

:::

:::note[Notes]

- The result always has two dimensions. For a 1-D tensor with `count` nonzero values, the shape is `{ count, 1 }`.
- With `asTuple = true`, the result is a table of index tensors and `#result` equals the input rank. Use `result[1]` for the first dimension.
- If no value is nonzero, the shape is `{ 0, ndim }`.
- A 0-D scalar tensor is treated as shape `{ 1 }` for this method.

:::

### bincount(minlength, weights)

**Use case:** Count how many times each non-negative whole number appears, such as class labels.

`bincount` reads a 1-D tensor of non-negative whole numbers and counts each value. The result has length `maxValue + 1`, or `minlength` if that is larger. With `weights`, the method adds the matching weight instead of adding `1`.

```text
t:bincount(minlength?: number, weights?: Tensor) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 2, 0, 5 })
local counts = t:bincount()
print(table.concat(counts:to_table(), " ")) -- 2 0 1 0 0 1
```

:::warning[Gotchas]

- The input must be 1-D, and every value must be a non-negative whole number. Otherwise the call raises `bincount needs a 1-D tensor` or `bincount values must be non-negative integers, got <v>`.
- `weights` must be 1-D with the same length as the input and must have dtype `Float32` or `Float64`.
- An empty input needs `minlength >= 1`; otherwise the call raises an error.
- Extra positional arguments raise an error. Use `minlength` and `weights` only.

:::

:::note[Notes]

- The output length is `max(maxValue + 1, minlength)`. A larger `minlength` pads the end with zeros.
- The output dtype is `Float32` by default, even for counts. With `weights`, the output uses the dtype of `weights`.

:::

### histc(bins, min, max)

**Use case:** Count how many values fall into each range, such as a simple histogram.

`histc` splits the range from `min` to `max` into equal-width bins and counts values in each bin. The result has shape `{ bins }`. The default is `100` bins. When `min` and `max` are both `0` (the default), the method uses the smallest and largest values in the data as the range. The last bin includes its right edge.

```text
t:histc(bins?: number | table, min?: number, max?: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 2, 4 })
local counts = t:histc(3, 1, 4)
print(table.concat(counts.shape, " ")) -- 3
print(table.concat(counts:to_table(), " ")) -- 1 2 1
```

:::warning[Gotcha]

- Pass both `min` and `max`, or omit both so the method finds the data range itself. Passing only one of them can raise `histc: max must be greater than min`.

:::

:::note[Notes]

- When `min` equals `max` in the data range, the method widens the range by `0.5` on each side.
- NaN values are skipped. Values outside `[min, max]` are not counted.
- The first argument can be an options table `{ bins = 3, min = 1, max = 4 }`.
- The result dtype is the input dtype when it is floating, and `Float32` otherwise.

:::

### diff(n, dim, prepend, append)

**Use case:** Find how much each value changed from the one before it.

`diff` returns the differences between neighboring values along a dimension: `out[i] = x[i + 1] - x[i]`. With `n`, it repeats this operation `n` times (the `n`-th difference). Without `prepend` or `append`, the output shape matches the input except the size along `dim` shrinks by `n`. The default is `n = 1` and the last dimension.

```text
t:diff(n?: number, dim?: number, prepend?: Tensor | number, append?: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 3, 6 })
local out = t:diff()
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 2 3
```

:::warning[Gotchas]

- `n` must be a non-negative whole number. If the size of `dim` is less than `n`, the call raises `diff: input size along dim must be at least n`.
- `prepend` adds a value to the start before the differences. `append` adds a value to the end. Both must match the input shape except along `dim`.

:::

:::note[Notes]

- `n` can be an options table `{ n = ..., dim = ..., prepend = ..., append = ... }` instead of a number.
- `dim` accepts negative numbers that count from the end.
- The output keeps the input dtype.

:::

## Custom reductions

### sum_expr(dim, fn)

**Use case:** Add up a custom value for every element when no built-in reduction fits.

`sum_expr` calls your function once for each element and adds the returned numbers. `dim` is a table of dimension numbers to reduce. Omit `dim` (or pass `nil`) to reduce every dimension. Dimensions that are not listed stay in the output shape.

```text
t:sum_expr(dim?: {number}, fn: (ctx) -> number) -> Tensor
```

The function receives a table with these fields:

- `index`: the flat 1-based position of the element.
- `indices`: a 1-based coordinate table for the element.
- `value`: the element value.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = t:sum_expr({ 2 }, function(ctx)
    return ctx.value * ctx.value
end)
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 5 25
```

:::warning[Gotchas]

- `dim` is a table of dimension numbers, not a single number. Use `{ 2 }` to reduce dimension `2`. Use `nil` to reduce all dimensions.
- The callback gets only `index`, `indices`, and `value`. Do not rely on other fields.
- `sum_expr` is not differentiable. Operations inside the callback are not recorded for gradients.
- It calls Lua for every element, so it is slower than the built-in reductions. Use it only for custom rules that the built-in methods cannot express.

:::

:::note[Note]

- The output keeps the input dtype. For a full reduction, the result is a 0-D tensor and `:item()` reads it.

:::

## Combine the methods

The examples below mix the methods from this page. Learn each method above first.

### Recipe: Center a tensor around zero

Subtract the mean from every value. The result has the same shape as the input.

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4 })
local mean = t:mean()
local centered = t:sub(mean)
print(mean:item()) -- 2.5
print(table.concat(centered:to_table(), " ")) -- -1.5 -0.5 0.5 1.5
```

`t:sub(mean)` uses the mean of the whole tensor. `mean` is a 0-D tensor, and a 0-D tensor broadcasts to every element of `t`.

### Recipe: Find the row with the largest sum

Sum each row, then find the largest row sum and its row number.

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 0 }, { 2, 2, 2 } })
local rowSums = t:sum(2)
local bestSum = rowSums:max()
local bestRow = rowSums:argmax()
print(table.concat(rowSums.shape, " ")) -- 3
print(bestSum:item()) -- 9
print(bestRow:item()) -- 2
```

### Recipe: Clip a tensor between the quarter points

Find the 25% and 75% values, then use them as limits.

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5 })
local low = t:nanquantile(0.25)
local high = t:nanquantile(0.75)
local clipped = t:clamp(low:item(), high:item())
print(low:item()) -- 2
print(high:item()) -- 4
print(table.concat(clipped:to_table(), " ")) -- 2 2 3 4 4
```

`clamp` is a math method. It is explained in [More math methods](./tensors-math-more.md).

### Recipe: Count labels and find the largest count

Use `bincount` to count each whole-number label, then `max` to find the largest count.

```lua
local labels = LewaTorch.tensor({ 0, 2, 0, 2, 2 }, { 5 }, false, LewaTorch.Enums.DType.Int64)
local counts = labels:bincount(3)
local biggest = counts:max()
print(table.concat(counts.shape, " ")) -- 3
print(table.concat(counts:to_table(), " ")) -- 2 0 3
print(biggest:item()) -- 3
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `mean: dtype ... is not floating point` | You called `mean`, `var`, or `std` on an integer tensor. | Cast first with `:to("f32")` or `:to("f64")`. |
| You wrote `local values, indices = t:max(2)` and `indices` is `nil`. | `max` and `min` return only values. | Use `argmax` or `argmin` to get positions. |
| `reduction dim out of range for shape [...]` | `dim` is `0`, too large, or negative for a core reduction. | Use a dimension from `1` to `ndim`. |
| A result has shape `{}` and you expected a number. | A full reduction returns a 0-D tensor. | Read it with `:item()`. |
| `t:var()` gives a smaller answer than expected. | `var` and `std` use the population formula and ignore `unbiased`. | Use `nanvar` or `nanstd` with `unbiased = true` for the `N - 1` form. |
| `nanargmax` raises `all values are NaN`. | Every value in the slice is NaN. | Check the input before you call it. |
| `t:cumsum()` raises an error. | `cumsum` and `cumprod` need `dim`. | Pass `dim`, such as `t:cumsum(1)`. |
| `t:mode()` gives a value that is not the most common one. | `mode` in this version returns the largest value and its index. | Use `bincount` or `unique` to count values. |
| `t:logsumexp()` gives a tensor, not a scalar. | The default dimension is the last dimension, not all elements. | Pass the dimension you want, or reduce again. |

## Next steps

- [Tensors](./tensors.md): tensor basics, creation, indexing, and comparison.
- [Shape methods](./tensors-shape.md): reshape, transpose, and join tensors before or after a reduction.
- [Boolean and selection](./tensors-selection.md): `all`, `any`, `where`, `isnan`, and index selection.
- [Linear algebra methods](./tensors-linalg.md): `trace`, `frobenius`, `cdist`, and matrix products.
- [Basic math methods](./tensors-math-basic.md): elementwise math that you can combine with reductions.
