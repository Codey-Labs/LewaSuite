---
description: "Use the root LewaTorch reduction functions and runtime helpers, one function at a time, with beginner explanations and examples."
---

# Root Reduction Helpers

This page covers the **root forms** of the reduction, statistics, and runtime helpers. A root function is called on the `LewaTorch` table and takes the input tensor as its first argument. For example, `LewaTorch.sum(t)` is the root form of `t:sum()`. The result rules are the same as the tensor method unless this page says otherwise. The tensor method pages give more detail about the shared ideas.

If you are new to tensors, read [Tensors](./tensors.md) and [Reductions and Statistics](./tensors-reductions.md) first. You do not need to know machine learning.

:::info[Script setup]

Every example on this page assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

In examples, `to_table()`, `item()`, and `get` are used only to display results. Each function has its own subsection, and each example calls only that function plus plain table literals for its input.
The last section, [Combine the methods](#combine-the-methods), shows several functions together. Type, dtype, and print helpers are on [Root tensor helpers](./namespaces-root-tensors.md), and `isnan`, `isinf`, and `isfinite` are on [Root math helpers](./namespaces-root-math.md).

## Reduction basics

A **reduction** combines many numbers into fewer numbers. A sum adds them. A mean averages them. A maximum picks the largest one.

- **`dim`** is a dimension number. Dimensions start at `1`. For a shape `{ 2, 3 }` tensor, `dim = 1` works down the rows (one result per column) and `dim = 2` works across the columns (one result per row). When `dim` is `nil` or omitted, the function combines every element into one result.
- **`keepdim`** keeps the reduced dimension with size `1` when it is `true`. The default is `false`, which removes that dimension.
- **A 0-D tensor** has shape `{}` and holds exactly one number. Call `:item()` to read it.
- **Two-result functions** return values first and positions second. Positions are 1-based and stored as `Int64`.
- **NaN** ("not a number") is produced by invalid math such as `0 / 0`. Normal reductions do not skip NaN. Functions whose names start with `nan` skip it.

The root wrappers have a few differences from the tensor methods. Read the tips in each subsection.

## Which function should I use?

| I want to... | Use |
| --- | --- |
| Add, average, or multiply all values | [`LewaTorch.sum`](#lewatorchsuminput-dim-keepdim-dtype), [`LewaTorch.mean`](#lewatorchmeaninput-dim-keepdim-dtype), [`LewaTorch.prod`](#lewatorchprodinput-dim-keepdim-dtype) |
| Count values that are not zero | [`LewaTorch.count_nonzero`](#lewatorchcount_nonzeroinput-dim) |
| Ask if every value or any value is true | [`LewaTorch.all`](#lewatorchallinput-dim-keepdim), [`LewaTorch.any`](#lewatorchanyinput-dim-keepdim) |
| Find the largest or smallest value | [`LewaTorch.max`](#lewatorchmaxinput-dim-keepdim), [`LewaTorch.min`](#lewatorchmininput-dim-keepdim), [`LewaTorch.amax`](#lewatorchamaxinput-dim-keepdim), [`LewaTorch.amin`](#lewatorchamininput-dim-keepdim), [`LewaTorch.aminmax`](#lewatorchaminmaxinput-dim-keepdim) |
| Find the position of the largest or smallest value | [`LewaTorch.argmax`](#lewatorchargmaxinput-dim-keepdim), [`LewaTorch.argmin`](#lewatorchargmininput-dim-keepdim), [`LewaTorch.nanargmax`](#lewatorchnanargmaxinput-dim-keepdim), [`LewaTorch.nanargmin`](#lewatorchnanargmininput-dim-keepdim), [`LewaTorch.mode`](#lewatorchmodeinput-dim-keepdim) |
| Measure spread | [`LewaTorch.var`](#lewatorchvarinput-dim-unbiased-keepdim), [`LewaTorch.std`](#lewatorchstdinput-dim-unbiased-keepdim), [`LewaTorch.nanvar`](#lewatorchnanvarinput-dim-unbiased-keepdim), [`LewaTorch.nanstd`](#lewatorchnanstdinput-dim-unbiased-keepdim) |
| Measure the length of a group of numbers | [`LewaTorch.norm`](#lewatorchnorminput-p-dim-keepdim) |
| Compute a stable log of a sum of exponentials | [`LewaTorch.logsumexp`](#lewatorchlogsumexpinput-dim-keepdim), [`LewaTorch.logcumsumexp`](#lewatorchlogcumsumexpinput-dim) |
| Sort or take the top values | [`LewaTorch.sort`](#lewatorchsortinput-dim-descending), [`LewaTorch.argsort`](#lewatorchargsortinput-dim-descending), [`LewaTorch.topk`](#lewatorchtopkinput-k-dim-largest-sorted) |
| Find a middle or k-th value | [`LewaTorch.median`](#lewatorchmedianinput-dim), [`LewaTorch.kthvalue`](#lewatorchkthvalueinput-k-dim), [`LewaTorch.nanmedian`](#lewatorchnanmedianinput-dim-keepdim), [`LewaTorch.quantile`](#lewatorchquantileinput-q-dim-keepdim), [`LewaTorch.nanquantile`](#lewatorchnanquantileinput-q-dim-keepdim) |
| Get running totals or running extremes | [`LewaTorch.cumsum`](#lewatorchcumsuminput-dim), [`LewaTorch.cumprod`](#lewatorchcumprodinput-dim), [`LewaTorch.cummax`](#lewatorchcummaxinput-dim), [`LewaTorch.cummin`](#lewatorchcummininput-dim) |
| Count values in bins | [`LewaTorch.histc`](#lewatorchhistcinput-bins-min-max) |
| Skip NaN in averages and sums | [`LewaTorch.nanmean`](#lewatorchnanmeaninput-dim-keepdim), [`LewaTorch.nansum`](#lewatorchnansuminput-dim-keepdim), [`LewaTorch.nan_to_num`](#lewatorchnan_to_numinput-nan-posinf-neginf) |

## Basic reductions

### LewaTorch.sum(input, dim?, keepdim?, dtype?)

**Use case:** Add values together, such as the total of a list or the sum of each row.

`LewaTorch.sum` adds all elements, or adds along one dimension when you pass `dim`. It calls the tensor `sum` method. The root form also takes an optional `dtype` as the fourth argument. When you pass `dtype`, the result is converted to that type.

```text
LewaTorch.sum(input: Tensor, dim?: number, keepdim?: boolean, dtype?: DType | string) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local total = LewaTorch.sum(t)
print(total:item()) -- 10
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local total = LewaTorch.sum(t, nil, nil, "float64")
print(total.dtype == LewaTorch.Enums.DType.Float64) -- true
print(total:item()) -- 10
```

:::tip[Tips]

- To reach `dtype`, pass `nil` for `dim` and `keepdim`: `LewaTorch.sum(t, nil, nil, "float64")`.
- With no `dim`, the result has shape `{}`. Use `:item()` to read it.

:::

:::warning[Gotcha]

- The first argument must be a `Tensor`. A plain table raises `sum: expected a Tensor`.

:::

### LewaTorch.mean(input, dim?, keepdim?, dtype?)

**Use case:** Find the average of a list or of each row or column.

`LewaTorch.mean` adds the values and divides by the count. Like `sum`, it accepts an optional output `dtype` in the fourth position.

```text
LewaTorch.mean(input: Tensor, dim?: number, keepdim?: boolean, dtype?: DType | string) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local average = LewaTorch.mean(t)
print(string.format("%.4f", average:item())) -- 2.5000
```

:::warning[Gotcha]

- The input must have a floating-point dtype. An integer tensor raises an error from the internal average step.

:::

:::note[Note]

- The `dtype` argument changes only the result type, not how the average is computed.

:::

### LewaTorch.prod(input, dim?, keepdim?, dtype?)

**Use case:** Multiply all values together, such as finding the product of a list.

`LewaTorch.prod` multiplies the values along `dim`, or all values when `dim` is omitted. The root form accepts an optional output `dtype` in the fourth position.

```text
LewaTorch.prod(input: Tensor, dim?: number, keepdim?: boolean, dtype?: DType | string) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local product = LewaTorch.prod(t)
print(product:item()) -- 24
```

:::warning[Gotcha]

- A single zero makes the whole product zero. A single NaN makes it NaN.

:::

:::note[Note]

- The optional `dtype` is the fourth argument, after `dim` and `keepdim`.

:::

### LewaTorch.count_nonzero(input, dim?)

**Use case:** Count how many values are not zero.

`LewaTorch.count_nonzero` treats NaN as nonzero because NaN is not equal to `0`. With no `dim`, it returns a 0-D `Int64` tensor. With `dim`, it returns the counts along that dimension as an `Int64` tensor.

```text
LewaTorch.count_nonzero(input: Tensor, dim?: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 0, 3 }, { 0, 0, 4 } })
local total = LewaTorch.count_nonzero(t)
print(total:item()) -- 3
```

```lua
local t = LewaTorch.tensor({ { 1, 0, 3 }, { 0, 0, 4 } })
local rows = LewaTorch.count_nonzero(t, 2)
print(table.concat(rows:to_table(), " ")) -- 2 1
```

:::tip[Tip]

- To get counts of specific labels instead of nonzero counts, use `LewaTorch.bincount` on an integer tensor.

:::

:::warning[Gotcha]

- There is no `keepdim` argument in this root function.

:::

:::note[Note]

- The counts use `Int64`, not the input dtype.

:::

### LewaTorch.all(input, dim?, keepdim?)

**Use case:** Ask whether every value in a tensor, or in one dimension, is nonzero.

`LewaTorch.all` treats `0` as false and every other value as true. It returns a `Bool` tensor with the same shape rules as the tensor method.

```text
LewaTorch.all(input: Tensor, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 0 }, { 1, 1 } })
local rows = LewaTorch.all(t, 2)
print(table.concat(rows.shape, " ")) -- 2
print(table.concat(rows:to_table(), " ")) -- 0 1
```

:::warning[Gotcha]

- It raises an error when the input has `requires_grad = true`. A true/false flag has no gradient.

:::

:::note[Notes]

- The result is a `Bool` tensor. `to_table` shows `0` for false and `1` for true.
- With no `dim`, the result is a 0-D tensor.

:::

### LewaTorch.any(input, dim?, keepdim?)

**Use case:** Ask whether at least one value in a tensor, or in one dimension, is nonzero.

`LewaTorch.any` returns a `Bool` tensor. With no `dim`, it returns a 0-D result. With `dim`, it removes that dimension unless `keepdim = true`.

```text
LewaTorch.any(input: Tensor, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 0 }, { 0, 0 } })
local rows = LewaTorch.any(t, 2)
print(table.concat(rows.shape, " ")) -- 2
print(table.concat(rows:to_table(), " ")) -- 1 0
```

:::tip[Tip]

- To count true values, call `LewaTorch.count_nonzero` on the result.

:::

:::warning[Gotcha]

- It raises an error when the input has `requires_grad = true`.

:::

## Extremes and positions

### LewaTorch.max(input, dim?, keepdim?)

**Use case:** Find the largest value in a tensor, or in each row or column.

`LewaTorch.max` returns a tensor of values. In this implementation it returns only the values, not the positions. When you omit `dim`, it returns the single largest value as a 0-D tensor.

```text
LewaTorch.max(input: Tensor, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local largest = LewaTorch.max(t)
print(largest:item()) -- 6
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local rows = LewaTorch.max(t, 2)
print(table.concat(rows:to_table(), " ")) -- 5 6
```

:::warning[Gotchas]

- It does not return an index. Use [`LewaTorch.argmax`](#lewatorchargmaxinput-dim-keepdim) for positions.
- `keepdim` works only together with `dim`.

:::

:::note[Note]

- The second return value is always `nil` in this build.

:::

### LewaTorch.min(input, dim?, keepdim?)

**Use case:** Find the smallest value in a tensor, or in each row or column.

`LewaTorch.min` is the partner of `max`. It returns only the values and uses the same shape rules.

```text
LewaTorch.min(input: Tensor, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local smallest = LewaTorch.min(t)
print(smallest:item()) -- 1
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local columns = LewaTorch.min(t, 1)
print(table.concat(columns:to_table(), " ")) -- 1 2 3
```

:::tip[Tip]

- To find both the smallest and largest value at once, use [`LewaTorch.aminmax`](#lewatorchaminmaxinput-dim-keepdim).

:::

:::warning[Gotcha]

- It does not return an index. Use [`LewaTorch.argmin`](#lewatorchargmininput-dim-keepdim) for positions.

:::

### LewaTorch.amin(input, dim?, keepdim?)

**Use case:** Find the smallest values while keeping only the values.

`LewaTorch.amin` works like `min`, but `dim` can also be a table of dimensions. Pass `{ 1, 2 }` to reduce over several dimensions at once.

```text
LewaTorch.amin(input: Tensor, dim?: number | { number }, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local rows = LewaTorch.amin(t, 2)
print(table.concat(rows:to_table(), " ")) -- 1 2
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local overall = LewaTorch.amin(t, { 1, 2 })
print(overall:item()) -- 1
```

:::warning[Gotcha]

- The name means "array minimum". It does not return indices.

:::

:::note[Notes]

- With a table of dimensions, the reduced dimensions are removed unless `keepdim = true`.
- A plain number in `dim` is a single dimension, not a list.

:::

### LewaTorch.amax(input, dim?, keepdim?)

**Use case:** Find the largest values, optionally over several dimensions at once.

`LewaTorch.amax` is the maximum partner of `amin`. It accepts one dimension or a table of dimensions.

```text
LewaTorch.amax(input: Tensor, dim?: number | { number }, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local rows = LewaTorch.amax(t, 2)
print(table.concat(rows:to_table(), " ")) -- 5 6
```

:::tip[Tip]

- To get the positions, reduce one dimension at a time with [`LewaTorch.argmax`](#lewatorchargmaxinput-dim-keepdim).

:::

:::warning[Gotcha]

- The name means "array maximum". It does not return indices.

:::

### LewaTorch.aminmax(input, dim?, keepdim?)

**Use case:** Get the smallest and largest values from one call.

`LewaTorch.aminmax` returns two tensors: the minimum first, then the maximum. The order is minimum then maximum, not values then indices.

```text
LewaTorch.aminmax(input: Tensor, dim?: number, keepdim?: boolean) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local lo, hi = LewaTorch.aminmax(t)
print(lo:item(), hi:item()) -- 1 6
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local lo, hi = LewaTorch.aminmax(t, 2)
print(table.concat(lo:to_table(), " ")) -- 1 2
print(table.concat(hi:to_table(), " ")) -- 5 6
```

:::warning[Gotcha]

- It returns values only. It does not return positions.

:::

:::note[Note]

- The first result is the minimum and the second is the maximum.

:::

### LewaTorch.argmax(input, dim?, keepdim?)

**Use case:** Find the position of the largest value, for example the predicted class.

`LewaTorch.argmax` returns 1-based positions in an `Int64` tensor. With no `dim`, it returns the position of the largest value over the whole tensor.

```text
LewaTorch.argmax(input: Tensor, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local rowPositions = LewaTorch.argmax(t, 2)
print(table.concat(rowPositions:to_table(), " ")) -- 2 3
```

:::warning[Gotcha]

- Positions are 1-based. The dtype is `Int64`.

:::

:::note[Notes]

- When two values tie, the first position wins.
- The result has no gradient.

:::

### LewaTorch.argmin(input, dim?, keepdim?)

**Use case:** Find the position of the smallest value.

`LewaTorch.argmin` returns 1-based positions in an `Int64` tensor. It follows the same shape rules as `argmax`.

```text
LewaTorch.argmin(input: Tensor, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local rowPositions = LewaTorch.argmin(t, 2)
print(table.concat(rowPositions:to_table(), " ")) -- 1 2
```

:::warning[Gotcha]

- Positions are 1-based. The dtype is `Int64`.

:::

:::note[Note]

- When two values tie, the first position wins.

:::

### LewaTorch.nanargmax(input, dim?, keepdim?)

**Use case:** Find the position of the largest value when the data can contain NaN.

`LewaTorch.nanargmax` ignores NaN values. With `dim`, it returns one `Int64` position per slice. With no `dim`, it returns one 0-D position over the whole tensor.

```text
LewaTorch.nanargmax(input: Tensor, dim?: number | table, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 5 })
local pos = LewaTorch.nanargmax(t)
print(pos:item()) -- 3
```

:::warning[Gotcha]

- If every value is NaN, it raises `nanargmax: all values are NaN` (or `... along a reduction slice` with `dim`).

:::

:::note[Notes]

- `dim` can also be an options table with `dim` and `keepdim` fields.
- `keepdim` is the third argument. An options table in the `dim` slot can carry both settings.

:::

### LewaTorch.nanargmin(input, dim?, keepdim?)

**Use case:** Find the position of the smallest value when the data can contain NaN.

`LewaTorch.nanargmin` ignores NaN values and returns 1-based `Int64` positions.

```text
LewaTorch.nanargmin(input: Tensor, dim?: number | table, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 4, 0 / 0, 2 })
local pos = LewaTorch.nanargmin(t)
print(pos:item()) -- 3
```

:::warning[Gotcha]

- If every value is NaN, it raises an error.

:::

:::note[Note]

- `dim` can be an options table with `dim` and `keepdim` fields, as with `nanargmax`.

:::

### LewaTorch.mode(input, dim?, keepdim?)

**Use case:** Get the largest value and its position from one call.

:::warning[Important]

In this build, `mode` returns the largest value and its first position. It does not return the most frequent value, even though the name suggests that.

:::

```text
LewaTorch.mode(input: Tensor, dim?: number | table, keepdim?: boolean) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 1, 3, 3, 2 })
local value, index = LewaTorch.mode(t)
print(value:item(), index:item()) -- 3 2
```

:::tip[Tip]

- To count how often a value appears, use `LewaTorch.bincount` or `LewaTorch.unique`.

:::

:::warning[Gotcha]

- The default dimension is the last dimension.

:::

:::note[Notes]

- A tie picks the first position.
- `dim` can be an options table with `dim` and `keepdim` fields.

:::

## Spread, norms, and log-sum-exp

### LewaTorch.var(input, dim?, unbiased?, keepdim?)

**Use case:** Measure how spread out values are around their average.

`LewaTorch.var` returns the variance. Look at the argument order: at the root the third argument is `unbiased` and the fourth is `keepdim`. This order is different from the tensor method `t:var(dim, keepdim, unbiased)`. The current implementation computes the **population variance** (divide by `N`) and ignores `unbiased`.

```text
LewaTorch.var(input: Tensor, dim?: number, unbiased?: boolean, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4 })
print(string.format("%.4f", LewaTorch.var(t):item())) -- 1.2500
```

:::tip[Tip]

- For the `N - 1` form, use [`LewaTorch.nanvar`](#lewatorchnanvarinput-dim-unbiased-keepdim), which uses `N - 1` by default.

:::

:::warning[Gotchas]

- The third argument is `unbiased`, not `keepdim`. Write `LewaTorch.var(t, dim, nil, true)` to set `keepdim`.
- `unbiased` is accepted but ignored. The result always divides by `N`.
- The input must be a floating-point tensor. An integer tensor raises the average dtype error.

:::

### LewaTorch.std(input, dim?, unbiased?, keepdim?)

**Use case:** Measure spread on the same scale as the data.

`LewaTorch.std` returns the square root of `var`. It has the same root argument order as `var`: `dim`, then `unbiased`, then `keepdim`.

```text
LewaTorch.std(input: Tensor, dim?: number, unbiased?: boolean, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4 })
print(string.format("%.4f", LewaTorch.std(t):item())) -- 1.1180
```

:::tip[Tip]

- For the `N - 1` form, use [`LewaTorch.nanstd`](#lewatorchnanstdinput-dim-unbiased-keepdim).

:::

:::warning[Gotchas]

- `unbiased` is accepted but ignored, and the result uses the population formula.
- The input must be a floating-point tensor.

:::

### LewaTorch.norm(input, p?, dim?, keepdim?)

**Use case:** Measure the length of a vector or of a whole tensor.

`LewaTorch.norm` computes `(sum(x ^ p)) ^ (1 / p)` over `dim`, or over all elements when `dim` is omitted. `p` defaults to `2`, the straight-line length. `p` can also be the string `"fro"` (same as the default `2`) or `"inf"` (maps to `math.huge`).

```text
LewaTorch.norm(input: Tensor, p?: number | string, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 3, 0 }, { 0, 4 } })
print(string.format("%.4f", LewaTorch.norm(t):item())) -- 5.0000
```

:::warning[Gotchas]

- Only the strings `"fro"` and `"inf"` are recognized. Other strings fail later in the norm step.
- `p` must be greater than `0`. Zero or a negative number raises `norm requires p > 0`.
- The norm does not take absolute values before the power. For `p = 1` with negative numbers, the result is the plain sum, not the sum of magnitudes.

:::

### LewaTorch.logsumexp(input, dim?, keepdim?)

**Use case:** Compute the log of a sum of exponentials without overflow.

`LewaTorch.logsumexp` computes `log(sum(exp(x)))` in a stable way. With no `dim`, it uses the last dimension.

```text
LewaTorch.logsumexp(input: Tensor, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 0, 0 } })
local out = LewaTorch.logsumexp(t)
local values = out:to_table()
print(table.concat(out.shape, " ")) -- 2
print(string.format("%.4f", values[1])) -- 2.3133
```

:::warning[Gotcha]

- The default dimension is the last dimension, not all elements.

:::

:::note[Notes]

- `keepdim = true` keeps the reduced dimension with size `1`.
- The tensor method [`logcumsumexp`](./tensors-reductions.md) gives prefixes instead of one result.

:::

### LewaTorch.nanvar(input, dim?, unbiased?, keepdim?)

**Use case:** Measure variance when the data can contain NaN.

`LewaTorch.nanvar` skips NaN values. Its default is **unbiased** (`N - 1`, one degree of freedom). The `unbiased` argument can also be a number (the correction) or an options table with `dim`, `unbiased`, `correction`, and `keepdim`.

```text
LewaTorch.nanvar(input: Tensor, dim?: number | table, unbiased?: boolean | number | table, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3, 5 })
print(string.format("%.4f", LewaTorch.nanvar(t):item())) -- 4.0000
```

:::warning[Gotcha]

- If the non-NaN count is `0` or not greater than the correction, the result is NaN.

:::

:::note[Notes]

- The default `unbiased = true` divides by `count - 1`, where `count` is the number of non-NaN values.
- This implementation builds the result without a graph, so it does not record gradients.
- Output dtype is the input dtype when it is floating, and `Float32` otherwise.

:::

### LewaTorch.nanstd(input, dim?, unbiased?, keepdim?)

**Use case:** Measure spread when the data can contain NaN.

`LewaTorch.nanstd` is the square root of `nanvar`. It skips NaN and uses `N - 1` by default.

```text
LewaTorch.nanstd(input: Tensor, dim?: number | table, unbiased?: boolean | number | table, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3, 5 })
print(string.format("%.4f", LewaTorch.nanstd(t):item())) -- 2.0000
```

:::warning[Gotcha]

- The default divides by `count - 1`. Pass `false` in the third argument to divide by `count`.

:::

:::note[Note]

- It does not record gradients.

:::

## Order, quantiles, and counts

### LewaTorch.sort(input, dim?, descending?)

**Use case:** Sort values and get the positions that produce the order.

`LewaTorch.sort` returns two tensors: the sorted values and the 1-based positions. The default dimension is the last dimension, and the default order is ascending.

```text
LewaTorch.sort(input: Tensor, dim?: number, descending?: boolean) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 3, 1, 4 })
local values, positions = LewaTorch.sort(t)
print(table.concat(values:to_table(), " ")) -- 1 3 4
print(table.concat(positions:to_table(), " ")) -- 2 1 3
```

:::tip[Tip]

- Pass `true` as the third argument for descending order.

:::

:::note[Notes]

- Positions use `Int64` and have no gradient.
- On a tie, the lower position comes first.

:::

### LewaTorch.argsort(input, dim?, descending?)

**Use case:** Get only the positions that sort a tensor.

`LewaTorch.argsort` returns an `Int64` tensor of 1-based positions in sorted order. It does not return the sorted values.

```text
LewaTorch.argsort(input: Tensor, dim?: number, descending?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 3, 1, 4 })
local order = LewaTorch.argsort(t)
print(table.concat(order:to_table(), " ")) -- 2 1 3
```

:::tip[Tip]

- Use `LewaTorch.index_select` or `LewaTorch.gather` to apply the same order to another tensor.

:::

:::note[Note]

- The result has the same shape as the input.

:::

### LewaTorch.topk(input, k, dim?, largest?, sorted?)

**Use case:** Keep only the `k` largest values, such as the top 3 scores.

`LewaTorch.topk` returns the selected values and their 1-based positions. By default it uses the last dimension, keeps the largest values, and sorts them from largest to smallest.

```text
LewaTorch.topk(input: Tensor, k: number, dim?: number, largest?: boolean, sorted?: boolean) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 3, 1, 4 })
local values, positions = LewaTorch.topk(t, 2)
print(table.concat(values:to_table(), " ")) -- 4 3
print(table.concat(positions:to_table(), " ")) -- 3 1
```

:::tip[Tip]

- To get the smallest `k`, pass `false` for `largest`.

:::

:::warning[Gotcha]

- `k` must be from `1` to the size of `dim`.

:::

:::note[Note]

- The output keeps the input shape except along `dim`, where the size is `k`.

:::

### LewaTorch.kthvalue(input, k, dim?)

**Use case:** Find the `k`-th smallest value and its position.

`LewaTorch.kthvalue` returns the value and its 1-based position. `k = 1` gives the minimum. The default dimension is the last one.

```text
LewaTorch.kthvalue(input: Tensor, k: number, dim?: number) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 3, 1, 4 })
local value, position = LewaTorch.kthvalue(t, 2)
print(value:item(), position:item()) -- 3 1
```

:::warning[Gotcha]

- `k` is 1-based and must be from `1` to the size of `dim`.

:::

:::note[Notes]

- The result keeps the reduced dimension with size `1`. Use `:item()` to read it.
- On a tie, the lower position wins.

:::

### LewaTorch.median(input, dim?)

**Use case:** Find the middle value and its position.

`LewaTorch.median` returns the median value and its 1-based position. For an even count, it picks the lower middle value. With no `dim`, the input is treated as a flat list and the results have shape `{ 1 }`.

```text
LewaTorch.median(input: Tensor, dim?: number) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 3, 1, 4 })
local value, position = LewaTorch.median(t)
print(value:item(), position:item()) -- 3 1
```

:::tip[Tip]

- Use [`LewaTorch.nanmedian`](#lewatorchnanmedianinput-dim-keepdim) when the data can contain NaN.

:::

:::warning[Gotchas]

- There is no `keepdim` argument. With `dim`, the result keeps that dimension with size `1`.
- For an even count, the lower middle value is used: the median of `{ 1, 4 }` is `1`.

:::

### LewaTorch.nanmedian(input, dim?, keepdim?)

**Use case:** Find the middle value when the data can contain NaN.

`LewaTorch.nanmedian` skips NaN values and picks the lower middle value of the rest. With no `dim`, it returns one 0-D value tensor and `nil` as the second result.

```text
LewaTorch.nanmedian(input: Tensor, dim?: number | table, keepdim?: boolean) -> (Tensor, Tensor?)
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3, 2 })
local value = LewaTorch.nanmedian(t)
print(value:item()) -- 2
```

:::note[Notes]

- With `dim`, it returns values and positions. The position is the original 1-based position in that slice.
- If every value is NaN, the value is NaN.
- With no `dim`, the value has shape `{}`.

:::

### LewaTorch.quantile(input, q, dim?, keepdim?)

**Use case:** Find a value at a fraction of a sorted list, such as the median or a quartile.

`LewaTorch.quantile` returns the value at probability `q` in `[0, 1]`. It interpolates between neighboring values. When `q` is a number, the result is a 0-D tensor. When `q` is a tensor, the result has the shape of `q` followed by the reduced shape.

```text
LewaTorch.quantile(input: Tensor, q: number | Tensor | { number }, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5 })
local middle = LewaTorch.quantile(t, 0.5)
print(middle:item()) -- 3
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5 })
local probs = LewaTorch.tensor({ 0.25, 0.75 })
local cuts = LewaTorch.quantile(t, probs)
print(table.concat(cuts.shape, " ")) -- 2
print(table.concat(cuts:to_table(), " ")) -- 2 4
```

:::warning[Gotchas]

- `q` must be in `[0, 1]`. Values outside that range raise `quantile: q values must be in [0, 1]`.
- This function does not skip NaN. Use [`LewaTorch.nanquantile`](#lewatorchnanquantileinput-q-dim-keepdim) when the data can contain NaN.
- With `dim`, no interpolation happens between slices. `keepdim = true` keeps the reduced dimension with size `1`.

:::

:::note[Notes]

- `q` can be a number, a tensor, or a plain table of numbers.
- The output dtype is `Float32`, or `Float64` when the input is `Float64`.

:::

### LewaTorch.nanquantile(input, q, dim?, keepdim?)

**Use case:** Find a quantile when the data can contain NaN.

`LewaTorch.nanquantile` ignores NaN values and interpolates between the remaining sorted values. The rules for `q` are the same as in `quantile`.

```text
LewaTorch.nanquantile(input: Tensor, q: number | Tensor | { number }, dim?: number | table, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3, 4 })
local middle = LewaTorch.nanquantile(t, 0.5)
print(middle:item()) -- 3
```

:::warning[Gotchas]

- `q` must be in `[0, 1]`.
- If there are no non-NaN values, the result is NaN.

:::

:::note[Notes]

- `dim` can be an options table with `dim` and `keepdim` fields.
- Output dtype is the input dtype when it is floating, and `Float32` otherwise.

:::

### LewaTorch.histc(input, bins?, min?, max?)

**Use case:** Count how many values fall in each range (bin).

`LewaTorch.histc` counts values between `min` and `max` into `bins` equal-width ranges. Both ends are included, and a value equal to `max` goes into the last bin. When both `min` and `max` are omitted or `0`, the function finds the data minimum and maximum itself.

```text
LewaTorch.histc(input: Tensor, bins?: number | table, min?: number, max?: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 2, 4 })
local counts = LewaTorch.histc(t, 3, 1, 4)
print(table.concat(counts:to_table(), " ")) -- 1 2 1
```

:::warning[Gotcha]

- `bins` must be a positive whole number. The default is `100`, not a small number.

:::

:::note[Notes]

- You can pass an options table as the second argument: `{ bins = 10, min = 0, max = 1 }`.
- NaN values are skipped because a NaN is not inside `[min, max]`.
- The result has shape `{ bins }`. Its dtype is the floating input dtype, or `Float32` for integer input.

:::

## Cumulative operations

### LewaTorch.cumsum(input, dim)

**Use case:** Get running totals, such as a cumulative sum along a list.

`LewaTorch.cumsum` returns a tensor of the same shape. Each element is the sum of all elements up to that position along `dim`.

```text
LewaTorch.cumsum(input: Tensor, dim: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local totals = LewaTorch.cumsum(t, 1)
print(table.concat(totals:to_table(), " ")) -- 1 3 6
```

:::warning[Gotchas]

- `dim` is required. Unlike `sum`, there is no "all elements" form.
- Dimensions are 1-based.

:::

### LewaTorch.cumprod(input, dim)

**Use case:** Get running products, such as a cumulative product along a list.

`LewaTorch.cumprod` returns a tensor of the same shape. Each element is the product of all elements up to that position along `dim`.

```text
LewaTorch.cumprod(input: Tensor, dim: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local products = LewaTorch.cumprod(t, 1)
print(table.concat(products:to_table(), " ")) -- 1 2 6
```

:::warning[Gotcha]

- `dim` is required.

:::

:::note[Note]

- A zero at any position makes every later running product zero.

:::

### LewaTorch.cummax(input, dim?)

**Use case:** Get running maximums and the position of each running maximum.

`LewaTorch.cummax` returns two tensors: the running maximum values and the 1-based positions of those maximums. The default dimension is the last dimension.

```text
LewaTorch.cummax(input: Tensor, dim?: number) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 1, 3, 2 })
local values, positions = LewaTorch.cummax(t)
print(table.concat(values:to_table(), " ")) -- 1 3 3
print(table.concat(positions:to_table(), " ")) -- 1 2 2
```

:::warning[Gotchas]

- The positions point to the position of the largest value seen so far, not to the current position.
- With no `dim`, the input must have at least one dimension.

:::

### LewaTorch.cummin(input, dim?)

**Use case:** Get running minimums and the position of each running minimum.

`LewaTorch.cummin` returns the running minimum values and the 1-based positions of those minimums. The default dimension is the last dimension.

```text
LewaTorch.cummin(input: Tensor, dim?: number) -> (Tensor, Tensor)
```

```lua
local t = LewaTorch.tensor({ 4, 2, 3 })
local values, positions = LewaTorch.cummin(t)
print(table.concat(values:to_table(), " ")) -- 4 2 2
print(table.concat(positions:to_table(), " ")) -- 1 2 2
```

:::warning[Gotchas]

- The positions point to the position of the smallest value seen so far.
- With no `dim`, the input must have at least one dimension.

:::

### LewaTorch.logcumsumexp(input, dim?)

**Use case:** Get running log-sum-exp values in a stable way.

`LewaTorch.logcumsumexp` returns a tensor of the same shape. Each element is the log-sum-exp of all elements up to that position along `dim`. The default dimension is the last dimension.

```text
LewaTorch.logcumsumexp(input: Tensor, dim?: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0 })
local out = LewaTorch.logcumsumexp(t)
local values = out:to_table()
print(string.format("%.4f %.4f", values[1], values[2])) -- 0.0000 0.6931
```

:::warning[Gotcha]

- With no `dim`, the input must have at least one dimension.

:::

:::note[Note]

- It uses a running maximum, so large inputs do not overflow to infinity.

:::

## NaN handling

### LewaTorch.nan_to_num(input, nan?, posinf?, neginf?)

**Use case:** Replace NaN, positive infinity, and negative infinity with useful numbers.

`LewaTorch.nan_to_num` returns a new tensor of the same shape. `nan` is the replacement for NaN (default `0`). `posinf` is the replacement for positive infinity (default the largest finite value of the input dtype). `neginf` is the replacement for negative infinity (default the smallest finite value of the input dtype).

```text
LewaTorch.nan_to_num(input: Tensor, nan?: number, posinf?: number, neginf?: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3 })
local fixed = LewaTorch.nan_to_num(t)
print(table.concat(fixed:to_table(), " ")) -- 1 0 3
```

```lua
local t = LewaTorch.tensor({ 0 / 0, math.huge, -math.huge })
local fixed = LewaTorch.nan_to_num(t, -1, 99, -99)
print(table.concat(fixed:to_table(), " ")) -- -1 99 -99
```

:::warning[Gotcha]

- The replacements are positional: `nan` first, then `posinf`, then `neginf`.

:::

:::note[Notes]

- The default infinity replacements come from `finfo` for the input dtype.
- Finite values are not changed.

:::

### LewaTorch.nanmean(input, dim?, keepdim?)

**Use case:** Find the average when the data can contain NaN.

`LewaTorch.nanmean` treats NaN like a missing measurement and averages the rest.

```text
LewaTorch.nanmean(input: Tensor, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3 })
local average = LewaTorch.nanmean(t)
print(string.format("%.4f", average:item())) -- 2.0000
```

:::warning[Gotchas]

- If every value in a slice is NaN, the count is zero and the result is NaN.
- Unlike `nanvar` and `nanstd`, `nanmean` accepts only a number for `dim`, not an options table.

:::

### LewaTorch.nansum(input, dim?, keepdim?)

**Use case:** Add values when the data can contain NaN.

`LewaTorch.nansum` replaces NaN with `0` and then sums.

```text
LewaTorch.nansum(input: Tensor, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3 })
local total = LewaTorch.nansum(t)
print(string.format("%.4f", total:item())) -- 4.0000
```

:::tip[Tip]

- If you need `-0` or another replacement, use `LewaTorch.nan_to_num` first.

:::

:::warning[Gotcha]

- An all-NaN slice sums to `0`, not NaN.

:::

## Runtime helpers

These functions exist so code written for other tensor tools can run. Most of them do nothing in this Luau build, because tensors always run in Luau on the CPU.

### LewaTorch.is_conj(input)

**Use case:** Ask whether a tensor is flagged as a conjugated view.

`LewaTorch.is_conj` checks that the input is a `Tensor` and always returns `false`. Real tensors have no conjugate-view flag.

```text
LewaTorch.is_conj(input: Tensor) -> boolean
```

```lua
local t = LewaTorch.tensor({ 1, 2 })
print(LewaTorch.is_conj(t)) -- false
```

:::warning[Gotcha]

- A value that is not a `Tensor` raises `is_conj: expected a Tensor`.

:::

:::note[Note]

- It always returns `false` on a valid tensor.

:::

### LewaTorch.is_neg(input)

**Use case:** Ask whether a tensor is flagged as a negated view.

`LewaTorch.is_neg` checks that the input is a `Tensor` and always returns `false`.

```text
LewaTorch.is_neg(input: Tensor) -> boolean
```

```lua
local t = LewaTorch.tensor({ 1, 2 })
print(LewaTorch.is_neg(t)) -- false
```

:::warning[Gotcha]

- A value that is not a `Tensor` raises `is_neg: expected a Tensor`.

:::

:::note[Note]

- It always returns `false` on a valid tensor.

:::

### LewaTorch.inference_mode(fn)

**Use case:** Run a function with gradient recording off, for evaluation or prediction.

`LewaTorch.inference_mode` calls `fn()` with gradients disabled, restores the previous setting, and returns the results of `fn`. If `fn` raises an error, the error passes through and the previous setting is restored.

```text
LewaTorch.inference_mode(fn: () -> ...) -> ...
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y = LewaTorch.inference_mode(function()
    return x:mul(2)
end)
print(table.concat(y:to_table(), " ")) -- 2 4
```

:::warning[Gotcha]

- `fn` must be a function. Another value raises `inference_mode: expected a function`.

:::

:::note[Notes]

- It returns the exact results of `fn`, including several return values.
- See [Autograd](./autograd.md) for `with_no_grad` and other gradient switches.

:::

### LewaTorch.is_inference_mode_enabled()

**Use case:** Ask whether gradient recording is currently off.

`LewaTorch.is_inference_mode_enabled` returns `true` when gradients are disabled. This is a wider check than its name suggests: it returns `true` inside `inference_mode`, inside `with_no_grad`, and whenever `no_grad()` or `set_grad_enabled(false)` is active.

```text
LewaTorch.is_inference_mode_enabled() -> boolean
```

```lua
print(LewaTorch.is_inference_mode_enabled()) -- false
local inside = LewaTorch.inference_mode(function()
    return LewaTorch.is_inference_mode_enabled()
end)
print(inside) -- true
```

:::warning[Gotcha]

- It reads the global grad switch. It cannot tell `inference_mode` apart from `no_grad`.

:::

:::note[Note]

- It takes no arguments.

:::

### LewaTorch.get_num_threads()

**Use case:** Read the number of worker threads that tensor math uses.

`LewaTorch.get_num_threads` always returns `1`. Luau runs tensor math on one thread.

```text
LewaTorch.get_num_threads() -> number
```

```lua
print(LewaTorch.get_num_threads()) -- 1
```

:::note[Note]

- The value never changes, even after `set_num_threads`.

:::

### LewaTorch.set_num_threads(n)

**Use case:** Set the number of worker threads in code that expects a thread setting.

`LewaTorch.set_num_threads` checks that `n` is a number of at least `1`, then does nothing. The getter still returns `1`.

```text
LewaTorch.set_num_threads(n: number) -> ()
```

```lua
print(pcall(LewaTorch.set_num_threads, 4)) -- true
```

:::warning[Gotcha]

- A value that is not a number or is less than `1` raises an error (`set_num_threads: n >= 1`).

:::

:::note[Note]

- `pcall` is used in the example to show that the call returns without an error. The function itself returns nothing.

:::

### LewaTorch.get_num_interop_threads()

**Use case:** Read the number of threads used between separate tensor libraries.

`LewaTorch.get_num_interop_threads` always returns `1`. There are no separate tensor libraries in this build.

```text
LewaTorch.get_num_interop_threads() -> number
```

```lua
print(LewaTorch.get_num_interop_threads()) -- 1
```

:::note[Note]

- The value never changes.

:::

### LewaTorch.set_num_interop_threads(n)

**Use case:** Set the interop thread count in code that expects that setting.

`LewaTorch.set_num_interop_threads` checks that `n` is a number of at least `1`, then does nothing.

```text
LewaTorch.set_num_interop_threads(n: number) -> ()
```

```lua
print(pcall(LewaTorch.set_num_interop_threads, 2)) -- true
```

:::warning[Gotcha]

- A value that is not a number or is less than `1` raises an assertion error.

:::

:::note[Note]

- It returns nothing.

:::

### LewaTorch.use_deterministic_algorithms(flag, warn_only?)

**Use case:** Request repeatable algorithms in code written for other tensor tools.

`LewaTorch.use_deterministic_algorithms` accepts a boolean `flag` and an optional `warn_only` boolean, then does nothing. The algorithms in this build do not have a separate non-deterministic mode to switch off.

```text
LewaTorch.use_deterministic_algorithms(flag: boolean, warn_only?: boolean) -> ()
```

```lua
local ok = pcall(LewaTorch.use_deterministic_algorithms, true, false)
print(ok) -- true
```

:::note[Notes]

- It does not change the result of `are_deterministic_algorithms_enabled`, which always returns `false`.
- It returns nothing.

:::

### LewaTorch.are_deterministic_algorithms_enabled()

**Use case:** Ask whether deterministic algorithms are required.

`LewaTorch.are_deterministic_algorithms_enabled` always returns `false`, even after `use_deterministic_algorithms(true)`.

```text
LewaTorch.are_deterministic_algorithms_enabled() -> boolean
```

```lua
print(LewaTorch.are_deterministic_algorithms_enabled()) -- false
```

:::warning[Gotcha]

- This is a compatibility stub. Do not use it to decide whether a run is repeatable. Control randomness with `LewaTorch.seed` instead.

:::

### LewaTorch.set_flush_denormal(flag)

**Use case:** Set the flush-denormal mode in code written for other tensor tools.

`LewaTorch.set_flush_denormal` accepts a boolean and always returns `true`. It does not change any numeric behavior.

```text
LewaTorch.set_flush_denormal(flag: boolean) -> boolean
```

```lua
print(LewaTorch.set_flush_denormal(true)) -- true
```

:::warning[Gotcha]

- The argument is ignored. The getter always returns `false`.

:::

### LewaTorch.get_flush_denormal()

**Use case:** Read the flush-denormal setting.

`LewaTorch.get_flush_denormal` always returns `false`, even after `set_flush_denormal(true)`.

```text
LewaTorch.get_flush_denormal() -> boolean
```

```lua
print(LewaTorch.get_flush_denormal()) -- false
```

:::note[Note]

- This is a compatibility stub.

:::

## Type, dtype, and print helpers

The type, dtype, and print helpers live on other pages so each function has one owner:

- `isnan`, `isinf`, and `isfinite` are in [Root math helpers](./namespaces-root-math.md).
- `numel`, `is_nonzero`, `is_tensor`, `result_type`, `promote_types`, `can_cast`, `is_floating_point`, `is_complex`, `is_signed`, `get_default_dtype`, `set_default_dtype`, `finfo`, `iinfo`, `set_printoptions`, and `get_printoptions` are in [Root tensor helpers](./namespaces-root-tensors.md).

## Combine the methods

These recipes mix several root functions. This is the right place to combine methods.

### Recipe: summarize a batch of scores

```lua
local scores = LewaTorch.tensor({ { 0.2, 0.8 }, { 0.9, 0.1 }, { 0.4, 0.6 } })
print(string.format("%.4f", LewaTorch.mean(scores):item())) -- 0.5000
local totals = LewaTorch.sum(scores, 2)
print(table.concat(totals.shape, " ")) -- 3
local best = LewaTorch.argmax(scores, 2)
print(table.concat(best:to_table(), " ")) -- 2 1 2
```

### Recipe: clean bad values, then take statistics

```lua
local readings = LewaTorch.tensor({ 1, 0 / 0, 3, 5 })
local clean = LewaTorch.nan_to_num(readings, -1)
print(table.concat(clean:to_table(), " ")) -- 1 -1 3 5
print(string.format("%.4f", LewaTorch.nanmean(readings):item())) -- 3.0000
print(LewaTorch.count_nonzero(readings):item()) -- 4
```

### Recipe: find the best and worst of a row

```lua
local t = LewaTorch.tensor({ { 1, 5, 3 }, { 4, 2, 6 } })
local lo, hi = LewaTorch.aminmax(t, 2)
print(table.concat(lo:to_table(), " ")) -- 1 2
print(table.concat(hi:to_table(), " ")) -- 5 6
local order = LewaTorch.argsort(t, 2, true)
print(table.concat(order:to_table(), " ")) -- 2 3 1 3 1 2
```

### Recipe: guard an evaluation pass

```lua
local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, true)
local total = LewaTorch.inference_mode(function()
    return LewaTorch.sum(LewaTorch.nan_to_num(x))
end)
print(total:item()) -- 6
print(LewaTorch.is_inference_mode_enabled()) -- false
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `var` or `std` gives a different value than expected | The root argument order is `dim, unbiased, keepdim`, and `unbiased` is ignored | Use `nanvar` or `nanstd` for the `N - 1` form. |
| `LewaTorch.max` gives no index | The root `max` and `min` return values only | Use `argmax`, `argmin`, or `mode`. |
| `mode` does not return the most common value | In this build `mode` returns the largest value and its first position | Count values with `bincount` or `unique`. |
| `all` or `any` raises | The input requires gradients | Run it on a detached copy or a tensor without `requires_grad`. |
| `sum` dtype is not changed by the third argument | The root signature is `(input, dim?, keepdim?, dtype?)` | Pass `nil, nil` first: `LewaTorch.sum(t, nil, nil, "float64")`. |
| `cumsum` or `cumprod` fails with no dimension | Root `cumsum` and `cumprod` require `dim` | Pass `dim`, for example `LewaTorch.cumsum(t, 1)`. |
| `get_num_threads` stays `1` | Thread helpers are compatibility stubs | Do not use them to control speed. |

## Next steps

- [Namespaces hub](./namespaces.md): see every helper namespace.
- [Root math helpers](./namespaces-root-math.md): root unary and binary math functions.
- [Root tensor helpers](./namespaces-root-tensors.md): root shape, creation, and indexing helpers.
- [Reductions and Statistics](./tensors-reductions.md): the detailed tensor method guides.
- [Boolean and selection](./tensors-selection.md): `all`, `any`, masks, and index selection in depth.
- [Reference](./reference.md): the complete root helper list.
