---
description: "Change the shape and layout of a LewaTorch tensor one method at a time, with beginner examples and combined recipes."
---

# Shapes and Views

A tensor is a grid of numbers. Its **shape** is the list of sizes of its dimensions. For example, a tensor with shape `{ 2, 3 }` has 2 rows and 3 columns.

Some methods in this page return a **view**. A view is a second tensor object that looks at the same numbers in memory as the original tensor. If you change the numbers through a view, the original tensor changes too. Other methods return a **copy**, which has its own separate numbers.

This page explains one method per section. Each example uses only that method, a plain table input, and display helpers such as `to_table()`. At the end, the [Combine the methods](#combine-the-methods) section shows recipes that use several methods together.

You should read [Tensors](./tensors.md) first, or at least know how to make a tensor with `LewaTorch.tensor({ ... })`.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

:::warning[Reminder]

Dimensions and indices are 1-based. Dimension `1` is the first dimension, not dimension `0`.

:::

## Change the shape

### reshape(shape)

**Use case:** Give a tensor a new shape that has the same number of elements.

`reshape` keeps the same values in the same flat order, but groups them into a new shape. The total number of elements must not change. For example, 6 values can become shape `{ 2, 3 }` or `{ 3, 2 }`, but not `{ 2, 2 }`.

```text
t:reshape(shape: {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local out = t:reshape({ 2, 3 })
print(table.concat(t.shape, " ")) -- 6
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 5 6
```

You can put one `-1` in the shape. LewaTorch fills in that size for you:

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local out = t:reshape({ 2, -1 })
print(table.concat(out.shape, " ")) -- 2 3
```

:::tip[Tip]

- Use `:get(...)` and `:set_(...)` through the new shape when you want to read or write single numbers.

:::

:::warning[Gotchas]

- The result usually shares memory with the source tensor. If the source is not contiguous (for example, after a `transpose`), `reshape` first makes a contiguous copy.
- Only one `-1` is allowed.
- The number of elements must stay the same. A mismatch raises an error.

:::

### view(shape)

**Use case:** Give a tensor a new shape. This is another name for `reshape`.

`view` does the same thing as `reshape` in LewaTorch. It calls `reshape` directly, so it accepts the same shapes, including one `-1`, and has the same view and copy rules.

```text
t:view(shape: {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local out = t:view({ 3, 2 })
print(table.concat(out.shape, " ")) -- 3 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 5 6
```

:::tip[Tip]

- Pick one name, `reshape` or `view`, and use it consistently in your code.

:::

:::warning[Gotcha]

- When a tensor is contiguous, the result shares memory with the source. When it is not contiguous, you get a contiguous copy.

:::

### flatten(startDim, endDim)

**Use case:** Merge a range of dimensions into one dimension.

`flatten` turns several adjacent dimensions into one dimension whose size is their product. `startDim` defaults to `1` and `endDim` defaults to the last dimension. You can use negative numbers: `-1` is the last dimension.

```text
t:flatten(startDim: number?, endDim: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({
    { { 1, 2 }, { 3, 4 }, { 5, 6 } },
    { { 7, 8 }, { 9, 10 }, { 11, 12 } },
})
local flat = t:flatten(1, 2)
print(table.concat(t.shape, " ")) -- 2 3 2
print(table.concat(flat.shape, " ")) -- 6 2
```

:::warning[Gotcha]

- `startDim` must be less than or equal to `endDim`, and both must be inside the tensor dimensions. A bad range raises an error.

:::

:::note[Notes]

- With no arguments, `flatten()` merges every dimension into one long 1-D tensor.
- A 0-D tensor becomes shape `{ 1 }`.
- `flatten` calls `reshape`, so it returns a view for a contiguous tensor.

:::

### unflatten(dim, sizes)

**Use case:** Split one dimension into two or more dimensions.

`unflatten` is the opposite of `flatten`. It replaces dimension `dim` with several new dimensions. The product of the new sizes must equal the old size of `dim`. Negative `dim` values work, and `-1` means the last dimension.

```text
t:unflatten(dim: number, sizes: number | {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local out = t:unflatten(1, { 2, 3 })
print(table.concat(t.shape, " ")) -- 6
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 5 6
```

:::warning[Gotcha]

- The new sizes must multiply to the old size of `dim`. A wrong product raises an error.

:::

:::note[Notes]

- `sizes` can be a table, such as `{ 2, 3 }`. It can also be a single number `n` that divides the dimension size. In that case the new shape is `{ size / n, n }`: `unflatten(1, 2)` on a size-6 dimension gives shape `{ 3, 2 }`.
- `unflatten` calls `reshape`, so a contiguous input gives a view.

:::

## Add and remove size-1 dimensions

### squeeze(dim)

**Use case:** Remove a dimension of size `1` from the shape.

`squeeze` removes dimensions that have size `1`. With no argument, it removes every size-1 dimension. With `dim`, it removes that dimension only when its size is `1`. If the size is not `1`, the shape does not change. Negative `dim` values work.

```text
t:squeeze(dim: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({
    { { 1, 2, 3 } },
    { { 4, 5, 6 } },
})
local out = t:squeeze(2)
print(table.concat(t.shape, " ")) -- 2 1 3
print(table.concat(out.shape, " ")) -- 2 3
```

:::tip[Tip]

- Use `squeeze` when a shape has an extra size-1 dimension, for example `{ 1, 3 }` to `{ 3 }`.

:::

:::warning[Gotcha]

- If every dimension is size `1`, the result has shape `{ 1 }`, not shape `{}`.

:::

:::note[Note]

- `squeeze` calls `reshape`. For a non-contiguous tensor, the result is a contiguous copy.

:::

### unsqueeze(dim)

**Use case:** Add a new dimension of size `1` at a chosen position.

`unsqueeze` inserts a new dimension of size `1` at position `dim`. The total number of elements stays the same.

```text
t:unsqueeze(dim: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = t:unsqueeze(2)
print(table.concat(t.shape, " ")) -- 2 3
print(table.concat(out.shape, " ")) -- 2 1 3
```

:::warning[Gotchas]

- `dim` must be from `1` to `ndim + 1`. Use `ndim + 1` to add the new dimension at the end.
- The out-of-place `unsqueeze` does not accept negative `dim` values. Use `unsqueeze_` if you need a negative value.
- `unsqueeze` calls `reshape`. It shares memory when the input is contiguous.

:::

### squeeze_(dim)

**Use case:** Remove size-1 dimensions from the same tensor, in place.

This is the in-place form of `squeeze`. It changes the shape and strides of the same tensor and returns that same tensor. With no argument it removes every size-1 dimension. Negative `dim` values work.

```text
t:squeeze_(dim: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({
    { { 1, 2, 3 } },
    { { 4, 5, 6 } },
})
t:squeeze_(2)
print(table.concat(t.shape, " ")) -- 2 3
```

:::warning[Gotchas]

- The method changes the tensor you call it on. Use `squeeze` when you still need the original shape.
- Use in-place shape changes on plain data tensors, before you record gradients. A tensor inside a gradient graph can lose the shape that its recorded operations expect.

:::

:::note[Note]

- If `dim` is given and its size is not `1`, the tensor does not change.

:::

### unsqueeze_(dim)

**Use case:** Add a size-1 dimension to the same tensor, in place.

This is the in-place form of `unsqueeze`. It inserts a dimension of size `1` at position `dim`, changes the same tensor, and returns it. Negative `dim` values work.

```text
t:unsqueeze_(dim: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
t:unsqueeze_(2)
print(table.concat(t.shape, " ")) -- 2 1 3
```

:::warning[Gotchas]

- The method changes the tensor you call it on. Use `unsqueeze` to get a new tensor and keep the old shape.
- `dim` must be from `1` to `ndim + 1` after negative values are converted.
- Avoid in-place shape changes on tensors inside a gradient graph.

:::

## Swap and reorder dimensions

### transpose(dim0, dim1)

**Use case:** Swap two dimensions of a tensor.

`transpose` returns a view with dimension `dim0` and dimension `dim1` exchanged. The values do not move in memory, but the logical shape changes. For a 2-D tensor, `transpose(1, 2)` turns rows into columns.

```text
t:transpose(dim0: number, dim1: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = t:transpose(1, 2)
print(table.concat(t.shape, " ")) -- 2 3
print(table.concat(out.shape, " ")) -- 3 2
print(table.concat(out:to_table(), " ")) -- 1 4 2 5 3 6
```

:::warning[Gotchas]

- The result is a view. It shares memory with the source tensor.
- Both dimensions must be in `1 .. ndim`. The out-of-place `transpose` does not convert negative dimensions.

:::

:::note[Notes]

- Transposing a large tensor does not copy data, so it is cheap. The result is not contiguous.
- Gradients pass through `transpose` when the source tensor requires grad.

:::

### transpose_(dim0, dim1)

**Use case:** Swap two dimensions of the same tensor, in place.

This is the in-place form of `transpose`. It swaps the shape and stride entries of the same tensor and returns that same tensor. Negative dimension values work.

```text
t:transpose_(dim0: number, dim1: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
t:transpose_(1, 2)
print(table.concat(t.shape, " ")) -- 3 2
```

:::warning[Gotchas]

- The tensor must have at least 2 dimensions.
- The method changes the tensor you call it on. Use `transpose` when you need to keep the original shape.
- Use it on plain data tensors. Avoid in-place shape changes on tensors inside a gradient graph.

:::

### t()

**Use case:** Transpose a 2-D tensor, which turns rows into columns and columns into rows.

`x:t()` is a short form of `x:transpose(1, 2)` for 2-D tensors. It returns a view that shares memory with the source tensor. Call it with a colon. A bare `x()` copies the tensor instead; see [Call a tensor: x()](./tensors.md#call-a-tensor-x).

```text
t:t() -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = t:t()
print(table.concat(t.shape, " ")) -- 2 3
print(table.concat(out.shape, " ")) -- 3 2
```

:::warning[Gotchas]

- `x:t()` only accepts a 2-D tensor. Calling it on a 1-D or 3-D tensor raises an error.
- Use a colon: `x:t()` transposes. A bare `x()` copies the tensor. See [Call a tensor: x()](./tensors.md#call-a-tensor-x).
- `x:t` without parentheses gives a function value, not a tensor. Call it as `x:t()`.

:::

:::note[Note]

- The result is a view. Use `x:t()` when you want the transpose, not a new copy.

:::

### permute(order)

**Use case:** Reorder all dimensions of a tensor in one step.

`permute` takes a list of dimension numbers that gives the new order. The list must contain each dimension from `1` to `ndim` exactly once. For example, `permute({ 3, 1, 2 })` makes the old dimension 3 become the new dimension 1, the old dimension 1 become the new dimension 2, and the old dimension 2 become the new dimension 3.

```text
t:permute(order: {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({
    { { 1, 2 }, { 3, 4 }, { 5, 6 } },
    { { 7, 8 }, { 9, 10 }, { 11, 12 } },
})
local p = t:permute({ 3, 1, 2 })
print(table.concat(t.shape, " ")) -- 2 3 2
print(table.concat(p.shape, " ")) -- 2 2 3
```

:::tip[Tip]

- The result is not contiguous. Call `contiguous()` before code that needs row-major memory.

:::

:::warning[Gotchas]

- The length of `order` must equal `ndim`.
- Every dimension number must be in `1 .. ndim`, with no duplicates. A bad list raises an error.

:::

:::note[Notes]

- The result is a view. No values move in memory, so `permute` is cheap.
- Gradients pass through `permute` when the source tensor requires grad.

:::

## Copy and stretch data

### expand(shape)

**Use case:** Make a larger view without copying numbers, by stretching size-1 dimensions.

`expand` returns a view with a new shape. Every size-1 dimension in the source can take any new size. New dimensions can also be added at the front. Dimensions with a size other than `1` must keep the same size. The shape cannot have fewer dimensions than the source.

```text
t:expand(shape: {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local grid = t:expand({ 2, 3 })
print(table.concat(grid.shape, " ")) -- 2 3
print(table.concat(grid:to_table(), " ")) -- 1 2 3 1 2 3
```

:::tip[Tip]

- `expand` is cheap because it does not copy values. Use `repeat_tensor` when you need a real copy with repeated values.

:::

:::warning[Gotchas]

- The result is a view with stride `0` on stretched dimensions. Writing to it would change the same storage element several times. Do not write to an expanded tensor; use `:clone()` first if you need editable data.
- You cannot use `expand` to make a dimension smaller than its source size unless the source size is `1`.

:::

### repeat_tensor(repeats)

**Use case:** Make a new tensor by repeating the whole tensor a number of times along each dimension.

`repeat_tensor` tiles the source tensor. `repeats` is a table with one non-negative integer count for each dimension of the source. The result size on each dimension is `source size * repeat count`. The result has its own memory.

```text
t:repeat_tensor(repeats: {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2 })
local out = t:repeat_tensor({ 3 })
print(table.concat(out.shape, " ")) -- 6
print(table.concat(out:to_table(), " ")) -- 1 2 1 2 1 2
```

:::tip[Tip]

- Use `repeat_interleave` when you want each element repeated before moving to the next element.

:::

:::warning[Gotcha]

- The number of entries in `repeats` must equal `ndim`. For a 2-D tensor, use two counts, for example `{ 2, 1 }` to repeat the rows twice.

:::

:::note[Note]

- `repeat_tensor` copies the values into new storage. Writing to the result does not change the source.

:::

### repeat(dims, ...)

**Use case:** Repeat the whole tensor along dimensions with a short call that accepts a number, a table, or several numbers.

`repeat` tiles the tensor, like `tile` does. You can pass one number, a table of repeat counts, or several numbers as separate arguments. The counts line up with the last dimensions of the result. Missing leading counts are treated as `1`, and the tensor gets extra leading size-1 dimensions when you give more counts than its number of dimensions. The result has its own memory.

`repeat` is a reserved word in Luau. You cannot write `t:repeat(2)` or `t.repeat(2)`. Call the method with brackets and pass the tensor first: `t["repeat"](t, 2)`.

```text
t["repeat"](t, ...: number | {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = t["repeat"](t, 2, 1)
print(table.concat(out.shape, " ")) -- 4 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 1 2 3 4
```

:::warning[Gotchas]

- Each count must be a non-negative whole number. A bad count raises an error from `repeat_tensor`, for example `repeat_tensor: repeat 1 must be a non-negative integer, got -1`.
- Passing something other than numbers or a single table raises `repeat: dims must be numbers or a table of numbers`.

:::

:::note[Notes]

- `t["repeat"](t, 2)` repeats the last dimension only. For the 2-D tensor above, that call has shape `{ 2, 4 }`.
- `repeat_tensor` needs a table with exactly one count per dimension. `repeat` accepts a number, a table, or several numbers, and lines the counts up from the right.
- The result is a copy, not a view. Writing to the result does not change the source.
- The root form is `LewaTorch.tile(t, dims)` or `LewaTorch["repeat"](t, dims)`. See [Root tensor helpers](./namespaces-root-tensors.md).

:::

### repeat_interleave(repeats, dim)

**Use case:** Repeat each element along one dimension a number of times.

`repeat_interleave` repeats each entry along dimension `dim`. `repeats` is one positive integer, which repeats every element the same number of times, or a 1-D tensor with one count for each element along `dim`. `dim` defaults to the last dimension.

```text
t:repeat_interleave(repeats: Tensor | number | {number}, dim: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2 })
local out = t:repeat_interleave(2)
print(table.concat(out.shape, " ")) -- 4
print(table.concat(out:to_table(), " ")) -- 1 1 2 2
```

:::tip[Tips]

- With a 2-D tensor, pass `dim = 1` to repeat rows or `dim = 2` to repeat columns. Without `dim`, the last dimension is used.
- Use `repeat_tensor` to repeat the whole tensor as a block.

:::

:::warning[Gotcha]

- A number form of `repeats` must be a positive integer. A tensor form of `repeats` must have length equal to the size of `dim`, and each value must be a non-negative integer.

:::

:::note[Note]

- The result is a new tensor, not a view.

:::

## Take parts of a tensor

### narrow(dim, start, length)

**Use case:** Take a range of elements along one dimension.

`narrow` returns a view that keeps `length` elements starting at `start` along dimension `dim`. `start` is 1-based. The selected range must stay inside the dimension.

```text
t:narrow(dim: number, start: number, length: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 })
local out = t:narrow(1, 3, 4)
print(table.concat(out.shape, " ")) -- 4
print(table.concat(out:to_table(), " ")) -- 3 4 5 6
```

:::tip[Tip]

- Use `select` when you need one index and want to drop the dimension. Use `narrow` when you need a range and want to keep the dimension.

:::

:::warning[Gotchas]

- The result is a view. Writing to it changes the source tensor.
- `start` must be at least `1`. The method does not convert negative start values.
- `length` can be `0`, which gives an empty result. A range past the end of the dimension raises an error.

:::

### select(dim, index)

**Use case:** Take one index along a dimension and remove that dimension from the shape.

`select` picks position `index` along dimension `dim`. The picked dimension disappears from the result. For a 2-D tensor, `select(1, 2)` picks row `2` and gives a 1-D tensor.

```text
t:select(dim: number, index: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local row = t:select(1, 2)
print(table.concat(t.shape, " ")) -- 2 3
print(table.concat(row.shape, " ")) -- 3
print(table.concat(row:to_table(), " ")) -- 4 5 6
```

:::warning[Gotchas]

- The result is a view. Writing to it changes the source tensor.
- `index` must be from `1` to the size of `dim`.

:::

:::note[Notes]

- If the tensor is 1-D, selecting its only dimension gives a 0-D tensor with shape `{}`.
- `t[i]` uses `select` on dimension `1` internally, so `t[2]` and `t:select(1, 2)` give the same view.

:::

### chunk(chunks, dim)

**Use case:** Split a tensor into a chosen number of parts along one dimension.

`chunk` splits dimension `dim` into `chunks` parts that are as even as possible. It works by choosing a part size and calling `split`. `dim` defaults to `1`.

```text
t:chunk(chunks: number, dim: number?) -> {Tensor}
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 })
local parts = t:chunk(3, 1)
print(#parts) -- 3
print(table.concat(parts[1]:to_table(), " ")) -- 1 2 3 4
print(table.concat(parts[3]:to_table(), " ")) -- 9 10
```

:::tip[Tip]

- Use `split` when you want a fixed maximum part size instead of a fixed number of parts.

:::

:::warning[Gotchas]

- The parts are views that share memory with the source tensor.
- If `chunks` is larger than the size of `dim`, each part has size `1`, so you get fewer parts than `chunks`.

:::

:::note[Note]

- The parts can have different sizes. Earlier parts are larger, and the last part can be smaller.

:::

### split(size, dim)

**Use case:** Split a tensor into parts with at most `size` elements along one dimension.

`split` cuts dimension `dim` into pieces of `size` elements. The last piece can be smaller. `dim` defaults to `1`.

```text
t:split(size: number, dim: number?) -> {Tensor}
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 })
local parts = t:split(5, 1)
print(#parts) -- 2
print(table.concat(parts[2]:to_table(), " ")) -- 6 7 8 9 10
```

:::tip[Tips]

- `split` returns a table of tensors. Use `#parts` to count them and `parts[i]` to read one.
- Use `chunk` when you know the number of parts you want.

:::

:::warning[Gotchas]

- The parts are views that share memory with the source tensor.
- `size` must be a positive integer.

:::

## Join tensors

### cat(others, dim)

**Use case:** Join two or more tensors end to end along an existing dimension.

`cat` joins this tensor with every tensor in the `others` list along dimension `dim`. All tensors must have the same number of dimensions, the same dtype, and the same sizes on every dimension except `dim`.

```text
t:cat(others: {Tensor}, dim: number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 5, 6 } })
local out = a:cat({ b }, 1)
print(table.concat(out.shape, " ")) -- 3 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 5 6
```

:::warning[Gotchas]

- `dim` is required. Pass a number from `1` to `ndim`.
- Mixed dtypes raise an error. Cast inputs to one dtype first.
- If a size on a dimension other than `dim` does not match, `cat` raises a shape mismatch error.

:::

:::note[Notes]

- The result is a new tensor with its own copied storage.
- The root helper `LewaTorch.cat(tensors, dim)` does the same thing for a plain list of tensors.

:::

### stack(others, dim)

**Use case:** Join tensors of the same shape along a new dimension.

`stack` puts each input into the result along a new dimension at position `dim`. All inputs must have the same shape and dtype. For example, two tensors of shape `{ 2 }` stacked at `dim = 1` give shape `{ 2, 2 }`.

```text
t:stack(others: {Tensor}, dim: number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 3, 4 })
local out = a:stack({ b }, 1)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tips]

- `dim` can be from `1` to `ndim + 1`, where `ndim` is the number of dimensions of the inputs. Use `ndim + 1` to add the new dimension at the end.
- Use `cat` when you want to join along an existing dimension, and `stack` when you want a new dimension.

:::

:::note[Notes]

- The result is a new tensor with its own copied storage.
- The root helper `LewaTorch.stack(tensors, dim)` does the same thing for a plain list of tensors.

:::

## Reverse and reshape memory views

### flip(dims)

**Use case:** Reverse the order of elements along one or more dimensions.

`flip` reverses the elements along each dimension in `dims`. With no argument, it reverses every dimension. Negative dimension values work, and a negative value counts from the end. The result is a new tensor, not a view.

```text
t:flip(dims: {number}?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = t:flip({ 2 })
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 3 2 1 6 5 4
```

:::warning[Gotchas]

- A 0-D tensor raises an error.
- An empty `dims` table, such as `flip({})`, raises an error. Pass `nil` or omit the argument to flip every dimension.

:::

:::note[Notes]

- The result is a new tensor with copied values. It does not change the source tensor.
- `flip` copies the data, so it costs more than a view operation such as `narrow`.

:::

### fliplr()

**Use case:** Reverse the columns of a tensor that has at least two dimensions.

`fliplr` is a short form of `flip({ 2 })`. It reverses dimension `2`, which is the column dimension of a 2-D tensor.

```text
t:fliplr() -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = t:fliplr()
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 3 2 1 6 5 4
```

:::warning[Gotchas]

- The tensor must have at least 2 dimensions. A 1-D tensor raises an error.
- `fliplr` only reverses dimension `2`. For a tensor with 3 or more dimensions, use `flip` with the dimension you want.

:::

:::note[Note]

- The result is a new tensor, not a view.

:::

### flipud()

**Use case:** Reverse the rows of a tensor, which is the same as reversing dimension `1`.

`flipud` is a short form of `flip({ 1 })`. It reverses dimension `1`, which is the row dimension of a 2-D tensor.

```text
t:flipud() -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = t:flipud()
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 4 5 6 1 2 3
```

:::tip[Tip]

- Use `flip` when you need to reverse a dimension other than `1`.

:::

:::warning[Gotcha]

- The tensor must have at least 1 dimension.

:::

:::note[Note]

- The result is a new tensor, not a view.

:::

### as_strided(size, stride, storageOffset)

**Use case:** Build a custom view by stating the shape and the step size for each dimension by hand.

`as_strided` creates a view over the storage of this tensor with the shape `size` and the steps `stride`. Each stride is measured in elements. `storageOffset` is the starting element position from the start of the tensor's storage. When `storageOffset` is omitted, the view starts at the same place as the current tensor. The result does not track gradients.

```text
t:as_strided(size: {number}, stride: {number}, storageOffset: number?) -> Tensor
```

```lua
local base = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local view = base:as_strided({ 3 }, { 2 }, 0)
print(table.concat(view.shape, " ")) -- 3
print(table.concat(view:to_table(), " ")) -- 1 3 5
```

:::warning[Gotchas]

- `size` and `stride` must be tables of the same length. Entries in `size` must be non-negative integers, and entries in `stride` must be integers.
- A wrong stride can read the wrong numbers. The view must stay inside the tensor's storage, or `as_strided` raises an error.
- `storageOffset` is counted from the start of storage, not from the first element of this tensor. Do not assume that `0` means "this tensor's first element" for a tensor that has an offset.
- The result is a view and does not track gradients. Use it only when you know the memory layout well.

:::

## Combine the methods

This section is the place to combine shape methods. Each recipe uses several methods and says what each step does.

### Recipe: transpose a grid, then flatten it

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local grid = t:transpose(1, 2)  -- shape 3 2, not contiguous
local flat = grid:reshape({ 6 }) -- reshapes in logical order, so it copies
print(table.concat(flat.shape, " ")) -- 6
print(table.concat(flat:to_table(), " ")) -- 1 4 2 5 3 6
```

### Recipe: stack two rows into a batch, then split columns

```lua
local a = LewaTorch.tensor({ 1, 2, 3, 4 })
local b = LewaTorch.tensor({ 5, 6, 7, 8 })
local batch = a:stack({ b }, 1) -- 2 4
local parts = batch:split(2, 2) -- two tensors of shape 2 2
print(table.concat(batch.shape, " ")) -- 2 4
print(#parts, table.concat(parts[2].shape, " ")) -- 2 2 2
print(table.concat(parts[2]:to_table(), " ")) -- 3 4 7 8
```

### Recipe: add a batch dimension, stretch it, then reorder it

```lua
local row = LewaTorch.tensor({ 10, 20, 30 })
local batch = row:unsqueeze(1)          -- 1 3
local grid = batch:expand({ 2, 3 })     -- 2 3, shares storage
local p = grid:permute({ 2, 1 })        -- 3 2
print(table.concat(p.shape, " ")) -- 3 2
print(table.concat(p:to_table(), " ")) -- 10 10 20 20 30 30
```

### Recipe: cut a flat tensor into two halves and swap them

```lua
local a = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local head = a:narrow(1, 1, 3) -- 1 2 3
local tail = a:narrow(1, 4, 3) -- 4 5 6
local joined = tail:cat({ head }, 1)
print(table.concat(joined:to_table(), " ")) -- 4 5 6 1 2 3
```

### Recipe: tile a matrix, then flatten it

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local tiled = t:repeat_tensor({ 2, 1 }) -- 4 2
local flat = tiled:flatten()            -- 8
print(table.concat(tiled.shape, " ")) -- 4 2
print(table.concat(flat.shape, " ")) -- 8
print(table.concat(flat:to_table(), " ")) -- 1 2 3 4 1 2 3 4
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Reshape: numel mismatch` | The new shape does not hold the same number of elements. | Multiply the new sizes and compare with the old element count. Use one `-1` if you want LewaTorch to fill the size. |
| `Only one -1 allowed` | The shape list has two or more `-1` values. | Keep one `-1` at most. |
| `permute order length must equal ndim` or a duplicate error | The order list is too short, too long, or repeats a dimension. | List each dimension from `1` to `ndim` exactly once. |
| `transpose dim out of range` | A transpose dimension is `0` or larger than the rank. | Dimensions start at `1`. Negative values are not accepted by `transpose`; use `transpose_` if you need them. |
| `t() only for 2D` | You called `x:t()` on a tensor that is not 2-D. | Use `transpose(1, 2)` for 2-D tensors, or `permute` for higher ranks. |
| A write to a view changes the original tensor | `reshape`, `transpose`, `permute`, `expand`, `narrow`, `select`, `chunk`, and `split` can return views. | Call `:clone()` first if you need an independent copy. |
| The output of `fliplr` or `flipud` has an unexpected shape | `fliplr` reverses dimension `2` and `flipud` reverses dimension `1`. | Use `flip` with the dimension you want on tensors with 3 or more dimensions. |
| An expanded tensor gives strange values after a write | `expand` stretches a size-1 dimension with stride `0`, so many positions share one element. | Do not write to an expanded view. Clone it first. |

## Next steps

- [Tensors](./tensors.md): creation, dtypes, indexing, and fields.
- [Math methods](./tensors-math-basic.md): add, multiply, and other elementwise math.
- [Reductions and statistics](./tensors-reductions.md): sum, mean, max, and more.
- [Reference](./reference.md): the full method list and signatures.
