---
description: "Use the LewaTorch root tensor helpers for shapes, creation, dtypes, indexing, and small wrappers around Tensor methods."
---

# Root Tensor Helpers

A root helper is a function you call directly on `LewaTorch`, such as `LewaTorch.cat(tensors, 1)`. Some root helpers wrap an existing `Tensor` method and take the tensor as the first argument. Others do extra work, such as joining a Lua table of tensors or creating a tensor from a list of values.

This page explains each root helper for shapes, creation, data types, complex numbers, searching, sorting, integration, and indexing. Each helper has its own section, with a use case, an example, and tips.

Read [Tensors](./tensors.md) first if you do not know what a tensor, a shape, or a data type is.

:::info[Script setup]

Every example assumes this line at the top of your script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## How root helpers differ from Tensor methods

- A root helper takes the input tensor as the first argument: `LewaTorch.reshape(t, { 2, 3 })` does the same job as `t:reshape({ 2, 3 })`.
- Many root helpers accept a Lua table of tensors: `LewaTorch.cat({ a, b }, 1)`.
- Some root helpers have a default dimension, so you can omit it.
- A few root helpers only exist at the root, such as `LewaTorch.einsum`, `LewaTorch.bilinear`, `LewaTorch.meshgrid`, and `LewaTorch.view_as_real`.
- The root math helpers are on [Root math helpers](./namespaces-root-math.md). Root reductions are on [Root reductions](./namespaces-root-reductions.md).

## Shapes

### LewaTorch.cat(tensors, dim?)

**Use case:** Join several tensors end to end along one existing dimension, such as adding more rows to a table of numbers.

`cat` takes a table of tensors and returns one tensor. The tensors must have the same shape on every dimension except `dim`. The root form uses dimension `1` when you omit `dim`.

```text
LewaTorch.cat(tensors: {Tensor}, dim: number?) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 5, 6 } })
local out = LewaTorch.cat({ a, b }, 1)
print(table.concat(out.shape, " ")) -- 3 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 5 6
```

:::tip[Tip]

- The default dimension is `1`. Pass `dim` when you need another axis.

:::

:::warning[Gotcha]

- `tensors` must be a non-empty table of tensors. An empty table raises `cat: expected a non-empty table of Tensors`.

:::

### LewaTorch.concat(tensors, dim?)

**Use case:** Another name for `LewaTorch.cat`, useful when you copy a rule that says "concatenate".

`concat` is the same function as `cat`. It takes the same arguments and returns the same result.

```text
LewaTorch.concat(tensors: {Tensor}, dim: number?) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 } })
local b = LewaTorch.tensor({ { 3, 4 } })
local out = LewaTorch.concat({ a, b })
print(table.concat(out.shape, " ")) -- 2 2
```

:::note[Note]

- `concat` is an alias of `cat`. See `LewaTorch.cat` above for all rules.

:::

### LewaTorch.concatenate(tensors, dim?)

**Use case:** Another name for `LewaTorch.cat`.

`concatenate` is the same function as `cat`.

```text
LewaTorch.concatenate(tensors: {Tensor}, dim: number?) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 3, 4 })
local out = LewaTorch.concatenate({ a, b })
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::note[Note]

- `concatenate` is an alias of `cat`. See `LewaTorch.cat` above for all rules.

:::

### LewaTorch.stack(tensors, dim?)

**Use case:** Join tensors of the same shape along a new dimension, such as turning two rows into a two-row table.

`stack` adds one new dimension. The input tensors must all have the same shape. The root form uses dimension `1` when you omit `dim`.

```text
LewaTorch.stack(tensors: {Tensor}, dim: number?) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 3, 4 })
local out = LewaTorch.stack({ a, b })
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- `stack` needs a new axis. If you want to join along an axis that already exists, use `LewaTorch.cat`.

:::

### LewaTorch.vstack(tensors)

**Use case:** Stack tensors row by row, such as building a matrix from several rows.

`vstack` treats each 1-D input as a single row, then joins the rows along dimension `1`.

```text
LewaTorch.vstack(tensors: {Tensor}) -> Tensor
```

```lua
local r1 = LewaTorch.tensor({ 1, 2 })
local r2 = LewaTorch.tensor({ 3, 4 })
local out = LewaTorch.vstack({ r1, r2 })
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotcha]

- All inputs must have the same row length after that change.

:::

:::note[Note]

- Inputs with fewer than two dimensions get extra size-1 dimensions at the front first. A 1-D tensor of length 2 becomes shape `{ 1, 2 }`.

:::

### LewaTorch.row_stack(tensors)

**Use case:** Another name for `LewaTorch.vstack`.

`row_stack` is the same function as `vstack`.

```text
LewaTorch.row_stack(tensors: {Tensor}) -> Tensor
```

```lua
local r1 = LewaTorch.tensor({ 1, 2 })
local r2 = LewaTorch.tensor({ 3, 4 })
local out = LewaTorch.row_stack({ r1, r2 })
print(table.concat(out.shape, " ")) -- 2 2
```

:::note[Note]

- `row_stack` is an alias of `vstack`.

:::

### LewaTorch.hstack(tensors)

**Use case:** Join tensors side by side along columns.

`hstack` joins along dimension `2` for tensors with two or more dimensions. For 1-D tensors, it joins along dimension `1`, so the values line up end to end.

```text
LewaTorch.hstack(tensors: {Tensor}) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1 }, { 2 } })
local b = LewaTorch.tensor({ { 3 }, { 4 } })
local out = LewaTorch.hstack({ a, b })
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 3 2 4
```

:::warning[Gotchas]

- For 1-D inputs, `hstack` returns a longer 1-D tensor. It does not make rows.
- Inputs must agree on all dimensions except the join dimension.

:::

### LewaTorch.dstack(tensors)

**Use case:** Join tensors along a third (depth) dimension for image-like data.

`dstack` makes every input at least 3-D, then joins along dimension `3`.

```text
LewaTorch.dstack(tensors: {Tensor}) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 3, 4 })
local out = LewaTorch.dstack({ a, b })
print(table.concat(out.shape, " ")) -- 1 1 4
```

:::tip[Tip]

- Pass 3-D inputs when you want the result to keep your existing depth size.

:::

:::note[Note]

- A 1-D tensor of length 2 becomes shape `{ 1, 1, 2 }` before the join.

:::

### LewaTorch.column_stack(tensors)

**Use case:** Turn several 1-D tensors into columns of one 2-D matrix.

`column_stack` makes each 1-D input a column with shape `{ n, 1 }`, then joins them along dimension `2`.

```text
LewaTorch.column_stack(tensors: {Tensor}) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 3, 4 })
local out = LewaTorch.column_stack({ a, b })
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 3 2 4
```

:::warning[Gotcha]

- All inputs must have the same number of elements so their columns line up.

:::

:::note[Note]

- Values are stored row by row: row `1` holds the first value of each input.

:::

### LewaTorch.split(input, splitSize, dim?)

**Use case:** Cut one tensor into several pieces of a fixed size along one dimension.

`split` returns a table of tensors. A number `splitSize` gives pieces of at most that size; the last piece can be smaller. A table of sizes gives pieces with exactly those sizes. The dimension defaults to `1`.

```text
LewaTorch.split(input: Tensor, splitSize: number | {number}, dim: number?) -> {Tensor}
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5 })
local parts = LewaTorch.split(t, 2)
print(#parts) -- 3
print(table.concat(parts[1]:to_table(), " ")) -- 1 2
print(table.concat(parts[3]:to_table(), " ")) -- 5
```

:::warning[Gotchas]

- With a table of sizes, the sizes must add up to the dimension size, or the call raises `split: split sizes must sum to dimension size`.
- The pieces are views into the same storage. Writing through one piece changes the original tensor.

:::

### LewaTorch.chunk(input, chunks, dim?)

**Use case:** Ask for about `chunks` pieces along one dimension.

`chunk` asks for a target number of pieces. It computes the piece size as `ceil(size / chunks)`, then cuts the dimension into pieces of that size.

```text
LewaTorch.chunk(input: Tensor, chunks: number, dim: number?) -> {Tensor}
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local parts = LewaTorch.chunk(t, 3)
print(#parts) -- 3
print(table.concat(parts[2]:to_table(), " ")) -- 3 4
```

:::warning[Gotchas]

- The result can have fewer or more pieces than `chunks`. The piece size is rounded up with `ceil`, so only the piece size is exact.
- `chunks` must be a positive whole number.

:::

:::note[Note]

- The dimension defaults to `1`.

:::

### LewaTorch.tensor_split(input, indicesOrSections, dim?)

**Use case:** Split along a dimension at even positions or at exact cut points.

A number `indicesOrSections` asks for that many sections. A table of numbers gives cut points, where negative values count from the end. The dimension defaults to `1`.

```text
LewaTorch.tensor_split(input: Tensor, indicesOrSections: number | {number}, dim: number?) -> {Tensor}
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local parts = LewaTorch.tensor_split(t, 3)
print(#parts) -- 3
print(table.concat(parts[1]:to_table(), " ")) -- 1 2
```

:::note[Notes]

- A cut point of `0` or a point at the end creates no empty piece; empty pieces are dropped.
- Cut points outside the dimension are clamped to the valid range.

:::

### LewaTorch.hsplit(input, sections)

**Use case:** Split a tensor into sections along dimension `1`.

`hsplit` calls `tensor_split` with dimension `1`.

```text
LewaTorch.hsplit(input: Tensor, sections: number | {number}) -> {Tensor}
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3, 4 }, { 5, 6, 7, 8 } })
local parts = LewaTorch.hsplit(t, 2)
print(#parts) -- 2
print(table.concat(parts[1]:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotcha]

- This build passes dimension `1` to `tensor_split`, even though the name says `h`.

:::

### LewaTorch.vsplit(input, sections)

**Use case:** Split a tensor into sections along dimension `2`.

`vsplit` calls `tensor_split` with dimension `2`.

```text
LewaTorch.vsplit(input: Tensor, sections: number | {number}) -> {Tensor}
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3, 4 }, { 5, 6, 7, 8 } })
local parts = LewaTorch.vsplit(t, 2)
print(#parts) -- 2
print(table.concat(parts[1].shape, " ")) -- 2 2
```

:::warning[Gotchas]

- This build passes dimension `2` to `tensor_split`, even though the name says `v`.
- The tensor must have a second dimension.

:::

### LewaTorch.dsplit(input, sections)

**Use case:** Split a 3-D tensor into sections along dimension `3`.

`dsplit` calls `tensor_split` with dimension `3`.

```text
LewaTorch.dsplit(input: Tensor, sections: number | {number}) -> {Tensor}
```

```lua
local t = LewaTorch.tensor({
    { { 1, 2 }, { 3, 4 } },
    { { 5, 6 }, { 7, 8 } },
})
local parts = LewaTorch.dsplit(t, 2)
print(#parts) -- 2
print(table.concat(parts[2].shape, " ")) -- 2 2 1
```

:::warning[Gotcha]

- The input must have at least three dimensions.

:::

### LewaTorch.squeeze(input, dim?)

**Use case:** Remove size-1 dimensions that carry no extra values.

`squeeze` removes size-1 dimensions. With no `dim`, it removes every size-1 dimension.

```text
LewaTorch.squeeze(input: Tensor, dim: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { { 1 }, { 2 }, { 3 } } })
local out = LewaTorch.squeeze(t)
print(table.concat(t.shape, " ")) -- 1 3 1
print(table.concat(out.shape, " ")) -- 3
```

:::warning[Gotchas]

- A tensor whose dimensions are all size `1` does not become 0-D. The result keeps one dimension.
- Results are views when the layout allows. Writing through `out` can change `t`.

:::

### LewaTorch.unsqueeze(input, dim)

**Use case:** Add a size-1 dimension at a chosen position.

`unsqueeze` inserts a new dimension of size `1` at `dim`. Dimensions are 1-based.

```text
LewaTorch.unsqueeze(input: Tensor, dim: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = LewaTorch.unsqueeze(t, 1)
print(table.concat(out.shape, " ")) -- 1 3
```

:::tip[Tip]

- To add a dimension at the end, pass `t.ndim + 1`: `LewaTorch.unsqueeze(t, 2)` gives shape `{ 3, 1 }`.

:::

:::warning[Gotcha]

- `dim` must be in `1 .. ndim + 1`, or the call raises an error.

:::

### LewaTorch.reshape(input, ...)

**Use case:** Give a tensor a new shape without changing its values.

`reshape` accepts the new shape as one table or as separate numbers after the tensor.

```text
LewaTorch.reshape(input: Tensor, ...ShapeArg) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local out = LewaTorch.reshape(t, 2, 3)
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 5 6
```

:::warning[Gotcha]

- The total number of elements must stay the same.

:::

:::note[Note]

- A reshape returns a view when the storage order allows it, and a copy otherwise.

:::

### LewaTorch.view(input, ...)

**Use case:** Another name for `LewaTorch.reshape`.

`view` accepts the same arguments as `reshape` and returns the same result.

```text
LewaTorch.view(input: Tensor, ...ShapeArg) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.view(t, { 3, 2 })
print(table.concat(out.shape, " ")) -- 3 2
```

:::tip[Tip]

- In this build `view` is an alias of `reshape`. Call `LewaTorch.contiguous(t)` first if a reshape fails on a sliced or transposed tensor.

:::

### LewaTorch.flatten(input, startDim?, endDim?)

**Use case:** Merge a range of dimensions into one long dimension.

`flatten` merges dimensions `startDim` through `endDim` into one. The default is every dimension.

```text
LewaTorch.flatten(input: Tensor, startDim: number?, endDim: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.flatten(t)
print(table.concat(out.shape, " ")) -- 6
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 5 6
```

:::warning[Gotcha]

- Dimensions are 1-based and inclusive. Negative values count from the end of the shape.

:::

:::note[Note]

- A 0-D tensor becomes shape `{ 1 }`.

:::

### LewaTorch.ravel(input)

**Use case:** Turn any tensor into a flat 1-D tensor.

`ravel` flattens every dimension in row-major order.

```text
LewaTorch.ravel(input: Tensor) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = LewaTorch.ravel(t)
print(table.concat(out.shape, " ")) -- 4
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::note[Note]

- `ravel` is a shortcut for `LewaTorch.flatten(t)`.

:::

### LewaTorch.permute(input, ...)

**Use case:** Reorder dimensions so that one axis comes first, second, or last.

`permute` takes the new order as separate numbers or as one table. The order must list each dimension from `1` to `ndim` exactly once.

```text
LewaTorch.permute(input: Tensor, ...DimArg) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.permute(t, 2, 1)
print(table.concat(out.shape, " ")) -- 3 2
```

:::warning[Gotcha]

- The result is a view and shares storage with the input.

:::

:::note[Note]

- A table order and separate numbers are both accepted: `LewaTorch.permute(t, { 2, 1 })` works too.

:::

### LewaTorch.transpose(input, dim0, dim1)

**Use case:** Swap two dimensions, such as turning rows into columns.

`transpose` swaps dimensions `dim0` and `dim1`. Dimensions are 1-based.

```text
LewaTorch.transpose(input: Tensor, dim0: number, dim1: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.transpose(t, 1, 2)
print(table.concat(out.shape, " ")) -- 3 2
print(table.concat(out:to_table(), " ")) -- 1 4 2 5 3 6
```

:::tip[Tip]

- Call `LewaTorch.contiguous(out)` before an operation that needs a row-major layout.

:::

:::warning[Gotcha]

- The result is a view. Writing through `out` changes `t`.

:::

### LewaTorch.swapaxes(input, dim0, dim1)

**Use case:** Another name for `LewaTorch.transpose`.

`swapaxes` is the same function as `transpose`.

```text
LewaTorch.swapaxes(input: Tensor, dim0: number, dim1: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.swapaxes(t, 1, 2)
print(table.concat(out.shape, " ")) -- 3 2
```

:::note[Note]

- `swapaxes` is an alias of `transpose`.

:::

### LewaTorch.swapdims(input, dim0, dim1)

**Use case:** Another name for `LewaTorch.transpose`.

`swapdims` is the same function as `transpose`.

```text
LewaTorch.swapdims(input: Tensor, dim0: number, dim1: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.swapdims(t, 1, 2)
print(table.concat(out.shape, " ")) -- 3 2
```

:::note[Note]

- `swapdims` is an alias of `transpose`.

:::

### LewaTorch.movedim(input, source, destination)

**Use case:** Move one dimension, or several together, to a new position.

`movedim` moves the dimension at `source` to `destination`. Both values can be numbers or tables of numbers. When you move several dimensions, both tables must have the same length.

```text
LewaTorch.movedim(input: Tensor, source: number | {number}, destination: number | {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.movedim(t, 1, 2)
print(table.concat(out.shape, " ")) -- 3 2
```

:::note[Notes]

- `movedim` builds the new order and calls `permute`, so the result is a view.
- The other dimensions keep their relative order.

:::

### LewaTorch.moveaxis(input, source, destination)

**Use case:** Another name for `LewaTorch.movedim`.

`moveaxis` is the same function as `movedim`.

```text
LewaTorch.moveaxis(input: Tensor, source: number | {number}, destination: number | {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.moveaxis(t, 1, 2)
print(table.concat(out.shape, " ")) -- 3 2
```

:::note[Note]

- `moveaxis` is an alias of `movedim`.

:::

### LewaTorch.t(input)

**Use case:** Swap the two dimensions of a 2-D matrix.

`t` is the short transpose. For a 2-D tensor it swaps dimensions `1` and `2`. For a 1-D tensor it returns a copy.

```text
LewaTorch.t(input: Tensor) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.t(t)
print(table.concat(out.shape, " ")) -- 3 2
```

:::warning[Gotcha]

- For a 1-D input, the root form returns a `clone`, not a transpose error.

:::

### LewaTorch.expand_as(input, other)

**Use case:** Make `input` as large as `other` by repeating size-1 dimensions, without copying the values.

`expand_as` expands `input` to the shape of `other`. The expansion must follow the broadcast rules: each dimension either matches or `input` has size `1` there.

```text
LewaTorch.expand_as(input: Tensor, other: Tensor) -> Tensor
```

```lua
local row = LewaTorch.tensor({ 1, 2, 3 })
local other = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.expand_as(row, other)
print(table.concat(out.shape, " ")) -- 2 3
```

:::warning[Gotchas]

- The result is a view. Writing to `out` can change `row`.
- `other` is used only for its shape. Its values do not appear in the result.

:::

### LewaTorch.broadcast_to(input, ...)

**Use case:** Expand a small tensor to a target shape.

`broadcast_to` takes the target shape as separate numbers or as one table. Each dimension of `input` must match the target or be `1`.

```text
LewaTorch.broadcast_to(input: Tensor, ...ShapeArg) -> Tensor
```

```lua
local row = LewaTorch.tensor({ 1, 2, 3 })
local out = LewaTorch.broadcast_to(row, 2, 3)
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 1 2 3 1 2 3
```

:::warning[Gotchas]

- The result is an expanded view, not a copy. Use `LewaTorch.tile` when you need an independent tiled copy.
- A shape that cannot broadcast raises an error from `expand`.

:::

### LewaTorch.broadcast_shapes(...shapes)

**Use case:** Find the output shape that several shapes take when they are broadcast together, before you create any tensors.

Broadcasting lines shapes up from the right. Each pair of dimensions must match, or one of them must be `1`. `broadcast_shapes` applies that rule to shapes only and returns the common shape as a Lua table of numbers. You can pass shapes as separate tables, or pass one table that holds several shapes.

```text
LewaTorch.broadcast_shapes(...shapes) -> {number}
```

```lua
local shape = LewaTorch.broadcast_shapes({ 2, 1 }, { 1, 3 })
print(table.concat(shape, " ")) -- 2 3
print(LewaTorch.broadcast_shapes({ { 2, 1 }, { 1, 3 } })[2]) -- 3
```

:::warning[Gotchas]

- Each argument must be a shape table of whole numbers. A number in the shape slot raises `broadcast_shapes: shapes must be tables of numbers`.
- At least one shape is required. No arguments raise `broadcast_shapes: at least one shape is required`.
- Incompatible dimensions raise an error from the broadcast rule. For example, `2` and `3` cannot be paired.

:::

:::note[Note]

- The result is a plain Lua table, not a tensor.

:::

### LewaTorch.broadcast_tensors(...inputs)

**Use case:** Expand several tensors to one common shape so that they line up for an elementwise calculation.

`broadcast_tensors` finds the common broadcast shape of all inputs, then expands each input to that shape. It returns one tensor per input, in the same order. A dimension of size `1` repeats to fill the common shape.

```text
LewaTorch.broadcast_tensors(...inputs) -> ...Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ { 10 }, { 20 } })
local A, B = LewaTorch.broadcast_tensors(a, b)
print(table.concat(A.shape, " ")) -- 2 2
print(table.concat(B.shape, " ")) -- 2 2
print(table.concat(A:to_table(), " ")) -- 1 2 1 2
print(table.concat(B:to_table(), " ")) -- 10 10 20 20
```

:::warning[Gotchas]

- The result uses the same broadcast rules as `LewaTorch.broadcast_to`. Inputs that cannot line up raise an error.
- The expanded tensors share storage with the inputs when a dimension grows. Writing to an expanded tensor can change the input. Use a copy such as `LewaTorch.clone` when you need independent storage.
- No inputs raise `broadcast_tensors: at least one tensor is required`.

:::

### LewaTorch.tile(input, dims)

**Use case:** Repeat a whole tensor a number of times along each dimension.

`tile` returns a new tensor that repeats the input according to `dims`. A number repeats the last dimension. A table gives one repeat count per dimension. Missing leading counts are treated as `1`.

```text
LewaTorch.tile(input: Tensor, dims: number | {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2 })
local out = LewaTorch.tile(t, 2)
print(table.concat(out.shape, " ")) -- 4
print(table.concat(out:to_table(), " ")) -- 1 2 1 2
```

:::note[Notes]

- The result is a copy, not a view.
- `LewaTorch.tile(t, { 2, 1 })` repeats a 1-D tensor into two rows: shape `{ 2, 2 }`.

:::

### LewaTorch.repeat(input, dims)

**Use case:** Another name for `LewaTorch.tile`.

`repeat` is the same function as `tile`. `repeat` is a Lua keyword, so you cannot write `LewaTorch.repeat(...)` with a dot. Use bracket access: `LewaTorch["repeat"](t, 2)`.

```text
LewaTorch["repeat"](input: Tensor, dims: number | {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2 })
local out = LewaTorch["repeat"](t, 2)
print(table.concat(out:to_table(), " ")) -- 1 2 1 2
```

:::warning[Gotcha]

- Because `repeat` is a reserved word in Luau, `LewaTorch.repeat(t, 2)` is a syntax error. Use `LewaTorch["repeat"](t, 2)`.

:::

:::note[Note]

- `repeat` is an alias of `tile`. It is not the same as `repeat_interleave`, which repeats each element.

:::

### LewaTorch.rot90(input, k?, dims?)

**Use case:** Rotate a 2-D matrix by 90 degrees, a quarter turn at a time.

`rot90` rotates a 2-D tensor `k` quarter turns. `k` defaults to `1`. The direction is counterclockwise for each step.

```text
LewaTorch.rot90(input: Tensor, k: number?, dims: number | {number}?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = LewaTorch.rot90(t)
print(table.concat(out:to_table(), " ")) -- 2 4 1 3
```

:::warning[Gotchas]

- This build rotates only 2-D tensors. Another rank raises `rot90: this build rotates 2-D tensors only`.
- The `dims` argument is accepted but ignored in this build.

:::

:::note[Note]

- `k` is reduced modulo `4`, so negative turns and turns above `4` wrap around.

:::

### LewaTorch.flip(input, dims?)

**Use case:** Reverse the order of elements along one or more dimensions.

`flip` reverses the listed dimensions. With no `dims`, it reverses every dimension.

```text
LewaTorch.flip(input: Tensor, dims: DimArg?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.flip(t, { 2 })
print(table.concat(out:to_table(), " ")) -- 3 2 1 6 5 4
```

:::tip[Tip]

- Pass a table of dimensions, such as `{ 2 }`, or `nil` to flip every dimension.

:::

:::note[Note]

- The result is a new tensor with copied values. It does not change the input.

:::

### LewaTorch.fliplr(input)

**Use case:** Mirror a matrix left to right by reversing its columns.

`fliplr` reverses dimension `2`. The input must have at least two dimensions.

```text
LewaTorch.fliplr(input: Tensor) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.fliplr(t)
print(table.concat(out:to_table(), " ")) -- 3 2 1 6 5 4
```

:::warning[Gotcha]

- A 1-D input raises `fliplr: input must have at least 2 dimensions`.

:::

### LewaTorch.flipud(input)

**Use case:** Mirror a matrix top to bottom by reversing its rows.

`flipud` reverses dimension `1`. The input must have at least one dimension.

```text
LewaTorch.flipud(input: Tensor) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.flipud(t)
print(table.concat(out:to_table(), " ")) -- 4 5 6 1 2 3
```

:::note[Note]

- For a 1-D tensor, `flipud` is the same as reversing the whole vector.

:::

### LewaTorch.roll(input, shifts, dims?)

**Use case:** Shift values along a dimension and wrap the values that fall off the end to the front.

`roll` moves elements by `shifts` positions. With `dims`, it shifts along each listed dimension. With no `dims`, it shifts the flat order of all elements.

```text
LewaTorch.roll(input: Tensor, shifts: DimArg, dims: DimArg?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4 })
local out = LewaTorch.roll(t, 1)
print(table.concat(out:to_table(), " ")) -- 4 1 2 3
```

:::warning[Gotcha]

- When you pass tables for both `shifts` and `dims`, give them the same length. A single shift in a table applies to every listed dimension.

:::

:::note[Note]

- The result is a copy, not a view.

:::

### LewaTorch.narrow(input, dim, start, length)

**Use case:** Take a window of fixed length from one dimension without copying the data.

`narrow` starts at 1-based position `start` and takes `length` elements along `dim`. The window must stay inside the dimension.

```text
LewaTorch.narrow(input: Tensor, dim: number, start: number, length: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5 })
local out = LewaTorch.narrow(t, 1, 2, 3)
print(table.concat(out.shape, " ")) -- 3
print(table.concat(out:to_table(), " ")) -- 2 3 4
```

:::warning[Gotchas]

- `start` must be an integer of at least `1`, and `length` must be a non-negative integer.
- `start + length - 1` must not pass the end of the dimension, or the call raises `narrow out of bounds`.
- The result is a view. Writing to `out` changes `t`.

:::

### LewaTorch.select(input, dim, index)

**Use case:** Pick one slice along a dimension and remove that dimension.

`select` returns the slice at 1-based `index` along `dim`. The selected dimension disappears from the result shape.

```text
LewaTorch.select(input: Tensor, dim: number, index: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local out = LewaTorch.select(t, 1, 2)
print(table.concat(out.shape, " ")) -- 3
print(table.concat(out:to_table(), " ")) -- 4 5 6
```

:::warning[Gotchas]

- `dim` must be a valid dimension and `index` must be inside that dimension, or the call raises an error.
- The result is a view. Writing to it changes the input.

:::

:::note[Note]

- Selecting the only dimension of a 1-D tensor gives a 0-D tensor with shape `{}`.

:::

### LewaTorch.diagonal(input, offset?, dim1?, dim2?)

**Use case:** Read the diagonal entries of a 2-D matrix.

`diagonal` returns the diagonal of a 2-D input. `offset` moves the diagonal: `0` is the main diagonal, positive values move up, and negative values move down.

```text
LewaTorch.diagonal(input: Tensor, offset: number?, dim1: number?, dim2: number?) -> Tensor
```

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = LewaTorch.diagonal(m)
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 1 4
```

:::warning[Gotchas]

- This build accepts only 1-D and 2-D inputs. It ignores `dim1` and `dim2`.
- For a 1-D input, the call goes to `diag` and builds a diagonal matrix instead of reading one.

:::

### LewaTorch.diag(input, diagonal?)

**Use case:** Make a diagonal matrix from a vector, or read the diagonal of a matrix.

For a 1-D input, `diag` builds a square matrix with the input on the chosen diagonal. For a 2-D input, `diag` returns the diagonal as a 1-D tensor. `diagonal` defaults to `0`.

```text
LewaTorch.diag(input: Tensor, diagonal: number?) -> Tensor
```

```lua
local v = LewaTorch.tensor({ 1, 2 })
local out = LewaTorch.diag(v)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 0 0 2
```

:::tip[Tip]

- For a 2-D input, use `offset` intent with `LewaTorch.diagonal` when you want the diagonal only.

:::

:::note[Note]

- A positive `diagonal` puts the values above the main diagonal; a negative value puts them below it.

:::

### LewaTorch.diag_embed(input, offset?)

**Use case:** Always build a matrix from a vector, even when you want the values on an off-diagonal.

`diag_embed` places the elements of `input` (read in order) on the chosen diagonal of a new square matrix. The matrix side length is the number of values plus the absolute offset.

```text
LewaTorch.diag_embed(input: Tensor, offset: number?) -> Tensor
```

```lua
local v = LewaTorch.tensor({ 1, 2 })
local out = LewaTorch.diag_embed(v, 1)
print(table.concat(out.shape, " ")) -- 3 3
print(table.concat(out:to_table(), " ")) -- 0 1 0 0 0 2 0 0 0
```

:::note[Notes]

- `offset` defaults to `0`.
- The output dtype matches the input dtype.

:::

### LewaTorch.diagflat(input, offset?)

**Use case:** Turn any tensor into a square matrix with its values on one diagonal, such as building a diagonal scaling matrix from a list.

`diagflat` reads every element of `input` in row-major order, then places the values one by one on the chosen diagonal of a new zero-filled square matrix. The side length is the number of values plus the absolute offset. Unlike `diag`, it always builds a matrix, even when the input has two or more dimensions.

```text
LewaTorch.diagflat(input: Tensor, offset: number?) -> Tensor
```

```lua
local v = LewaTorch.tensor({ 1, 2, 3 })
local out = LewaTorch.diagflat(v)
print(table.concat(out.shape, " ")) -- 3 3
print(table.concat(out:to_table(), " ")) -- 1 0 0 0 2 0 0 0 3
```

:::warning[Gotchas]

- A non-integer offset raises `diagflat: offset must be an integer`.
- A 2-D input is flattened first. Its rows do not each get a diagonal.

:::

:::note[Notes]

- `offset` defaults to `0` (the main diagonal). A positive offset moves the values above the main diagonal, and a negative offset moves them below it.
- The output uses the input dtype.

:::

### LewaTorch.unflatten(input, dim, sizes)

**Use case:** Split one dimension into several smaller dimensions, such as turning a length-6 vector into a 2-by-3 grid.

`unflatten` replaces dimension `dim` with the dimensions in `sizes`. With a table, the product of the sizes must equal the size of that dimension. With one number, the dimension becomes `{ size // sizes, sizes }`.

```text
LewaTorch.unflatten(input: Tensor, dim: number, sizes: number | {number}) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local out = LewaTorch.unflatten(t, 1, { 2, 3 })
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 5 6
```

:::warning[Gotchas]

- A table whose sizes do not multiply to the dimension size raises `unflatten: sizes product ... does not match dim size ...`.
- A single number must divide the dimension size evenly. For example, `LewaTorch.unflatten(t, 1, 2)` gives shape `{ 3, 2 }`.

:::

### LewaTorch.atleast_1d(...)

**Use case:** Make sure a tensor has at least one dimension before code expects a vector.

`atleast_1d` adds leading size-1 dimensions until the tensor has at least one dimension. With one argument it returns one tensor. With several arguments it returns several tensors in order.

```text
LewaTorch.atleast_1d(...Tensor) -> Tensor | ...
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = LewaTorch.atleast_1d(t)
print(table.concat(out.shape, " ")) -- 3
```

:::tip[Tip]

- With more than one input, assign one variable per input: `local a, b = LewaTorch.atleast_1d(x, y)`. The results are separate values, not a table.

:::

:::note[Note]

- A tensor that already has enough dimensions comes back unchanged.

:::

### LewaTorch.atleast_2d(...)

**Use case:** Give a vector a row dimension so matrix code can use it.

`atleast_2d` adds leading size-1 dimensions until the tensor has at least two dimensions.

```text
LewaTorch.atleast_2d(...Tensor) -> Tensor | ...
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = LewaTorch.atleast_2d(t)
print(table.concat(out.shape, " ")) -- 1 3
```

:::warning[Gotcha]

- A 1-D tensor of length 3 becomes shape `{ 1, 3 }`, not `{ 3, 1 }`.

:::

:::note[Note]

- With several inputs, the call returns several values, one per input.

:::

### LewaTorch.atleast_3d(...)

**Use case:** Give data the three dimensions that 3-D operations expect.

`atleast_3d` adds leading size-1 dimensions until the tensor has at least three dimensions.

```text
LewaTorch.atleast_3d(...Tensor) -> Tensor | ...
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = LewaTorch.atleast_3d(t)
print(table.concat(out.shape, " ")) -- 1 2 2
```

:::note[Notes]

- A 1-D tensor of length 3 becomes shape `{ 1, 1, 3 }`.
- With several inputs, the call returns several values, one per input.

:::

### LewaTorch.unbind(input, dim?)

**Use case:** Take a tensor apart into a Lua table of slices along one dimension.

`unbind` returns a table with one tensor per index along `dim`. The dimension defaults to `1`. Each piece is the result of `select` on that index.

```text
LewaTorch.unbind(input: Tensor, dim: number?) -> {Tensor}
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local parts = LewaTorch.unbind(t, 2)
print(#parts) -- 2
print(table.concat(parts[1]:to_table(), " ")) -- 1 3
```

:::tip[Tip]

- Use `LewaTorch.cat(parts, dim)` to put the pieces back together.

:::

:::warning[Gotcha]

- The pieces are views of the input. Writing through one changes `t`.

:::

### LewaTorch.tril(input, diagonal?)

**Use case:** Keep only the lower-left triangle of a matrix and set the rest to zero.

`tril` keeps entries on and below the diagonal selected by `diagonal`, and sets the other entries to `0`. `diagonal` defaults to `0` (the main diagonal).

```text
LewaTorch.tril(input: Tensor, diagonal: number?) -> Tensor
```

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = LewaTorch.tril(m)
print(table.concat(out:to_table(), " ")) -- 1 0 3 4
```

:::note[Notes]

- A positive `diagonal` keeps one more diagonal above the main diagonal.
- The result is a new tensor. The input is not changed.

:::

### LewaTorch.triu(input, diagonal?)

**Use case:** Keep only the upper-right triangle of a matrix and set the rest to zero.

`triu` keeps entries on and above the diagonal selected by `diagonal`, and sets the other entries to `0`. `diagonal` defaults to `0`.

```text
LewaTorch.triu(input: Tensor, diagonal: number?) -> Tensor
```

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = LewaTorch.triu(m)
print(table.concat(out:to_table(), " ")) -- 1 2 0 4
```

:::note[Notes]

- A negative `diagonal` keeps one more diagonal below the main diagonal.
- The result is a new tensor.

:::

### LewaTorch.meshgrid(...)

**Use case:** Make coordinate grids from one list per axis, such as the rows and columns of a table of positions.

`meshgrid` takes one 1-D tensor per axis and returns the same number of tensors. Each output has the common grid shape, and its values repeat the matching input along its own axis. Pass `"ij"` (the default) for matrix-style order, or `"xy"` to swap the first two axes for image-style plotting. The mode goes at the end as a string or as a table `{ indexing = "xy" }`.

```text
LewaTorch.meshgrid(...inputs, indexing?: string | { indexing: string }) -> ...Tensor
```

```lua
local rows = LewaTorch.tensor({ 1, 2 })
local cols = LewaTorch.tensor({ 10, 20, 30 })
local R, C = LewaTorch.meshgrid(rows, cols)
print(table.concat(R.shape, " ")) -- 2 3
print(table.concat(R:to_table(), " ")) -- 1 1 1 2 2 2
print(table.concat(C:to_table(), " ")) -- 10 20 30 10 20 30
```

:::warning[Gotchas]

- Each input must be 0-D or 1-D. Higher ranks raise `meshgrid: inputs must be 0-D or 1-D tensors`.
- `indexing` must be `"ij"` or `"xy"`. `"xy"` needs at least two inputs, or it raises `meshgrid: indexing='xy' needs at least two tensors`.
- With no inputs, the call raises `meshgrid: at least one tensor is required`.

:::

:::note[Note]

- The outputs use the promoted dtype of all inputs. Every output has the full grid shape, not the length of its own input.

:::

### LewaTorch.cartesian_prod(...)

**Use case:** Build every combination of one value from each input list, such as all pairs of a row list and a column list.

`cartesian_prod` flattens each input and returns a 2-D tensor with one row per combination. The rows list the combinations in row-major order, and each row has one value from each input in argument order. With `n` inputs and `T` total combinations, the shape is `{ T, n }`.

```text
LewaTorch.cartesian_prod(...inputs) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 3, 4 })
local out = LewaTorch.cartesian_prod(a, b)
print(table.concat(out.shape, " ")) -- 4 2
print(table.concat(out:to_table(), " ")) -- 1 3 1 4 2 3 2 4
```

:::warning[Gotcha]

- No inputs raise `cartesian_prod: at least one tensor is required`.

:::

:::note[Notes]

- Each input is read as a flat list of values, whatever its shape.
- The output dtype is the promoted dtype of the inputs.

:::

### LewaTorch.block_diag(...)

**Use case:** Join several small matrices into one large matrix along the main diagonal, with zeros everywhere else.

`block_diag` places each input in its own block on the main diagonal of a new zero-filled matrix. A 1-D input becomes one row, a 0-D input becomes a 1-by-1 block, and a 2-D input keeps its shape. You can pass the tensors as separate arguments or as one table of tensors.

```text
LewaTorch.block_diag(...inputs) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 3 })
local out = LewaTorch.block_diag(a, b)
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 1 2 0 0 0 3
```

:::warning[Gotchas]

- Inputs with three or more dimensions raise `block_diag: tensors must be 0-D, 1-D or 2-D`.
- No inputs raise `block_diag: at least one tensor is required`.
- A 1-D input is a single row, not a column. Shape `{ 2 }` adds `1` row and `2` columns.

:::

:::note[Note]

- The output dtype is the promoted dtype of the inputs.

:::

## Creation, dtypes, and checks

### LewaTorch.empty(...)

**Use case:** Create a tensor of a given shape that starts at zero.

`empty` accepts a shape table, or separate dimension numbers, and an optional dtype or options table. In this build the new tensor is filled with zeros.

```text
LewaTorch.empty(shape: Shape | ...number, opts?: DTypeSpec | TensorOptions) -> Tensor
```

```lua
local t = LewaTorch.empty({ 2, 2 })
print(table.concat(t.shape, " ")) -- 2 2
print(table.concat(t:to_table(), " ")) -- 0 0 0 0
```

:::tip[Tip]

- Pass a dtype as the last argument or as `{ dtype = "float64" }`.

:::

:::warning[Gotcha]

- The result is all zeros. It is not uninitialized memory.

:::

:::note[Note]

- Both `LewaTorch.empty({ 2, 2 })` and `LewaTorch.empty(2, 2)` work.

:::

### LewaTorch.empty_like(input, opts?)

**Use case:** Make a zero-filled tensor with the same shape and dtype as another tensor.

`empty_like` creates a new tensor shaped like `input`. Its values are zeros. The dtype is `input.dtype` unless you pass another one.

```text
LewaTorch.empty_like(input: Tensor, opts: TensorOptions?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = LewaTorch.empty_like(t)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 0 0 0 0
```

:::note[Notes]

- In this build `empty_like` and `zeros_like` are the same function.
- The options table accepts `dtype` and `requires_grad = true`.

:::

### LewaTorch.zeros_like(input, opts?)

**Use case:** Make a zero tensor with the same shape and dtype as another tensor.

`zeros_like` creates a new tensor shaped like `input`, filled with `0`.

```text
LewaTorch.zeros_like(input: Tensor, opts: TensorOptions?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = LewaTorch.zeros_like(t)
print(table.concat(out:to_table(), " ")) -- 0 0 0
```

:::note[Notes]

- In this build `zeros_like` is the same function as `empty_like`.
- `out.dtype` equals `input.dtype` unless you pass another dtype in `opts`.

:::

### LewaTorch.ones_like(input, opts?)

**Use case:** Make a tensor of ones with the same shape and dtype as another tensor.

`ones_like` creates a new tensor shaped like `input`, filled with `1`.

```text
LewaTorch.ones_like(input: Tensor, opts: TensorOptions?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = LewaTorch.ones_like(t)
print(table.concat(out:to_table(), " ")) -- 1 1 1
```

:::note[Note]

- The output dtype matches `input.dtype` unless you pass another dtype in `opts`.

:::

### LewaTorch.full_like(input, fill_value, opts?)

**Use case:** Make a tensor with the same shape as another tensor, filled with your chosen number.

`full_like` creates a new tensor shaped like `input`, with every element equal to `fill_value`.

```text
LewaTorch.full_like(input: Tensor, fill_value: number, opts: TensorOptions?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2 })
local out = LewaTorch.full_like(t, 5)
print(table.concat(out:to_table(), " ")) -- 5 5
```

:::warning[Gotcha]

- `fill_value` must be a number.

:::

:::note[Note]

- The output dtype matches `input.dtype` unless you pass another dtype in `opts`.

:::

### LewaTorch.empty_strided(shape, strides, opts?)

**Use case:** Ask for a new zero tensor with an explicit shape.

`empty_strided` accepts a shape table, a strides table, and optional options. In this build the strides table is not used.

```text
LewaTorch.empty_strided(shape: {number}, strides: {number}, opts: TensorOptions?) -> Tensor
```

```lua
local t = LewaTorch.empty_strided({ 2, 3 }, { 3, 1 })
print(table.concat(t.shape, " ")) -- 2 3
print(table.concat(t:to_table(), " ")) -- 0 0 0 0 0 0
```

:::warning[Gotchas]

- `shape` must be a table, or the call raises `empty_strided: shape must be a table`.
- This build ignores `strides`. Use `LewaTorch.as_strided` when you need a custom strided view.

:::

### LewaTorch.rand_like(input, opts?)

**Use case:** Make a tensor of random numbers between `0` and `1` with the same shape as another tensor.

`rand_like` creates a tensor shaped like `input`. Each value is drawn from `[0, 1)` with the random generator.

```text
LewaTorch.rand_like(input: Tensor, opts: TensorOptions?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2 })
local out = LewaTorch.rand_like(t)
print(table.concat(out.shape, " ")) -- 2
```

:::tip[Tips]

- Do not print exact random values in tests. Check the shape, or check that each value is `>= 0` and `< 1`.
- Seed first with `LewaTorch.seed(n)` when you need repeatable random values.

:::

:::note[Note]

- The output dtype matches `input.dtype` unless you pass another dtype in `opts`.

:::

### LewaTorch.randn_like(input, opts?)

**Use case:** Make a tensor of normal-distributed random numbers with the same shape as another tensor.

`randn_like` creates a tensor shaped like `input`. Each value comes from a normal distribution with mean `0` and standard deviation `1`.

```text
LewaTorch.randn_like(input: Tensor, opts: TensorOptions?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = LewaTorch.randn_like(t)
print(table.concat(out.shape, " ")) -- 3
```

:::tip[Tip]

- Seed first with `LewaTorch.seed(n)` when you need repeatable random values.

:::

:::note[Note]

- Values can be negative, zero, or positive.

:::

### LewaTorch.randint_like(input, low?, high?, opts?)

**Use case:** Make a tensor of random whole numbers with the same shape as another tensor.

`randint_like` creates a tensor shaped like `input`. Values are whole numbers from `low` up to `high - 1`. With one number, that number is `high` and `low` is `0`. With no numbers, the range is `0 .. 0` (value `0`).

```text
LewaTorch.randint_like(input: Tensor, low?: number, high?: number, opts?: TensorOptions) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3, 4 })
local out = LewaTorch.randint_like(t, 1, 5, { dtype = "int64" })
print(table.concat(out.shape, " ")) -- 4
print(out.dtype) -- LewaTorch.DType.Int64
```

:::tip[Tip]

- The default dtype is `input.dtype`. Pass `{ dtype = "int64" }` for whole-number tensors.

:::

:::warning[Gotchas]

- `high` is not included. `(1, 5)` gives values `1`, `2`, `3`, or `4`.
- When you pass an options table, pass all four arguments: `randint_like(t, 1, 5, opts)`. Otherwise the table lands in the `high` slot.

:::

### LewaTorch.as_tensor(data, dtype?, device?)

**Use case:** Turn a Lua number, table, or existing tensor into a tensor.

`as_tensor` converts `data` to a tensor. If `data` is already a tensor with the same dtype, you get the same tensor back. If you pass a different dtype, the tensor is cast.

```text
LewaTorch.as_tensor(data: TensorData, dtype: DTypeSpec?, device: DeviceSpec?) -> Tensor
```

```lua
local t = LewaTorch.as_tensor({ 1, 2 })
print(table.concat(t:to_table(), " ")) -- 1 2
print(t.dtype) -- LewaTorch.DType.Float32
```

:::warning[Gotcha]

- When `data` is a tensor and the dtype matches, the function returns the same object, not a copy. Call `clone` if you need an independent tensor.

:::

:::note[Notes]

- The default dtype is `Float32`.
- `device` is accepted for API compatibility. Computation still runs on the CPU in Luau.

:::

### LewaTorch.asarray(data, dtype?, device?)

**Use case:** Another name for `LewaTorch.as_tensor`.

`asarray` is the same function as `as_tensor`.

```text
LewaTorch.asarray(data: TensorData, dtype: DTypeSpec?, device: DeviceSpec?) -> Tensor
```

```lua
local t = LewaTorch.asarray({ 1, 2 }, "int32")
print(table.concat(t:to_table(), " ")) -- 1 2
```

:::note[Note]

- `asarray` is an alias of `as_tensor`.

:::

### LewaTorch.from_numpy(data, dtype?, device?)

**Use case:** Another name for `LewaTorch.as_tensor`, kept for code that uses that name.

`from_numpy` is the same function as `as_tensor`. It reads Luau tables and numbers, not files.

```text
LewaTorch.from_numpy(data: TensorData, dtype: DTypeSpec?, device: DeviceSpec?) -> Tensor
```

```lua
local t = LewaTorch.from_numpy({ { 1, 2 }, { 3, 4 } })
print(table.concat(t.shape, " ")) -- 2 2
```

:::note[Note]

- `from_numpy` is an alias of `as_tensor`.

:::

### LewaTorch.scalar_tensor(value, opts?)

**Use case:** Make a 0-D tensor that holds one value.

`scalar_tensor` returns a 0-D tensor. Its shape is `{}` and it holds one element.

```text
LewaTorch.scalar_tensor(value: number | boolean | Tensor, opts: TensorOptions?) -> Tensor
```

```lua
local s = LewaTorch.scalar_tensor(5)
print(s.numel, s.ndim) -- 1 0
print(s:item()) -- 5
```

:::tip[Tip]

- A 0-D tensor has no dimensions. Use `LewaTorch.atleast_1d` or `LewaTorch.reshape(s, { 1 })` when an operation needs a rank.

:::

:::note[Note]

- The default dtype is `Float32`, even for a plain number.

:::

### LewaTorch.logspace(start, stop, steps, base?, dtype?)

**Use case:** Create values that grow by a constant factor, such as `1`, `10`, `100`.

`logspace` returns `steps` values evenly spaced in the exponent from `start` to `stop`. The base defaults to `10`. Both ends are included.

```text
LewaTorch.logspace(start: number, stop: number, steps: number, base: number?, dtype: DTypeSpec?) -> Tensor
```

```lua
local out = LewaTorch.logspace(0, 2, 3)
print(table.concat(out:to_table(), " ")) -- 1 10 100
```

:::warning[Gotcha]

- `steps` must be at least `1`, or the call raises `logspace: steps must be >= 1`.

:::

:::note[Notes]

- With `steps = 1`, the result is `base ^ start`.
- The default dtype is `Float32`.

:::

### LewaTorch.range(start, stop?, step?, dtype?)

**Use case:** Create a 1-D tensor of evenly spaced numbers with a start, an exclusive stop, and a step.

`range` works like a Lua counting loop. It starts at `start`, adds `step`, and stops before `stop`. With one argument, it counts from `0` up to that value.

```text
LewaTorch.range(start: number, stop: number?, step: number?, dtype: DTypeSpec?) -> Tensor
```

```lua
local out = LewaTorch.range(1, 6, 2)
print(table.concat(out:to_table(), " ")) -- 1 3 5
```

:::tip[Tip]

- `range` returns a new tensor of the default dtype `Float32`. Pass a dtype as the fourth argument if needed.

:::

:::warning[Gotchas]

- The stop value is not included. `LewaTorch.range(4)` returns `0 1 2 3`.
- A `step` of `0` raises `range: step must be non-zero`.

:::

### LewaTorch.clone(input)

**Use case:** Make an independent copy of a tensor.

`clone` copies the tensor and its values. The copy has its own storage.

```text
LewaTorch.clone(input: Tensor) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = LewaTorch.clone(t)
print(table.concat(out:to_table(), " ")) -- 1 2 3
```

:::note[Notes]

- In-place changes to the copy do not change the original tensor.
- The copy keeps the autograd link to the original when the input needs gradients.

:::

### LewaTorch.contiguous(input)

**Use case:** Make sure a tensor has a simple row-major layout before an operation that needs it.

`contiguous` returns the tensor itself when it is already contiguous. Otherwise it returns a contiguous copy.

```text
LewaTorch.contiguous(input: Tensor) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = LewaTorch.contiguous(t)
print(table.concat(out.shape, " ")) -- 2 2
```

:::tip[Tip]

- A transposed or sliced tensor is often not contiguous. Call `contiguous` before `reshape` or a raw buffer read.

:::

:::note[Note]

- Values do not change. Only the storage layout can change.

:::

### LewaTorch.detach(input)

**Use case:** Stop gradient tracking for a tensor while keeping its values.

`detach` returns a new tensor that shares storage with the input but has no autograd history. The result cannot require gradients.

```text
LewaTorch.detach(input: Tensor) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local out = LewaTorch.detach(t)
print(out.requires_grad) -- false
print(t.requires_grad) -- true
```

:::tip[Tip]

- Use `clone` when you need both independent storage and no gradients.

:::

:::warning[Gotcha]

- The result shares storage with `input`. An in-place change through one can change the other.

:::

### LewaTorch.numel(input)

**Use case:** Count the total number of elements in a tensor.

`numel` returns the product of all dimension sizes.

```text
LewaTorch.numel(input: Tensor) -> number
```

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
print(LewaTorch.numel(t)) -- 4
```

:::note[Notes]

- `LewaTorch.numel(t)` is the same value as the field `t.numel`.
- A 0-D tensor has one element.

:::

### LewaTorch.is_nonzero(input)

**Use case:** Check whether the single value in a one-element tensor is not zero.

`is_nonzero` reads the only element and returns `true` when it is not `0`.

```text
LewaTorch.is_nonzero(input: Tensor) -> boolean
```

```lua
local a = LewaTorch.tensor({ 3 })
local b = LewaTorch.tensor({ 0 })
print(LewaTorch.is_nonzero(a)) -- true
print(LewaTorch.is_nonzero(b)) -- false
```

:::warning[Gotchas]

- The tensor must have exactly one element. More than one element raises `is_nonzero: expected a single-element tensor`.
- `NaN` counts as nonzero, because `NaN ~= 0` is true.

:::

### LewaTorch.is_tensor(value)

**Use case:** Test whether a Lua value is a LewaTorch tensor.

`is_tensor` returns `true` only for tensor objects. Other values return `false`.

```text
LewaTorch.is_tensor(value: any) -> boolean
```

```lua
local t = LewaTorch.tensor({ 1 })
print(LewaTorch.is_tensor(t)) -- true
print(LewaTorch.is_tensor({ 1 })) -- false
```

:::note[Note]

- A plain table is not a tensor. Numbers, strings, and booleans also return `false`.

:::

For `isnan`, `isinf`, and `isfinite`, use the [Root math helpers](./namespaces-root-math.md) page. Those checks live there.

### LewaTorch.result_type(a, b)

**Use case:** Ask which dtype a calculation between two values would use.

`result_type` takes two operands (tensors, dtype names, or numbers) and returns the dtype that the promotion rules pick.

```text
LewaTorch.result_type(a: Tensor | DTypeSpec | number, b: Tensor | DTypeSpec | number) -> DType
```

```lua
print(LewaTorch.result_type("float32", "float64")) -- LewaTorch.DType.Float64
```

:::tip[Tip]

- A plain number is treated as `Float32`. Pass a tensor or a dtype name to choose another type.

:::

:::warning[Gotcha]

- The current source reads exactly two operands, even though the type stub marks the list as open-ended.

:::

### LewaTorch.promote_types(a, b)

**Use case:** Find a common dtype for two tensors before a binary operation.

`promote_types` takes two dtype names and returns the dtype that both can safely convert to.

```text
LewaTorch.promote_types(a: DTypeSpec, b: DTypeSpec) -> DType
```

```lua
print(LewaTorch.promote_types("float32", "float64")) -- LewaTorch.DType.Float64
```

:::warning[Gotcha]

- Both arguments must be dtype names or dtype enum values. A tensor is not accepted here; use `result_type` for tensors.

:::

### LewaTorch.can_cast(from, to, casting?)

**Use case:** Check whether a value can be cast from one dtype to another without losing information in the allowed direction.

`can_cast` returns `true` when a cast from `from` to `to` is allowed.

```text
LewaTorch.can_cast(from: Tensor | DTypeSpec | number, to: Tensor | DTypeSpec | number, casting: string?) -> boolean
```

```lua
print(LewaTorch.can_cast("int8", "int32")) -- true
print(LewaTorch.can_cast("float32", "int32")) -- false
```

:::warning[Gotchas]

- A cast to a floating type is always allowed. A cast from floating to a non-floating type is never allowed.
- Same signedness is allowed when the target is at least as wide. Unsigned to signed needs a wider target.
- The `casting` argument is accepted but ignored in this build.

:::

### LewaTorch.is_floating_point(input)

**Use case:** Test whether a tensor holds floating-point numbers.

`is_floating_point` checks the tensor dtype.

```text
LewaTorch.is_floating_point(input: Tensor) -> boolean
```

```lua
local f = LewaTorch.tensor({ 1 })
local i = LewaTorch.tensor({ 1 }, { 1 }, nil, "int32")
print(LewaTorch.is_floating_point(f)) -- true
print(LewaTorch.is_floating_point(i)) -- false
```

:::note[Note]

- `Float16`, `BFloat16`, `Float32`, and `Float64` return `true`. Integer and `Bool` dtypes return `false`.

:::

### LewaTorch.is_complex(input)

**Use case:** Test whether a tensor holds complex numbers.

`is_complex` checks whether the tensor dtype is complex. In this build tensors have no complex dtype.

```text
LewaTorch.is_complex(input: Tensor) -> boolean
```

```lua
local t = LewaTorch.tensor({ 1 })
print(LewaTorch.is_complex(t)) -- false
```

:::note[Note]

- This function always returns `false` in this build. Complex values use pair tables or `Flow` tensors instead.

:::

### LewaTorch.is_signed(input)

**Use case:** Test whether a tensor's dtype can hold negative numbers.

`is_signed` returns `true` for signed integers and floating-point dtypes. It returns `false` for unsigned integers and `Bool`.

```text
LewaTorch.is_signed(input: Tensor) -> boolean
```

```lua
local f = LewaTorch.tensor({ 1 })
local u = LewaTorch.tensor({ 1 }, { 1 }, nil, "uint8")
print(LewaTorch.is_signed(f)) -- true
print(LewaTorch.is_signed(u)) -- false
```

:::note[Note]

- Floating-point dtypes count as signed, because they store both positive and negative values.

:::

### LewaTorch.get_default_dtype()

**Use case:** Read the dtype value that the library stores as the default.

`get_default_dtype` returns the default dtype. It starts as `Float32`.

```text
LewaTorch.get_default_dtype() -> DType
```

```lua
print(LewaTorch.get_default_dtype()) -- LewaTorch.DType.Float32
```

:::tip[Tip]

- Change it with `LewaTorch.set_default_dtype`.

:::

:::warning[Gotcha]

- In this build the tensor creation functions still use `Float32` unless you pass a dtype. Do not expect `tensor({ 1 })` to change dtype after you set another default.

:::

### LewaTorch.set_default_dtype(dtype)

**Use case:** Change the dtype value that `get_default_dtype` returns.

`set_default_dtype` stores a new default dtype for later reads.

```text
LewaTorch.set_default_dtype(dtype: DTypeSpec) -> ()
```

```lua
LewaTorch.set_default_dtype("float64")
print(LewaTorch.get_default_dtype()) -- LewaTorch.DType.Float64
```

:::warning[Gotchas]

- The dtype must resolve to a known dtype, or the call raises an error.
- In this build it does not change the default dtype of `LewaTorch.tensor`, `zeros`, and the other factories. Pass the dtype to those functions when you need it.

:::

:::note[Note]

- The value is process-wide. Later calls to `get_default_dtype` in any script see it.

:::

### LewaTorch.finfo(dtype)

**Use case:** Read the number limits of a floating-point dtype.

`finfo` returns a table that describes the floating-point format: smallest positive value, largest value, machine epsilon, and bit width.

```text
LewaTorch.finfo(dtype: DTypeSpec | Tensor) -> FloatInfo
```

```lua
local info = LewaTorch.finfo("float32")
print(info.bits, info.eps > 0) -- 32 true
```

:::warning[Gotcha]

- An integer dtype gives float-sized guesses, not integer limits. Use `iinfo` for integer dtypes.

:::

:::note[Note]

- The result has these fields: `dtype`, `eps`, `min`, `max`, `tiny`, `smallest_normal`, `resolution`, `bits`, `epsneg`, and `machep`.

:::

### LewaTorch.iinfo(dtype)

**Use case:** Read the smallest and largest values of an integer dtype.

`iinfo` returns a table with `dtype`, `min`, `max`, and `bits`.

```text
LewaTorch.iinfo(dtype: DTypeSpec | Tensor) -> IntInfo
```

```lua
local info = LewaTorch.iinfo("int8")
print(info.min, info.max, info.bits) -- -128 127 8
```

:::warning[Gotcha]

- A dtype is required. Calling `iinfo(nil)` raises `iinfo: dtype required`.

:::

:::note[Note]

- For `Bool`, the limits are `0` and `1` and the bit count comes from the descriptor size.

:::

### LewaTorch.set_printoptions(opts?)

**Use case:** Change how tensors print in logs and `tostring`.

`set_printoptions` copies the fields in `opts` over the current print options.

```text
LewaTorch.set_printoptions(opts: PrintOptions?) -> ()
```

```lua
LewaTorch.set_printoptions({ precision = 2 })
print(LewaTorch.get_printoptions().precision) -- 2
```

:::warning[Gotchas]

- The fields have no validation here. Use the names shown in `get_printoptions`.
- This changes shared state for the rest of the session.

:::

:::note[Note]

- The function merges keys. Keys you leave out keep their current values.

:::

### LewaTorch.get_printoptions()

**Use case:** Read the current tensor print options.

`get_printoptions` returns a copy of the print options table.

```text
LewaTorch.get_printoptions() -> PrintOptions
```

```lua
local opts = LewaTorch.get_printoptions()
print(opts.precision, opts.linewidth) -- 4 80
```

:::tip[Tip]

- Change a field with `LewaTorch.set_printoptions`.

:::

:::note[Note]

- The table has the fields `precision` (`4`), `threshold` (`1000`), `edgeitems` (`3`), and `linewidth` (`80`) by default.

:::

## Complex helpers

LewaTorch has no complex dtype. A complex value is held as a pair table: `{ real = Tensor, imag = Tensor }`. Two tensors of the same shape give the real and imaginary parts. The FFT functions and `LewaTorch.view_as_complex` return this form. The helpers below build, inspect, and convert that pair.

### LewaTorch.isreal(input)

**Use case:** Test whether a complex pair has no imaginary part, or confirm that a plain tensor is all real.

For a complex pair table, `isreal` returns a `Bool` tensor that is true where the imaginary part is exactly zero. For a plain tensor, every element is real by definition, so the result is a `Bool` tensor of all true values with the same shape.

```text
LewaTorch.isreal(input: Tensor | { real: Tensor, imag: Tensor }) -> Tensor
```

```lua
local z = {
    real = LewaTorch.tensor({ 1, 2 }),
    imag = LewaTorch.tensor({ 0, 3 }),
}
local out = LewaTorch.isreal(z)
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 1 0
```

:::tip[Tip]

- Print a `Bool` tensor with `to_table`. True appears as `1` and false as `0`.

:::

:::warning[Gotcha]

- A pair table must have `real` and `imag` tensors of equal shape. Different shapes raise `isreal: real and imag shapes differ`.

:::

:::note[Notes]

- For a plain tensor, the result is never false. A `NaN` real value still counts as a real value.
- Only a table with `real` and `imag` tensor fields counts as a complex pair. Any other valid input is read as a plain real tensor and returns all true.

:::

### LewaTorch.polar(abs, angle)

**Use case:** Build complex numbers from a length and an angle, such as rotating points around a circle.

`polar` takes the distance from the origin (the absolute value) and the angle in radians. It returns a pair table with `real = abs * cos(angle)` and `imag = abs * sin(angle)`. Both inputs broadcast together, so one can be a scalar-shaped tensor and the other a list.

```text
LewaTorch.polar(abs: Tensor, angle: Tensor) -> { real: Tensor, imag: Tensor }
```

```lua
local radius = LewaTorch.tensor({ 2 })
local turn = LewaTorch.tensor({ 0 })
local z = LewaTorch.polar(radius, turn)
print(table.concat(z.real.shape, " ")) -- 1
print(table.concat(z.real:to_table(), " ")) -- 2
print(table.concat(z.imag:to_table(), " ")) -- 0
```

:::tip[Tip]

- The result is a pair table, not a tensor. Read `z.real` and `z.imag`, or convert both with `LewaTorch.view_as_real(z)`.

:::

:::warning[Gotchas]

- Angles are in radians, not degrees. A full turn is `2 * math.pi`.
- The first argument is the length and the second is the angle. Swapping them gives a different pair.

:::

### LewaTorch.view_as_real(input)

**Use case:** Store a complex pair as one real tensor whose last dimension has size `2`, for example to write values into a buffer or compare them.

`view_as_real` takes a pair table with real and imaginary tensors of equal shape. It returns one real tensor with the same shape plus one new last dimension of size `2`. In the last dimension, index `1` holds the real part and index `2` holds the imaginary part. It copies the values into new storage. A plain tensor is accepted too: it is read as the real part, and the imaginary part is treated as zeros.

```text
LewaTorch.view_as_real(input: { real: Tensor, imag: Tensor } | Tensor) -> Tensor
```

```lua
local z = {
    real = LewaTorch.tensor({ 1, 3 }),
    imag = LewaTorch.tensor({ 2, 4 }),
}
local out = LewaTorch.view_as_real(z)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- To go the other way, use `LewaTorch.view_as_complex` on a tensor whose last dimension is `2`.

:::

:::warning[Gotcha]

- When you pass a pair table, the real and imaginary tensors must have equal shapes, or the call raises `view_as_real: real and imag shapes differ`.

:::

:::note[Notes]

- When you pass a plain tensor of shape `S`, the result has shape `S` with a new last dimension `2`. Every imaginary entry is `0`.
- The new last dimension is always `2` and holds `{ real, imag }` in that order on every row.
- `view_as_real` makes a new tensor. It does not share storage with the two input tensors, so changes to the output do not change the pair.

:::

## Indexing and tensor wrappers

### LewaTorch.index_put(input, indices, values, accumulate?)

**Use case:** Write or add values at chosen positions, using one index tensor or a list of index tensors.

`index_put` returns a copy of `input` with new values. `indices` can be one tensor (positions on dimension `1`, with the remaining dimensions covered as a block) or a Lua table of 1-D index tensors for the leading dimensions. `values` can be a tensor or one number. With `accumulate = true`, the values are added to the old values instead of replacing them.

```text
LewaTorch.index_put(input: Tensor, indices: Tensor | {Tensor}, values: Tensor | number, accumulate: boolean?) -> Tensor
```

```lua
local base = LewaTorch.tensor({ 1, 2, 3, 4 })
local idx = LewaTorch.tensor({ 1, 3 }, { 2 }, nil, "int64")
local out = LewaTorch.index_put(base, idx, 5, true)
print(table.concat(out:to_table(), " ")) -- 6 2 8 4
```

:::warning[Gotchas]

- Index positions are 1-based. An out-of-range value raises `index_put: index out of range`.
- With a tensor `values`, it must hold exactly as many elements as the update writes. A wrong count raises `index_put: values has <n> elements, expected <m>`.
- With a table of index tensors, every index tensor must be 1-D and all must have the same length.

:::

:::note[Note]

- `accumulate` also accepts the table form `{ accumulate = true }`.

:::

### LewaTorch.index_copy(input, dim, index, source)

**Use case:** Overwrite whole slices of a tensor with other slices, chosen by a list of positions.

`index_copy` returns a copy of `input`. For each position in the 1-D tensor `index`, it writes the matching slice of `source` into that position along `dim`.

```text
LewaTorch.index_copy(input: Tensor, dim: number, index: Tensor, source: Tensor) -> Tensor
```

```lua
local base = LewaTorch.tensor({ { 0, 0 }, { 0, 0 }, { 0, 0 } })
local index = LewaTorch.tensor({ 2, 1 }, { 2 }, nil, "int64")
local source = LewaTorch.tensor({ { 7, 8 }, { 9, 10 } })
local out = LewaTorch.index_copy(base, 1, index, source)
print(table.concat(out:to_table(), " ")) -- 9 10 7 8 0 0
```

:::warning[Gotchas]

- `index` must be 1-D. `source` must have the same rank as `input`, and along `dim` its size must equal the length of `index`.
- Index values are 1-based and must fit inside `dim`.

:::

:::note[Note]

- The result is a new tensor. `base` is not changed.

:::

### LewaTorch.index_fill(input, dim, index, value)

**Use case:** Fill chosen slices of a tensor with one number.

`index_fill` returns a copy of `input` with the positions in `index` set to `value` along `dim`.

```text
LewaTorch.index_fill(input: Tensor, dim: number, index: Tensor, value: number | Tensor) -> Tensor
```

```lua
local base = LewaTorch.tensor({ 0, 0, 0, 0 })
local index = LewaTorch.tensor({ 2, 4 }, { 2 }, nil, "int64")
local out = LewaTorch.index_fill(base, 1, index, 5)
print(table.concat(out:to_table(), " ")) -- 0 5 0 5
```

:::warning[Gotcha]

- Index values are 1-based and must fit inside `dim`.

:::

:::note[Notes]

- `value` can be a number or a one-element tensor.
- The result is a new tensor. `base` is not changed.

:::

### LewaTorch.masked_scatter(input, mask, source)

**Use case:** Copy values from `source` into the positions where a mask is true.

`masked_scatter` returns a new tensor. It walks the positions in row-major order. Each time `mask` is nonzero, it takes the next value from `source` and writes it there. Other positions keep their input value.

```text
LewaTorch.masked_scatter(input: Tensor, mask: Tensor, source: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local base = LewaTorch.tensor({ 1, 2, 3, 4 })
local mask = LewaTorch.tensor({ false, true, false, true }, { 4 }, nil, D.Bool)
local source = LewaTorch.tensor({ 7, 9 })
local out = LewaTorch.masked_scatter(base, mask, source)
print(table.concat(out:to_table(), " ")) -- 1 7 3 9
```

:::warning[Gotchas]

- `mask` must have the same number of dimensions as `input`. Each mask dimension can also be `1`, which copies that mask entry across the dimension.
- `source` needs at least as many values as the mask selects. Fewer values raise `masked_scatter: source has <n> elements but the mask selects more`.
- Extra values in `source` are ignored.

:::

### LewaTorch.take(input, index)

**Use case:** Select elements by position in the flat, row-major order of the tensor.

`take` reads the positions listed in `index` as if the input were one long row. The result has the shape of `index`.

```text
LewaTorch.take(input: Tensor, index: Tensor) -> Tensor
```

```lua
local base = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local index = LewaTorch.tensor({ 4, 1 }, { 2 }, nil, "int64")
local out = LewaTorch.take(base, index)
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 4 1
```

:::warning[Gotcha]

- Positions are 1-based and must be in `1 .. numel`, or the call raises `take: index out of range 1..<numel>`.

:::

:::note[Note]

- `index` can have any shape. The output uses that same shape.

:::

### LewaTorch.take_along_dim(input, indices, dim?)

**Use case:** Pick one value per position along a chosen dimension, or by flat positions when you omit the dimension.

With `dim`, `take_along_dim` reads from `input` along `dim`, and the shapes of `input` and `indices` must broadcast. Index values are 1-based positions inside `dim`. Without `dim`, it treats `indices` as flat row-major positions and returns a 1-D tensor.

```text
LewaTorch.take_along_dim(input: Tensor, indices: Tensor, dim: number?) -> Tensor
```

```lua
local source = LewaTorch.tensor({ { 10, 20, 30 }, { 40, 50, 60 } })
local indices = LewaTorch.tensor({ { 1, 3 }, { 2, 1 } }, { 2, 2 }, nil, "int64")
local out = LewaTorch.take_along_dim(source, indices, 2)
print(table.concat(out:to_table(), " ")) -- 10 30 50 40
```

:::warning[Gotcha]

- With `dim`, `indices` must have the same number of dimensions as `input`, or the call raises `take_along_dim: indices must have the same number of dimensions as input`.

:::

:::note[Note]

- Without `dim`, the output is 1-D with one value per index in `indices`.

:::

### LewaTorch.as_strided(input, size, stride, storageOffset?)

**Use case:** Make a view with hand-written shape and step sizes over the input storage.

`as_strided` returns a view with the given shape `size`, step sizes `stride`, and optional start offset `storageOffset`.

```text
LewaTorch.as_strided(input: Tensor, size: {number}, stride: {number}, storageOffset: number?) -> Tensor
```

```lua
local base = LewaTorch.tensor({ 0, 1, 2, 3, 4, 5 })
local out = LewaTorch.as_strided(base, { 2 }, { 2 })
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 0 2
```

:::warning[Gotchas]

- `size` and `stride` must both be tables of the same length, or the call raises an error.
- The stride is measured in elements. A wrong stride can read storage outside the values you expect. Use this only when you know the layout.

:::

### LewaTorch.bincount(input, weightsOrMinlength?, minlength?)

**Use case:** Count how many times each non-negative whole number appears, such as class labels.

`bincount` returns a count tensor. The input must be 1-D with non-negative whole numbers. The root form accepts a minimum length as a number in the second slot, or a weights tensor and a minimum length.

```text
LewaTorch.bincount(input: Tensor, weightsOrMinlength: Tensor | number?, minlength: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 1, 1, 3 }, { 4 }, nil, "int64")
local counts = LewaTorch.bincount(t, 5)
print(table.concat(counts.shape, " ")) -- 5
print(table.concat(counts:to_table(), " ")) -- 1 2 0 1 0
```

:::warning[Gotchas]

- With weights, the root order is `LewaTorch.bincount(t, weights, minlength)`. This is the reverse of the tensor method, which takes `(minlength, weights)`.
- The weights tensor must be 1-D with the same length as the input, and must use `Float32` or `Float64`.

:::

:::note[Notes]

- The output length is `max(maxValue + 1, minlength)`. A larger `minlength` pads the end with zeros.
- The default output dtype is `Float32`, even for plain counts. With weights, the output uses the weights dtype.

:::

### LewaTorch.bmm(input, other)

**Use case:** Multiply a batch of matrices by another batch of matrices.

`bmm` multiplies two 3-D tensors. `input` has shape `{ B, N, K }` and `other` has shape `{ B, K, M }`. The result has shape `{ B, N, M }`.

```text
LewaTorch.bmm(input: Tensor, other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { { 1, 2 }, { 3, 4 } } })
local b = LewaTorch.tensor({ { { 5, 6 }, { 7, 8 } } })
local out = LewaTorch.bmm(a, b)
print(table.concat(out.shape, " ")) -- 1 2 2
print(table.concat(out:to_table(), " ")) -- 19 22 43 50
```

:::warning[Gotchas]

- Both inputs must be 3-D and have the same batch size and matching inner size.
- Both inputs must use the same dtype, or the call raises an error.

:::

### LewaTorch.cdist(input, other, p?)

**Use case:** Compare every row of one matrix with every row of another matrix.

`cdist` returns a distance grid. If `input` has shape `{ P, M }` and `other` has shape `{ R, M }`, the result has shape `{ P, R }`. Entry `(i, j)` is the distance between row `i` of `input` and row `j` of `other`.

```text
LewaTorch.cdist(input: Tensor, other: Tensor, p: number?) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local b = LewaTorch.tensor({ { 4, 0 }, { 0, 5 } })
local out = LewaTorch.cdist(a, b, 2)
print(table.concat(out.shape, " ")) -- 2 2
print(out:get({ 1, 1 })) -- 3
```

:::warning[Gotchas]

- Both inputs must be 2-D with the same number of columns, or the call raises an error.
- `p` defaults to `2` (straight-line distance) and must be greater than `0`.

:::

### LewaTorch.gather(input, dim, index)

**Use case:** Pick one value per output position from a chosen dimension.

`gather` reads from `input` along `dim` at the positions in `index`. The output has the same shape as `index`, and every index position acts as an output position.

```text
LewaTorch.gather(input: Tensor, dim: number, index: Tensor) -> Tensor
```

```lua
local source = LewaTorch.tensor({ { 10, 20, 30 }, { 40, 50, 60 } })
local index = LewaTorch.tensor({ { 1, 3 }, { 2, 1 } }, { 2, 2 }, nil, "int64")
local out = LewaTorch.gather(source, 2, index)
print(table.concat(out:to_table(), " ")) -- 10 30 50 40
```

:::tip[Tip]

- Use `gather` when every output position has its own index. Use `index_select` when one list of rows or columns is enough.

:::

:::warning[Gotchas]

- `index` must have the same number of dimensions as `input`, and each other dimension must not be larger than the input size.
- Index values are 1-based and must be in `1 .. size(dim)`.

:::

### LewaTorch.index_add(input, dim, index, source)

**Use case:** Add whole slices of `source` into chosen positions along one dimension.

`index_add` returns a copy of `input` with `source` added at the positions in the 1-D tensor `index` along `dim`.

```text
LewaTorch.index_add(input: Tensor, dim: number, index: Tensor, source: Tensor) -> Tensor
```

```lua
local base = LewaTorch.tensor({ 1, 2, 3 })
local index = LewaTorch.tensor({ 1, 3 }, { 2 }, nil, "int64")
local source = LewaTorch.tensor({ 10, 20 })
local out = LewaTorch.index_add(base, 1, index, source)
print(table.concat(out:to_table(), " ")) -- 11 2 23
```

:::tip[Tip]

- The result is a new tensor. `base` is not changed. Use `index_copy` to overwrite instead of add.

:::

:::warning[Gotchas]

- Index values are 1-based and must fit inside `dim`.
- `source` must have the same rank as `input` and size equal to the length of `index` along `dim`.

:::

### LewaTorch.index_select(input, dim, index)

**Use case:** Pick, reorder, or repeat whole rows or columns with one 1-D list of positions.

`index_select` returns the slices of `input` along `dim` named by `index`. Other dimensions keep their full size.

```text
LewaTorch.index_select(input: Tensor, dim: number, index: Tensor) -> Tensor
```

```lua
local source = LewaTorch.tensor({ { 10, 20 }, { 30, 40 }, { 50, 60 } })
local rows = LewaTorch.tensor({ 3, 1 }, { 2 }, nil, "int64")
local out = LewaTorch.index_select(source, 1, rows)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 50 60 10 20
```

:::warning[Gotchas]

- `index` must be 1-D and use an integer dtype.
- Index values are 1-based and must fit inside `dim`.

:::

### LewaTorch.masked_fill(input, mask, value)

**Use case:** Replace every position where a mask is true with one fixed number.

`masked_fill` returns a new tensor. Positions where `mask` is nonzero become `value`. Other positions keep their value.

```text
LewaTorch.masked_fill(input: Tensor, mask: Tensor, value: number) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local base = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local mask = LewaTorch.tensor({ true, false, true, false }, { 2, 2 }, nil, D.Bool)
local out = LewaTorch.masked_fill(base, mask, 0)
print(table.concat(out:to_table(), " ")) -- 0 2 0 4
```

:::warning[Gotchas]

- `mask` must be a `Bool` tensor. A floating-point mask raises `masked_fill: mask must be a Bool mask, build one with :gt/:lt/:eq`.
- The mask is read by element count in row-major order. Its shape does not need to match, but `mask.numel` must equal the input `numel`.
- `value` must be a number. On a `Bool` tensor, `true` and `false` are also accepted.

:::

:::note[Note]

- The result is a new tensor. The input is not changed.

:::

### LewaTorch.masked_select(input, mask)

**Use case:** Pull out only the masked values into a flat 1-D tensor.

`masked_select` returns a 1-D tensor that holds every value whose mask position is true, in row-major order.

```text
LewaTorch.masked_select(input: Tensor, mask: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local base = LewaTorch.tensor({ { -1, 2 }, { 3, -4 } })
local mask = LewaTorch.tensor({ false, true, true, false }, { 2, 2 }, nil, D.Bool)
local out = LewaTorch.masked_select(base, mask)
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 2 3
```

:::tip[Tip]

- Pass a `Bool` mask for clear intent. Any nonzero mask value counts as true.

:::

:::warning[Gotcha]

- The mask is read by element count. Its shape can differ from the input, but `mask.numel` must equal the input `numel`.

:::

:::note[Note]

- The output is always 1-D. If no position is true, the result has shape `{ 0 }`.

:::

### LewaTorch.mv(input, vec)

**Use case:** Multiply a matrix by a vector, such as applying one weight matrix to one row of features.

`mv` multiplies a 2-D matrix `input` with shape `{ N, M }` by a 1-D vector `vec` of length `M`. The result is a 1-D tensor of length `N`.

```text
LewaTorch.mv(input: Tensor, vec: Tensor) -> Tensor
```

```lua
local matrix = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local vector = LewaTorch.tensor({ 5, 6 })
local out = LewaTorch.mv(matrix, vector)
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 17 39
```

:::warning[Gotchas]

- `matrix` must be 2-D and `vector` must be 1-D. The vector length must equal the number of columns.
- Both inputs must use the same dtype.

:::

### LewaTorch.pdist(input, p?)

**Use case:** Compare every row of one matrix with the rows below it, getting each pair once.

`pdist` takes a 2-D tensor with shape `{ N, M }` and returns a 1-D tensor with one distance for each pair of rows: `(1, 2)`, `(1, 3)`, ..., `(2, 3)`, and so on.

```text
LewaTorch.pdist(input: Tensor, p: number?) -> Tensor
```

```lua
local points = LewaTorch.tensor({ { 0, 0 }, { 3, 4 }, { 0, 4 } })
local out = LewaTorch.pdist(points, 2)
print(table.concat(out.shape, " ")) -- 3
print(table.concat(out:to_table(), " ")) -- 5 4 3
```

:::warning[Gotchas]

- The input must be 2-D, or the call raises `pdist v1 expects a 2D tensor`.
- `p` defaults to `2` and must be greater than `0`.

:::

:::note[Note]

- The distances are exact for this example: `5`, `4`, and `3`. With real data they can be long decimals.

:::

### LewaTorch.repeat_interleave(input, repeats, dim?)

**Use case:** Repeat each element a number of times, such as repeating every value twice.

`repeat_interleave` repeats each element according to `repeats`. With no `dim`, it works on the flattened order. `repeats` can be a number, a table, or a tensor.

```text
LewaTorch.repeat_interleave(input: Tensor, repeats: Tensor | number | {number}, dim: number?) -> Tensor
```

```lua
local row = LewaTorch.tensor({ 1, 2 })
local out = LewaTorch.repeat_interleave(row, 2)
print(table.concat(out.shape, " ")) -- 4
print(table.concat(out:to_table(), " ")) -- 1 1 2 2
```

:::warning[Gotcha]

- A number repeats every element that many times. A tensor or table must have one count per element along `dim`.

:::

:::note[Note]

- This is different from `LewaTorch.tile`, which repeats the whole tensor.

:::

### LewaTorch.scatter_add(input, dim, index, src)

**Use case:** Add values at chosen positions along a dimension, with duplicate positions adding together.

`scatter_add` returns a copy of `input` with each value of `src` added at the position named by `index` along `dim`.

```text
LewaTorch.scatter_add(input: Tensor, dim: number, index: Tensor, src: Tensor) -> Tensor
```

```lua
local base = LewaTorch.tensor({ { 0, 0, 0 }, { 0, 0, 0 } })
local index = LewaTorch.tensor({ { 1, 2 }, { 2, 3 } }, { 2, 2 }, nil, "int64")
local source = LewaTorch.tensor({ { 7, 8 }, { 9, 10 } })
local out = LewaTorch.scatter_add(base, 2, index, source)
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 7 8 0 0 9 10
```

:::tip[Tip]

- The result is a new tensor. Use `LewaTorch.scatter` for overwrite behavior.

:::

:::warning[Gotchas]

- `index` must have the same number of dimensions as `input`. Its non-`dim` sizes must not be larger than the input sizes.
- Index values are 1-based and must be in `1 .. size(dim)`.
- `src` must have the same rank as `index`, with each size at least as large as the matching index size.

:::

### LewaTorch.scatter(input, dim, index, srcOrValue, reduce?)

**Use case:** Build a new tensor by writing values at chosen positions along one dimension.

`scatter` copies `input` and writes values at the positions named by `index` along `dim`. The value comes from a tensor `srcOrValue`, or the same number at every position. An optional `reduce` rule combines duplicate writes.

```text
LewaTorch.scatter(input: Tensor, dim: number, index: Tensor, srcOrValue: Tensor | number, reduce: string?) -> Tensor
```

```lua
local base = LewaTorch.tensor({ { 0, 0, 0 }, { 0, 0, 0 } })
local index = LewaTorch.tensor({ { 1, 2 }, { 2, 3 } }, { 2, 2 }, nil, "int64")
local source = LewaTorch.tensor({ { 7, 8 }, { 9, 10 } })
local out = LewaTorch.scatter(base, 2, index, source)
print(table.concat(out:to_table(), " ")) -- 7 8 0 0 9 10
```

:::warning[Gotchas]

- `index` must have the same number of dimensions as `input`, and its non-`dim` sizes must not be larger than the input sizes.
- Index values are 1-based and must be in `1 .. size(dim)`.
- When `srcOrValue` is a tensor, it must have the same rank as `index` and each size must be at least the matching index size.
- `reduce` accepts `"sum"`, `"multiply"`, `"amax"`, `"amin"`, or `"mean"`, or a table `{ reduce = "sum" }`. Any other name raises an error.
- With no `reduce`, a later duplicate index overwrites an earlier write at the same position. With `reduce`, duplicate writes combine.

:::

:::note[Note]

- The result is a new tensor. `base` is not changed.

:::

### LewaTorch.bilinear(input1, input2, weight, bias?)

**Use case:** Combine two input vectors with a learned three-dimensional weight, as in a bilinear layer.

`bilinear` takes two 2-D inputs with shapes `{ batch, in1 }` and `{ batch, in2 }`, a 3-D weight with shape `{ out, in1, in2 }`, and an optional 1-D bias of length `out`. The result has shape `{ batch, out }`.

```text
LewaTorch.bilinear(input1: Tensor, input2: Tensor, weight: Tensor, bias: Tensor?) -> Tensor
```

```lua
local input1 = LewaTorch.tensor({ { 1, 2 } })
local input2 = LewaTorch.tensor({ { 3, 4, 5 } })
local weight = LewaTorch.tensor({ { { 1, 0, 0 }, { 0, 1, 0 } } })
local out = LewaTorch.bilinear(input1, input2, weight)
print(table.concat(out.shape, " ")) -- 1 1
print(out:get({ 1, 1 })) -- 11
```

:::warning[Gotchas]

- Both inputs must be 2-D, or the call raises `bilinear v1 expects 2D inputs`.
- The weight shape is `{ out, in1, in2 }`. Its inner sizes must match the input feature sizes.
- The weight layout differs from the module weight layout. Check `Modules.Bilinear` if you use the layer form.

:::

### LewaTorch.einsum(equation, ...)

**Use case:** Write a sum-and-product over tensor axes in one short equation.

`einsum` takes an equation string and one or more tensors. Letters name axes. Repeated letters must have the same size. Axes on the left that do not appear on the right are summed.

```text
LewaTorch.einsum(equation: string, ...Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
local y = LewaTorch.tensor({ 4, 5, 6 })
local out = LewaTorch.einsum("i,i->", x, y)
print(out:item()) -- 32
```

:::warning[Gotchas]

- The arrow `->` and the output letters are required in this build.
- A mismatched repeated label raises `einsum: repeated label '<letter>' has mismatched sizes ...`.
- You can pass an optional options table as the last argument with `{ optimize = true }`. Other option keys raise `einsum: unknown option '<key>'`.

:::

:::note[Note]

- The same helper is also available as `LewaTorch.NN.Einsum.einsum`.

:::

### LewaTorch.outer(input, other)

**Use case:** Multiply every value of one vector by every value of another to make a table.

`outer` takes two 1-D tensors and returns a 2-D tensor. Entry `(i, j)` is `input[i] * other[j]`.

```text
LewaTorch.outer(input: Tensor, other: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
local y = LewaTorch.tensor({ 4, 5, 6 })
local out = LewaTorch.outer(x, y)
print(table.concat(out.shape, " ")) -- 3 3
print(table.concat(out:to_table(), " ")) -- 4 5 6 8 10 12 12 15 18
```

:::warning[Gotchas]

- Both inputs must be 1-D. The result shape is `{ #input, #other }`.
- The root helper builds this with `unsqueeze` and `matmul`. Both inputs must use the same dtype.

:::

### LewaTorch.mm(input, other)

**Use case:** Multiply two matrices.

`mm` multiplies two matrices and returns the matrix product.

```text
LewaTorch.mm(input: Tensor, other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 5, 6 }, { 7, 8 } })
local out = LewaTorch.mm(a, b)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 19 22 43 50
```

:::warning[Gotchas]

- In this build the root `mm` forwards to `matmul`, so it does not add its own 2-D check. Use `t:mm(b)` when you want strict 2-D input checks.
- Both inputs must use the same dtype.

:::

### LewaTorch.matmul(input, other)

**Use case:** Multiply tensors with matrix-style rules, such as matrices times matrices.

`matmul` calls the same operation as the `Tensor` method `matmul`. It handles the matrix cases that the method accepts.

```text
LewaTorch.matmul(input: Tensor, other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 5, 6 }, { 7, 8 } })
local out = LewaTorch.matmul(a, b)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 19 22 43 50
```

:::warning[Gotchas]

- The inner sizes must match. For 2-D inputs `{ N, K }` times `{ K, M }` gives `{ N, M }`.
- Both inputs must use the same dtype.

:::

### LewaTorch.dot(input, other)

**Use case:** Multiply two vectors element by element and add the results.

`dot` in this build multiplies the two tensors element by element, then sums every element. For two 1-D tensors of the same length, that is the usual dot product. Because it uses elementwise multiplication, the inputs must be broadcastable.

```text
LewaTorch.dot(input: Tensor, other: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
local y = LewaTorch.tensor({ 4, 5, 6 })
local out = LewaTorch.dot(x, y)
print(out:item()) -- 32
```

:::tip[Tip]

- The result is a single-value tensor, not a Lua number. Read it with `item()`.

:::

:::warning[Gotcha]

- Passing shapes that do not broadcast raises the usual binary operation error, not a dot-product length error.

:::

:::note[Note]

- The four products are `1*4`, `2*5`, and `3*6`, adding up to `32`.

:::

### LewaTorch.vdot(input, other)

**Use case:** Another name for `LewaTorch.dot` in this build.

`vdot` runs the same elementwise multiply-and-sum code as `dot`. It does not conjugate either input.

```text
LewaTorch.vdot(input: Tensor, other: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
local y = LewaTorch.tensor({ 4, 5, 6 })
local out = LewaTorch.vdot(x, y)
print(out:item()) -- 32
```

:::note[Note]

- In this build `vdot` is the same calculation as `dot`. It differs from tools that conjugate the first input, because tensors here are real.

:::

### LewaTorch.kron(input, other)

**Use case:** Build the Kronecker product, where each value of one matrix scales a whole copy of the other matrix.

`kron` returns the Kronecker product of two 2-D tensors. Each element of `input` multiplies a full copy of `other`.

```text
LewaTorch.kron(input: Tensor, other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 } })
local b = LewaTorch.tensor({ { 3, 4 } })
local out = LewaTorch.kron(a, b)
print(table.concat(out.shape, " ")) -- 1 4
print(table.concat(out:to_table(), " ")) -- 3 4 6 8
```

:::warning[Gotcha]

- Both inputs must be 2-D and use the same dtype.

:::

:::note[Note]

- The result shape is the per-dimension product of the two sizes.

:::

### LewaTorch.histogram(input, bins?, min?, max?)

**Use case:** Count how many values fall into each equal-width range.

`histogram` counts values in `bins` buckets between `min` and `max`. `bins` defaults to `10`. If you omit `min` or `max`, it takes that bound from the values. The result has shape `{ bins }`.

```text
LewaTorch.histogram(input: Tensor, bins: number?, min: number?, max: number?) -> Tensor
```

```lua
local values = LewaTorch.tensor({ 0, 1, 2, 3, 4 })
local counts = LewaTorch.histogram(values, 2, 0, 4)
print(table.concat(counts.shape, " ")) -- 2
print(table.concat(counts:to_table(), " ")) -- 2 3
```

:::warning[Gotchas]

- An inner bin includes its lower edge and excludes its upper edge. The last bin includes its top edge. So `2`, `3`, and `4` all land in the second bin here.
- Values outside `[min, max]` are clamped into the first or last bin. The counts always add up to `numel`.
- `bins` must be a positive whole number, or the call raises `histogram needs a positive integer bin count`.
- `min` must not be larger than `max`, or the call raises `histogram needs min <= max`.

:::

:::note[Note]

- This runs with gradients off. It returns plain counts.

:::

### LewaTorch.argwhere(input)

**Use case:** Find the positions of every nonzero element, such as the locations of set bits in a mask.

`argwhere` is the same as `LewaTorch.nonzero(input)` with the default tuple setting. It returns a 2-D `Int64` tensor with one row per nonzero element. Each row lists the 1-based coordinates of that element, one column per dimension. Rows come in row-major order.

```text
LewaTorch.argwhere(input: Tensor) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 2, 0, 5 })
local out = LewaTorch.argwhere(t)
print(table.concat(out.shape, " ")) -- 2 1
print(table.concat(out:to_table(), " ")) -- 2 4
```

:::warning[Gotchas]

- Coordinates are 1-based. Position `2` is the second element, not the third.
- `NaN` counts as nonzero because `NaN ~= 0` is true.

:::

:::note[Notes]

- The result has shape `{ count, ndim }`, where `count` is the number of nonzero values. An input with no nonzero values gives shape `{ 0, ndim }`.
- The dtype is `Int64`, and values are plain numbers, so you can read them with `to_table`.

:::

### LewaTorch.isin(elements, testElements, assumeUnique?, invert?)

**Use case:** Mark which values in one tensor appear in another tensor, such as filtering labels against a list of allowed classes.

`isin` returns a `Bool` tensor with the same shape as `elements`. An element is true when its value appears in `testElements`. The values in `testElements` are flattened and compared by plain number equality. Pass a table `{ invert = true }` as the third argument, or `true` as the fourth argument (`invert`), to flip true and false.

```text
LewaTorch.isin(elements: Tensor, testElements: Tensor, assumeUnique?: boolean | { invert: boolean? }, invert?: boolean) -> Tensor
```

```lua
local values = LewaTorch.tensor({ 1, 3, 5 })
local allowed = LewaTorch.tensor({ 3, 4 })
local out = LewaTorch.isin(values, allowed)
print(table.concat(out.shape, " ")) -- 3
print(table.concat(out:to_table(), " ")) -- 0 1 0
```

:::warning[Gotchas]

- The third boolean argument (`assumeUnique`) does not change the result in this build. Use the `invert` field of the third table argument or the fourth boolean argument to flip the result.
- If the third argument is a table with an `invert` field, that field wins over the fourth argument.
- `NaN` never matches `NaN`, because the comparison uses `v == v`.

:::

:::note[Notes]

- The result has the shape of `elements`, not the shape of `testElements`.
- `testElements` is read as a flat list, so its shape does not matter.

:::

## Sorting and integration

### LewaTorch.lexsort(keys, dim?)

**Use case:** Sort positions by several keys in order, such as sorting records by the main key and then by a tie-break key.

`lexsort` takes a table of key tensors. All keys must have the same shape. It returns an `Int64` tensor of 1-based positions, in the same shape as the keys, that puts the values along `dim` in ascending order. The LAST key in the table is the main key. Earlier keys break ties only. `dim` defaults to the last dimension.

```text
LewaTorch.lexsort(keys: {Tensor}, dim: number?) -> Tensor
```

```lua
local tieBreak = LewaTorch.tensor({ 2, 1, 2 })
local mainKey = LewaTorch.tensor({ 5, 5, 5 })
local order = LewaTorch.lexsort({ tieBreak, mainKey })
print(table.concat(order.shape, " ")) -- 3
print(table.concat(order:to_table(), " ")) -- 2 1 3
```

:::warning[Gotchas]

- The last key is the most important one. Put the tie-break key first.
- All keys must have the same shape, or the call raises `lexsort: all keys must have the same shape`.
- An empty table raises `lexsort: keys must be a non-empty table of tensors`. A 0-D key raises `lexsort: keys must have at least one dimension`.
- Positions are 1-based, matching `sort` and `topk` index tensors.

:::

:::note[Note]

- Equal keys keep their original order because positions are compared as the final tie-break.

:::

### LewaTorch.trapezoid(input, x?, dx?, dim?)

**Use case:** Estimate the area under a curve with the trapezoid rule, such as the integral of a reward or error curve.

`trapezoid` sums the area of the trapezoids between neighboring values along `dim`. With no `x` or `dx`, adjacent samples are `1` apart. Pass `dx` to set a constant spacing, or pass `x` as a 1-D tensor of sample positions with the same length as `input` along `dim`. When you pass both, `x` sets the spacing. The result removes `dim`. `dim` defaults to the last dimension.

```text
LewaTorch.trapezoid(input: Tensor, x?: Tensor | number | {number}, dx?: number, dim?: number) -> Tensor
```

```lua
local values = LewaTorch.tensor({ 1, 2, 3 })
local area = LewaTorch.trapezoid(values)
print(string.format("%.1f", area:item())) -- 4.0
```

:::warning[Gotchas]

- `x` must be 1-D and have the same length as `input` along `dim`, or the call raises `trapezoid: x must be 1-D with the same length as input along dim`.
- A scalar `x` is read as a one-value coordinate list, so it usually fails the length check. Pass a list or tensor of coordinates instead.

:::

:::note[Notes]

- With `dx = 1`, the area of `{ 1, 2, 3 }` is `0.5 * (1 + 2) + 0.5 * (2 + 3) = 4.0`.
- The output is a floating-point tensor. A non-floating input gives a `Float32` result.
- `LewaTorch.trapz` is an alias of `trapezoid`.

:::

## Combine the methods

Now that each helper has its own section, the examples below mix them. Use them as patterns for real work.

### Reshape a flat list and turn rows into columns

```lua
local flat = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6 })
local grid = LewaTorch.reshape(flat, 2, 3)
local columns = LewaTorch.transpose(grid, 1, 2)

print(table.concat(grid.shape, " ")) -- 2 3
print(table.concat(columns.shape, " ")) -- 3 2
```

`reshape` makes a 2-by-3 grid. `transpose` swaps the two dimensions, so each old row becomes a column.

### Build a matrix from rows and repeat it

```lua
local rowA = LewaTorch.tensor({ 1, 0 })
local rowB = LewaTorch.tensor({ 0, 1 })
local matrix = LewaTorch.stack({ rowA, rowB })
local doubled = LewaTorch.tile(matrix, { 1, 2 })

print(table.concat(matrix.shape, " ")) -- 2 2
print(table.concat(doubled.shape, " ")) -- 2 4
print(table.concat(doubled:to_table(), " ")) -- 1 0 1 0 0 1 0 1
```

`stack` adds a new first dimension to the two vectors. `tile` then copies the whole tensor twice along dimension `2`.

### Count weighted positions with a scatter add

```lua
local scores = LewaTorch.tensor({ 0, 0, 0, 0 })
local index = LewaTorch.tensor({ 2, 2, 4 }, { 3 }, nil, "int64")
local src = LewaTorch.tensor({ 1.5, 2.5, 4 })
local out = LewaTorch.scatter_add(scores, 1, index, src)

print(table.concat(out:to_table(), " ")) -- 0 4 0 4
```

Both writes that point at position `2` add together (`1.5 + 2.5 = 4`). The write at position `4` lands on its own.

### Mask, select, and bucket values

```lua
local D = LewaTorch.Enums.DType
local data = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local mask = LewaTorch.tensor({ true, false, false, true }, { 2, 2 }, nil, D.Bool)

local cleaned = LewaTorch.masked_fill(data, mask, 0)
local picked = LewaTorch.masked_select(data, mask)
local buckets = LewaTorch.histogram(picked, 2, 1, 4)

print(table.concat(cleaned:to_table(), " ")) -- 0 2 3 0
print(table.concat(picked:to_table(), " ")) -- 1 4
print(table.concat(buckets:to_table(), " ")) -- 1 1
```

`masked_fill` zeroes the two diagonal corners. `masked_select` keeps only those two values in a flat tensor. `histogram` puts each of them in its own bucket of the `1 .. 4` range.

### Cut a table into rows and build a flat index list

```lua
local tableData = LewaTorch.tensor({ { 10, 20, 30 }, { 40, 50, 60 }, { 70, 80, 90 } })
local rows = LewaTorch.split(tableData, 2, 1)
local picked = LewaTorch.index_select(tableData, 1, LewaTorch.tensor({ 3, 1 }, { 2 }, nil, "int64"))
local flat = LewaTorch.ravel(picked)

print(#rows) -- 2
print(table.concat(rows[2].shape, " ")) -- 1 3
print(table.concat(flat.shape, " ")) -- 6
print(table.concat(flat:to_table(), " ")) -- 70 80 90 10 20 30
```

`split` cuts the three rows into two pieces: two rows, then one row. `index_select` reorders the rows in the opposite order. `ravel` flattens the result to a 1-D tensor.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `attempt to index a nil value` or an argument error from a wrapper | The input tensor was not passed first. Root helpers take the tensor as argument `1`. | Write `LewaTorch.reshape(t, 2, 3)`, not `LewaTorch.reshape(2, 3)`. |
| `cat` or `stack` joins along the wrong axis | The root form defaults to dimension `1` when `dim` is omitted. | Pass the dimension: `LewaTorch.cat({ a, b }, 2)`. |
| `vsplit` cuts the wrong side of a matrix | In this build `vsplit` splits dimension `2`, `hsplit` splits dimension `1`, and `dsplit` splits dimension `3`. | Pick the helper for the dimension you want, or call `LewaTorch.tensor_split` with an explicit dimension. |
| `take` or `gather` raises an out-of-range error | Index positions are 1-based whole numbers. | Build index tensors with `"int64"` and start positions at `1`. |
| `masked_fill` raises a mask error | The mask is not a `Bool` tensor, or its element count is different. | Build the mask with `D.Bool` and the same number of elements. |
| `empty_strided` ignores the strides you passed | This build does not apply the strides argument. | Use `LewaTorch.as_strided` for a strided view. |
| `rot90` raises on a 3-D tensor | This build rotates only 2-D tensors. | Squeeze the extra dimensions first, or rotate each 2-D slice in a loop. |
| `randint_like` uses the wrong range | The options table was passed in the `high` slot. | Pass all four arguments: `LewaTorch.randint_like(t, 1, 5, opts)`. |
| `lexsort` sorts by the wrong key | The last key in the table is the main key. | Put the main key last and tie-break keys first: `lexsort({ tieBreak, mainKey })`. |
| `view_as_real` raises a shape error | The `real` and `imag` tensors in the pair have different shapes. | Build both parts with the same shape, or use a pair returned by `polar` or an FFT call. |
| `meshgrid` gives a single tensor instead of two | The call was written as one assignment, but `meshgrid` returns one tensor per input. | Use `local X, Y = LewaTorch.meshgrid(a, b)`. |

## Next steps

- [Root math helpers](./namespaces-root-math.md): root forms of unary and binary math.
- [Root reductions](./namespaces-root-reductions.md): root forms of sums, norms, and statistics.
- [Complex math methods](./tensors-math-misc.md): the `Tensor` methods for complex accessors such as `real`, `imag`, and `view_as_complex`.
- [Shape methods](./tensors-shape.md): the `Tensor` methods behind the shape helpers.
- [Boolean and selection methods](./tensors-selection.md): the `Tensor` methods behind masks and index helpers.
- [Linear algebra methods](./tensors-linalg.md): the `Tensor` methods behind `matmul`, `dot`, and `outer`.
- [Namespaces hub](./namespaces.md): the full list of helper namespaces.
- [Reference](./reference.md): the complete root helper index.
