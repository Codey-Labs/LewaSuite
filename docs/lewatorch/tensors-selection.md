---
description: "Compare tensor values, build true/false masks, choose values with masks, and select or scatter values with index tensors."
---

# Comparisons, Masks, and Selection

This page shows how to compare tensor values, build true/false masks, and pick or overwrite values with masks and index tensors.

Read [Tensors](./tensors.md) first. It explains shapes, dtypes, 1-based positions, and the basic creation functions used here.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Plain-language primer

### True/false tensors

A `Bool` tensor is a tensor whose elements are true or false. LewaTorch stores `true` as `1` and `false` as `0`. When you read a `Bool` tensor with `get`, `item`, `to_table`, or `to_nested_table`, you get the numbers `0` and `1`, not Lua booleans. `allclose` is the one method here that returns a real Lua boolean (`true` or `false`).

Build a `Bool` tensor from a table of booleans. You must pass the `Bool` dtype, because the default dtype is `Float32` and cannot hold booleans:

```lua
local D = LewaTorch.Enums.DType
local mask = LewaTorch.tensor({ true, false, true }, { 3 }, nil, D.Bool)
print(table.concat(mask:to_table(), " ")) -- 1 0 1
```

### Masks

A **mask** is a `Bool` tensor used to choose positions:

- A value of `1` (true) means "select this position".
- A value of `0` (false) means "skip this position".

Some methods compare a mask by **shape** and broadcast it. Other methods compare a mask by **number of elements** and read it flat, in row-major order. Each method below states which rule it uses.

### Index tensors

An **index tensor** is a tensor of whole numbers that point to positions. Positions are 1-based: `1` is the first position. Use an integer dtype such as `Int64` for index tensors:

```lua
local D = LewaTorch.Enums.DType
local indices = LewaTorch.tensor({ 3, 1 }, { 2 }, nil, D.Int64)
```

Some methods accept any integer dtype. A few also accept a floating-point tensor when every value is a whole number. `index_select` accepts integer dtypes only. Each method below states its rule.

### Which method should I use?

| Goal | Method |
| --- | --- |
| Compare each element with a number or tensor | [eq](#eqother), [ne](#neother), [lt](#ltother), [le](#leother), [gt](#gtother), [ge](#geother) |
| Compare with a tolerance | [isclose](#iscloseother-rtol-atol), [allclose](#allcloseother-rtol-atol) |
| Find NaN or infinity | [isnan](#isnan), [isinf](#isinf), [isfinite](#isfinite) |
| Check whether values are all nonzero or any nonzero | [all](#alldim-keepdim), [any](#anydim-keepdim) |
| Choose one of two values by a mask | [where](#wherecondition-y) |
| Replace masked positions | [masked_fill](#masked_fillmask-value), [masked_fill_](#masked_fill_mask-value), [masked_scatter](#masked_scattermask-source) |
| Keep only masked values | [masked_select](#masked_selectmask) |
| Read values at positions from an index tensor | [gather](#gatherdim-index), [index_select](#index_selectdim-indices), [take](#takeindex), [take_along_dim](#take_along_dimindices-dim) |
| Write values at positions from an index tensor | [scatter](#scatterdim-index-srcorvalue-reduce), [scatter_](#scatter_dim-index-src), [scatter_add](#scatter_adddim-index-src), [index_add](#index_adddim-index-src), [index_copy](#index_copydim-index-source), [index_fill](#index_filldim-index-value), [index_put](#index_putindices-values-accumulate) |

## Comparisons

### eq(other)

**Use case:** Compare each element with a number or another tensor and get a true/false mask.

`eq` checks "equal". It returns a new `Bool` tensor with the broadcast shape. A number `other` is converted to the tensor dtype and compared with every element. A tensor `other` must have the same dtype as `self`.

```text
t:eq(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local mask = t:eq(2)
print(table.concat(mask.shape, " ")) -- 3
print(table.concat(mask:to_table(), " ")) -- 0 1 0
```

:::warning[Gotchas]

- The result is a `Bool` tensor. Reading it gives `0` or `1`, not `true` or `false`.
- A tensor `other` must have the same dtype. A different dtype raises `eq: dtype mismatch`.
- The `==` operator compares two whole tensors and returns one Lua boolean. Use `eq` for an element-by-element mask. See [Equality operator](./tensors.md#equality-operator).

:::

### ne(other)

**Use case:** Find elements that are not equal to a number or another tensor.

`ne` checks "not equal". It returns a new `Bool` tensor with the broadcast shape. A tensor `other` must have the same dtype as `self`.

```text
t:ne(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local mask = t:ne(2)
print(table.concat(mask.shape, " ")) -- 3
print(table.concat(mask:to_table(), " ")) -- 1 0 1
```

:::warning[Gotcha]

- A tensor `other` with a different dtype raises `ne: dtype mismatch`.

:::

:::note[Note]

- A number `other` is converted to the tensor dtype before the compare.

:::

### lt(other)

**Use case:** Mark the elements that are strictly less than a number or another tensor.

`lt` checks "less than". It returns a new `Bool` tensor with the broadcast shape.

```text
t:lt(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 5, 3 })
local mask = t:lt(3)
print(table.concat(mask.shape, " ")) -- 3
print(table.concat(mask:to_table(), " ")) -- 1 0 0
```

:::warning[Gotchas]

- The `<` operator does not build an elementwise mask in LewaTorch. Use `lt`.
- A tensor `other` must have the same dtype; a different dtype raises `lt: dtype mismatch`.

:::

### le(other)

**Use case:** Mark the elements that are less than or equal to a number or another tensor.

`le` checks "less than or equal". It returns a new `Bool` tensor with the broadcast shape.

```text
t:le(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local mask = t:le(2)
print(table.concat(mask.shape, " ")) -- 3
print(table.concat(mask:to_table(), " ")) -- 1 1 0
```

:::warning[Gotchas]

- A tensor `other` with a different dtype raises `le: dtype mismatch`.
- `le(2)` is true for the value `2` itself. Use `lt(2)` to exclude it.

:::

### gt(other)

**Use case:** Mark the elements that are strictly greater than a number or another tensor.

`gt` checks "greater than". It returns a new `Bool` tensor with the broadcast shape.

```text
t:gt(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local mask = t:gt(2)
print(table.concat(mask.shape, " ")) -- 3
print(table.concat(mask:to_table(), " ")) -- 0 0 1
```

:::warning[Gotchas]

- The `>` operator does not build an elementwise mask in LewaTorch. Use `gt`.
- A tensor `other` with a different dtype raises `gt: dtype mismatch`.

:::

:::note[Note]

- This mask is a common input for `masked_fill`, `masked_select`, and `where`.

:::

### ge(other)

**Use case:** Mark the elements that are greater than or equal to a number or another tensor.

`ge` checks "greater than or equal". It returns a new `Bool` tensor with the broadcast shape.

```text
t:ge(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local mask = t:ge(2)
print(table.concat(mask.shape, " ")) -- 3
print(table.concat(mask:to_table(), " ")) -- 0 1 1
```

:::warning[Gotchas]

- A tensor `other` with a different dtype raises `ge: dtype mismatch`.
- `ge(2)` is true for the value `2` itself. Use `gt(2)` to exclude it.

:::

## Tolerance checks and true/false results

### isclose(other, rtol?, atol?)

**Use case:** Compare two tensors with a tolerance, when rounding errors make exact equality fail.

`isclose` returns a `Bool` tensor. Two values `a` (from `self`) and `b` (from `other`) count as close when:

```text
abs(a - b) <= atol + rtol * abs(b)
```

`rtol` is the relative tolerance. `atol` is the absolute tolerance. Defaults are `rtol = 1e-5` and `atol = 1e-8`. The shapes of `self` and `other` are broadcast to a common shape.

```text
t:isclose(other: Tensor, rtol: number?, atol: number?) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 1, 2.001 })
local close = a:isclose(b, 1e-3, 1e-3)
print(table.concat(close:to_table(), " ")) -- 1 1
```

:::tip[Tip]

- To get one true/false answer for the whole tensor, use `allclose`.

:::

:::warning[Gotchas]

- With the default tolerances, `2` and `2.001` are not close. Raise `rtol` or `atol` when a calculation has rounding noise.
- NaN and infinite entries never count as close.

:::

:::note[Note]

- The relative part uses `abs(b)`, the value from `other`.

:::

### allclose(other, rtol?, atol?)

**Use case:** Check with one call whether every element of two tensors matches within a tolerance.

`allclose` returns a Lua boolean: `true` when `isclose` is true for every element, and `false` otherwise. It takes the same `rtol` and `atol` arguments with the same defaults as `isclose`.

```text
t:allclose(other: Tensor, rtol: number?, atol: number?) -> boolean
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 1, 2.001 })
print(a:allclose(b, 1e-3, 1e-3)) -- true
```

:::warning[Gotcha]

- NaN and infinite entries make the result `false`.

:::

:::note[Notes]

- The result is a Lua boolean `true` or `false`, not a tensor.
- One far element makes the result `false`.

:::

### isnan()

**Use case:** Find entries that are NaN ("not a number"), for example after `0 / 0`.

NaN is a special number value that means "not a number". `isnan` returns a `Bool` tensor with the same shape as the input. An entry is `1` when it is NaN.

```text
t:isnan() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, 3 })
local mask = t:isnan()
print(table.concat(mask.shape, " ")) -- 3
print(table.concat(mask:to_table(), " ")) -- 0 1 0
```

:::tip[Tip]

- Use `isnan` before `masked_fill` when you want to replace NaN values.

:::

:::warning[Gotcha]

- NaN is not equal to anything, including itself. Use `isnan` to find it.

:::

:::note[Note]

- `0 / 0` gives NaN in Luau.

:::

### isinf()

**Use case:** Find entries that are positive or negative infinity.

An infinite value is larger than every finite number, or smaller than every finite number. `isinf` returns a `Bool` tensor with the same shape. Both `math.huge` and `-math.huge` give `1`.

```text
t:isinf() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, math.huge, -math.huge })
local mask = t:isinf()
print(table.concat(mask.shape, " ")) -- 3
print(table.concat(mask:to_table(), " ")) -- 0 1 1
```

:::tip[Tip]

- Use `isfinite` to test for both conditions in one call.

:::

:::warning[Gotchas]

- Infinity can come from overflow or from division by zero. Check for it before you use values in later math.
- `isinf` does not mark NaN. Use `isnan` for NaN.

:::

### isfinite()

**Use case:** Check that entries are normal numbers, with no NaN and no infinity.

`isfinite` returns a `Bool` tensor with the same shape. An entry is `1` when it is neither NaN nor infinite.

```text
t:isfinite() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 / 0, math.huge })
local mask = t:isfinite()
print(table.concat(mask.shape, " ")) -- 3
print(table.concat(mask:to_table(), " ")) -- 1 0 0
```

:::tip[Tip]

- Use `masked_select` with `isfinite` to keep only the valid values.

:::

:::note[Note]

- `isfinite` is true for normal numbers only. NaN and both infinities give `0`.

:::

### all(dim?, keepdim?)

**Use case:** Ask whether every value in a tensor, or in one dimension, is nonzero.

`all` treats `0` as false and every other value as true. It returns a `Bool` tensor:

- With no `dim`, it checks the whole tensor and returns a 0-D tensor with one value.
- With `dim`, it checks along that dimension and removes the dimension.
- With `keepdim = true`, it keeps the dimension with size `1`.

```text
t:all(dim: number?, keepdim: boolean?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 0 }, { 1, 1 } })
local rows = t:all(2)
print(table.concat(rows.shape, " ")) -- 2
print(table.concat(rows:to_table(), " ")) -- 0 1
```

:::tip[Tips]

- The result is a `Bool` tensor. Read it with `get`, `item`, or `to_table` to get `0` or `1`.
- `all()` with no argument returns a 0-D tensor. Use `:item()` to read its value.

:::

:::warning[Gotchas]

- It raises an error when the input has `requires_grad = true`. A true/false flag has no gradient and cannot sit on a backward path.
- Dimensions are 1-based. On a shape `{ 2, 2 }` tensor, `all(2)` checks each row.

:::

### any(dim?, keepdim?)

**Use case:** Ask whether at least one value in a tensor, or in one dimension, is nonzero.

`any` treats `0` as false and every other value as true. It returns a `Bool` tensor with the same shape rules as `all`: no `dim` gives a 0-D tensor, `dim` removes that dimension, and `keepdim = true` keeps it with size `1`.

```text
t:any(dim: number?, keepdim: boolean?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ { 1, 0 }, { 0, 0 } })
local rows = t:any(2)
print(table.concat(rows.shape, " ")) -- 2
print(table.concat(rows:to_table(), " ")) -- 1 0
```

:::tip[Tips]

- The result is a `Bool` tensor. Read it with `get`, `item`, or `to_table` to get `0` or `1`.
- `any()` with no argument returns a 0-D tensor. Use `:item()` to read its value.

:::

:::warning[Gotcha]

- It raises an error when the input has `requires_grad = true`.

:::

## Choose values with masks

### where(condition, y)

**Use case:** Pick each output value from `self` where a condition is true, and from `y` where it is false.

`where` returns a new tensor. Where `condition` is true, the output takes the value from `self`. Where `condition` is false, the output takes the value from `y`. `condition` must be a `Bool` tensor. All three tensors must be broadcast-compatible, and the output has the broadcast shape.

```text
t:where(condition: Tensor, y: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local x = LewaTorch.tensor({ 1, 2, 3, 4 })
local condition = LewaTorch.tensor({ true, false, true, false }, { 4 }, nil, D.Bool)
local y = LewaTorch.tensor({ 0, 0, 0, 0 })
local out = x:where(condition, y)
print(table.concat(out:to_table(), " ")) -- 1 0 3 0
```

:::tip[Tip]

- Use `LewaTorch.where(condition, x, y)` when you want the condition first.

:::

:::warning[Gotchas]

- `condition` must be a `Bool` tensor. A numeric mask raises `where: condition must be a Bool mask, build one with :gt/:lt/:eq`.
- The tensor you call the method on is the "true" source. Write `x:where(condition, y)`, not `condition:where(x, y)`.
- The shapes of `condition`, `self`, and `y` must broadcast together.

:::

### masked_fill(mask, value)

**Use case:** Replace values where a mask is true with a single fixed number, without changing the original tensor.

`masked_fill` returns a new tensor with the same shape and dtype as `self`. Every position where `mask` holds a nonzero value becomes `value`. Other positions keep their value.

```text
t:masked_fill(mask: Tensor, value: number) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local mask = LewaTorch.tensor({ true, false, true, false }, { 2, 2 }, nil, D.Bool)
local out = t:masked_fill(mask, 0)
print(table.concat(out:to_table(), " ")) -- 0 2 0 4
```

:::tip[Tip]

- `masked_fill` returns a new tensor. Use `masked_fill_` to change the tensor in place.

:::

:::warning[Gotchas]

- `mask` must be a `Bool` tensor. A floating-point mask raises `masked_fill: mask must be a Bool mask, build one with :gt/:lt/:eq`.
- The mask is read by **element count**, in row-major order. Its shape does not need to match the input, but `mask.numel` must equal the input `numel`.
- Broadcasting is not supported for the mask. A mask with one element is rejected when the input has more elements.

:::

:::note[Note]

- `value` is a number. On a `Bool` tensor, `true` and `false` are also accepted.

:::

### masked_fill_(mask, value)

**Use case:** Replace masked values directly in a tensor you own, such as a scratch buffer.

`masked_fill_` does the same work as `masked_fill`, but it writes the result into `self` and returns `self`. The mask rules match `masked_fill`.

```text
t:masked_fill_(mask: Tensor, value: number) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local mask = LewaTorch.tensor({ false, true, false, true }, { 2, 2 }, nil, D.Bool)
t:masked_fill_(mask, -1)
print(table.concat(t:to_table(), " ")) -- 1 -1 3 -1
```

:::warning[Gotchas]

- `mask` must be a `Bool` tensor with the same element count as `self`.
- `value` must be a number.

:::

:::note[Notes]

- The trailing underscore means the method changes `self` in place and returns the same tensor.
- The shape of the mask does not matter; the mask is read in row-major order.

:::

### masked_scatter(mask, source)

**Use case:** Copy different values from `source` into the masked positions of a new tensor.

`masked_scatter` returns a new tensor. It walks the input in row-major order. Each time `mask` is true, it takes the next value from `source` and writes it there. Unmasked positions keep their input value.

```text
t:masked_scatter(mask: Tensor, source: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local mask = LewaTorch.tensor({ true, false, false, true }, { 2, 2 }, nil, D.Bool)
local source = LewaTorch.tensor({ 10, 20 })
local out = t:masked_scatter(mask, source)
print(table.concat(out:to_table(), " ")) -- 10 2 3 20
```

:::tip[Tip]

- Use `masked_fill` for one repeated value. Use `masked_scatter` when each selected position gets its own value.

:::

:::warning[Gotchas]

- `mask` must have the same number of dimensions as the input. Each mask dimension must equal the input dimension or be `1`.
- The mask is read by position, not by index. Each true position consumes one value from `source`.
- `source` must have at least as many elements as there are true mask positions. Extra source elements are ignored.

:::

### masked_select(mask)

**Use case:** Pull out only the masked values into a flat 1-D tensor, such as keeping the positive values.

`masked_select` returns a new 1-D tensor that holds every value whose mask position is true. Values appear in row-major order. The result shape is `{ count }`, where `count` is the number of true mask positions.

```text
t:masked_select(mask: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local t = LewaTorch.tensor({ { -1, 2 }, { 3, -4 } })
local mask = LewaTorch.tensor({ false, true, true, false }, { 2, 2 }, nil, D.Bool)
local picked = t:masked_select(mask)
print(table.concat(picked.shape, " ")) -- 2
print(table.concat(picked:to_table(), " ")) -- 2 3
```

:::tip[Tip]

- Pass a `Bool` mask for clear intent. Any nonzero mask value counts as true.

:::

:::warning[Gotchas]

- The output is always 1-D, even when the input has more dimensions. A `{ 2, 2 }` input with two selected values gives shape `{ 2 }`.
- The mask is read by element count in row-major order. Its shape does not need to match the input, but `mask.numel` must equal the input `numel`.
- A mask with the wrong element count raises `masked_select: mask must have the same element count as input`.

:::

:::note[Note]

- If no mask position is true, the result has shape `{ 0 }` and no elements.

:::

## Select with index tensors

### gather(dim, index)

**Use case:** Pick values along one dimension when each output position has its own index, such as taking one score per row.

`gather` reads from `self` along `dim` and returns a new tensor with the same shape as `index`. For each position in `index`, the value is the element of `self` at coordinate `index` on dimension `dim`, and at the same coordinate as the output on every other dimension.

```text
t:gather(dim: number, index: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local source = LewaTorch.tensor({ { 10, 20, 30 }, { 40, 50, 60 } })
local index = LewaTorch.tensor({ { 1, 3 }, { 2, 1 } }, { 2, 2 }, nil, D.Int64)
local picked = source:gather(2, index)
print(table.concat(picked.shape, " ")) -- 2 2
print(table.concat(picked:to_table(), " ")) -- 10 30 50 40
```

:::tip[Tip]

- Use `index_select` to pick whole rows or columns with one shared index list. Use `gather` when every output position has its own index.

:::

:::warning[Gotchas]

- `index` must have the same number of dimensions as the input.
- Index values are 1-based and must be in `1 .. size(dim)`.
- `index` must use an integer dtype, or a floating-point tensor whose values are all whole numbers.
- Dimensions are 1-based. `dim = 2` means the second dimension (the columns of a 2-D tensor).

:::

:::note[Note]

- The output shape equals the shape of `index`.

:::

### index_select(dim, indices)

**Use case:** Pick, reorder, or repeat whole rows or columns with a single 1-D list of positions.

`index_select` returns a new tensor. It chooses slices along `dim` at the positions in `indices`, in the order given. The size of `dim` in the output equals the length of `indices`. All other dimensions keep their size.

```text
t:index_select(dim: number, indices: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local source = LewaTorch.tensor({ { 10, 20 }, { 30, 40 }, { 50, 60 } })
local rows = LewaTorch.tensor({ 3, 1 }, { 2 }, nil, D.Int64)
local selected = source:index_select(1, rows)
print(table.concat(selected.shape, " ")) -- 2 2
print(table.concat(selected:to_table(), " ")) -- 50 60 10 20
```

:::warning[Gotchas]

- `indices` must be a 1-D tensor with an integer dtype. A floating-point tensor raises `index_select indices must be integer dtype`.
- Index values are 1-based and must be in `1 .. size(dim)`.

:::

:::note[Notes]

- The same index can appear more than once. The slice is copied for each occurrence.
- The result is always a new tensor; it does not share storage with the input.

:::

### take(index)

**Use case:** Pick elements by their flat row-major position, using an index tensor of any shape.

`take` reads elements from `self` as if all elements were in one flat list. Position `1` is the first element in row-major order. It returns a new tensor with the same shape as `index`.

```text
t:take(index: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local t = LewaTorch.tensor({ { 10, 20 }, { 30, 40 } })
local index = LewaTorch.tensor({ 4, 1, 3 }, { 3 }, nil, D.Int64)
local picked = t:take(index)
print(table.concat(picked.shape, " ")) -- 3
print(table.concat(picked:to_table(), " ")) -- 40 10 30
```

:::tip[Tip]

- Use `gather` when positions apply to one dimension. Use `take` when positions apply to the whole flat tensor.

:::

:::warning[Gotchas]

- Flat positions are 1-based and must be in `1 .. t.numel`.
- Index values must be whole numbers. A fractional value raises an error.

:::

:::note[Note]

- The output shape equals the shape of `index`. A 2-D index gives a 2-D output.

:::

### take_along_dim(indices, dim?)

**Use case:** Pick values along one dimension with an indices tensor that can broadcast.

With `dim` given, `take_along_dim` reads along `dim` and returns a tensor with the broadcast shape of `self` and `indices`. With `dim` omitted, it treats `indices` as flat row-major positions and returns a 1-D tensor with one value per index.

```text
t:take_along_dim(indices: Tensor, dim: number?) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local t = LewaTorch.tensor({ { 10, 20, 30 }, { 40, 50, 60 } })
local indices = LewaTorch.tensor({ { 1, 2, 1 }, { 3, 1, 2 } }, { 2, 3 }, nil, D.Int64)
local picked = t:take_along_dim(indices, 2)
print(table.concat(picked.shape, " ")) -- 2 3
print(table.concat(picked:to_table(), " ")) -- 10 20 10 60 40 50
```

:::tip[Tip]

- Use `gather` when the index shape must equal the output shape. Use `take_along_dim` when you want shape broadcasting.

:::

:::warning[Gotchas]

- With `dim`, `indices` must have the same number of dimensions as the input. Each dimension size must match, or one of the two sizes must be `1`.
- Index values are 1-based and must be in `1 .. size(dim)`.

:::

:::note[Note]

- Without `dim`, index values are flat row-major positions from `1 .. t.numel`, and the output shape is `{ indices.numel }`.

:::

## Place values with index tensors

### scatter(dim, index, srcOrValue, reduce?)

**Use case:** Build a new tensor by overwriting values at chosen positions along one dimension.

`scatter` copies `self` and writes values at the positions named by `index` along `dim`. It returns the new tensor and leaves `self` unchanged. The value to write comes from a tensor `srcOrValue`, or the same number at every position.

```text
t:scatter(dim: number, index: Tensor, srcOrValue: Tensor | number, reduce: string?) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local base = LewaTorch.tensor({ { 0, 0, 0 }, { 0, 0, 0 } })
local index = LewaTorch.tensor({ { 1, 2 }, { 2, 3 } }, { 2, 2 }, nil, D.Int64)
local source = LewaTorch.tensor({ { 7, 8 }, { 9, 10 } })
local out = base:scatter(2, index, source)
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 7 8 0 0 9 10
```

:::tip[Tip]

- `scatter` returns a new tensor. Use `scatter_` for an in-place write.

:::

:::warning[Gotchas]

- `index` must have the same number of dimensions as the input. Its non-`dim` sizes must not be larger than the input sizes.
- Index values are 1-based and must be in `1 .. size(dim)`.
- When `srcOrValue` is a tensor, it must have the same number of dimensions as `index`. Each of its sizes must be at least the matching size of `index`.
- `reduce` is optional. The accepted strings are `"sum"`, `"multiply"`, `"amax"`, `"amin"`, and `"mean"`. An unknown string raises an error that lists the accepted names.
- With no `reduce`, a later duplicate index overwrites an earlier write at the same position. With `reduce`, duplicate writes combine.

:::

### scatter_add(dim, index, src)

**Use case:** Add values at chosen positions along one dimension, with duplicate positions adding together.

`scatter_add` copies `self` and adds each value of `src` into the position named by `index` along `dim`. If two entries point to the same position, their values both add to the original value.

```text
t:scatter_add(dim: number, index: Tensor, src: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local base = LewaTorch.tensor({ { 1, 1, 1 }, { 1, 1, 1 } })
local index = LewaTorch.tensor({ { 1, 2, 2 }, { 3, 3, 1 } }, { 2, 3 }, nil, D.Int64)
local src = LewaTorch.tensor({ { 10, 20, 30 }, { 40, 50, 60 } })
local out = base:scatter_add(2, index, src)
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 11 51 1 61 1 91
```

:::warning[Gotchas]

- `index` must have the same number of dimensions as the input.
- `src` must have the same shape as `index`. Unlike `scatter`, a larger `src` is not accepted here.
- Index values are 1-based and must be in `1 .. size(dim)`.
- Repeated index values accumulate. `scatter` without `reduce` does not add; `scatter_add` does.

:::

:::note[Notes]

- It keeps the gradient path for `self` and `src` when either needs gradients.
- The result is a new tensor with the shape of `self`.

:::

### scatter_(dim, index, src)

**Use case:** Write values into an owned tensor in place at positions from an index tensor, without allocating a new tensor.

`scatter_` writes values from `src` into `self` at the positions named by `index` along `dim`, and returns `self`. The rules match `scatter` without a `reduce` option.

```text
t:scatter_(dim: number, index: Tensor, src: Tensor | number) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local base = LewaTorch.tensor({ { 0, 0, 0 }, { 0, 0, 0 } })
local index = LewaTorch.tensor({ { 1, 2 }, { 2, 3 } }, { 2, 2 }, nil, D.Int64)
local source = LewaTorch.tensor({ { 7, 8 }, { 9, 10 } })
base:scatter_(2, index, source)
print(table.concat(base:to_table(), " ")) -- 7 8 0 0 9 10
```

:::warning[Gotchas]

- `self` must be contiguous, must not be destroyed, and must not have `requires_grad = true`.
- `src` can be a number or a tensor. A tensor `src` must have the same shape as `index` and the same dtype as `self`.
- `scatter_` has no `reduce` argument. Use `scatter` to combine values at the same position.
- Index values are 1-based and must be in `1 .. size(dim)`.

:::

:::note[Note]

- The trailing underscore means the method changes `self` in place and returns the same tensor.

:::

### index_add(dim, index, src)

**Use case:** Add rows or slices from `src` into chosen positions along `dim` of a copy of `self`.

`index_add` returns a new tensor. For each position `k` in the 1-D `index`, it adds the slice `src` at position `k` along `dim` into the slice of the input at position `index[k]`. Repeated index values add into the same slice.

```text
t:index_add(dim: number, index: Tensor, src: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local base = LewaTorch.tensor({ { 1, 1 }, { 2, 2 }, { 3, 3 } })
local index = LewaTorch.tensor({ 1, 3, 1 }, { 3 }, nil, D.Int64)
local src = LewaTorch.tensor({ { 10, 10 }, { 20, 20 }, { 30, 30 } })
local out = base:index_add(1, index, src)
print(table.concat(out.shape, " ")) -- 3 2
print(table.concat(out:to_table(), " ")) -- 41 41 2 2 23 23
```

:::warning[Gotchas]

- `index` must be a 1-D tensor.
- `src` must have the same number of dimensions as `self`. On `dim`, its size must equal the number of entries in `index`. On every other dimension, its size must equal the size of `self`.
- Index values are 1-based and must be in `1 .. size(dim)`.
- Index entries must be whole numbers. `src` holds the values to add and can hold any numbers.

:::

:::note[Notes]

- Repeated index values accumulate. Row 1 above gets `10 + 30` added.
- It keeps the gradient path for `self` and `src` when either needs gradients.

:::

### index_copy(dim, index, source)

**Use case:** Overwrite chosen rows or slices along `dim` with slices from `source`.

`index_copy` returns a new tensor. For each entry in the 1-D `index`, it copies the matching slice from `source` into the input at that position along `dim`. Other positions keep their input value.

```text
t:index_copy(dim: number, index: Tensor, source: Tensor) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local base = LewaTorch.tensor({ { 1, 1 }, { 2, 2 }, { 3, 3 } })
local index = LewaTorch.tensor({ 3, 1 }, { 2 }, nil, D.Int64)
local source = LewaTorch.tensor({ { 30, 30 }, { 10, 10 } })
local out = base:index_copy(1, index, source)
print(table.concat(out.shape, " ")) -- 3 2
print(table.concat(out:to_table(), " ")) -- 10 10 2 2 30 30
```

:::tip[Tip]

- Use `index_add` when you want values to add instead of overwrite.

:::

:::warning[Gotchas]

- `index` must be a 1-D tensor.
- `source` must have the same number of dimensions as `self`. Its size on `dim` must equal the number of entries in `index`, and its other sizes must match `self`.
- Index values are 1-based and must be in `1 .. size(dim)`.
- If an index value repeats, the later source slice overwrites the earlier one.

:::

### index_fill(dim, index, value)

**Use case:** Fill chosen rows or slices along `dim` with one value.

`index_fill` returns a new tensor. It sets every slice at a position in `index` along `dim` to `value`, and keeps other positions unchanged.

```text
t:index_fill(dim: number, index: Tensor, value: number) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local base = LewaTorch.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 } })
local index = LewaTorch.tensor({ 1, 3 }, { 2 }, nil, D.Int64)
local out = base:index_fill(1, index, 0)
print(table.concat(out.shape, " ")) -- 3 2
print(table.concat(out:to_table(), " ")) -- 0 0 3 4 0 0
```

:::tip[Tip]

- `index` is read flat. A 1-D index tensor is the clearest form.

:::

:::warning[Gotcha]

- Index values are 1-based and must be in `1 .. size(dim)`. They must be whole numbers.

:::

:::note[Notes]

- `value` is a number. A tensor with exactly one element is also accepted.
- The result is a new tensor. The original tensor is not changed.

:::

### index_put(indices, values, accumulate?)

**Use case:** Write values into explicit positions given by one or more 1-D index tensors.

`index_put` returns a new tensor. `indices` can be one index tensor or a table of 1-D index tensors, one per dimension. `values` can be a number or a tensor with exactly the needed number of elements. With `accumulate = true`, values add to the existing values instead of replacing them.

```text
t:index_put(indices: Tensor | {Tensor}, values: Tensor | number, accumulate: boolean?) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType
local base = LewaTorch.tensor({ 0, 0, 0, 0 })
local indices = { LewaTorch.tensor({ 1, 3 }, { 2 }, nil, D.Int64) }
local values = LewaTorch.tensor({ 7, 9 })
local out = base:index_put(indices, values)
print(table.concat(out.shape, " ")) -- 4
print(table.concat(out:to_table(), " ")) -- 7 0 9 0
```

:::warning[Gotchas]

- With a table of index tensors, each tensor must be 1-D and all must have the same length. Entry `i` of each list forms one coordinate.
- `values` must be a number or a tensor with exactly the needed element count. For `k` index lists, the count is the index length times the sizes of the dimensions after `k`.
- Index values are 1-based and must be in range for their dimension.

:::

:::note[Notes]

- A single index tensor selects positions along dimension 1. For a 2-D input, each index selects a whole row.
- `accumulate` can be `true`, `false`, or a table `{ accumulate = true }`. With accumulation, repeated positions add.
- The result is a new tensor. The original tensor is not changed.

:::

## Combine the methods

This section mixes the methods you just learned. Each recipe is a small task.

### Recipe: keep values above a threshold

Use `gt` to build a mask, then `masked_select` to keep only the values that pass.

```lua
local t = LewaTorch.tensor({ -2, 0, 3, 5 })
local mask = t:gt(1)
local high = t:masked_select(mask)
print(table.concat(high.shape, " ")) -- 2
print(table.concat(high:to_table(), " ")) -- 3 5
```

### Recipe: replace negative values with zero

Use `lt` to find the negative entries, then `where` to choose between the original value and a zero tensor.

```lua
local t = LewaTorch.tensor({ { -3, 4 }, { 2, -1 } })
local zero = LewaTorch.tensor(0)
local mask = t:lt(0)
local out = t:where(mask, zero)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 0 4 2 0
```

### Recipe: zero out selected scores

Use `gt`, then `masked_fill` to set the selected scores to zero.

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local mask = t:gt(4)
local out = t:masked_fill(mask, 0)
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 0 0
```

### Recipe: pick one value per row

Use `gather` with a column index of shape `{ rows, 1 }` to take one value from each row.

```lua
local D = LewaTorch.Enums.DType
local scores = LewaTorch.tensor({ { 1, 5, 2 }, { 4, 2, 6 } })
local columns = LewaTorch.tensor({ { 2 }, { 3 } }, { 2, 1 }, nil, D.Int64)
local chosen = scores:gather(2, columns)
print(table.concat(chosen.shape, " ")) -- 2 1
print(table.concat(chosen:to_table(), " ")) -- 5 6
```

### Recipe: count how many times each index appears

Use `index_add` with a zero counter tensor and a row of ones as the source.

```lua
local D = LewaTorch.Enums.DType
local counts = LewaTorch.tensor({ 0, 0, 0 })
local index = LewaTorch.tensor({ 1, 3, 1, 1 }, { 4 }, nil, D.Int64)
local ones = LewaTorch.tensor({ 1, 1, 1, 1 })
local out = counts:index_add(1, index, ones)
print(table.concat(out:to_table(), " ")) -- 3 0 1
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| A `Bool` mask prints `0` and `1` instead of `true` and `false` | LewaTorch stores booleans as `0` and `1`, and reads return numbers. | Compare with `1` or `0`, or use a method that returns a Lua boolean such as `allclose`. |
| `where` raises `condition must be a Bool mask` | A `Float32` mask was passed. | Build the condition from a comparison method such as `gt`, or create it with the `Bool` dtype. |
| `masked_fill` says the mask must be a `Bool` mask | A number mask was passed to `masked_fill`. | Use a comparison method or a `Bool` tensor. |
| `masked_fill` rejects the mask element count | The mask and input have different numbers of elements. | Make `mask.numel == input.numel`; the shape can differ. |
| `masked_fill` fails with a one-element mask | A mask does not broadcast. | Build a mask with the same element count, or use `where`. |
| `gather` raises `index must have same ndim as input` | The index tensor has a different number of dimensions. | Match the index rank to the input rank, or use `index_select` or `take`. |
| `index_select` rejects a float index tensor | `index_select` requires an integer dtype for indices. | Build indices with `Int64`, for example `tensor(vals, { n }, nil, D.Int64)`. |
| `scatter_add` rejects `src` shape | `scatter_add` needs `src` to have the same shape as `index`. | Match the shapes exactly, or use `scatter` with a larger source. |
| Duplicate indices overwrite values | `scatter`, `index_copy`, and `index_put` without `accumulate` replace the old value. | Use `scatter_add`, `index_add`, or `index_put` with `accumulate = true`. |
| An index of `0` raises an out-of-range error | Indices are 1-based. | Start from `1`. |
| `all` or `any` raises an error on a grad tensor | A true/false flag has no gradient. | Call `all` or `any` on a tensor without `requires_grad`, for example a copy from `detach()`. |
| `eq` raises `dtype mismatch` | The other tensor has a different dtype. | Cast one tensor first, or compare with a number. |

## Next steps

- [Tensors](./tensors.md): creation, dtypes, indexing, and operators.
- [Shape methods](./tensors-shape.md): reshape, transpose, permute, and join.
- [Reductions](./tensors-reductions.md): sums, means, max, sorting, and statistics.
- [Linear algebra](./tensors-linalg.md): matrix products and distance helpers.
- [Reference](./reference.md): full type signatures for every method.
