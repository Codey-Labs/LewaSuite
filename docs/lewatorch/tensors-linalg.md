---
description: "Use LewaTorch Tensor methods for matrix multiplication, vector products, diagonals, triangles, distances, and sorted search helpers, with plain-language explanations for beginners."
---

# Linear Algebra Methods

A matrix is a grid of numbers. Linear algebra is the math of grids and lists of numbers. This page explains the words first, then gives one section for each related Tensor method.

Read [Tensors](./tensors.md) first. You need to know what a tensor is, what a shape is, and that indices are 1-based in LewaTorch.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Basic ideas in plain words

### Vectors and matrices

A **vector** is a list of numbers. In LewaTorch, a vector is a 1-D tensor. Its shape has one number, such as `{3}` for a list of three numbers.

```lua
local vector = LewaTorch.tensor({ 1, 2, 3 })
print(table.concat(vector.shape, " ")) -- 3
```

A **matrix** is a table of numbers with rows and columns. A matrix is a 2-D tensor. Its shape has two numbers, such as `{2, 3}` for two rows and three columns.

```lua
local matrix = LewaTorch.tensor({
    { 1, 2, 3 },
    { 4, 5, 6 },
})
print(table.concat(matrix.shape, " ")) -- 2 3
```

Dimensions are counted from `1`. Dimension `1` picks a row. Dimension `2` picks a column. `matrix:get({ 2, 3 })` reads row `2`, column `3`, which is `6`.

### The dot product

The **dot product** of two vectors multiplies matching entries and adds the results. It gives one number.

For vectors `{1, 2, 3}` and `{4, 5, 6}`, the dot product is `1*4 + 2*5 + 3*6 = 32`.

### Matrix multiplication

**Matrix multiplication** combines a matrix with another matrix. You multiply the rows of the first matrix by the columns of the second matrix.

For `A` with shape `{M, K}` and `B` with shape `{K, N}`:

- The inner sizes must match. The number of columns in `A` must equal the number of rows in `B` (`K`).
- The result has shape `{M, N}`.
- Entry `(i, j)` of the result is the dot product of row `i` of `A` and column `j` of `B`.

Matrix multiplication is not the same as multiplying matching cells. Matching-cell multiplication is the elementwise product, written with `*` or with `hadamard`.

### Diagonals and triangles

A square matrix has a **main diagonal**. These are the cells where the row number and the column number are the same.

The **upper triangle** holds the diagonal and the cells above it. The **lower triangle** holds the diagonal and the cells below it.

`diag`, `triu`, and `tril` read or build these parts. The offset argument `k` shifts the diagonal: `k = 0` is the main diagonal, a positive `k` moves up or right, and a negative `k` moves down or left.

### Batches of matrices

A 3-D tensor can hold several matrices of the same shape. Its shape is `{B, M, N}`, where `B` is the number of matrices. Think of it as a stack of `B` matrices, each with `M` rows and `N` columns.

`bmm` multiplies the matching matrix in each stack.

### Which method should I use?

| Goal | Method | Notes |
| --- | --- | --- |
| Multiply two matrices | [`mm(other)`](#mmother) | Only two 2-D matrices. |
| Multiply matrices of any allowed shape | [`matmul(other)`](#matmulother) | Handles vectors, matrices, and batches. |
| Multiply a stack of matrices | [`bmm(other)`](#bmmother) | Both inputs are 3-D with the same batch size. |
| Multiply a matrix by a vector | [`mv(vec)`](#mvvec) | The result is a vector. |
| Multiply two vectors into one number | [`dot(other)`](#dotother) | Same length, 1-D only. |
| Make a grid from two vectors | [`outer(other)`](#outerother) | Output shape is `{len(a), len(b)}`. |
| Multiply matching cells | [`hadamard(other)`](#hadamardother) | Same as the `*` operator. |
| Cross product of 3-component vectors | [`cross(other, dim?)`](#crossother-dim) | Last dimension must have size `3`. |
| Fused matrix multiply and add | [`addmm(mat1, mat2, alpha?, beta?)`](#addmmmat1-mat2-alpha-beta) | All operands are 2-D. |
| Read or build a diagonal | [`diag(offset?)`](#diagoffset) | 1-D builds a matrix; 2-D reads a vector. |
| Keep the upper or lower triangle | [`triu(k?)`](#triuk), [`tril(k?)`](#trilk) | Return a new tensor. |
| Same as above, in place | [`triu_(k?)`](#triu_k), [`tril_(k?)`](#tril_k) | Change the tensor itself. |
| Sum the main diagonal | [`trace()`](#trace) | One-element result. |
| Size of all entries together | [`frobenius()`](#frobenius) | Square root of the sum of squares. |
| Block product of two matrices | [`kron(other)`](#kronother) | Each entry scales a copy of the other matrix. |
| Distance between rows of two matrices | [`cdist(other, p_norm?)`](#cdistother-p_norm) | Output shape `{rowsA, rowsB}`. |
| Distance between rows of one matrix | [`pdist(p_norm?)`](#pdistp_norm) | Output is a 1-D list of pairs. |
| Find where values fit in a sorted list | [`searchsorted(values, opts?)`](#searchsortedvalues-opts) | Positions start at `0`. |
| Give each value a bucket number | [`bucketize(boundaries, right?)`](#bucketizeboundaries-right) | Bucket numbers start at `0`. |

## Matrix multiplication

### matmul(other)

**Use case:** Multiply two tensors with vector, matrix, or batched matrix rules. Use this when you are not sure which of `mm`, `mv`, or `bmm` fits your shapes.

`matmul` looks at the number of dimensions of each input and picks the right rule:

- 1-D with 1-D gives the dot product, with shape `{1}`.
- 2-D with 2-D gives a matrix product, shape `{M, N}` from shapes `{M, K}` and `{K, N}`.
- 2-D with 1-D gives a vector, shape `{M}` from shapes `{M, K}` and `{K}`.
- 1-D with 2-D gives a vector, shape `{N}` from shapes `{K}` and `{K, N}`.
- Higher dimensions are treated as batches of matrices. The batch sizes align from the right and must match or be `1`. The result has the batch shape followed by `{M, N}`.

```text
t:matmul(other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 5, 6 }, { 7, 8 } })
local out = a:matmul(b)

print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 19 22 43 50
```

The first row of the result is `{19, 22}`. It comes from row `1` of `a` (`1, 2`) multiplied by each column of `b`: `1*5 + 2*7 = 19` and `1*6 + 2*8 = 22`.

A vector on the left works too. The extra dimension is added, then removed:

```lua
local v = LewaTorch.tensor({ 1, 2 })
local m = LewaTorch.tensor({ { 3, 4 }, { 5, 6 } })
local out = v:matmul(m)

print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 13 16
```

:::tip[Tip]

- For two 2-D matrices, `mm` is the clear, strict form. For batches of matrices, `bmm` is the clear form.

:::

:::warning[Gotchas]

- The inner sizes must match: shape `{M, K}` times `{K, N}`. A mismatch raises `matmul: inner mismatch [2x3] @ [4x2]`.
- Both inputs must have at least one dimension. A 0-D tensor raises `matmul: both arguments must be at least 1-D`.
- Both inputs must have the same dtype. A mismatch raises `matmul: mixed dtypes ...; cast one tensor first`.
- Batches are allowed for 3-D and higher inputs, but their sizes must match or be `1`. Otherwise you get `matmul: batch dimensions cannot be broadcast`.

:::

### mm(other)

**Use case:** Multiply exactly two 2-D matrices.

`mm` is the strict version of `matmul` for matrices. Both inputs must be 2-D, so the shape rule is always `{M, K}` times `{K, N}` into `{M, N}`.

```text
t:mm(other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 5, 6 }, { 7, 8 } })
local out = a:mm(b)

print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 19 22 43 50
```

:::tip[Tip]

- Use `matmul` when your code handles vectors, matrices, and batches with one call.

:::

:::warning[Gotchas]

- If either input is not 2-D, `mm` raises `mm: both tensors must be 2-D`. Use `matmul` for other ranks, or `bmm` for 3-D batches.
- `mm` uses the same checks as `matmul`, so a shape mismatch or a mixed dtype raises the `matmul` error messages.

:::

### bmm(other)

**Use case:** Multiply a batch of matrices by another batch of matrices. Each step pairs the matrix at position `i` in the first tensor with the matrix at position `i` in the second tensor.

Both inputs are 3-D with shape `{B, N, K}` and `{B, K, M}`. The batch sizes must be the same and must not be broadcast. The result has shape `{B, N, M}`.

```text
t:bmm(other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({
    { { 1, 2 }, { 3, 4 } },
    { { 5, 6 }, { 7, 8 } },
})
local b = LewaTorch.tensor({
    { { 1, 0 }, { 0, 1 } },
    { { 2, 0 }, { 0, 2 } },
})
local out = a:bmm(b)

print(table.concat(out.shape, " ")) -- 2 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4 10 12 14 16
```

The first result matrix equals the first matrix of `a`, because `b` holds the identity matrix there. The second result matrix doubles the second matrix of `a`.

:::tip[Tip]

- Use `matmul` if you want broadcasted batch sizes. Use `bmm` when you want the batch count to be exact.

:::

:::warning[Gotchas]

- Both inputs must be 3-D. A 2-D input raises `bmm needs 3D inputs`.
- The batch sizes must be equal. They do not broadcast: a mismatch raises `bmm batch mismatch: [2x2x2] @ [3x2x2]`.
- The inner sizes must match: `a.shape[3]` must equal `b.shape[2]`. A mismatch raises `bmm inner mismatch: ...`.
- Both inputs must have the same dtype, or you get `bmm: mixed dtypes ...; cast one tensor first`.

:::

### mv(vec)

**Use case:** Multiply a matrix by a vector. You get one number per row of the matrix.

The matrix has shape `{M, K}` and the vector has shape `{K}`. The result has shape `{M}`. Each result entry is the dot product of one matrix row with the vector.

```text
t:mv(vec: Tensor) -> Tensor
```

```lua
local matrix = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local vector = LewaTorch.tensor({ 5, 6 })
local out = matrix:mv(vector)

print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 17 39
```

Entry `1` is `1*5 + 2*6 = 17`. Entry `2` is `3*5 + 4*6 = 39`.

:::warning[Gotchas]

- The matrix must be 2-D and the vector must be 1-D. Other ranks raise `mv expects 2D matrix and 1D vector`.
- The matrix columns must equal the vector length. A mismatch raises `mv inner dimension mismatch`.
- Both inputs must have the same dtype, or you get `mv: mixed dtypes ...; cast one tensor first`.

:::

## Vector products

### dot(other)

**Use case:** Multiply two 1-D vectors of the same length into one number (a one-element tensor).

`dot` multiplies matching entries and adds the products. Both inputs must be 1-D and must have the same length.

```text
t:dot(other: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
local y = LewaTorch.tensor({ 4, 5, 6 })
local out = x:dot(y)

print(table.concat(out.shape, " ")) -- 1
print(out:item()) -- 32
```

The result is `1*4 + 2*5 + 3*6 = 32`. The shape is `{1}`, so use `item()` to read the number.

:::tip[Tip]

- To multiply two matrices and keep a matrix result, use `mm` or `matmul`.

:::

:::warning[Gotchas]

- Both inputs must be 1-D. Matrices raise `dot needs 1D inputs`.
- Both vectors must have the same length. A mismatch raises `dot length mismatch: [3] @ [2]`.

:::

:::note[Note]

- `matmul` calls `dot` when both inputs are 1-D, so `x:matmul(y)` gives the same result.

:::

### outer(other)

**Use case:** Build a grid where each entry is a pair product. Entry `(i, j)` is `self[i] * other[j]`.

Both inputs are 1-D. They can have different lengths. For lengths `n` and `m`, the result has shape `{n, m}`.

```text
t:outer(other: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
local y = LewaTorch.tensor({ 4, 5, 6 })
local out = x:outer(y)

print(table.concat(out.shape, " ")) -- 3 3
print(table.concat(out:to_table(), " ")) -- 4 5 6 8 10 12 12 15 18
```

The first row is `1` times each entry of `y`: `4, 5, 6`. The second row is `2` times each entry of `y`, and so on.

:::warning[Gotchas]

- Both inputs must be 1-D. Other ranks raise `outer needs 1D inputs (any lengths)`.
- Both inputs must have the same dtype, or you get `outer: mixed dtypes ...; cast one tensor first`.
- Do not confuse `outer` with `dot`. `dot` gives one number. `outer` gives a full matrix.

:::

### hadamard(other)

**Use case:** Multiply two tensors cell by cell. This is the elementwise product, not matrix multiplication.

`hadamard(other)` is the named form of the `*` operator. Shapes follow the broadcasting rules: each pair of dimensions must match or one of them must be `1`. The result has the broadcast shape.

```text
t:hadamard(other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 10, 20 }, { 30, 40 } })
local out = a:hadamard(b)

print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 10 40 90 160
```

:::tip[Tips]

- Use `matmul` or `mm` when you need a matrix product. `hadamard` only multiplies matching cells.
- The `*` operator does the same work. Use `hadamard` when you want the name of the operation to be clear in your code.

:::

:::warning[Gotcha]

- Shapes that do not broadcast raise a broadcast shape error.

:::

:::note[Note]

- Broadcasting works. For example, a `{2, 2}` tensor with a `{2}` tensor multiplies each row by the two values.

:::

### cross(other, dim?)

**Use case:** Take the cross product of 3-component vectors. Use it for geometry tasks such as finding a vector that points out of a plane.

Each vector has three components along the **last** dimension. Both inputs must have the same shape. For vectors `a` and `b`, the result is:

- `x = a[2]*b[3] - a[3]*b[2]`
- `y = a[3]*b[1] - a[1]*b[3]`
- `z = a[1]*b[2] - a[2]*b[1]`

Higher-rank tensors work too. Each 3-component group along the last dimension is crossed with the matching group in the other tensor.

```text
t:cross(other: Tensor, dim: number?) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 0, 0 })
local b = LewaTorch.tensor({ 0, 1, 0 })
local out = a:cross(b)

print(table.concat(out.shape, " ")) -- 3
print(table.concat(out:to_table(), " ")) -- 0 0 1
```

:::warning[Gotchas]

- The last dimension must have size `3`. Other sizes raise `cross expects size-3 vectors`, or `cross expects 3-vectors along the last dimension, got 2`.
- Both inputs must have exactly the same shape. A mismatch raises `cross shape mismatch`.
- The optional `dim` argument only accepts the last dimension. Pass `nil` (or nothing) for the normal case. Any other dimension raises `cross only supports the last dimension`.

:::

:::note[Note]

- A 2-D tensor with shape `{N, 3}` crosses each row with the matching row of the other tensor. The result also has shape `{N, 3}`.

:::

## Matrix helpers

### addmm(mat1, mat2, alpha?, beta?)

**Use case:** Do a matrix multiplication and an addition in one step. You can also scale both parts.

`addmm` computes:

`beta * self + alpha * (mat1 @ mat2)`

`alpha` multiplies the matrix product. `beta` multiplies `self`. Both default to `1`. All three tensors must be 2-D. `mat1` has shape `{M, K}`, `mat2` has shape `{K, N}`, and `self` must have shape `{M, N}`.

```text
t:addmm(mat1: Tensor, mat2: Tensor, alpha: number?, beta: number?) -> Tensor
```

```lua
local base = LewaTorch.tensor({ { 10, 20 }, { 30, 40 } })
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local out = base:addmm(a, b, 1, 1)

print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 11 22 33 44
```

The product `a @ b` equals `a` here, because `b` is the identity matrix. The result is `1 * a + 1 * base`.

:::tip[Tips]

- `alpha` and `beta` default to `1`. To keep only the product, use `beta = 0`. To drop the product, use `alpha = 0`.
- Use `mm` followed by `+` when you want to read the two steps one by one. Use `addmm` when you want one call.

:::

:::warning[Gotchas]

- All three tensors must be 2-D. Other ranks raise `addmm expects 2D tensors`.
- The shapes must line up exactly: `self` must be `{M, N}`, `mat1` must be `{M, K}`, and `mat2` must be `{K, N}`. Read the error: `addmm inner dimension mismatch` or `addmm input shape mismatch`.
- All three tensors must have the same dtype, or you get `addmm: mixed dtypes ...; cast one tensor first`.

:::

### diag(offset?)

**Use case:** Go between a vector and a square matrix. On a 1-D tensor, `diag` builds a matrix with the values on a diagonal. On a 2-D tensor, `diag` reads one diagonal into a vector.

`offset` selects a diagonal. The default is `0`, the main diagonal. A positive `offset` moves the diagonal up and to the right. A negative `offset` moves it down and to the left. The input must be 1-D or 2-D.

From a 2-D matrix, `diag(0)` reads the main diagonal:

```text
t:diag(offset: number?) -> Tensor
```

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = m:diag()

print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 1 4
```

From a 1-D vector, `diag()` builds a square matrix with zeros off the diagonal:

```lua
local v = LewaTorch.tensor({ 1, 2 })
local out = v:diag()

print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 0 0 2
```

The offset works on both forms:

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = m:diag(1)

print(table.concat(out.shape, " ")) -- 1
print(table.concat(out:to_table(), " ")) -- 2
```

With `offset = 1`, the diagonal above the main diagonal of `m` is just `2`. With `offset = -1`, the diagonal below the main diagonal is `3`.

:::warning[Gotcha]

- The input must be 1-D or 2-D. A 3-D tensor raises `diag expects 1D or 2D tensor`.

:::

:::note[Notes]

- A 1-D input with length `n` and offset `k` gives a square matrix of size `n + |k|`.
- A 2-D input with shape `{N, M}` gives a vector. For `k >= 0` its length is `min(N, M - k)`. For `k < 0` its length is `min(N + k, M)`.
- The values keep the input dtype. The off-diagonal cells of a built matrix are `0`.
- `trace()` uses this method: it reads the main diagonal and sums it.

:::

### triu(k?)

**Use case:** Keep the upper triangle of a matrix and set the rest to zero. Use it to mask out the lower part of a matrix.

`triu` returns a new tensor with the same shape. A cell stays when its column number minus its row number is at least `k`. The default `k` is `0`, which keeps the main diagonal and the cells above it. Cells that are not kept become `0`.

The input must have at least two dimensions. For tensors with more than two dimensions, `triu` works on the last two dimensions and keeps the other dimensions.

```text
t:triu(k: number?) -> Tensor
```

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = m:triu()

print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 0 4
```

A positive `k` keeps fewer cells. A negative `k` keeps the main diagonal and the cells just below it:

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = m:triu(1)

print(table.concat(out:to_table(), " ")) -- 0 2 0 0
```

:::warning[Gotcha]

- The input must have at least two dimensions. A 1-D input raises `triu needs at least 2D tensor`.

:::

:::note[Notes]

- The result is a new tensor. The input is not changed.
- `k = 0` is the main diagonal (the default). `k = 1` skips the main diagonal. `k = -1` starts one row below it.
- For a 3-D tensor, the rule uses the last two dimensions, so each matrix in the batch gets the same triangle treatment.
- `triu` does not require a square matrix. Non-square matrices work too.

:::

### tril(k?)

**Use case:** Keep the lower triangle of a matrix and set the rest to zero. Use it to mask out the upper part of a matrix.

`tril` returns a new tensor with the same shape. A cell stays when its column number minus its row number is at most `k`. The default `k` is `0`, which keeps the main diagonal and the cells below it. Cells that are not kept become `0`.

The input must have at least two dimensions. For higher-rank tensors, `tril` works on the last two dimensions.

```text
t:tril(k: number?) -> Tensor
```

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = m:tril()

print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 0 3 4
```

:::warning[Gotcha]

- The input must have at least two dimensions. A 1-D input raises `tril needs at least 2D tensor`.

:::

:::note[Notes]

- The result is a new tensor. The input is not changed.
- `k = 0` is the main diagonal (the default). `k = -1` skips the main diagonal. `k = 1` starts one column to the right of it.
- For a 3-D tensor, the rule uses the last two dimensions.
- `tril` does not require a square matrix.

:::

### triu_(k?)

**Use case:** Keep the upper triangle and write the result back into the same tensor. Use it when you already have a buffer and want to avoid a new tensor.

`triu_` does the same work as `triu` but changes the tensor in place. It overwrites the cells that are not kept with `0` and returns the same tensor object.

```text
t:triu_(k: number?) -> Tensor
```

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = m:triu_()

print(table.concat(out:to_table(), " ")) -- 1 2 0 4
print(table.concat(m:to_table(), " ")) -- 1 2 0 4
```

Both `out` and `m` show the changed values, because they are the same tensor.

:::tip[Tip]

- Use the out-of-place `triu` when you need the input values again later.

:::

:::warning[Gotchas]

- The input must have at least two dimensions. A 1-D input raises `triu needs at least 2D tensor`.
- The original values in the lower triangle are lost. Call `clone()` first if you need a copy of the input.
- The in-place form cannot be used inside a captured `LewaTorch.Graph`. Use `triu` there.

:::

### tril_(k?)

**Use case:** Keep the lower triangle and write the result back into the same tensor. Use it when you already have a buffer and want to avoid a new tensor.

`tril_` does the same work as `tril` but changes the tensor in place. It overwrites the cells that are not kept with `0` and returns the same tensor object.

```text
t:tril_(k: number?) -> Tensor
```

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = m:tril_()

print(table.concat(out:to_table(), " ")) -- 1 0 3 4
print(table.concat(m:to_table(), " ")) -- 1 0 3 4
```

:::tip[Tip]

- Use the out-of-place `tril` when you need the input values again later.

:::

:::warning[Gotchas]

- The input must have at least two dimensions. A 1-D input raises `tril needs at least 2D tensor`.
- The original values in the upper triangle are lost. Call `clone()` first if you need a copy of the input.
- The in-place form cannot be used inside a captured `LewaTorch.Graph`. Use `tril` there.

:::

### trace()

**Use case:** Add the entries on the main diagonal of a matrix.

`trace` reads the main diagonal with `diag()` and sums it with `sum()`. The result is a 0-D tensor (shape `{}`) with one value. Use `item()` to read the value as a number.

```text
t:trace() -> Tensor
```

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = m:trace()

print(out:item()) -- 5
```

The main diagonal is `1` and `4`. Their sum is `5`.

:::tip[Tip]

- Use `diag()` first when you need every diagonal value, not just the sum.

:::

:::warning[Gotcha]

- The input should be a 2-D matrix. A tensor with more than two dimensions raises `diag expects 1D or 2D tensor`, because `trace` uses `diag`.

:::

:::note[Notes]

- For a 2-D input, the off-diagonal values do not affect the result.
- `trace` calls `diag()` on a 1-D input too. That builds a diagonal matrix, so the result is the sum of the 1-D values.

:::

### frobenius()

**Use case:** Measure the size of all entries together. This is the square root of the sum of the squared entries.

`frobenius()` works on a tensor of any shape. It squares every entry, adds the squares, and takes the square root. The result is a 0-D tensor (shape `{}`) with one value. Use `item()` to read the value as a number.

```text
t:frobenius() -> Tensor
```

```lua
local m = LewaTorch.tensor({ { 3, 0 }, { 0, 4 } })
local out = m:frobenius()

print(out:item()) -- 5
```

The sum of squares is `3^2 + 0^2 + 0^2 + 4^2 = 25`. The square root is `5`.

:::note[Notes]

- The result has shape `{}` (0-D) and one element. Use `item()` to read the number.
- This method is the `p = 2` case of the general `norm` method. See [Reductions](./tensors-reductions.md) for `norm` with other norms and dimensions.
- Values can be negative. Squaring removes the sign.

:::

### kron(other)

**Use case:** Build the Kronecker product of two matrices. Each entry of the first matrix scales a full copy of the second matrix.

Both inputs must be 2-D and have the same dtype. If the first matrix has shape `{M1, N1}` and the second has shape `{M2, N2}`, the result has shape `{M1 * M2, N1 * N2}`.

For entry `a[i][j]`, the result gets a block equal to `a[i][j]` times the whole second matrix `b`.

```text
t:kron(other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 } })
local b = LewaTorch.tensor({ { 3, 4 } })
local out = a:kron(b)

print(table.concat(out.shape, " ")) -- 1 4
print(table.concat(out:to_table(), " ")) -- 3 4 6 8
```

The single row in `a` has two entries: `1` and `2`. Entry `1` gives `1 * b` (`3, 4`). Entry `2` gives `2 * b` (`6, 8`). They sit side by side.

:::warning[Gotchas]

- Both inputs must be 2-D. A 1-D input raises `kron v1 expects 2D tensors`.
- Both inputs must have the same dtype. A mismatch raises `kron: dtype mismatch`. Cast one tensor first.
- The result grows quickly. Two matrices of size `N` by `N` give a result of size `N * N` by `N * N`.
- Do not confuse `kron` with `outer`. `kron` copies a whole matrix for each entry. `outer` multiplies single numbers.

:::

## Distances and search

### cdist(other, p_norm?)

**Use case:** Compare every row of one matrix with every row of another matrix. You get a grid of distances.

Both inputs are 2-D. They must have the same number of columns. If `t` has shape `{P, M}` and `other` has shape `{R, M}`, the result has shape `{P, R}`. Entry `(i, j)` is the distance between row `i` of `t` and row `j` of `other`.

The distance formula for `p_norm` (also called `p`) is:

`( |a[1] - b[1]|^p + |a[2] - b[2]|^p + ... + |a[M] - b[M]|^p )^(1/p)`

The default is `p = 2`, which is the straight-line (Euclidean) distance. `p = 1` adds the absolute differences.

```text
t:cdist(other: Tensor, p_norm: number?) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local b = LewaTorch.tensor({ { 4, 0 }, { 0, 5 } })
local out = a:cdist(b)

print(table.concat(out.shape, " ")) -- 2 2
print(out:get({ 1, 1 }), out:get({ 2, 2 })) -- 3 4
print(string.format("%.4f", out:get({ 1, 2 }))) -- 5.0990
```

Row `1` of `a` is `{1, 0}`. Row `1` of `b` is `{4, 0}`. Their distance is `3`. Row `1` of `a` to row `2` of `b` (`{0, 5}`) is the square root of `1 + 25`, about `5.0990`.

:::tip[Tip]

- When comparing the rows of one matrix with each other, use `pdist` to get only the pairs without repeats.

:::

:::warning[Gotchas]

- Both inputs must be 2-D with the same number of columns. Other shapes raise `cdist v1 expects 2D tensors` or `cdist feature mismatch`.
- `p_norm` must be greater than `0`. Other values raise `cdist p must be > 0`.

:::

:::note[Notes]

- The result is not symmetric in shape unless both inputs have the same number of rows. `t:cdist(other)` has shape `{rows(t), rows(other)}`.
- A row compared with itself gives distance `0`.

:::

### pdist(p_norm?)

**Use case:** Compare every row of one matrix with the rows below it. Use it to get each pair of rows once.

The input is 2-D with shape `{N, M}`. The output is a 1-D tensor with `N * (N - 1) / 2` entries. The pairs come in row order:

- row `1` with row `2`,
- row `1` with row `3`, ...,
- row `2` with row `3`, and so on.

The distance uses the same formula as `cdist`, with `p_norm` defaulting to `2`.

```text
t:pdist(p_norm: number?) -> Tensor
```

```lua
local points = LewaTorch.tensor({ { 0, 0 }, { 3, 4 }, { 0, 4 } })
local out = points:pdist()

print(table.concat(out.shape, " ")) -- 3
print(table.concat(out:to_table(), " ")) -- 5 4 3
```

The pairs are `(row 1, row 2)`, `(row 1, row 3)`, and `(row 2, row 3)`. Their distances are `5`, `4`, and `3`.

:::tip[Tip]

- Use `cdist` when the two sets of rows are different tensors.

:::

:::warning[Gotchas]

- The input must be 2-D. A 1-D input raises `pdist v1 expects a 2D tensor`.
- `p_norm` must be greater than `0`. Other values raise `pdist p must be > 0`.

:::

:::note[Notes]

- The output is always 1-D. You do not get the pair numbers; they follow the row order above.
- With one row, the result is an empty tensor with shape `{0}`. With two rows, the result has one entry.

:::

### searchsorted(values, opts?)

**Use case:** Find where values fit in a sorted list. The result is an insertion position for each value.

Call `searchsorted` on the **sorted sequence**. Pass the values to look up as the first argument. The sequence must be sorted in ascending order. LewaTorch does not check the order, so a wrong order gives wrong positions.

Each result is a position from `0` to `N`, where `N` is the length of the sorted sequence. **Positions start at `0`, not `1`.** This is different from tensor indices.

By default, `right` is `false` (the left side). That means equal values go before the existing value. With `right = true` (or `side = "right"`), equal values go after it.

```text
t:searchsorted(values: Tensor | number, opts: boolean | SearchSortedOptions?) -> Tensor
```

```lua
local sorted = LewaTorch.tensor({ 1, 3, 5 })
local values = LewaTorch.tensor({ 0, 2, 4, 6 })
local positions = sorted:searchsorted(values)

print(table.concat(positions.shape, " ")) -- 4
print(table.concat(positions:to_table(), " ")) -- 0 1 2 3
```

The values `0, 2, 4, 6` sit before `1`, between `1` and `3`, between `3` and `5`, and after `5`. So their positions are `0, 1, 2, 3`.

The `right` option changes where an exact match goes:

```lua
local sorted = LewaTorch.tensor({ 1, 3, 5 })
local exact = LewaTorch.tensor({ 3 })
local left = sorted:searchsorted(exact)
local right = sorted:searchsorted(exact, true)

print(left:item(), right:item()) -- 1 2
```

:::tip[Tip]

- The default dtype of the result is `Int64`. Pass an options table with `out_int32 = true` to get `Int32`.

:::

:::warning[Gotchas]

- The output positions start at `0`. Do not add one unless you convert them to 1-based tensor indices.
- The options argument can be a boolean (`true` means right side) or a table with these fields:
  - `right`: boolean. `true` puts equal values after the sequence value. Default `false`.
  - `side`: `"left"` or `"right"`. This sets the same choice as `right`. Other strings raise `searchsorted side must be 'left' or 'right'`.
  - `out_int32`: boolean. Return `Int32` positions instead of `Int64`.
  - `sorter`: optional tensor with the same shape as the sorted sequence. It gives the order of the sequence entries.
- For a sequence with batch dimensions, the last dimension is the sorted part to search. The batch dimensions of `values` must match the sequence batch dimensions, or `values` can be one number.
- The first argument of the method is the values. The sequence is `self`. Read that again if you are used to writing the list first.

:::

:::note[Note]

- A number as `values` gives one result as a 0-D tensor. A 1-D tensor gives a result with the same shape as `values`.

:::

### bucketize(boundaries, right?)

**Use case:** Give each value a bucket number based on sorted boundary values.

Call `bucketize` on the **input values**. Pass the sorted **boundaries** as the first argument. The boundaries must be 1-D and sorted in ascending order.

For each input value, the result is the position where the value would be inserted into the boundaries. The result has the same shape as the input. **Bucket numbers start at `0`.**

`right` defaults to `false` (left side). With `right = true`, a value that equals a boundary goes into the bucket after that boundary.

```text
t:bucketize(boundaries: Tensor, right: boolean?) -> Tensor
```

```lua
local boundaries = LewaTorch.tensor({ 1, 3, 5 })
local values = LewaTorch.tensor({ 0, 2, 4, 6 })
local buckets = values:bucketize(boundaries)

print(table.concat(buckets.shape, " ")) -- 4
print(table.concat(buckets:to_table(), " ")) -- 0 1 2 3
```

The values land like this: `0` is below `1` (bucket `0`), `2` is between `1` and `3` (bucket `1`), `4` is between `3` and `5` (bucket `2`), and `6` is above `5` (bucket `3`).

An exact match shows the `right` option:

```lua
local boundaries = LewaTorch.tensor({ 1, 3, 5 })
local values = LewaTorch.tensor({ 3 })
local left = values:bucketize(boundaries)
local right = values:bucketize(boundaries, true)

print(left:item(), right:item()) -- 1 2
```

:::warning[Gotchas]

- Bucket numbers start at `0`, not `1`. With `N` boundaries, the possible results are `0` to `N`.
- The tensor you call the method on holds the **values**. The first argument holds the **boundaries**. `values:bucketize(boundaries)` is the correct order.
- The boundaries must be 1-D. A matrix raises `bucketize: boundaries must be 1-D`.
- The boundaries must be sorted in ascending order. LewaTorch does not check this.

:::

:::note[Notes]

- The result dtype is `Int64`.
- The result has the same shape as the input values. A 2-D input gives a 2-D result.

:::

## Combine the methods

This section mixes the methods above. The examples are complete tasks, not one-method lessons.

### Scale matrix rows with a diagonal matrix

A diagonal matrix has zeros off the diagonal and chosen values on it. Multiplying a matrix on the left by a diagonal matrix scales each row by the matching diagonal value.

```lua
local weights = LewaTorch.tensor({ 2, 3 })
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })

local scale = weights:diag()
local scaled = scale:matmul(m)

print(table.concat(scaled.shape, " ")) -- 2 2
print(table.concat(scaled:to_table(), " ")) -- 2 4 9 12
```

Row `1` is doubled and row `2` is tripled.

### Split a matrix into triangles and rebuild it

Every matrix is the sum of its lower triangle and its strict upper triangle (the upper triangle without the main diagonal).

```lua
local m = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })

local lower = m:tril()
local upper = m:triu(1)
local rebuilt = lower + upper

print(table.concat(rebuilt.shape, " ")) -- 2 2
print(table.concat(rebuilt:to_table(), " ")) -- 1 2 3 4
```

`tril()` keeps the diagonal in the lower part. `triu(1)` keeps only the cells above the diagonal, so the diagonal is not added twice.

### Put distances into buckets

Compute distances from points to centers, then group each distance by sorted edges.

```lua
local points = LewaTorch.tensor({ { 0, 0 }, { 3, 4 } })
local centers = LewaTorch.tensor({ { 0, 0 }, { 6, 8 } })
local edges = LewaTorch.tensor({ 3, 7 })

local distances = points:cdist(centers)
local buckets = distances:bucketize(edges)

print(table.concat(distances.shape, " ")) -- 2 2
print(table.concat(buckets:to_table(), " ")) -- 0 2 1 1
```

The distances are `0`, `10`, `5`, and `5`. With edges `3` and `7`, those become buckets `0`, `2`, `1`, and `1`.

### Link the outer product, the dot product, and the trace

For two vectors `x` and `y`, the diagonal of the outer product holds `x[i] * y[i]`. The trace adds that diagonal, so it equals the dot product.

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
local y = LewaTorch.tensor({ 4, 5, 6 })

local grid = x:outer(y)
print(x:dot(y):item()) -- 32
print(grid:trace():item()) -- 32
```

## Common mistakes

| Symptom or error | Cause | Fix |
| --- | --- | --- |
| `matmul: inner mismatch [2x3] @ [4x2]` | The columns of the first matrix do not equal the rows of the second. | Make the inner sizes match: `{2, 3}` times `{3, 4}`. |
| `mm: both tensors must be 2-D` | A 1-D or 3-D tensor was passed to `mm`. | Use `matmul` for other ranks or `bmm` for 3-D batches. |
| `matmul: mixed dtypes ...; cast one tensor first` | The operands have different dtypes. | Convert one tensor to the other dtype first. |
| `dot needs 1D inputs` | A matrix was passed to `dot`. | Use `matmul` or `mm` for matrices. |
| `bmm needs 3D inputs` | A 2-D tensor was passed to `bmm`. | Use `mm` or `matmul` for 2-D matrices. |
| `kron v1 expects 2D tensors` | A 1-D tensor was passed to `kron`. | Make both inputs 2-D. A single row can be written as `{ { 1, 2 } }`. |
| `diag expects 1D or 2D tensor` | A 3-D tensor was passed to `diag`. | Use a 1-D or 2-D tensor. |
| The triangle result is all zeros or missing a diagonal | The offset `k` was wrong. | `k = 0` keeps the diagonal. `k = 1` skips it. Check the sign of `k`. |
| A bucket or search position is one less than expected | `searchsorted` and `bucketize` positions start at `0`. | Treat the result as a 0-based position. Tensor indices are 1-based. |
| `bucketize: boundaries must be 1-D` | The boundaries tensor has more than one dimension. | Pass a 1-D sorted tensor as the boundaries. |
| `cross expects 3-vectors along the last dimension` | The last dimension is not size `3`. | Give each vector exactly three components. |
| The input matrix changed after `triu_` or `tril_` | The underscore form changes the tensor in place. | Call `clone()` first, or use `triu` or `tril` to get a new tensor. |

## Next steps

- [Tensors](./tensors.md): tensor fields, creation, indexing, and the trailing underscore rule.
- [Shape methods](./tensors-shape.md): reshape, transpose, permute, and joins.
- [Reductions and statistics](./tensors-reductions.md): `sum`, `mean`, `norm`, `max`, and the related methods that `trace` and `frobenius` use.
- [Reference](./reference.md): the full method index.
