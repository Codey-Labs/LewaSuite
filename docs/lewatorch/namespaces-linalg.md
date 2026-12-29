---
description: "Learn every function in LewaTorch.linalg: determinants, inverses, solves, factorizations, norms, products, diagonals, covariance, and see worked examples."
---

# Linear Algebra Functions

`LewaTorch.linalg` holds functions for matrices and vectors. A matrix is a grid of numbers with two dimensions: rows and columns. A vector is a list of numbers with one dimension. These functions find things such as a matrix inverse, the solution of a set of equations, or the main directions of a matrix.

You do not need to know linear algebra before you read this page. The first sections explain the words in plain English.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

The examples also write `local linalg = LewaTorch.linalg`, so you can copy each example by itself. If you are new to tensors, read [Tensors](./tensors.md) first. For the matrix methods that live on a tensor itself, see [Tensor linear algebra methods](./tensors-linalg.md).

## Start here: the words in plain English

- **Vector:** a list of numbers, such as `{ 1, 2, 3 }`. A tensor with shape `{3}` is a vector.
- **Matrix:** a grid of numbers, such as `{ { 1, 2 }, { 3, 4 } }`. A tensor with shape `{2, 2}` is a matrix. Most functions on this page require a 2-D matrix.
- **Square matrix:** a matrix with the same number of rows and columns, such as a 2x2 matrix. Many routines, such as `det` and `inverse`, need a square matrix.
- **Determinant:** one number that describes how a square matrix stretches or flips space. A determinant of `0` means the matrix has no inverse.
- **Inverse:** the matrix that undoes the work of another matrix. If `A` times `B` gives the identity matrix, then `B` is the inverse of `A`.
- **Identity matrix:** the matrix with `1` on the main diagonal and `0` everywhere else. Multiplying any matrix by the identity matrix leaves it unchanged.
- **Linear system:** a set of equations such as `A x = B`. Solving the system finds the unknown vector or matrix `x`.
- **Factorization:** writing a matrix as a product of simpler matrices. For example, `A = L U` writes `A` as a lower-triangular matrix `L` times an upper-triangular matrix `U`.
- **Norm:** a measure of size. The norm of a vector is like the length of an arrow. The Frobenius norm of a matrix is the square root of the sum of all squared entries.
- **Rank:** the number of independent rows or columns in a matrix. A rank of `0` means all entries are `0`.
- **Condition number:** a measure of how much small errors can grow when you solve a system. A large condition number means the problem is sensitive.
- **Eigenvalue and eigenvector:** a number and a direction that stay in the same direction after the matrix is applied. Only square matrices have eigenvalues.
- **Covariance:** a measure of how two lists of numbers change together.
- **Contraction:** a sum of products over selected dimensions, such as a dot product.

## Shared rules

- **Shapes:** most functions here accept one 2-D matrix only. They do not accept a batch of matrices. `vector_norm`, `cross`, `tensordot`, `vecdot`, and `inner` work on other ranks too.
- **Dimensions are 1-based.** A dimension number of `1` means the first dimension.
- **Output dtype:** matrix routines run in higher-precision Lua numbers and return `Float32`, or `Float64` when the input is `Float64`. The sections that return a different dtype from another input say so.
- **Scalar results:** functions such as `det`, `slogdet`, `logdet`, `trace`, `cond`, and `matrix_norm` return a 0-D tensor (shape `{}`). Call `:item()` to read the number.
- **Read-only inputs:** no function here changes the input tensors. Each one returns a new tensor or several new tensors.
- **Aliases:** `inv` is the same function as `inverse`, and `pinv` is the same function as `pinverse`. Each alias also has its own subsection: [inv(A)](#inva) and [pinv(A, rcond?)](#pinva-rcond). `nuclear_norm` calls `matrix_norm` with the nuclear norm. `diagonal` and `trace` build on `diag`.
- **Root aliases:** the root `LewaTorch` table also receives these functions under the same names when the name is free. For example, `LewaTorch.det(A)` is `LewaTorch.linalg.det(A)`. Use `LewaTorch.linalg.<name>` in new code.
- **Errors:** a wrong rank or shape raises an error that names the function, such as `linalg.det: input must be square` or `linalg.det: expected a 2-D matrix, got ndim 1`.
- **Gradients:** many routines record gradients for inputs with `requires_grad = true`. The tips in each subsection state whether that function supports gradients. The routines that do not support gradients raise an error when an input needs a gradient and gradients are enabled; detach the input or disable gradients before you call them.

## Which function should I use?

| Task | Function |
| --- | --- |
| Find the determinant of a square matrix | [det(A)](#deta) |
| Invert a matrix | [inverse(A)](#inversea) or its alias [inv(A)](#inva) |
| Find a pseudo-inverse for a rectangular or singular matrix | [pinverse(A, rcond?)](#pinversea-rcond) or its alias [pinv(A, rcond?)](#pinva-rcond) |
| Solve `A x = B` | [solve(A, B, left?)](#solvea-b-left) |
| Solve a least-squares problem | [lstsq(A, B, rcond?, driver?)](#lstsqa-b-rcond-driver) |
| Factor a symmetric positive matrix | [cholesky(A, upper?)](#choleskya-upper) |
| Factor a general square matrix | [lu(A)](#lua) |
| Split a matrix into an orthogonal matrix and a triangular matrix | [qr(A, mode?)](#qra-mode) |
| Find singular values and singular vectors | [svd(A, full_matrices?)](#svda-full_matrices) |
| Find eigenvalues of a symmetric matrix | [eigh(A)](#eigha) |
| Measure the size of a vector or matrix | [vector_norm(x, ord?, dim?, keepdim?)](#vector_normx-ord-dim-keepdim), [matrix_norm(A, ord?, dim?, keepdim?)](#matrix_norma-ord-dim-keepdim) |
| Multiply tensors along chosen dimensions | [tensordot(a, b, dims?, out_dims?)](#tensordota-b-dims-out_dims) |
| Take a dot product or an outer product | [vecdot(x, y, dim?)](#vecdotx-y-dim), [ger(a, b)](#gera-b) |
| Covariance or correlation matrix | [cov(x, rowvar?, fweights?, aweights?)](#covx-rowvar-fweights-aweights), [corrcoef(x, rowvar?)](#corrcoefx-rowvar) |
| Read or build a diagonal | [diag(input, diagonal?)](#diaginput-diagonal), [trace(input)](#traceinput) |

## Determinants and inverses

### det(A)

**Use case:** Find the single number that tells how a square matrix scales area or volume.

`det` needs a 2-D square matrix. A determinant of `0` means the matrix is singular: its rows are not independent and it has no inverse. The result is a 0-D tensor, so call `:item()` to read it.

```text
linalg.det(A: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 4, 1 }, { 2, 3 } })
print(linalg.det(A):item()) -- 10
```

:::warning[Gotchas]

- A non-square input raises `linalg.det: input must be square`.
- A 1-D input raises `linalg.det: expected a 2-D matrix, got ndim 1`.

:::

:::note[Note]

- Gradients are supported when `A` needs them.

:::

### slogdet(A)

**Use case:** Find the sign and the logarithm of the determinant without overflow.

`slogdet` returns two 0-D tensors: the sign of the determinant (`1` or `-1`) and the natural logarithm of its absolute value. Use it when the determinant itself would be too large or too small.

```text
linalg.slogdet(A: Tensor) -> (Tensor, Tensor)   -- sign, logabsdet
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 4, 1 }, { 2, 3 } })
local sign, logabsdet = linalg.slogdet(A)
print(sign:item()) -- 1
print(string.format("%.4f", logabsdet:item())) -- 2.3026
```

:::warning[Gotcha]

- If `A` is singular, the result is sign `0` and log absolute determinant `-math.huge`. A gradient call on a singular matrix raises `linalg.slogdet: gradient is undefined for a singular matrix`.

:::

:::note[Note]

- Gradients are attached to the log determinant result.

:::

### logdet(A)

**Use case:** Find the natural logarithm of the determinant when you know the determinant is positive.

`logdet` returns one 0-D tensor: `log(det(A))`. It raises when the determinant is zero or negative, so do not use it for matrices that can flip orientation.

```text
linalg.logdet(A: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 0 }, { 0, 4 } })
print(string.format("%.4f", linalg.logdet(A):item())) -- 2.0794
```

:::tip[Tip]

- For any square matrix, use [slogdet](#slogdeta) instead.

:::

:::warning[Gotcha]

- A matrix with a negative determinant raises `linalg.logdet: matrix is not positive definite`, even if the matrix is not symmetric.

:::

:::note[Note]

- Gradients are supported.

:::

### inverse(A)

**Use case:** Find the matrix that undoes another square matrix.

`inverse` returns a matrix `X` with shape `{n, n}` such that `A @ X` is the identity matrix. Use it when you need the whole inverse. When you only need to solve `A x = B`, use [solve](#solvea-b-left) instead; it is more accurate and faster.

```text
linalg.inverse(A: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 0 }, { 0, 4 } })
local X = linalg.inverse(A)
print(table.concat(X:to_table(), " ")) -- 0.5 0 0 0.25
```

:::warning[Gotcha]

- A singular matrix raises `linalg.inverse: matrix is singular`.

:::

:::note[Notes]

- `inv` is an alias of this function.
- Gradients are supported when `A` needs them.

:::

### inv(A)

**Use case:** Use this shorter name when you want the inverse of a square matrix and prefer the name `inv`.

`inv` is the same function as [inverse](#inversea). It takes the same square matrix `A`, returns the same `{n, n}` inverse, and raises the same errors. The two names point to the same function, so gradients and error behavior are the same.

```text
linalg.inv(A: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 0 }, { 0, 4 } })
local X = linalg.inv(A)
print(table.concat(X:to_table(), " ")) -- 0.5 0 0 0.25
```

:::tip[Tip]

- `inv` and `inverse` are the same function. Pick one name and use it through your code.

:::

:::warning[Gotcha]

- A singular matrix raises `linalg.inverse: matrix is singular`.

:::

:::note[Notes]

- The error messages use the `linalg.inverse` name because the alias calls the same function.
- Gradients are supported when `A` needs them.

:::

### inv_ex(A, check_errors?)

**Use case:** Invert a matrix and report failure with an info number instead of stopping a whole batch of work.

`inv_ex` returns two values: the inverse (or a zero matrix on failure) and a 0-D `Int32` info tensor. `info` is `0` on success and `1` when the matrix is singular.

```text
linalg.inv_ex(A: Tensor, check_errors: boolean?) -> (Tensor, Tensor)
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 0 }, { 0, 4 } })
local X, info = linalg.inv_ex(A)
print(table.concat(X.shape, " ")) -- 2 2
print(info:item()) -- 0
```

:::warning[Gotchas]

- When `check_errors = true`, a singular matrix raises instead of returning `info = 1`.
- A non-boolean `check_errors` raises `linalg.inv_ex: check_errors must be true or false`.

:::

:::note[Note]

- On success, gradients work because the function calls [inverse](#inversea).

:::

### pinverse(A, rcond?)

**Use case:** Find a pseudo-inverse for a matrix that is not square or not invertible.

`pinverse` returns the Moore-Penrose pseudo-inverse. It uses the singular values of `A`. A singular value `s` is dropped when it is less than or equal to `rcond * max(singular values)`. The default `rcond` is `1e-15`. This is the standard way to solve least-squares problems by hand.

```text
linalg.pinverse(A: Tensor, rcond: number?) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 0 }, { 0, 2 } })
local P = linalg.pinverse(A)
print(table.concat(P:to_table(), " ")) -- 1 0 0 0.5
```

:::tip[Tip]

- For linear equations, prefer [lstsq](#lstsqa-b-rcond-driver), which also returns the rank and residuals.

:::

:::warning[Gotcha]

- Gradients are only defined for a full-rank matrix. A rank-deficient input with gradients enabled raises `linalg.pinverse: gradient is undefined for a rank-deficient matrix`.

:::

:::note[Note]

- `pinv` is an alias of this function.

:::

### pinv(A, rcond?)

**Use case:** Use this shorter name when you want the pseudo-inverse of a rectangular or singular matrix and prefer the name `pinv`.

`pinv` is the same function as [pinverse](#pinversea-rcond). It takes the same matrix `A` and the same optional `rcond` threshold, returns the same pseudo-inverse, and raises the same errors. The two names point to the same function, so gradients and error behavior are the same.

```text
linalg.pinv(A: Tensor, rcond: number?) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 0 }, { 0, 2 } })
local P = linalg.pinv(A)
print(table.concat(P:to_table(), " ")) -- 1 0 0 0.5
```

:::tip[Tips]

- `pinv` and `pinverse` are the same function. Pick one name and use it through your code.
- For linear equations, prefer [lstsq](#lstsqa-b-rcond-driver), which also returns the rank and residuals.

:::

:::warning[Gotcha]

- Error messages and gradient errors use the `linalg.pinverse` name because the alias calls the same function. A rank-deficient input with gradients enabled raises `linalg.pinverse: gradient is undefined for a rank-deficient matrix`.

:::

:::note[Note]

- The default `rcond` is `1e-15`. A singular value `s` is dropped when it is less than or equal to `rcond * max(singular values)`.

:::

## Linear solves

### solve(A, B, left?)

**Use case:** Solve the equation `A x = B` for `x`.

`solve` works on a square matrix `A`. `B` can be a 1-D vector of length `n` (one right side) or a 2-D matrix with `n` rows (several right sides). The result has the same shape as `B` for the vector case, and shape `{n, k}` for `B` of shape `{n, k}`. The result dtype matches `B`: `Float64` when `B` is `Float64`, otherwise `Float32`.

```text
linalg.solve(A: Tensor, B: Tensor, left: boolean?) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 1 }, { 1, 3 } })
local B = LewaTorch.tensor({ 4, 7 })
local X = linalg.solve(A, B)
print(table.concat(X:to_table(), " ")) -- 1 2
```

:::warning[Gotchas]

- `A` must be square and `B` must match the row count of `A`. A singular `A` raises `linalg.solve: A is singular`.
- `left` is accepted for compatibility and is currently ignored. Use [solve_ex](#solve_exa-b-left-check_errors) when you need to validate a boolean `left`.

:::

:::note[Note]

- Gradients are supported for both `A` and `B`.

:::

### solve_ex(A, B, left?, check_errors?)

**Use case:** Solve `A x = B` and get an info number when the matrix is singular.

`solve_ex` returns two values: the solution and a 0-D `Int32` info tensor (`0` for success, `1` for a singular matrix). When `check_errors = true`, a singular matrix raises an error instead.

```text
linalg.solve_ex(A: Tensor, B: Tensor, left: boolean?, check_errors: boolean?) -> (Tensor, Tensor)
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 1 }, { 1, 3 } })
local B = LewaTorch.tensor({ 4, 7 })
local X, info = linalg.solve_ex(A, B)
print(table.concat(X:to_table(), " ")) -- 1 2
print(info:item()) -- 0
```

:::warning[Gotchas]

- `left` and `check_errors` must be booleans when you pass them. Other values raise a type error.
- On failure without `check_errors`, the function returns a zero-filled tensor with the shape of the solution and `info = 1`.

:::

:::note[Note]

- The dtype of the result follows `B`. On success, gradients are attached through [solve](#solvea-b-left).

:::

### triangular_solve(B, A, upper?, transpose?, unitriangular?)

**Use case:** Solve a linear system quickly when `A` is already triangular (all entries on one side of the diagonal are zero).

`triangular_solve` takes `B` first and the triangular matrix `A` second. It returns two values: the solution `X` and a matrix copy of `A` (after the optional transpose). `upper` defaults to `true`, `transpose` defaults to `false`, and `unitriangular` defaults to `false`. With `unitriangular = true`, the diagonal of `A` is treated as all ones.

```text
linalg.triangular_solve(B: Tensor, A: Tensor, upper: boolean?, transpose: boolean?, unitriangular: boolean?) -> (Tensor, Tensor)
```

```lua
local linalg = LewaTorch.linalg
local B = LewaTorch.tensor({ 5, 6 })
local A = LewaTorch.tensor({ { 2, 1 }, { 0, 3 } })
local X, M = linalg.triangular_solve(B, A)
print(table.concat(X:to_table(), " ")) -- 1.5 2
print(table.concat(M.shape, " ")) -- 2 2
```

:::tip[Tip]

- `upper` defaults to `true`. Pass `upper = false` for a lower-triangular matrix.

:::

:::warning[Gotcha]

- The argument order is `B, A`, not `A, B`. This matches the `B X = ...` style of the reference API.

:::

:::note[Notes]

- `B` can be a 1-D vector of length `n` or a 2-D matrix with `n` rows. The output dtype follows `B`.
- Gradients are supported for `B` and `A`.

:::

### cholesky_solve(B, L, upper?)

**Use case:** Solve `A X = B` after you already have the Cholesky factor `L` of `A`.

`L` comes from [cholesky](#choleskya-upper) for the symmetric matrix `A = L L^T`. Pass `upper = true` when `L` is the upper factor `U = L^T`. The output has the shape and dtype of `B`.

```text
linalg.cholesky_solve(B: Tensor, L: Tensor, upper: boolean?) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local L = LewaTorch.tensor({ { 2, 0 }, { 1, 2 } })
local B = LewaTorch.tensor({ 4, 2 })
local X = linalg.cholesky_solve(B, L)
print(table.concat(X:to_table(), " ")) -- 1 0
```

:::warning[Gotchas]

- `B` must have `n` rows (or length `n` for a vector), where `L` is `n x n`.
- A singular factor raises `linalg.cholesky_solve: singular factor`.

:::

:::note[Note]

- Gradients are supported for `B` and `L`.

:::

### lu_solve(B, LU, pivots)

**Use case:** Solve `A x = B` after you already factored `A` once with [lu_factor](#lu_factora).

`LU` and `pivots` must come from `lu_factor`. You can solve several right sides with one factorization. The output dtype follows `B`.

```text
linalg.lu_solve(B: Tensor, LU: Tensor, pivots: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 1 }, { 4, 3 } })
local B = LewaTorch.tensor({ 4, 10 })
local LU, pivots = linalg.lu_factor(A)
local X = linalg.lu_solve(B, LU, pivots)
print(table.concat(X:to_table(), " ")) -- 1 2
```

:::warning[Gotchas]

- `pivots` must have exactly `n` values. A wrong length raises `linalg.lu_solve: pivots length must match LU`.
- A singular factor raises `linalg.lu_solve: gradient is undefined for a singular matrix` when gradients are in use.

:::

:::note[Note]

- Gradients are supported for `B` and `LU`. The example uses `lu_factor` only to prepare the inputs.

:::

### ldl_solve(LD, pivots, B)

**Use case:** Solve `A x = B` after you factored a symmetric matrix with [ldl_factor](#ldl_factora).

`LD` and `pivots` come from `ldl_factor`. `B` can be a 1-D vector or a 2-D matrix. The result dtype follows `B`.

```text
linalg.ldl_solve(LD: Tensor, pivots: Tensor, B: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 4, 0 }, { 0, 2 } })
local B = LewaTorch.tensor({ 8, 6 })
local LD, pivots = linalg.ldl_factor(A)
local X = linalg.ldl_solve(LD, pivots, B)
print(table.concat(X:to_table(), " ")) -- 2 3
```

:::warning[Gotchas]

- This function refuses gradients. An input that needs a gradient raises `linalg.ldl_solve: backward is not implemented for requires_grad inputs`.
- `pivots` must have `n` values. Use [solve](#solvea-b-left) or [lu_solve](#lu_solveb-lu-pivots) when you need gradients.

:::

### lstsq(A, B, rcond?, driver?)

**Use case:** Find the best fit for a system that may have more equations than unknowns, or may be rank deficient.

`lstsq` solves `A X = B` in the least-squares sense. `A` has shape `{m, n}`. `B` can be a 1-D vector of length `m` or a 2-D matrix of shape `{m, k}`. It returns four values: the solution `X`, the residual norm (a 0-D tensor), the rank (a Lua number), and the singular values of `A` (a 1-D tensor). `rcond` controls which singular values are dropped.

```text
linalg.lstsq(A: Tensor, B: Tensor, rcond: number?, driver: string?) -> (Tensor, Tensor, number, Tensor)
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local B = LewaTorch.tensor({ 3, 4 })
local X, residual, rank, singular = linalg.lstsq(A, B)
print(table.concat(X:to_table(), " ")) -- 3 4
print(string.format("%.4f", residual:item())) -- 0.0000
print(rank) -- 2
print(singular.numel) -- 2
```

:::tip[Tip]

- The residual is the Frobenius norm of `B - A X`. Check it before you trust the fit.

:::

:::warning[Gotchas]

- Gradients are not implemented. A gradient-enabled call with an input that needs a gradient raises an error that starts `linalg.lstsq: backward is not implemented`.
- `driver` is accepted for compatibility and is currently ignored.
- `B` must have `m` rows. A wrong row count raises `linalg.lstsq: B rows must match A rows`.

:::

### tensorsolve(A, B, dims?)

**Use case:** Solve `A x = B` where `A` is stored as a higher-dimensional tensor.

`tensorsolve` reshapes the problem into a matrix system. By default, the first `B.ndim` dimensions of `A` form the rows. Pass `dims` (a non-empty table of dimension numbers) to name the dimensions of `A` that are solved instead. It returns the solution with the remaining dimensions of `A`.

```text
linalg.tensorsolve(A: Tensor, B: Tensor, dims: {number}?) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 0 }, { 0, 4 } })
local B = LewaTorch.tensor({ 4, 8 })
local X = linalg.tensorsolve(A, B)
print(table.concat(X:to_table(), " ")) -- 2 2
```

:::warning[Gotchas]

- The row block and the rest of `A` must have the same number of elements: `linalg.tensorsolve: A must be square: products are ...`.
- This function refuses gradients. An input that needs a gradient raises an error when gradients are enabled.

:::

### tensorinv(A, ind?)

**Use case:** Invert a matrix that is stored as a higher-dimensional tensor.

`tensorinv` groups the first `ind` dimensions of `A` into rows and the remaining dimensions into columns, inverts the resulting matrix, and returns the result with the dimension groups swapped. `ind` defaults to `2`. The row count and column count must match.

```text
linalg.tensorinv(A: Tensor, ind: number?) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 0 }, { 0, 4 } })
local X = linalg.tensorinv(A, 1)
print(table.concat(X:to_table(), " ")) -- 0.5 0 0 0.25
```

:::warning[Gotchas]

- The default `ind = 2` needs at least a 4-D tensor whose first two dimension sizes multiply to the same value as the rest. The example uses `ind = 1` on a 2-D matrix.
- `ind` must be an integer from `1` to `A.ndim`, or the function raises.
- This function refuses gradients.

:::

## Factorizations

### cholesky(A, upper?)

**Use case:** Factor a symmetric positive definite matrix into a triangular matrix.

`cholesky` returns the lower-triangular matrix `L` such that `A = L L^T`. It reads the lower triangle of `A` and raises when a diagonal pivot is not positive. Pass `upper = true` to get `U = L^T` instead.

```text
linalg.cholesky(A: Tensor, upper: boolean?) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 4, 2 }, { 2, 5 } })
local L = linalg.cholesky(A)
print(table.concat(L:to_table(), " ")) -- 2 0 1 2
```

:::tip[Tip]

- Gradients are supported. If you only need the check and not a raise, use [cholesky_ex](#cholesky_exa-upper-check_errors).

:::

:::warning[Gotchas]

- A matrix that is not positive definite raises `linalg.cholesky: matrix is not positive definite`. The function does not check symmetry, so pass a symmetric matrix.
- This function works only for 2-D square matrices.

:::

### cholesky_ex(A, upper?, check_errors?)

**Use case:** Try a Cholesky factorization and get an info number when the matrix fails.

`cholesky_ex` returns two values: the Cholesky factor and a 0-D `Int32` info tensor. On success, `info` is `0`. When the matrix is not positive definite, `info` is `1`, the factor is a zero matrix, and no error is raised unless `check_errors = true`.

```text
linalg.cholesky_ex(A: Tensor, upper: boolean?, check_errors: boolean?) -> (Tensor, Tensor)
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 4, 2 }, { 2, 5 } })
local L, info = linalg.cholesky_ex(A)
print(table.concat(L.shape, " ")) -- 2 2
print(info:item()) -- 0
```

:::warning[Gotchas]

- `upper` and `check_errors` must be booleans when you pass them.
- On failure without `check_errors`, the factor has the shape of `A` and all entries are `0`.

:::

:::note[Note]

- On success, gradients work because the function calls [cholesky](#choleskya-upper).

:::

### cholesky_inverse(L, upper?)

**Use case:** Get the inverse of `L L^T` when you already have the Cholesky factor `L`.

`cholesky_inverse` computes `(L L^T)^-1` without a general matrix inverse. Pass `upper = true` when `L` is the upper factor `U = L^T`. The input dtype decides the result dtype.

```text
linalg.cholesky_inverse(L: Tensor, upper: boolean?) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local L = LewaTorch.tensor({ { 2, 0 }, { 1, 2 } })
local X = linalg.cholesky_inverse(L)
print(table.concat(X:to_table(), " ")) -- 0.3125 -0.125 -0.125 0.25
```

:::warning[Gotcha]

- A singular factor raises `linalg.cholesky_inverse: singular factor`.

:::

:::note[Note]

- Gradients are supported for `L`.

:::

### lu(A)

**Use case:** Split a general square matrix into a permutation, a lower-triangular matrix, and an upper-triangular matrix.

`lu` returns three matrices `P`, `L`, and `U` with `A = P^T L U`. `P` is a permutation matrix (one `1` in each row and column), `L` is unit lower triangular (ones on the diagonal), and `U` is upper triangular.

```text
linalg.lu(A: Tensor) -> (Tensor, Tensor, Tensor)   -- P, L, U
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 1 }, { 4, 3 } })
local P, L, U = linalg.lu(A)
print(table.concat(P.shape, " ")) -- 2 2
print(table.concat(L.shape, " ")) -- 2 2
print(table.concat(U.shape, " ")) -- 2 2
```

:::tip[Tip]

- Use [lu_factor](#lu_factora) when you want to solve several systems with one factorization.

:::

:::warning[Gotcha]

- The input must be a square 2-D matrix.

:::

:::note[Note]

- Gradients are supported for `L` and `U`. `P` is not differentiable.

:::

### lu_factor(A)

**Use case:** Store an LU factorization in one packed matrix and a pivot list.

`lu_factor` returns `LU` (shape `{n, n}`) and `pivots` (shape `{n}` with dtype `Int64`). `LU` stores `L` below the diagonal and `U` on and above the diagonal. Pass both to [lu_solve](#lu_solveb-lu-pivots) or [lu_unpack](#lu_unpacklu-pivots-unpack_data-unpack_pivots).

```text
linalg.lu_factor(A: Tensor) -> (Tensor, Tensor)   -- LU, pivots
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 1 }, { 4, 3 } })
local LU, pivots = linalg.lu_factor(A)
print(table.concat(LU.shape, " ")) -- 2 2
print(pivots.numel) -- 2
```

:::warning[Gotchas]

- `pivots` holds 1-based row indices. Do not edit it by hand.
- The input must be square, or the function raises.

:::

:::note[Note]

- Gradients are attached to `LU`.

:::

### lu_factor_ex(A, pivot?, check_errors?)

**Use case:** Factor a matrix in the packed LU form and get an info number for a zero pivot.

`lu_factor_ex` returns `LU`, `pivots`, and a 0-D `Int32` info tensor. `info` is `0` for success, or the 1-based index of the first zero pivot. `pivot` defaults to `true`; pass `pivot = false` to skip row swaps. `check_errors = true` raises on a zero pivot.

```text
linalg.lu_factor_ex(A: Tensor, pivot: boolean?, check_errors: boolean?) -> (Tensor, Tensor, Tensor)
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 1 }, { 4, 3 } })
local LU, pivots, info = linalg.lu_factor_ex(A)
print(table.concat(LU.shape, " ")) -- 2 2
print(info:item()) -- 0
```

:::warning[Gotchas]

- `pivot` and `check_errors` must be booleans when you pass them.
- This function refuses gradients. An input that needs a gradient raises an error.

:::

:::note[Note]

- With `pivot = false`, `pivots` is the list `1..n` and a zero pivot sets `info`.

:::

### lu_unpack(LU, pivots, unpack_data?, unpack_pivots?)

**Use case:** Turn the packed output of [lu_factor](#lu_factora) back into separate `P`, `L`, and `U` matrices.

`lu_unpack` returns `P`, `L`, and `U` with the same meaning as in [lu](#lua). `unpack_data` defaults to `true`; set it to `false` to get identity matrices for `L` and `U`. `unpack_pivots` defaults to `true`; set it to `false` to get the identity matrix for `P`.

```text
linalg.lu_unpack(LU: Tensor, pivots: Tensor, unpack_data: boolean?, unpack_pivots: boolean?) -> (Tensor, Tensor, Tensor)
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 1 }, { 4, 3 } })
local LU, pivots = linalg.lu_factor(A)
local P, L, U = linalg.lu_unpack(LU, pivots)
print(table.concat(P.shape, " ")) -- 2 2
print(table.concat(L.shape, " ")) -- 2 2
print(table.concat(U.shape, " ")) -- 2 2
```

:::warning[Gotcha]

- `pivots` must have `n` values, where `LU` is `n x n`.

:::

:::note[Notes]

- Gradients are attached to `L` and `U` only when `unpack_data` is not `false`.
- The example uses `lu_factor` only to prepare the inputs.

:::

### ldl_factor(A)

**Use case:** Factor a symmetric matrix as `L D L^T` with diagonal pivoting.

`ldl_factor` returns two values: a packed matrix `LD` and a 1-D `Int64` pivot tensor. `LD` stores the unit lower factor `L` below the diagonal and the diagonal matrix `D` on the diagonal. Use it with [ldl_solve](#ldl_solveld-pivots-b).

```text
linalg.ldl_factor(A: Tensor) -> (Tensor, Tensor)   -- LD, pivots
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 4, 0 }, { 0, 2 } })
local LD, pivots = linalg.ldl_factor(A)
print(table.concat(LD:to_table(), " ")) -- 4 0 0 2
print(pivots.numel) -- 2
```

:::warning[Gotchas]

- The input must be square. The routine expects a symmetric matrix; it does not check symmetry.
- This function refuses gradients.
- When a diagonal pivot is zero, the factor gets a zero in that position; use [ldl_factor_ex](#ldl_factor_exa-hermitian-check_errors) to read the info number.

:::

### ldl_factor_ex(A, hermitian?, check_errors?)

**Use case:** Factor a symmetric matrix and get an info number when a pivot is zero.

`ldl_factor_ex` returns `LD`, `pivots`, and a 0-D `Int32` info tensor. `info` is `0` for success, or the 1-based index of the first zero pivot. With `check_errors = true`, a zero pivot raises an error instead.

```text
linalg.ldl_factor_ex(A: Tensor, hermitian: boolean?, check_errors: boolean?) -> (Tensor, Tensor, Tensor)
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 4, 0 }, { 0, 2 } })
local LD, pivots, info = linalg.ldl_factor_ex(A)
print(table.concat(LD.shape, " ")) -- 2 2
print(info:item()) -- 0
```

:::warning[Gotchas]

- `hermitian` and `check_errors` must be booleans when you pass them. `hermitian` is validated and then ignored.
- This function refuses gradients.
- A zero pivot with `check_errors = true` raises `linalg.ldl_factor_ex: matrix is singular (zero pivot at <index>)`.

:::

### qr(A, mode?)

**Use case:** Split a matrix into an orthogonal matrix `Q` (its columns are at right angles with length 1) and an upper-triangular matrix `R`.

`qr` returns `Q` and `R` such that `A = Q @ R`. `mode` is `"reduced"` (the default), `"complete"`, or `"r"`. With mode `"r"`, the function returns only `R`, not a pair.

```text
linalg.qr(A: Tensor, mode: string?) -> (Tensor, Tensor)
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local Q, R = linalg.qr(A)
print(table.concat(Q.shape, " ")) -- 2 2
print(table.concat(R.shape, " ")) -- 2 2
```

:::warning[Gotchas]

- An unknown `mode` raises `linalg.qr: mode must be 'reduced', 'complete', or 'r'`.
- Complete mode with more rows than columns refuses gradients. Gradients are attached to `Q` and `R` in the other modes.

:::

:::note[Note]

- For a matrix with `m` rows and `n` columns, the reduced shapes are `Q` `{m, k}` and `R` `{k, n}` with `k = min(m, n)`. Complete mode returns `Q` `{m, m}` and `R` `{m, n}`.

:::

### householder_product(A, tau)

**Use case:** Build an orthogonal matrix `Q` from Householder reflector vectors.

`householder_product` reads the reflector vectors from the columns below the diagonal of `A` and the scale factors from `tau`. It returns an `{m, n}` matrix with `m >= n`. `tau` must have a length from `1` to `n`.

```text
linalg.householder_product(A: Tensor, tau: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local tau = LewaTorch.tensor({ 0, 0 })
local Q = linalg.householder_product(A, tau)
print(table.concat(Q:to_table(), " ")) -- 1 0 0 1
```

:::warning[Gotchas]

- `A` must have at least as many rows as columns: `linalg.householder_product: expected A to have at least as many rows as columns`.
- `tau` must be a 1-D tensor with length in `1..n`. A wrong length raises.
- This function refuses gradients.

:::

### svd(A, full_matrices?)

**Use case:** Find the singular values and singular vectors of any 2-D matrix.

`svd` returns three values: `U`, the singular values `S` (a 1-D tensor sorted from largest to smallest), and `Vh`. In this build the result always uses reduced shapes: for `A` of shape `{m, n}`, `U` is `{m, k}`, `S` is `{k}`, and `Vh` is `{k, n}`, where `k = min(m, n)`. `A` can be square, tall, or wide.

```text
linalg.svd(A: Tensor, full_matrices: boolean?) -> (Tensor, Tensor, Tensor)   -- U, S, Vh
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local U, S, Vh = linalg.svd(A)
print(table.concat(U.shape, " ")) -- 2 2
print(table.concat(S.shape, " ")) -- 2
print(table.concat(Vh.shape, " ")) -- 2 2
```

:::tip[Tip]

- Use [svdvals](#svdvalsa) when you only need the singular values.

:::

:::warning[Gotchas]

- `full_matrices` must be `true` or `false` when you pass it. In this build it is checked and then ignored: the shapes are always reduced.
- Gradients are attached to `U`, `S`, and `Vh`. They assume distinct non-zero singular values.

:::

### svdvals(A)

**Use case:** Read only the singular values of a matrix.

`svdvals` returns the singular values as a 1-D tensor, sorted from largest to smallest. It works on square, tall, and wide matrices.

```text
linalg.svdvals(A: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 3, 0 }, { 0, 4 } })
local S = linalg.svdvals(A)
print(table.concat(S:to_table(), " ")) -- 4 3
```

:::note[Notes]

- The number of values is `min(rows, columns)`.
- Gradients are supported.
- Singular values are always non-negative. Very small values near zero can mean the matrix is close to rank deficient.

:::

### eigh(A)

**Use case:** Find the eigenvalues and eigenvectors of a symmetric matrix.

`eigh` returns two values: the eigenvalues as a 1-D tensor sorted from smallest to largest, and the eigenvectors as a matrix whose columns match the eigenvalues. The function first replaces `A` with `0.5 * (A + A^T)`, so it uses only the symmetric part of the input.

```text
linalg.eigh(A: Tensor) -> (Tensor, Tensor)   -- eigenvalues, eigenvectors
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 0 }, { 0, 3 } })
local values, vectors = linalg.eigh(A)
print(table.concat(values:to_table(), " ")) -- 1 3
print(table.concat(vectors.shape, " ")) -- 2 2
```

:::warning[Gotchas]

- The input must be square 2-D, or the function raises.
- Because the input is symmetrized first, a non-symmetric matrix does not raise; it quietly loses its non-symmetric part.
- Gradients are supported. Gradients assume separated eigenvalues.

:::

### eigvalsh(A)

**Use case:** Read only the eigenvalues of a symmetric matrix.

`eigvalsh` returns a 1-D tensor of eigenvalues in ascending order. It symmetrizes the input in the same way as [eigh](#eigha), without building the eigenvector matrix.

```text
linalg.eigvalsh(A: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 0 }, { 0, 3 } })
local values = linalg.eigvalsh(A)
print(table.concat(values:to_table(), " ")) -- 1 3
```

:::warning[Gotcha]

- For a matrix that is not symmetric, use [eigvals](#eigvalsa) instead; this function ignores the non-symmetric part.

:::

:::note[Note]

- Gradients are supported.

:::

### eig(A)

**Use case:** Find eigenvalues and eigenvectors of a square matrix.

`eig` returns the eigenvalues and eigenvectors of a square matrix. For a symmetric matrix, it uses the same path as [eigh](#eigha) and returns real eigenvalues in ascending order. For a general non-symmetric matrix, it uses a real-arithmetic QR iteration and returns only the real diagonal entries. The tensor dtype system has no complex dtype, so complex eigenvalues are not returned.

```text
linalg.eig(A: Tensor) -> (Tensor, Tensor)   -- eigenvalues, eigenvectors
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 0 }, { 0, 3 } })
local values, vectors = linalg.eig(A)
print(table.concat(values:to_table(), " ")) -- 1 3
print(table.concat(vectors.shape, " ")) -- 2 2
```

:::tip[Tip]

- For symmetric matrices, prefer [eigh](#eigha), which is clearer about the input requirement.

:::

:::warning[Gotchas]

- The input must be square 2-D.
- Gradients require a symmetric input. A non-symmetric input that needs a gradient raises `linalg.eig: backward requires a symmetric input`.

:::

### eigvals(A)

**Use case:** Read only the eigenvalues of a square matrix.

`eigvals` returns the eigenvalues of a square matrix as a 1-D tensor. It follows the same rules as [eig](#eiga): symmetric matrices take the fast real path, and general matrices return only the real diagonal values from QR iteration.

```text
linalg.eigvals(A: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 0 }, { 0, 3 } })
local values = linalg.eigvals(A)
print(table.concat(values:to_table(), " ")) -- 1 3
```

:::tip[Tip]

- Use [eigvalsh](#eigvalsha) for symmetric matrices, or [svdvals](#svdvalsa) when you want non-negative values for any matrix.

:::

:::warning[Gotchas]

- The input must be square 2-D.
- Gradients are supported only for symmetric inputs. Other inputs with gradients raise.

:::

## Ranks, powers, exponentials, and conditions

### matrix_rank(A, rtol?)

**Use case:** Count how many rows or columns of a matrix are independent.

`matrix_rank` returns a plain Lua number, not a tensor. It counts the pivots found by row elimination. The default tolerance is `rtol or (max(m, n) * 1e-7)` times the largest absolute entry, with a minimum of `1e-12`. `rtol` lets you set the relative tolerance yourself.

```text
linalg.matrix_rank(A: Tensor, rtol: number?) -> number
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 2 }, { 2, 4 } })
print(linalg.matrix_rank(A)) -- 1
```

:::warning[Gotchas]

- The result is a Lua number, so do not call `:item()` on it.
- A matrix from a gradient-enabled graph raises `linalg.matrix_rank: has no gradient`; detach the input or turn off gradients first.
- Extra arguments after `rtol` are accepted and ignored.

:::

### matrix_power(A, n)

**Use case:** Raise a square matrix to an integer power.

`matrix_power` returns `A` multiplied by itself `n` times. `n` must be a whole number. `n = 0` returns the identity matrix. A negative `n` first inverts `A`, then raises the inverse to the absolute power.

```text
linalg.matrix_power(A: Tensor, n: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 1 }, { 0, 1 } })
local P = linalg.matrix_power(A, 3)
print(table.concat(P:to_table(), " ")) -- 1 3 0 1
```

:::warning[Gotchas]

- A non-integer `n` raises `linalg.matrix_power: exponent must be an integer`. A fractional exponent raises a type error.
- A negative `n` needs an invertible matrix; a singular matrix raises `linalg.matrix_power: matrix is singular`.

:::

:::note[Note]

- Gradients are supported, including for negative exponents.

:::

### matrix_exp(A)

**Use case:** Compute the matrix exponential, the matrix version of `exp(x)`.

`matrix_exp` returns the matrix exponential of a square matrix. It is useful for solving some differential equations and for continuous transformations. The routine uses scaling and squaring with a Taylor series.

```text
linalg.matrix_exp(A: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
local E = linalg.matrix_exp(A)
print(table.concat(E:to_table(), " ")) -- 1 0 0 1
```

:::warning[Gotcha]

- The input must be square 2-D, or the function raises.

:::

:::note[Notes]

- Gradients are supported.
- The zero matrix gives the identity matrix, as in the example.

:::

### cond(A, p?)

**Use case:** Measure how sensitive a matrix is to small changes when you solve a system.

`cond` returns the condition number for the norm `p`. The default `p = nil` and `p = 2` give the spectral condition number (largest singular value divided by the smallest). `p` can also be `"fro"`, `"nuc"`, `1`, or `math.huge`. A large result means the answer can change a lot from small input errors.

```text
linalg.cond(A: Tensor, p: number | string?) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 0 }, { 0, 4 } })
print(linalg.cond(A, 2):item()) -- 2
```

:::warning[Gotchas]

- A singular matrix raises `linalg.cond: matrix is singular`.
- Another `p` value raises `linalg.cond: p must be 1, 2, 'fro', 'nuc', or math.huge`.
- This function refuses gradients. An input that needs a gradient raises an error.

:::

## Norms

### vector_norm(x, ord?, dim?, keepdim?)

**Use case:** Measure the size of a vector tensor, or of each vector along a dimension.

`vector_norm` computes the `ord`-norm. The default `ord = 2` is the usual Euclidean length. Supported orders are any number, plus the strings `"inf"`, `"fro"`, and `"nuc"`. `ord = 0` counts non-zero elements. With no `dim`, the function reduces all elements to one scalar tensor. With a `dim`, it reduces along that dimension and `keepdim = true` keeps the reduced dimension as size `1`.

```text
linalg.vector_norm(x: Tensor, ord?: number | string, dim?: number, keepdim?: boolean) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local x = LewaTorch.tensor({ 3, 4 })
print(string.format("%.4f", linalg.vector_norm(x):item())) -- 5.0000
```

:::warning[Gotchas]

- Dimensions are 1-based. Negative dimensions count from the end.
- An unknown string `ord` raises `linalg.vector_norm: unknown ord ...`.

:::

:::note[Notes]

- The function is built from tensor operations, so gradients follow the usual tensor rules.
- It accepts any rank, unlike the matrix-only routines.

:::

### matrix_norm(A, ord?, dim?, keepdim?)

**Use case:** Measure the size of a 2-D matrix in a chosen matrix norm.

`matrix_norm` computes the Frobenius norm by default (`ord = nil` or `"fro"`). `ord = 1` is the maximum column sum, `ord = math.huge` is the maximum row sum, `ord = 2` is the largest singular value, and `ord = "nuc"` is the sum of the singular values. `ord` must be `1`, `2`, `math.huge`, `"fro"`, or `"nuc"`.

```text
linalg.matrix_norm(A: Tensor, ord?: number | string, dim?: number | {number}, keepdim?: boolean) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 3, 0 }, { 0, 4 } })
print(string.format("%.4f", linalg.matrix_norm(A):item())) -- 5.0000
```

:::warning[Gotchas]

- Only 2-D matrix input is supported; the function reads the matrix with a 2-D requirement.
- `dim` and `keepdim` are accepted but currently ignored. Use [vector_norm](#vector_normx-ord-dim-keepdim) for norms along a dimension of a higher-rank tensor.
- Gradients are supported. A wrong `ord` raises an error that lists the accepted values.

:::

### norm(A, ord?, dim?, keepdim?)

**Use case:** Call the right norm routine without deciding whether the input counts as a matrix or a vector.

`norm` sends a 2-D matrix with no `dim` to [matrix_norm](#matrix_norma-ord-dim-keepdim) (so the default is the Frobenius norm). All other cases go to [vector_norm](#vector_normx-ord-dim-keepdim).

```text
linalg.norm(A: Tensor, ord?: number | string, dim?: number | {number}, keepdim?: boolean) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 3, 0 }, { 0, 4 } })
print(string.format("%.4f", linalg.norm(A):item())) -- 5.0000
```

:::tip[Tip]

- For a 2-D matrix with no `dim`, `norm(A)` gives the Frobenius norm. Call `matrix_norm(A, 2)` when you want the spectral norm.

:::

:::warning[Gotcha]

- `keepdim` is passed only in the vector case; the matrix case ignores it.

:::

:::note[Note]

- For a 2-D matrix with a `dim`, the call goes to `vector_norm` and returns a vector norm along that dimension.

:::

### nuclear_norm(A)

**Use case:** Get the sum of the singular values of a matrix.

`nuclear_norm` returns the nuclear norm, which is the sum of the singular values. It is the same as `matrix_norm(A, "nuc")`.

```text
linalg.nuclear_norm(A: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 3, 0 }, { 0, 4 } })
print(string.format("%.4f", linalg.nuclear_norm(A):item())) -- 7.0000
```

:::tip[Tip]

- For the largest singular value alone, use `matrix_norm(A, 2)`.

:::

:::warning[Gotcha]

- Only 2-D matrices are supported.

:::

:::note[Note]

- Gradients are supported through the underlying matrix norm.

:::

## Products, contractions, and combinations

### tensordot(a, b, dims?, out_dims?)

**Use case:** Multiply two tensors and sum over selected dimensions, such as a generalized matrix product.

By default (`dims = nil`), `tensordot` contracts the last dimension of `a` with the first dimension of `b`. A number `dims = k` contracts the last `k` dimensions of `a` with the first `k` dimensions of `b`. A table of dimension numbers uses the same dimensions on both inputs. A nested table `{ { dimsA }, { dimsB } }` pairs dimensions of `a` with dimensions of `b`. The result has the remaining dimensions of `a` followed by the remaining dimensions of `b`. The dtype is promoted from both inputs.

```text
linalg.tensordot(a: Tensor, b: Tensor, dims?: number | {number} | {{number}}, out_dims?: number | {number}) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local B = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local C = linalg.tensordot(A, B)
print(table.concat(C:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotchas]

- The contracted dimensions must have the same size, or the function raises `linalg.tensordot: dim size mismatch (...)`.
- Because of the check order, passing the number `2` as `dims` follows the default last-to-first rule. Use a table of dimension numbers when you need to contract two specific axes.
- `out_dims` is accepted and currently ignored. The output dimensions follow the order described above.

:::

:::note[Note]

- Gradients are supported for both inputs.

:::

### inner(a, b)

**Use case:** Multiply two tensors and sum over their last dimension.

`inner` contracts the last dimension of `a` with the last dimension of `b`. When both inputs are vectors, it returns the ordinary dot product as a scalar tensor. `inner` is a special case of [tensordot](#tensordota-b-dims-out_dims).

```text
linalg.inner(a: Tensor, b: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 3, 4 })
print(linalg.inner(a, b):item()) -- 11
```

:::tip[Tip]

- For a dot product along a chosen dimension of higher-rank tensors, use [vecdot](#vecdotx-y-dim).

:::

:::warning[Gotcha]

- Both inputs need at least one dimension, and their last dimension sizes must match: `linalg.inner: last dimensions must match`.

:::

:::note[Note]

- Gradients are supported.

:::

### ger(a, b)

**Use case:** Build the outer product of two vectors.

`ger` multiplies every element of `a` by every element of `b` to form a matrix of shape `{numel(a), numel(b)}`. The inputs are flattened in row-major order before the product.

```text
linalg.ger(a: Tensor, b: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 3, 4 })
local G = linalg.ger(a, b)
print(table.concat(G:to_table(), " ")) -- 3 4 6 8
```

:::warning[Gotcha]

- Empty inputs raise `linalg.ger: empty vector`.

:::

:::note[Notes]

- The output dtype is promoted from both inputs.
- Gradients are supported.
- The root `LewaTorch.outer` and the tensor `outer` method are separate functions with their own signatures. This page documents only `linalg.ger`.

:::

### vecdot(x, y, dim?)

**Use case:** Take the dot product of two tensors along one dimension.

`vecdot` multiplies `x` and `y` element by element and sums along `dim`. `dim` defaults to the last dimension. Inputs with different ranks are padded with leading size-1 dimensions. For two 1-D vectors, the result is a 0-D tensor.

```text
linalg.vecdot(x: Tensor, y: Tensor, dim?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local x = LewaTorch.tensor({ 1, 2 })
local y = LewaTorch.tensor({ 3, 4 })
print(linalg.vecdot(x, y):item()) -- 11
```

:::warning[Gotcha]

- `dim` is 1-based. A negative value adds `ndim + 1` before the range check. An out-of-range value raises `linalg.vecdot: dim ... out of range for ndim ...`.

:::

:::note[Notes]

- The result is a 0-D tensor only when both inputs are 1-D. For higher ranks it keeps the remaining dimensions.
- The output dtype is promoted.

:::

### cross(a, b, dim?)

**Use case:** Compute the cross product of two vectors or batches of vectors.

`cross` needs a dimension of size `3` in both inputs. `dim` defaults to the last dimension (or `1` for 1-D vectors). It computes the standard cross product for every slice along `dim` and broadcasts other dimensions.

```text
linalg.cross(a: Tensor, b: Tensor, dim?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local a = LewaTorch.tensor({ 1, 0, 0 })
local b = LewaTorch.tensor({ 0, 1, 0 })
local c = linalg.cross(a, b)
print(table.concat(c:to_table(), " ")) -- 0 0 1
```

:::warning[Gotcha]

- Both inputs must have the same number of dimensions, and the chosen dimension must have size `3`: `linalg.cross: dimension must have size 3`.

:::

:::note[Notes]

- Gradients are supported for both inputs.
- The output dtype is promoted.

:::

### multi_dot(tensors)

**Use case:** Multiply a list of two or more matrices in one call.

`multi_dot` takes a table of tensors (or one tensor, which then fails the two-input check) and multiplies them in the given order. It returns one tensor.

```text
linalg.multi_dot(tensors: {Tensor}) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local B = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local C = linalg.multi_dot({ A, B })
print(table.concat(C:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotcha]

- Fewer than two tensors raises `linalg.multi_dot: need at least two tensors`.

:::

:::note[Notes]

- In this build the matrices are multiplied from left to right. It does not choose a cheaper parenthesization.
- Gradients follow the underlying matrix multiplications.

:::

### chain_matmul(...)

**Use case:** Multiply several matrices passed as separate arguments.

`chain_matmul` multiplies its arguments from left to right. It needs at least one argument.

```text
linalg.chain_matmul(...Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local B = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local C = linalg.chain_matmul(A, B)
print(table.concat(C:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotcha]

- With no arguments it raises `linalg.chain_matmul: need at least one matrix`.

:::

:::note[Notes]

- In this build it multiplies from left to right and does not optimize the order.
- Gradients are supported through the matrix multiplications.

:::

### addr(input, vec1, vec2, beta?, alpha?)

**Use case:** Add a scaled outer product to a matrix.

`addr` returns `beta * input + alpha * outer(vec1, vec2)`. `beta` and `alpha` default to `1`. With `beta = 0`, the `input` term is skipped.

```text
linalg.addr(input: Tensor, vec1: Tensor, vec2: Tensor, beta?: number, alpha?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local input = LewaTorch.tensor({ { 1, 1 }, { 1, 1 } })
local vec1 = LewaTorch.tensor({ 1, 2 })
local vec2 = LewaTorch.tensor({ 3, 4 })
local out = linalg.addr(input, vec1, vec2)
print(table.concat(out:to_table(), " ")) -- 4 5 7 9
```

:::warning[Gotcha]

- The shape of `input` must match the outer product shape: `linalg.addr: shape mismatch`.

:::

:::note[Note]

- The function builds on tensor operations and calls `ger`, so gradients are supported.

:::

### addbmm(input, batch1, batch2, beta?, alpha?)

**Use case:** Add the sum of a batch of matrix products to a matrix.

`addbmm` returns `beta * input + alpha * sum_i (batch1[i] @ batch2[i])`. `batch1` and `batch2` are 3-D tensors with the same batch size. `beta` and `alpha` default to `1`. With `beta = 0`, the `input` term is skipped.

```text
linalg.addbmm(input: Tensor, batch1: Tensor, batch2: Tensor, beta?: number, alpha?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local input = LewaTorch.tensor({ { 1, 1 }, { 1, 1 } })
local batch1 = LewaTorch.tensor({ { { 1, 0 }, { 0, 1 } } })
local batch2 = LewaTorch.tensor({ { { 1, 0 }, { 0, 1 } } })
local out = linalg.addbmm(input, batch1, batch2)
print(table.concat(out:to_table(), " ")) -- 2 1 1 2
```

:::warning[Gotchas]

- `batch1` and `batch2` must be 3-D, or the function raises `linalg.addbmm: batch1/batch2 must be 3-D`.
- `input` must have the shape of one matrix product, `{m, n}`.

:::

:::note[Note]

- Gradients are supported through the underlying tensor operations.

:::

### baddbmm(input, batch1, batch2, beta?, alpha?)

**Use case:** Apply a scaled batched matrix product plus a batch of base matrices, one batch slice at a time.

`baddbmm` computes, for each batch index `i`, `beta * input[i] + alpha * (batch1[i] @ batch2[i])`. `input`, `batch1`, and `batch2` are 3-D with the same batch size. `beta` and `alpha` default to `1`.

```text
linalg.baddbmm(input: Tensor, batch1: Tensor, batch2: Tensor, beta?: number, alpha?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local input = LewaTorch.tensor({ { { 0, 0 }, { 0, 0 } } })
local batch1 = LewaTorch.tensor({ { { 1, 0 }, { 0, 1 } } })
local batch2 = LewaTorch.tensor({ { { 1, 0 }, { 0, 1 } } })
local out = linalg.baddbmm(input, batch1, batch2)
print(table.concat(out.shape, " ")) -- 2 2 2
```

:::warning[Gotchas]

- `batch1` and `batch2` must be 3-D, or the function raises.
- In this build the result is built with `parts[1]:stack(parts, 2)`. The first batch slice is included twice, and the slices stack along dimension `2`. For a batch of size 1 with 2x2 matrices, the output shape is `{2, 2, 2}` as the example shows.
- An empty batch raises `linalg.baddbmm: empty batch`.

:::

:::note[Note]

- Gradients follow the underlying tensor operations.

:::

### addcmul(input, t1, t2, value?)

**Use case:** Add `value * t1 * t2` to a tensor element by element.

`addcmul` returns `input + value * t1 * t2`. `value` defaults to `1`. All inputs broadcast with the usual tensor rules.

```text
linalg.addcmul(input: Tensor, t1: Tensor, t2: Tensor, value?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local input = LewaTorch.tensor({ { 1, 1 }, { 1, 1 } })
local t1 = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local t2 = LewaTorch.tensor({ { 1, 1 }, { 1, 1 } })
local out = linalg.addcmul(input, t1, t2, 2)
print(table.concat(out:to_table(), " ")) -- 3 5 7 9
```

:::warning[Gotcha]

- All shapes must broadcast, or the function raises from the underlying tensor operations.

:::

:::note[Note]

- Gradients follow the usual tensor rules.

:::

### addcdiv(input, t1, t2, value?)

**Use case:** Add `value * t1 / t2` to a tensor element by element.

`addcdiv` returns `input + value * (t1 / t2)`. `value` defaults to `1`. All inputs broadcast with the usual tensor rules.

```text
linalg.addcdiv(input: Tensor, t1: Tensor, t2: Tensor, value?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local input = LewaTorch.tensor({ { 1, 1 }, { 1, 1 } })
local t1 = LewaTorch.tensor({ { 2, 4 }, { 6, 8 } })
local t2 = LewaTorch.tensor({ { 2, 2 }, { 2, 2 } })
local out = linalg.addcdiv(input, t1, t2)
print(table.concat(out:to_table(), " ")) -- 2 3 4 5
```

:::warning[Gotcha]

- Division by zero follows normal tensor rules and can give infinity or NaN.

:::

:::note[Note]

- Gradients follow the usual tensor rules.

:::

### addmv(input, mat, vec, beta?, alpha?)

**Use case:** Add a scaled matrix-vector product to a vector.

`addmv` returns `beta * input + alpha * (mat @ vec)`. `beta` and `alpha` default to `1`. With `beta = 0`, the `input` term is skipped.

```text
linalg.addmv(input: Tensor, mat: Tensor, vec: Tensor, beta?: number, alpha?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local input = LewaTorch.tensor({ 0, 0 })
local mat = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local vec = LewaTorch.tensor({ 1, 1 })
local out = linalg.addmv(input, mat, vec)
print(table.concat(out:to_table(), " ")) -- 3 7
```

:::warning[Gotcha]

- `input` and `vec` are 1-D vectors, and `mat` is 2-D. A shape mismatch raises.

:::

:::note[Note]

- Gradients are supported through the tensor operations.

:::

### vander(x, N?, increasing?)

**Use case:** Build a Vandermonde matrix from a vector.

`vander` returns a matrix whose row `i` holds powers of `x[i]`. By default the powers run from `N - 1` down to `0`, so the first power is the largest. Set `increasing = true` to reverse that order. `N` defaults to the number of elements in `x`. The output dtype is the dtype of `x`.

```text
linalg.vander(x: Tensor, N?: number, increasing?: boolean) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local x = LewaTorch.tensor({ 2, 3 })
local V = linalg.vander(x, 3)
print(table.concat(V:to_table(), " ")) -- 4 2 1 9 3 1
```

:::note[Notes]

- `x` is flattened if it is not already 1-D. The output shape is `{numel(x), N}`.
- Gradients are supported.
- The dtype is not promoted to `Float64` unless `x` is already `Float64`; other dtypes keep their own dtype.

:::

### cov(x, rowvar?, fweights?, aweights?)

**Use case:** Build the covariance matrix that shows how each variable changes with the others.

`cov` accepts a 1-D or 2-D tensor. With the default `rowvar = true`, each row is a variable and each column is an observation. Set `rowvar = false` to treat each column as a variable instead. The result is a square `{n, n}` matrix. The covariance divides by `observations - 1` (if that is not positive, it uses `1`).

```text
linalg.cov(x: Tensor, rowvar?: boolean, fweights?: Tensor, aweights?: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local x = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local C = linalg.cov(x)
print(table.concat(C:to_table(), " ")) -- 1 1 1 1
```

:::tip[Tip]

- For scale-free values, use [corrcoef](#corrcoefx-rowvar).

:::

:::warning[Gotchas]

- An input with more than two dimensions raises `linalg.cov: input must be 1-D or 2-D`.
- `fweights` and `aweights` are accepted but do not change the result in this build. They raise an error only when they require gradients and gradients are enabled.

:::

:::note[Note]

- Gradients are supported for `x`.

:::

### corrcoef(x, rowvar?)

**Use case:** Build the correlation matrix, a version of covariance with values from `-1` to `1`.

`corrcoef` accepts a 1-D or 2-D tensor with the same `rowvar` rule as [cov](#covx-rowvar-fweights-aweights). Each entry is the covariance divided by the product of the two standard deviations. The diagonal is `1` when a variable has non-zero variance.

```text
linalg.corrcoef(x: Tensor, rowvar?: boolean) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local x = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local R = linalg.corrcoef(x)
print(table.concat(R:to_table(), " ")) -- 1 1 1 1
```

:::warning[Gotcha]

- An input with more than two dimensions raises `linalg.corrcoef: input must be 1-D or 2-D`.

:::

:::note[Notes]

- When a variance is zero, the division gives `0` for that entry instead of `NaN`.
- Gradients are supported for `x`.

:::

## Diagonal and trace helpers

### diag(input, diagonal?)

**Use case:** Build a diagonal matrix from a vector, or read the diagonal of a matrix.

With a 1-D input, `diag` returns a square matrix with the input values on the chosen diagonal and zeros elsewhere. With a 2-D input, `diag` returns a 1-D tensor with the values on that diagonal. `diagonal` defaults to `0` and must be an integer. A positive offset moves the diagonal up and to the right; a negative offset moves it down and to the left.

```text
linalg.diag(input: Tensor, diagonal?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local d = linalg.diag(A)
print(table.concat(d:to_table(), " ")) -- 1 4
```

:::warning[Gotchas]

- A non-integer `diagonal` raises `linalg.diag: diagonal must be an integer`.
- An input that is neither 1-D nor 2-D raises `linalg.diag: expected a 1-D or 2-D tensor`.

:::

:::note[Notes]

- For a 1-D input with offset `d`, the result has size `numel + abs(d)`.
- Gradients are supported.

:::

### diag_embed(input, offset?)

**Use case:** Turn a vector or a batch of vectors into diagonal matrices.

`diag_embed` places the input values on a diagonal matrix. A 1-D input of length `n` gives a square matrix of size `n + abs(offset)`. A 2-D input of shape `{batch, n}` gives a 3-D tensor of shape `{batch, n + abs(offset), n + abs(offset)}`. `offset` defaults to `0` and must be an integer.

```text
linalg.diag_embed(input: Tensor, offset?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local v = LewaTorch.tensor({ 5, 6 })
local M = linalg.diag_embed(v)
print(table.concat(M:to_table(), " ")) -- 5 0 0 6
```

:::warning[Gotchas]

- A non-integer `offset` raises `linalg.diag_embed: offset must be an integer`.
- An input that is neither 1-D nor 2-D raises `linalg.diag_embed: expected a 1-D or 2-D tensor`.

:::

:::note[Note]

- Gradients are supported.

:::

### diagonal(input, offset?, dim1?, dim2?)

**Use case:** Read the diagonal entries of a 2-D matrix.

`diagonal` returns a 1-D tensor of the diagonal values at `offset` (default `0`). In this build it supports only 2-D input and forwards to [diag](#diaginput-diagonal).

```text
linalg.diagonal(input: Tensor, offset?: number, dim1?: number, dim2?: number) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local d = linalg.diagonal(A)
print(table.concat(d:to_table(), " ")) -- 1 4
```

:::warning[Gotchas]

- Only 2-D input is supported: `linalg.diagonal: only 2-D input is supported`.
- `dim1` and `dim2` are accepted and currently ignored.

:::

:::note[Note]

- Gradients are supported.

:::

### trace(input)

**Use case:** Add up the main diagonal entries of a square matrix.

`trace` returns a 0-D tensor with the sum of the main diagonal of a 2-D matrix, which equals the sum of its eigenvalues for a square matrix.

```text
linalg.trace(input: Tensor) -> Tensor
```

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
print(linalg.trace(A):item()) -- 5
```

:::warning[Gotcha]

- The input must be 2-D, because `trace` builds on [diagonal](#diagonalinput-offset-dim1-dim2).

:::

:::note[Notes]

- Gradients are supported.
- `trace(A)` is the sum of `diag(A)`, but this page keeps both forms separate because `diag` on a 1-D tensor does the reverse.

:::

## Combine the methods

These examples mix functions from this page. Each one starts from literal tensors.

### Solve a system, then check the residual

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 4, 1 }, { 2, 3 } })
local B = LewaTorch.tensor({ 6, 8 })
local X = linalg.solve(A, B)
local residual = linalg.tensordot(A, X, { { 2 }, { 1 } })
print(table.concat(X:to_table(), " ")) -- 1 2
print(table.concat(residual:to_table(), " ")) -- 6 8
```

### Invert through a factorization and verify

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 4, 2 }, { 2, 5 } })
local L = linalg.cholesky(A)
local inverseA = linalg.cholesky_inverse(L)
local product = linalg.tensordot(A, inverseA, { { 2 }, { 1 } })
print(string.format("%.4f", linalg.det(product):item())) -- 1.0000
```

### Factor once and solve two right sides

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 1 }, { 4, 3 } })
local LU, pivots = linalg.lu_factor(A)
local X = linalg.lu_solve(LewaTorch.tensor({ { 4, 7 }, { 10, 17 } }), LU, pivots)
print(table.concat(X:to_table(), " ")) -- 1 2 2 3
```

### Best fit and norms

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local B = LewaTorch.tensor({ 3, 4 })
local X, residual, rank, singular = linalg.lstsq(A, B)
print(string.format("%.4f", linalg.vector_norm(X, 2):item())) -- 5.0000
print(rank) -- 2
print(singular.numel) -- 2
```

### Diagonal, trace, and determinant of a 3x3 matrix

```lua
local linalg = LewaTorch.linalg
local A = LewaTorch.tensor({ { 2, 0, 0 }, { 0, 3, 0 }, { 0, 0, 4 } })
print(linalg.trace(A):item()) -- 9
print(linalg.det(A):item()) -- 24
print(table.concat(linalg.diag(A):to_table(), " ")) -- 2 3 4
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `linalg.det: expected a 2-D matrix, got ndim 1` | A vector was passed where a matrix is required. | Shape the input as `{{ ... }}`. |
| `... input must be square` | A matrix with a different number of rows and columns was passed to a square-only routine. | Use `lstsq`, `svd`, `qr`, or `pinv` for rectangular matrices. |
| `... matrix is singular` | The matrix has no inverse or no unique solution. | Use the `_ex` form to get an info number, or use `pinverse`/`lstsq`. |
| A function refuses gradients | The routine does not implement backward. | Detach the input or turn off gradients. |
| `cond` gives a very large number | The matrix is close to singular. | Use `solve_ex` or `lstsq` and check the residual. |
| `baddbmm` shape is not `{batch, m, n}` | This build stacks slices along dimension 2 and repeats the first slice. | Flatten the batch or use `addbmm` for the summed form. |
| `diagonal` ignores `dim1` and `dim2` | Only 2-D input is supported in this build. | Use the tensor method `diagonal` on the higher-rank tensor instead. |

## Next steps

- [Namespaces hub](./namespaces.md): the other math and probability namespaces.
- [Tensor linear algebra methods](./tensors-linalg.md): the matrix methods that live on every tensor.
- [Tensors](./tensors.md): shapes, dtypes, and basic operations.
- [Reference](./reference.md): the complete namespace index and shared types.
