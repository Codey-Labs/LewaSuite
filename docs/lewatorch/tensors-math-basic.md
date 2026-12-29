---
description: "Use the basic math methods on a LewaTorch tensor: add, subtract, multiply, divide, power, sign, roots, exponentials, logarithms, and their in-place forms."
---

# Basic Math Methods

This page explains the basic math methods on a tensor. A tensor is a grid of numbers. If you are new to tensors, read [Tensors](./tensors.md) first.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

Each method on this page works **elementwise**. That means it does the same math to every number in the tensor on its own. For example, an elementwise square turns `{ 2, 3, 5 }` into `{ 4, 9, 25 }`.

Some methods take a second tensor. The two tensors must have the same shape, or shapes that can line up by **broadcasting**. Broadcasting repeats a smaller tensor across a larger one. For example, you can multiply a tensor of shape `{ 2, 3 }` by a tensor of shape `{ 3 }`: the second tensor is used again for each of the two rows. See [Tensors](./tensors.md) for the full broadcast rules.

A method whose name does not end with `_` returns a new tensor and leaves the original tensor alone. A method whose name ends with `_` changes the original tensor in place. The in-place forms are in [In-place math methods](#in-place-math-methods) near the end.

Examples create their input with a plain table, such as `LewaTorch.tensor({ 1, 2, 3 })`. They show the result with `to_table()` or `item()`. These are display helpers only. The default dtype is `Float32`, which is a floating-point type. Some methods accept only floating-point tensors. If you have an integer tensor, cast it first as shown in [Tensors](./tensors.md).

The operators `+`, `-`, `*`, `/`, and `^` do the same work as `add`, `sub`, `mul`, `div`, and `pow`. This page documents the named methods. Operators are covered in [Tensors](./tensors.md).

## Add, subtract, multiply, divide, and power

These five methods take a second value and return a new tensor. The second value can be a number or a tensor. If it is a tensor, the shapes must match or broadcast. When two tensors have different dtypes, the result uses the wider dtype.

### add(other)

**Use case:** Add a number to every element, or add two tensors elementwise.

`add` returns a new tensor where each element is the sum of the matching elements of the two operands. A number operand is added to every element.

```text
t:add(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:add(10)
print(table.concat(out:to_table(), " ")) -- 11 12 13
```

To add two tensors, pass a tensor with the same shape or a broadcastable shape:

```lua
local a = LewaTorch.tensor({ 1, 2, 3 })
local b = LewaTorch.tensor({ 10, 20, 30 })
local out = a:add(b)
print(table.concat(out:to_table(), " ")) -- 11 22 33
```

:::tip[Tip]

- `add` returns a new tensor. Use `add_` to change the original tensor in place.

:::

:::warning[Gotchas]

- If the second value is not a tensor or a number, the call raises an error such as `add: expected a Tensor or number, got string`.
- Shapes that do not line up raise an error such as `broadcast: shapes [2x3] vs [4] are not broadcast-compatible`.

:::

### sub(other)

**Use case:** Subtract a number from every element, or subtract one tensor from another.

`sub` returns a new tensor where each element is the first operand minus the second operand. The order matters: `a:sub(b)` is not the same as `b:sub(a)`.

```text
t:sub(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 10, 20, 30 })
local out = t:sub(1)
print(table.concat(out:to_table(), " ")) -- 9 19 29
```

:::tip[Tip]

- `sub` returns a new tensor. Use `sub_` to change the original tensor in place.

:::

:::note[Note]

- A number operand is subtracted from every element. A tensor operand follows the same shape and broadcast rules as `add`.

:::

### mul(other)

**Use case:** Multiply every element by a number, or multiply two tensors elementwise.

`mul` returns a new tensor where each element is the product of the matching elements. When both operands are tensors, each pair of matching elements is multiplied on its own.

```text
t:mul(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:mul(3)
print(table.concat(out:to_table(), " ")) -- 3 6 9
```

:::tip[Tip]

- `mul` returns a new tensor. Use `mul_` to change the original tensor in place.

:::

:::warning[Gotcha]

- `mul` is elementwise multiplication. It does not do a matrix product. For a matrix product, see [Linear algebra methods](./tensors-linalg.md).

:::

### div(other)

**Use case:** Divide every element by a number, or divide one tensor by another elementwise.

`div` returns a new tensor where each element is the first operand divided by the second operand. The result is always floating point.

```text
t:div(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:div(2)
print(table.concat(out:to_table(), " ")) -- 0.5 1 1.5
```

:::tip[Tip]

- `div` returns a new tensor. Use `div_` to change the original tensor in place.

:::

:::warning[Gotchas]

- If the result dtype would be an integer, `div` raises an error such as `div: dtype <dtype> is not floating point; cast to Float32 or Float64 first`. Negative integer inputs cause the same error. Use a floating-point tensor (the default) or cast first.
- Division by zero follows normal floating-point rules: `1 / 0` gives `inf`, and `0 / 0` gives `nan`. Check your values before you divide.

:::

### pow(exponent)

**Use case:** Raise every element to a power.

`pow` returns a new tensor where each element is raised to `exponent`. The exponent is a number, not a tensor.

```text
t:pow(exponent: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:pow(2)
print(table.concat(out:to_table(), " ")) -- 1 4 9
```

:::tip[Tip]

- `pow` returns a new tensor. Use `pow_` to change the original tensor in place.

:::

:::warning[Gotchas]

- The exponent must be a number. Another type raises an error such as `pow: exponent must be a number, got string`.
- On an integer tensor, the exponent must be a non-negative whole number. A negative or fractional exponent raises an error that tells you to cast to `Float32` or `Float64` first.
- A negative base with a fractional exponent gives `nan`, because the result is not a real number.

:::

## Sign methods: neg, abs, and sign

These methods take no second value. Each returns a new tensor with the same shape.

### neg()

**Use case:** Flip the sign of every element.

`neg` returns a new tensor where each element is multiplied by `-1`. Positive values become negative, negative values become positive, and zero stays zero.

```text
t:neg() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, -2, 0 })
local out = t:neg()
print(table.concat(out:to_table(), " ")) -- -1 2 0
```

:::tip[Tip]

- `neg` returns a new tensor. Use `neg_` to change the original tensor in place.

:::

:::note[Note]

- `out = -t` does the same thing with an operator. See [Tensors](./tensors.md).

:::

### abs()

**Use case:** Remove the sign from every element.

`abs` returns a new tensor where each element is the distance from zero. Negative values become positive. Positive values and zero stay the same.

```text
t:abs() -> Tensor
```

```lua
local t = LewaTorch.tensor({ -2, 0, 3 })
local out = t:abs()
print(table.concat(out:to_table(), " ")) -- 2 0 3
```

:::tip[Tip]

- `abs` returns a new tensor. Use `abs_` to change the original tensor in place.

:::

### sign()

**Use case:** Get the sign of every element as `-1`, `0`, or `1`.

`sign` returns a new tensor with `-1` for negative values, `0` for zero, and `1` for positive values.

```text
t:sign() -> Tensor
```

```lua
local t = LewaTorch.tensor({ -5, 0, 2 })
local out = t:sign()
print(table.concat(out:to_table(), " ")) -- -1 0 1
```

:::tip[Tip]

- Use `sign` when you only need the direction of a number, not its size.

:::

:::note[Note]

- `sign` returns the same dtype as the input tensor. The values are still `-1`, `0`, and `1`.

:::

## Roots, squares, and reciprocals

These methods take no second value and return a new tensor with the same shape. They work on floating-point tensors. Check for zero and negative inputs before you call them if your data can contain such values.

### sqrt()

**Use case:** Take the square root of every element.

`sqrt` returns a new tensor where each element is the square root of the input value. A square root is the number that gives the input when multiplied by itself. For example, the square root of `9` is `3`.

```text
t:sqrt() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 4, 9, 16 })
local out = t:sqrt()
print(table.concat(out:to_table(), " ")) -- 2 3 4
```

:::tip[Tip]

- `sqrt` returns a new tensor. Use `sqrt_` to change the original tensor in place.

:::

:::warning[Gotchas]

- `sqrt` needs a floating-point tensor. An integer tensor raises an error that says the dtype is not floating point.
- A negative input gives `nan`, because a real number has no square root for a negative value.

:::

### rsqrt()

**Use case:** Compute `1 / sqrt(x)` for every element in one step.

`rsqrt` returns a new tensor where each element is one divided by the square root of the input value. It is a short form of `sqrt` followed by `reciprocal`.

```text
t:rsqrt() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 4, 16 })
local out = t:rsqrt()
print(table.concat(out:to_table(), " ")) -- 0.5 0.25
```

:::warning[Gotchas]

- Use a floating-point tensor. The result is stored in the input dtype, so choose a floating-point dtype for fractional results.
- An input of `0` gives `inf`. A negative input gives `nan`.
- This page has no in-place `rsqrt_` method. Use `rsqrt()` and assign the result.

:::

### square()

**Use case:** Multiply every element by itself.

`square` returns a new tensor where each element is `x * x`.

```text
t:square() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 2, -3 })
local out = t:square()
print(table.concat(out:to_table(), " ")) -- 4 9
```

:::tip[Tip]

- `square` gives the same result as `pow(2)`. Use `square()` when you want the intent to be clear.

:::

:::warning[Gotcha]

- This page has no in-place `square_` method. Use `square()` and assign the result.

:::

:::note[Note]

- `square` works on integer and floating-point tensors.

:::

### reciprocal()

**Use case:** Compute `1 / x` for every element.

`reciprocal` returns a new tensor where each element is one divided by the input value.

```text
t:reciprocal() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 2, 4 })
local out = t:reciprocal()
print(table.concat(out:to_table(), " ")) -- 0.5 0.25
```

:::tip[Tip]

- Use `reciprocal` instead of `pow(-1)` when you want clear code.

:::

:::warning[Gotchas]

- `reciprocal` needs a floating-point tensor. An integer tensor raises an error that says the dtype is not floating point.
- An input of `0` gives `inf`.

:::

## Exponentials and logarithms

These methods take no second value and return a new tensor with the same shape. `exp`, `log`, `log2`, `log10`, and `log1p` need a floating-point tensor. `exp2` writes the result in the input dtype, so use a floating-point tensor for it too.

### exp()

**Use case:** Compute `e^x` for every element.

`exp` returns a new tensor where each element is the number `e` (about `2.71828`) raised to the input value. It is the inverse of the natural logarithm.

```text
t:exp() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0 })
local out = t:exp()
print(out:item()) -- 1
```

:::tip[Tip]

- `exp` returns a new tensor. Use `exp_` to change the original tensor in place.

:::

:::warning[Gotchas]

- `exp` needs a floating-point tensor. An integer tensor raises an error that says the dtype is not floating point.
- Large inputs overflow to `inf`. Very negative inputs become `0`.

:::

### exp2()

**Use case:** Compute `2^x` for every element.

`exp2` returns a new tensor where each element is `2` raised to the input value. This is a fast way to build powers of two.

```text
t:exp2() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 1, 3 })
local out = t:exp2()
print(table.concat(out:to_table(), " ")) -- 1 2 8
```

:::warning[Gotchas]

- Use a floating-point tensor. The result is stored in the input dtype, so choose a floating-point dtype for fractional results.
- This page has no in-place `exp2_` method. Use `exp2()` and assign the result.

:::

### log()

**Use case:** Take the natural logarithm of every element.

`log` returns a new tensor where each element is the logarithm to base `e` (about `2.71828`) of the input value. For example, the natural log of `1` is `0`.

```text
t:log() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1 })
local out = t:log()
print(out:item()) -- 0
```

:::tip[Tip]

- `log` returns a new tensor. Use `log_` to change the original tensor in place.

:::

:::warning[Gotchas]

- `log` needs a floating-point tensor. An integer tensor raises an error that says the dtype is not floating point.
- The input values must be positive. `log(0)` gives `-inf`, and a negative input gives `nan`.
- The tensor form takes no base argument. `t:log(10)` still computes the natural log; the extra number is ignored. Use `log10()` for base 10, `log2()` for base 2, or the in-place `log_(2)` for a number base.

:::

### log2()

**Use case:** Take the base-2 logarithm of every element.

`log2` returns a new tensor where each element is the logarithm to base `2` of the input value. For example, the base-2 log of `8` is `3` because `2^3 = 8`.

```text
t:log2() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 4 })
local out = t:log2()
print(table.concat(out:to_table(), " ")) -- 0 1 2
```

:::tip[Tip]

- `log2` returns a new tensor. Use `log2_` to change the original tensor in place.

:::

:::warning[Gotchas]

- `log2` needs a floating-point tensor. An integer tensor raises an error that says the dtype is not floating point.
- The input values must be positive. Zero gives `-inf` and a negative input gives `nan`.

:::

### log10()

**Use case:** Take the base-10 logarithm of every element.

`log10` returns a new tensor where each element is the logarithm to base `10` of the input value. For example, the base-10 log of `100` is `2`.

```text
t:log10() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 10 })
local out = t:log10()
print(table.concat(out:to_table(), " ")) -- 0 1
```

:::tip[Tip]

- `log10` returns a new tensor. Use `log10_` to change the original tensor in place.

:::

:::warning[Gotchas]

- `log10` needs a floating-point tensor. An integer tensor raises an error that says the dtype is not floating point.
- The input values must be positive. Zero gives `-inf` and a negative input gives `nan`.

:::

### log1p()

**Use case:** Compute `log(1 + x)` for every element, with better accuracy for tiny `x`.

`log1p` returns a new tensor where each element is the natural logarithm of `1 + x`. It is more accurate than `log(1 + x)` when `x` is close to zero, because it avoids rounding `1 + x` first.

```text
t:log1p() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0 })
local out = t:log1p()
print(out:item()) -- 0
```

:::tip[Tip]

- `log1p` returns a new tensor. Use `log1p_` to change the original tensor in place.

:::

:::warning[Gotchas]

- `log1p` needs a floating-point tensor. An integer tensor raises an error that says the dtype is not floating point.
- The input values must be greater than `-1`. An input of `-1` gives `-inf`, and a smaller input gives `nan`.

:::

## In-place math methods

A method that ends with `_` changes the tensor in place and returns the same tensor. The original storage changes. Use these forms for plain buffers that you own, such as a scratch tensor or the values of a layer after you decide to update them.

Do not use in-place methods on a tensor that needs gradients. The `add_`, `sub_`, `mul_`, `div_`, and internal `map_` paths raise an error when `requires_grad` is true. Other in-place forms do not check that flag, so use the out-of-place form when gradients are involved. See [Autograd](./autograd.md).

Each example below shows the tensor after the call.

### add_(other)

**Use case:** Add a number or tensor to every element of a tensor in place.

`add_` does the same math as `add`, but it writes the result into the tensor itself and returns that tensor. It does not allocate a new tensor for the result.

```text
t:add_(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
t:add_(10)
print(table.concat(t:to_table(), " ")) -- 11 12 13
```

:::warning[Gotchas]

- A tensor with `requires_grad = true` raises `add_: inplace not allowed on requires_grad tensor`. Use `add` instead.
- The tensor must be contiguous. A sliced view can raise `add_: requires contiguous tensor`.
- A tensor operand must have the same dtype. Another dtype raises `add_: dtype mismatch`.
- A destroyed tensor raises `add_ on destroyed tensor`.
- This method cannot run inside a `LewaTorch.Graph` capture.

:::

### sub_(other)

**Use case:** Subtract a number or tensor from every element of a tensor in place.

`sub_` does the same math as `sub`, writes the result into the tensor itself, and returns that tensor.

```text
t:sub_(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 10, 20, 30 })
t:sub_(4)
print(table.concat(t:to_table(), " ")) -- 6 16 26
```

:::warning[Gotchas]

- A tensor with `requires_grad = true` raises `sub_: inplace not allowed on requires_grad tensor`. Use `sub` instead.
- The tensor must be contiguous. A sliced view can raise `sub_: requires contiguous tensor`.
- A tensor operand must have the same dtype. Another dtype raises `sub_: dtype mismatch`.
- A destroyed tensor raises `sub_ on destroyed tensor`.
- This method cannot run inside a `LewaTorch.Graph` capture.

:::

### mul_(other)

**Use case:** Multiply every element of a tensor in place by a number or tensor.

`mul_` does the same math as `mul`, writes the result into the tensor itself, and returns that tensor.

```text
t:mul_(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
t:mul_(3)
print(table.concat(t:to_table(), " ")) -- 3 6 9
```

:::warning[Gotchas]

- A tensor with `requires_grad = true` raises `mul_: inplace not allowed on requires_grad tensor`. Use `mul` instead.
- The tensor must be contiguous. A sliced view can raise `mul_: requires contiguous tensor`.
- A tensor operand must have the same dtype. Another dtype raises `mul_: dtype mismatch`.
- This method cannot run inside a `LewaTorch.Graph` capture.

:::

### div_(other)

**Use case:** Divide every element of a tensor in place by a number or tensor.

`div_` does the same math as `div`, writes the result into the tensor itself, and returns that tensor.

```text
t:div_(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 2, 4, 6 })
t:div_(2)
print(table.concat(t:to_table(), " ")) -- 1 2 3
```

:::warning[Gotchas]

- A tensor with `requires_grad = true` raises `div_: inplace not allowed on requires_grad tensor`. Use `div` instead.
- The tensor must be contiguous. A sliced view can raise `div_: requires contiguous tensor`.
- A tensor operand must have the same dtype. Another dtype raises `div_: dtype mismatch`.
- The division kernel needs a floating-point result. An integer tensor raises an error from `div` that says the dtype is not floating point.
- Division by zero gives `inf` or `nan`.

:::

### pow_(exponent)

**Use case:** Raise every element of a tensor to a power in place.

`pow_` computes `self:pow(exponent)` and then copies the result back into the same tensor. It returns that tensor.

```text
t:pow_(exponent: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
t:pow_(2)
print(table.concat(t:to_table(), " ")) -- 1 4 9
```

:::warning[Gotchas]

- It computes the out-of-place result first, so the same exponent rules and errors apply. For example, a non-number exponent raises `pow: exponent must be a number, got string`.
- On an integer tensor, the exponent must be a non-negative whole number.
- Do not use it on a tensor with `requires_grad = true`. Use `pow` instead.

:::

### neg_()

**Use case:** Flip the sign of every element of a tensor in place.

`neg_` computes `self:neg()` and copies the result back into the same tensor. It returns that tensor.

```text
t:neg_() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, -2, 0 })
t:neg_()
print(table.concat(t:to_table(), " ")) -- -1 2 0
```

:::warning[Gotchas]

- Do not use it on a tensor with `requires_grad = true`. Use `neg` instead.
- A destroyed tensor raises `copy_ destroyed`, because the result is copied back with `copy_`.

:::

### abs_()

**Use case:** Make every element of a tensor non-negative in place.

`abs_` computes `self:abs()` and copies the result back into the same tensor. It returns that tensor.

```text
t:abs_() -> Tensor
```

```lua
local t = LewaTorch.tensor({ -2, 0, 3 })
t:abs_()
print(table.concat(t:to_table(), " ")) -- 2 0 3
```

:::warning[Gotchas]

- Do not use it on a tensor with `requires_grad = true`. Use `abs` instead.
- A destroyed tensor raises `copy_ destroyed`, because the result is copied back with `copy_`.

:::

### exp_()

**Use case:** Apply `exp` to every element of a tensor in place.

`exp_` computes `self:exp()` and copies the result back into the same tensor. It returns that tensor.

```text
t:exp_() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0 })
t:exp_()
print(t:item()) -- 1
```

:::warning[Gotchas]

- `exp_` needs a floating-point tensor, like `exp`. An integer tensor raises an error from `exp` that says the dtype is not floating point.
- Do not use it on a tensor with `requires_grad = true`. Use `exp` instead.
- A destroyed tensor raises `copy_ destroyed`.

:::

### sqrt_()

**Use case:** Take the square root of every element of a tensor in place.

`sqrt_` computes `self:sqrt()` and copies the result back into the same tensor. It returns that tensor.

```text
t:sqrt_() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 4, 9 })
t:sqrt_()
print(table.concat(t:to_table(), " ")) -- 2 3
```

:::warning[Gotchas]

- `sqrt_` needs a floating-point tensor, like `sqrt`. An integer tensor raises an error from `sqrt` that says the dtype is not floating point.
- A negative input gives `nan`.
- Do not use it on a tensor with `requires_grad = true`. Use `sqrt` instead.

:::

### log_(base?)

**Use case:** Take a logarithm of every element of a tensor in place, with an optional base.

`log_` computes the logarithm of each element and writes the result back into the same tensor. It returns that tensor. With no argument, the base is `e` (the natural logarithm), like `log`. Pass a number to use another base.

```text
t:log_(base?: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 4 })
t:log_(2)
print(table.concat(t:to_table(), " ")) -- 0 2
```

:::warning[Gotchas]

- The optional base must be a number. Anything else, such as a tensor, raises `log_: tensor base not supported`.
- Input values must be positive, like `log`. Zero gives `-inf` and a negative input gives `nan`.
- `log_` writes each element through the internal `map_` path. A tensor with `requires_grad = true` raises `map_: inplace not allowed on requires_grad tensor`.
- Use a floating-point tensor. The result is stored in the input dtype, so choose a floating-point dtype for fractional results.

:::

### log2_()

**Use case:** Take the base-2 logarithm of every element of a tensor in place.

`log2_` computes the base-2 logarithm of each element and writes the result back into the same tensor. It returns that tensor.

```text
t:log2_() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 4 })
t:log2_()
print(table.concat(t:to_table(), " ")) -- 0 1 2
```

:::warning[Gotchas]

- It writes each element through the internal `map_` path. A tensor with `requires_grad = true` raises `map_: inplace not allowed on requires_grad tensor`.
- Input values must be positive. Zero gives `-inf` and a negative input gives `nan`.
- Use a floating-point tensor. The result is stored in the input dtype, so choose a floating-point dtype for fractional results.

:::

### log10_()

**Use case:** Take the base-10 logarithm of every element of a tensor in place.

`log10_` computes the base-10 logarithm of each element and writes the result back into the same tensor. It returns that tensor.

```text
t:log10_() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 10 })
t:log10_()
print(table.concat(t:to_table(), " ")) -- 0 1
```

:::warning[Gotchas]

- It writes each element through the internal `map_` path. A tensor with `requires_grad = true` raises `map_: inplace not allowed on requires_grad tensor`.
- Input values must be positive. Zero gives `-inf` and a negative input gives `nan`.
- Use a floating-point tensor. The result is stored in the input dtype, so choose a floating-point dtype for fractional results.

:::

### log1p_()

**Use case:** Replace every element with `log(1 + x)` in place, with better accuracy for tiny `x`.

`log1p_` computes the natural logarithm of `1 + x` for each element and writes the result back into the same tensor. It returns that tensor.

```text
t:log1p_() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0 })
t:log1p_()
print(t:item()) -- 0
```

:::warning[Gotchas]

- It writes each element through the internal `map_` path. A tensor with `requires_grad = true` raises `map_: inplace not allowed on requires_grad tensor`.
- Input values must be greater than `-1`. An input of `-1` gives `-inf`, and a smaller input gives `nan`.
- Use a floating-point tensor. The result is stored in the input dtype, so choose a floating-point dtype for fractional results.

:::

## Combine the methods

The examples above show one method at a time. This section shows short recipes that combine several methods.

### Shift a tensor, then scale it

This recipe adds `2` to every element, then multiplies every result by `3`.

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:add(2):mul(3)
print(table.concat(out:to_table(), " ")) -- 9 12 15
```

### Undo a square root with a square

Square root and square are inverse operations for non-negative numbers.

```lua
local t = LewaTorch.tensor({ 1, 4, 9 })
local out = t:sqrt():square()
print(table.concat(out:to_table(), " ")) -- 1 4 9
```

### Build decaying weights from step numbers

`exp2` turns step numbers into powers of two. `reciprocal` then turns `1, 2, 4` into `1, 0.5, 0.25`.

```lua
local steps = LewaTorch.tensor({ 0, 1, 2 })
local weights = steps:exp2():reciprocal()
print(table.concat(weights:to_table(), " ")) -- 1 0.5 0.25
```

### Update a buffer with chained in-place methods

Each in-place method returns the same tensor, so you can chain them. The input tensor changes.

```lua
local values = LewaTorch.tensor({ -3, -1, 2, 5 })
values:abs_():mul_(2):add_(1)
print(table.concat(values:to_table(), " ")) -- 7 3 5 11
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `div: dtype ... is not floating point; cast to Float32 or Float64 first` | You called `div` on an integer tensor. | Use the default `Float32` tensor, or cast the tensor first. See [Tensors](./tensors.md). |
| `exp: dtype ... is not floating point; cast to Float32 or Float64 first` (also for `sqrt`, `log`, `log2`, `log10`, `log1p`, and `reciprocal`) | The method needs a floating-point tensor. | Create the tensor with a floating-point dtype, or cast it first. |
| `add_: inplace not allowed on requires_grad tensor` | You called an in-place form on a tensor that needs gradients. | Use the out-of-place method, such as `add`. |
| `add_: requires contiguous tensor` | The in-place binary call got a sliced or otherwise non-contiguous tensor. | Use the out-of-place method, or make the tensor contiguous first. |
| `pow: exponent must be a number, got string` | The exponent is not a number. | Pass a number, such as `pow(2)`. |
| `pow: integer dtype ... requires a non-negative integer exponent, got -1; cast to Float32 or Float64 first` | You called `pow` on an integer tensor with a negative or fractional exponent. | Use a floating-point tensor, or pass a non-negative whole number. |
| `log_: tensor base not supported` | You passed a tensor as the base of `log_`. | Pass a number, such as `t:log_(2)`. |
| `t:log(2)` gives the natural log, not a base-2 log | The tensor `log` method takes no base argument. | Use `log2()`, `log10()`, or the in-place `log_(2)`. |
| `broadcast: shapes [2x3] vs [4] are not broadcast-compatible` | The two tensor shapes cannot line up. | Use tensors with the same shape or compatible broadcast shapes. |
| `add: expected a Tensor or number, got string` | The second value is neither a tensor nor a number. | Pass a tensor or a number. |

## Next steps

- [Tensors](./tensors.md): tensor creation, dtypes, indexing, views, and operators.
- [More math methods](./tensors-math-more.md): trigonometric functions, rounding, clamp, and special arithmetic.
- [Reductions and statistics](./tensors-reductions.md): sum, mean, max, min, and other ways to combine many elements.
- [Linear algebra methods](./tensors-linalg.md): matrix products, dot products, and distances.
- [Autograd](./autograd.md): gradients and why in-place methods are risky on tensors that need them.
