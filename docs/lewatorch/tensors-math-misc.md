---
description: "Use tensor extras: custom element maps, in-place helpers, activation methods, complex-number accessors, and random fills."
---

# Tensor Math Extras: Maps, Activations, Complex Numbers, and Random Fills

This page covers `Tensor` methods that do custom work on each number, common activation functions, complex-number accessors, and methods that fill a tensor with random values.

Read [Tensors](./tensors.md) first. It explains what a tensor is, how shape works, and why a method name that ends with `_` changes the tensor in place. This page uses those ideas without repeating them.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Words you will see on this page

- **Elementwise** means "one number at a time". A method works on each element by itself and keeps the tensor shape.
- **In-place** means a method changes the tensor you call it on. An in-place method returns that same tensor, not a new one.
- **Gradient** (`requires_grad`) means LewaTorch records how a value was computed so it can learn from it later. Simple math works on values with `requires_grad = true`, but in-place changes can break that record. See [Autograd](./autograd.md).
- **Random distribution** is the pattern that random numbers follow. For example, a coin flip is a distribution with two results, `0` and `1`.
- **Complex number** is a number with two parts, called the real part and the imaginary part. LewaTorch stores a complex value as a pair of normal tensors: `{ real = Tensor, imag = Tensor }`. See [Namespaces and Helpers](./namespaces.md) for complex-number functions.

The `to_table()` call in the examples only prints values. It does not change the tensor. See [Tensors](./tensors.md) for `to_table`.

## Custom element maps

Some math cannot be written with a built-in method. These methods call a Lua function that you write for each element.

### map(fn, dfn?)

**Use case:** Change every element with your own Lua function and get a new tensor with the same shape.

`map` calls `fn(value)` once for each element. The function receives one number and must return one number. The result is a new tensor with the same shape and dtype as the input. The input tensor does not change.

If the input has `requires_grad = true`, `map` still records the operation. By default, it estimates the derivative with small finite differences, which is slower and only approximate. Pass `dfn`, the derivative of `fn`, to give an exact derivative: `dfn(value)` must return the derivative of `fn` at that value. The function and its derivative must depend only on the input value.

```text
t:map(fn: (number) -> number, dfn: ((number) -> number)?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:map(function(v)
    return v * 10 + 1
end)
print(table.concat(out:to_table(), " ")) -- 11 21 31
```

:::tip[Tip]

- `map` runs Lua code for each element. For simple math, use the built-in methods in [Basic math methods](./tensors-math-basic.md) and [More math methods](./tensors-math-more.md), because they are faster.

:::

:::warning[Gotchas]

- `fn` must be pure: the same input must always give the same output, and it must not change anything outside the function. Backward can call `fn` more than once.
- When you pass `dfn`, it must return the derivative of `fn`. For `fn(v) = v * v`, the derivative is `2 * v`.
- Without `dfn`, a tensor that tracks gradients still works, but each gradient uses an estimate.

:::

### map_(fn)

**Use case:** Change every element in place with your own Lua function, without creating a new tensor.

`map_` calls `fn(value)` for each element and writes the returned number back into the same position. It returns the same tensor. It does not accept a derivative callback, because it does not record gradients.

```text
t:map_(fn: (number) -> number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:map_(function(v)
    return v * 2
end)
print(table.concat(out:to_table(), " ")) -- 2 4 6
print(rawequal(out, t)) -- true
```

:::warning[Gotchas]

- It raises `map_: inplace not allowed on requires_grad tensor` when the tensor has `requires_grad = true`. Use `map` instead.
- It raises `map_ on destroyed tensor` after `destroy()`. See [Tensors](./tensors.md) for `destroy`.
- Do not call it inside a captured `LewaTorch.Graph`. The graph system is pure: it records out-of-place operations only, so in-place calls raise an error during capture. See [Diagnostics and Extending](./tools.md).
- Each element is read, passed to `fn`, then written. The function must return a number.

:::

### map2(other, fn)

**Use case:** Combine two tensors element by element with your own Lua function.

`map2` calls `fn(a, b)` once for each pair of elements. `a` comes from the tensor you call the method on, and `b` comes from `other`. It returns a new tensor with the shape and dtype of the first tensor.

If both tensors have the same shape, elements are paired by position. If the shapes differ but the number of elements is the same, elements are paired in flat row-major order. `map2` does not broadcast: `{2, 3}` with `{3}` fails even though `add` accepts it.

If either input has `requires_grad = true`, `map2` records the operation and estimates both derivatives with finite differences. There is no derivative callback.

```text
t:map2(other: Tensor, fn: (number, number) -> number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 10, 20 }, { 30, 40 } })
local out = a:map2(b, function(x, y)
    return x + y
end)
print(table.concat(out:to_table(), " ")) -- 11 22 33 44
```

:::tip[Tip]

- For normal addition, subtraction, or multiplication with broadcasting, use the built-in methods. `map2` is for custom logic.

:::

:::warning[Gotchas]

- `other` must be a `Tensor`. Any other value raises `map2: second argument must be a Tensor`.
- Both tensors must have the same shape or the same number of elements. Otherwise it raises `map2: shape mismatch of {...}, expected {...}`.

:::

:::note[Note]

- The result uses the dtype of the first tensor. Values from `other` are read as numbers.

:::

### in_place(fn)

**Use case:** Run several ordinary tensor methods and write their result into this tensor without making a new tensor for the result.

`in_place` calls `fn(tensor)` and then returns the same tensor. While `fn` runs, any out-of-place operation whose result has the same shape and dtype as this tensor writes its result back into this tensor. Operations that must allocate memory run into a temporary tensor and copy the result back. Results with a different shape or dtype are computed and then discarded, so the target keeps its old values.

This is not the same as an underscore method. `in_place` wraps normal methods such as `add`, `matmul`, or `relu`; the underscore methods are separate in-place versions.

```text
t:in_place(fn: (Tensor) -> ()) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:in_place(function(x)
    x:add(10)
end)
print(table.concat(out:to_table(), " ")) -- 11 12 13
print(rawequal(out, t)) -- true
```

:::warning[Gotchas]

- The result of `fn` is ignored. Only operations that run inside `fn` matter.
- If an operation inside `fn` would record an autograd graph on a tensor with `requires_grad = true`, it raises `Tensor.in_place: cannot capture autograd-tracked op ...`. The tensor keeps its old values. Use the out-of-place form when you train with gradients.
- It cannot be captured in `LewaTorch.Graph`, for the same purity reason as `map_`.
- An operation whose result does not fit the target shape or dtype is discarded. Check the shapes before you rely on the result.

:::

:::note[Note]

- Nested `in_place` calls work.

:::

## Activation methods

An **activation** is a simple math function that changes each number of a tensor. Neural networks use activations to add non-linear behavior. These methods call the same functions as `LewaTorch.NN.Activations`; see [Activations](./nn-activations.md) for the full family and for gated and softmax variants.

Use floating-point tensors for these methods. On an integer tensor, fractional results must be rounded to the tensor dtype.

### relu()

**Use case:** Replace negative values with zero and keep positive values as they are.

`relu` means "rectified linear unit". It returns `value` when `value > 0`, and `0` otherwise. The result is a new tensor with the same shape and dtype. The input does not change.

```text
t:relu() -> Tensor
```

```lua
local x = LewaTorch.tensor({ -2, -0.5, 0, 3 })
local y = x:relu()
print(table.concat(y:to_table(), " ")) -- 0 0 0 3
```

:::warning[Gotcha]

- It accepts only a `Tensor`. Passing another type raises `relu: input must be a Tensor`.

:::

:::note[Notes]

- Zero stays zero, because the test is `value > 0`.
- The gradient is `1` for positive inputs and `0` for zero or negative inputs when the tensor tracks gradients.

:::

### relu_()

**Use case:** Apply `relu` in place to save memory when you no longer need the old values.

`relu_` replaces each element with `max(value, 0)` in the same tensor and returns that tensor. It first computes the result with `relu`, then copies it back into the tensor.

```text
t:relu_() -> Tensor
```

```lua
local t = LewaTorch.tensor({ -2, 0, 2 })
local out = t:relu_()
print(table.concat(out:to_table(), " ")) -- 0 0 2
print(rawequal(out, t)) -- true
```

:::tip[Tip]

- Use `relu` when the tensor tracks gradients or when other code still needs the old values. In-place changes do not build a gradient graph.

:::

:::warning[Gotchas]

- In-place methods also change any view that shares the tensor storage. See [Tensors](./tensors.md) for views and copies.
- Do not use it inside a captured `LewaTorch.Graph`.

:::

### sigmoid()

**Use case:** Squash every value into the range from `0` to `1`, often to treat a value as a probability.

`sigmoid` maps a number to `1 / (1 + exp(-value))`. Very large positive values become close to `1`; very large negative values become close to `0`; `0` becomes `0.5`. The result is a new tensor with the same shape and dtype.

```text
t:sigmoid() -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0, 1 })
local y = x:sigmoid()
local out = y:to_table()
print(string.format("%.4f %.4f", out[1], out[2])) -- 0.5000 0.7311
```

:::tip[Tip]

- Use `sigmoid` (not `softmax`) when each number is independent. Use `softmax` when a group of numbers must add up to `1`.

:::

:::note[Notes]

- The result is always between `0` and `1` for finite input. It is never exactly `0` or `1` for finite input.
- The calculation uses a stable form for large inputs, so it does not overflow for values like `1000`.

:::

### sigmoid_()

**Use case:** Apply `sigmoid` in place when you only need the transformed values.

`sigmoid_` replaces each element with its sigmoid value and returns the same tensor.

```text
t:sigmoid_() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0 })
local out = t:sigmoid_()
local values = out:to_table()
print(string.format("%.4f %.4f", values[1], values[2])) -- 0.5000 0.5000
print(rawequal(out, t)) -- true
```

:::warning[Gotchas]

- The input tensor is overwritten. Use `sigmoid` if you need the original values.
- Do not use it on a tensor that tracks gradients. Use `sigmoid` and keep the graph.
- Do not use it inside a captured `LewaTorch.Graph`.

:::

### tanh_()

**Use case:** Apply `tanh` in place when you only need the transformed values and want to reuse the same tensor.

`tanh_` replaces each element with its hyperbolic tangent value and returns the same tensor. The hyperbolic tangent maps `0` to `0`, large positive values toward `1`, and large negative values toward `-1`. It first computes `tanh(value)` and copies the result back into the tensor.

```text
t:tanh_() -> Tensor
```

```lua
local t = LewaTorch.tensor({ -1, 0, 1 })
local out = t:tanh_()
local values = out:to_table()
print(string.format("%.4f %.4f %.4f", values[1], values[2], values[3])) -- -0.7616 0.0000 0.7616
print(rawequal(out, t)) -- true
```

:::warning[Gotchas]

- The input tensor is overwritten. Use `tanh` if you still need the original values.
- Do not use it on a tensor that tracks gradients. Use `tanh` and keep the graph.
- In-place methods also change any view that shares the tensor storage. See [Tensors](./tensors.md) for views and copies.
- Do not use it inside a captured `LewaTorch.Graph`.

:::

:::note[Note]

- Results stay between `-1` and `1`. Finite values are never exactly `-1` or `1`.

:::

### softmax(dim?)

**Use case:** Turn a group of numbers into probabilities that add up to `1`.

`softmax` treats the numbers along one dimension as a group and gives each number a share of `1`, based on how large it is compared with the others. Larger numbers get larger shares. Every value is between `0` and `1`, and the values along `dim` add up to `1`.

`dim` says which dimension to use. Dimensions are 1-based. If you omit `dim`, it uses the last dimension. A negative `dim` counts from the end, so `-1` is the last dimension. The result is a new tensor with the same shape and dtype.

```text
t:softmax(dim: number?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local p = x:softmax(2)
local out = p:to_table()
print(string.format("%.4f %.4f %.4f %.4f", out[1], out[2], out[3], out[4])) -- 0.2689 0.7311 0.2689 0.7311
```

:::warning[Gotchas]

- `dim = 0` is invalid. Use a dimension from `1` to `t.ndim`, or a negative dimension that falls in that range. Other values raise `Dimension out of range`.
- A non-integer `dim` raises `Dimension out of range: dim must be an integer`.
- Use floating-point tensors. On an integer tensor the fractional results are rounded to whole numbers.

:::

:::note[Notes]

- The values along `dim` add up to `1`. For shape `{2, 3}` with `dim = 2`, each of the two rows adds up to `1`.
- `softmax` is also available as `LewaTorch.NN.Activations.softmax(x, dim)` and `LewaTorch.NN.Functional.softmax(x, dim)`. See [Activations](./nn-activations.md).

:::

### log_softmax(dim?)

**Use case:** Get the logarithm of `softmax` for each group, often before a negative log-likelihood loss.

`log_softmax` returns `log(softmax(value))` along `dim`. This gives each group of log-probabilities that add up to `1` after exponentiation. Working with logs avoids very small numbers underflowing to `0` in large groups.

The `dim` rules are the same as for `softmax`: 1-based, default is the last dimension, negative values count from the end. The result is a new tensor with the same shape and dtype.

```text
t:log_softmax(dim: number?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0, 0 })
local lp = x:log_softmax(1)
local out = lp:to_table()
print(string.format("%.4f %.4f", out[1], out[2])) -- -0.6931 -0.6931
```

:::warning[Gotchas]

- Do not apply `softmax` before `cross_entropy` or `nll_loss` when those losses expect raw scores. `cross_entropy` applies `log_softmax` itself, and `nll_loss` expects log-probabilities from `log_softmax`.
- The same `dim` errors as `softmax` apply.

:::

:::note[Notes]

- Every value is zero or negative, because a probability is at most `1`.
- It is also available as `LewaTorch.NN.Activations.log_softmax(x, dim)`. See [Activations](./nn-activations.md).

:::

## Complex-number accessors

A complex number has a real part and an imaginary part. LewaTorch does not have a complex dtype for `Tensor`. Instead, a complex tensor is a table with two real tensors:

```text
ComplexTensor = { real: Tensor, imag: Tensor }
```

You get these pair tables from `LewaTorch.fft` functions and from `view_as_complex`. The methods below work on a normal real `Tensor`.

### real()

**Use case:** Read the real part of a tensor. For a normal real tensor, every value is already real.

On a real tensor, `real()` returns the same tensor. It is not a copy: changes to one appear in the other.

```text
t:real() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, -2, 3 })
local r = t:real()
print(table.concat(r:to_table(), " ")) -- 1 -2 3
print(rawequal(r, t)) -- true
```

:::tip[Tips]

- To get an independent copy, use `clone`. See [Tensors](./tensors.md).
- For a complex pair table, read the `real` field: `z.real`.

:::

### imag()

**Use case:** Read the imaginary part of a tensor. For a normal real tensor, every imaginary part is zero.

On a real tensor, `imag()` returns a new tensor of zeros with the same shape. Its dtype is `Float64` when the input dtype is `Float64`; otherwise it is `Float32`. It does not change the input.

```text
t:imag() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, -2, 3 })
local z = t:imag()
print(table.concat(z:to_table(), " ")) -- 0 0 0
print(z.dtype) -- LewaTorch.DType.Float32
```

:::tip[Tip]

- For a complex pair table, read the `imag` field: `z.imag`.

:::

:::note[Note]

- The result is a new tensor with fresh storage, not a view of the input.

:::

### conj()

**Use case:** Get the complex conjugate of a tensor. For a normal real tensor, the values do not change.

The conjugate of `a + b*i` is `a - b*i`. A real number has `b = 0`, so the conjugate equals the original value. On a real tensor, `conj()` returns the same tensor, not a copy.

```text
t:conj() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, -2, 3 })
local c = t:conj()
print(table.concat(c:to_table(), " ")) -- 1 -2 3
print(rawequal(c, t)) -- true
```

:::tip[Tip]

- On a real tensor, `conj()` changes nothing. To get an independent tensor, use `clone`.

:::

:::note[Note]

- On a complex pair table, `LewaTorch.conj(z)` negates the imaginary part. See [Namespaces and Helpers](./namespaces.md).

:::

### angle()

**Use case:** Get the angle, in radians, of each number on the complex plane.

For a real tensor, `angle()` returns `0` for every non-negative value and `math.pi` for every negative value. It returns a new tensor with the same shape and dtype, and it does not change the input.

```text
t:angle() -> Tensor
```

```lua
local t = LewaTorch.tensor({ -2, 0, 3 })
local a = t:angle()
local out = a:to_table()
print(string.format("%.4f %.4f %.4f", out[1], out[2], out[3])) -- 3.1416 0.0000 0.0000
```

:::tip[Tip]

- For a complex pair table, use `LewaTorch.angle(z)`. It computes `atan(imag, real)` for each element.

:::

:::warning[Gotcha]

- Use a floating-point tensor. On an integer tensor the value `pi` is rounded to a whole number.

:::

:::note[Note]

- A positive real number points along the positive x-axis, so its angle is `0`. A negative real number points along the negative x-axis, so its angle is `pi` (`3.1416...`).

:::

### view_as_complex()

**Use case:** Pack pairs of real numbers into complex numbers.

`view_as_complex` reads the last dimension of the input. That dimension must have size `2`. Each pair of numbers along the last dimension becomes one complex value: the first number is the real part, and the second number is the imaginary part. The result is a `ComplexTensor` table with `real` and `imag` tensors. Their shape is the input shape without the last dimension.

The input must have at least one dimension, and its last dimension must be `2`. Otherwise it raises `view_as_complex: input must have last dimension of size 2`.

The result dtype is `Float64` when the input dtype is `Float64`; otherwise it is `Float32`.

```text
t:view_as_complex() -> ComplexTensor
```

```lua
local pairs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local z = pairs:view_as_complex()
print(table.concat(z.real:to_table(), " ")) -- 1 3
print(table.concat(z.imag:to_table(), " ")) -- 2 4
```

:::tip[Tip]

- To go back to a real tensor, use `LewaTorch.view_as_real(z)`. See [Namespaces and Helpers](./namespaces.md).

:::

:::note[Notes]

- The result has two new tensors. It does not change the input and does not share its storage.
- The last dimension shrinks: shape `{2, 2}` becomes two tensors of shape `{2}`.

:::

## Random fill methods

These methods fill the current tensor with random numbers in place. Each method writes a new value into every element and returns the same tensor. They use Luau's `math.random`, so `LewaTorch.seed(n)` or `LewaTorch.manual_seed(n)` makes their output repeat from run to run.

Use a floating-point tensor for values with fractional parts. On an integer tensor, written values follow the normal dtype conversion rules. These methods write values directly and do not record gradients.

### bernoulli_(p?)

**Use case:** Fill a tensor with `0` and `1`, like repeated coin flips.

Each element becomes `1` with probability `p`, and `0` otherwise. `p` must be a number from `0` to `1`. If you omit `p`, it defaults to `0.5`. A value outside `[0, 1]` raises `bernoulli_: p must be in [0, 1]`.

```text
t:bernoulli_(p: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0, 0, 0 })
t:bernoulli_(0.5)
local ok = true
for _, v in ipairs(t:to_table()) do
    if v ~= 0 and v ~= 1 then
        ok = false
    end
end
print(ok) -- true
```

:::warning[Gotcha]

- It cannot run inside a captured `LewaTorch.Graph`.

:::

:::note[Notes]

- `bernoulli_(1)` always writes `1`, and `bernoulli_(0)` always writes `0`.
- It changes the tensor and returns the same tensor.

:::

### cauchy_(median?, sigma?)

**Use case:** Fill a tensor with random values from a Cauchy distribution, which has very heavy tails.

The equations draw values with center `median` and scale `sigma`. `median` defaults to `0`; `sigma` defaults to `1` and must be greater than `0`, or it raises `cauchy_: sigma must be positive`.

A Cauchy distribution looks like a bell curve near its center, but extreme values appear much more often than in a normal distribution. Do not use it when you need values far from the center to be rare.

```text
t:cauchy_(median: number?, sigma: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0, 0 })
local out = t:cauchy_(0, 1)
print(rawequal(out, t), out.dtype) -- true LewaTorch.DType.Float32
```

:::warning[Gotchas]

- `sigma` must be greater than `0`. Use `normal_` when you need lighter tails.
- It changes the tensor and returns the same tensor. It cannot run inside a captured `LewaTorch.Graph`.

:::

:::note[Note]

- The values can be positive or negative, and very large values are possible.

:::

### exponential_(lambd?)

**Use case:** Fill a tensor with non-negative random values from an exponential distribution, often used for waiting times.

The rate is `lambd`. It defaults to `1` and must be greater than `0`, or it raises `exponential_: lambda must be positive`. Larger rates make the values smaller on average.

```text
t:exponential_(lambd: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0, 0, 0 })
t:exponential_(1)
local ok = true
for _, v in ipairs(t:to_table()) do
    if v < 0 then
        ok = false
    end
end
print(ok) -- true
```

:::warning[Gotcha]

- It changes the tensor and returns the same tensor. It cannot run inside a captured `LewaTorch.Graph`.

:::

:::note[Notes]

- All values are `0` or greater. Small values are common and large values are rare.
- The parameter name is `lambd` because `lambda` is a reserved word in Luau.

:::

### geometric_(p?)

**Use case:** Fill a tensor with the number of tries until the first success, like counting coin flips until the first head.

Each element is a whole number from `1` upward. The success probability is `p`. `p` defaults to `0.5` and must be greater than `0` and at most `1`, or it raises `geometric_: p must be in (0, 1]`. A larger `p` makes small counts more common.

```text
t:geometric_(p: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0, 0, 0 })
t:geometric_(0.5)
local ok = true
for _, v in ipairs(t:to_table()) do
    if v < 1 or v ~= math.floor(v) then
        ok = false
    end
end
print(ok) -- true
```

:::tip[Tip]

- Use a floating-point tensor if you want the values stored as floats.

:::

:::warning[Gotcha]

- It changes the tensor and returns the same tensor. It cannot run inside a captured `LewaTorch.Graph`.

:::

:::note[Note]

- Every result is a whole number of at least `1`. `0` is never returned.

:::

### log_normal_(mean?, std?)

**Use case:** Fill a tensor with positive random values whose logarithm follows a bell curve.

Each value is `exp(x)`, where `x` is a normal random value with center `mean` and spread `std`. `mean` defaults to `0`, and `std` defaults to `1` and must be `0` or greater. It raises `log_normal_: std must be non-negative` for a negative `std`.

```text
t:log_normal_(mean: number?, std: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0, 0 })
t:log_normal_(0, 0)
print(table.concat(t:to_table(), " ")) -- 1 1 1
```

:::warning[Gotcha]

- It changes the tensor and returns the same tensor. It cannot run inside a captured `LewaTorch.Graph`.

:::

:::note[Notes]

- Every value is greater than `0`.
- With `std = 0`, every value is exactly `exp(mean)`. That is why the example with `mean = 0` gives ones.

:::

### normal_(mean?, std?)

**Use case:** Fill a tensor with random values that follow a bell curve.

The values have center `mean` and spread `std` (standard deviation). `mean` defaults to `0`. `std` defaults to `1` and must be `0` or greater; a negative value raises `normal_: std must be non-negative`.

```text
t:normal_(mean: number?, std: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0, 0 })
t:normal_(5, 0)
print(table.concat(t:to_table(), " ")) -- 5 5 5
```

:::warning[Gotcha]

- It changes the tensor and returns the same tensor. It cannot run inside a captured `LewaTorch.Graph`.

:::

:::note[Notes]

- Most values fall near `mean`; values far from it are rare.
- With `std = 0`, every value is exactly `mean`.

:::

### random_(from?, to?)

**Use case:** Fill a tensor with random whole numbers.

The method has two forms:

- `t:random_(max)` fills whole numbers from `0` to `max`, including both ends.
- `t:random_(from, to)` fills whole numbers from `from` to `to - 1`, including `from` and excluding `to`. It requires `to > from`.

With no arguments, it fills zeros. Use whole numbers for the bounds.

```text
t:random_(from: number?, to: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0, 0, 0 })
t:random_(1)
local ok = true
for _, v in ipairs(t:to_table()) do
    if v ~= 0 and v ~= 1 then
        ok = false
    end
end
print(ok) -- true
```

:::tip[Tip]

- It is an integer version. Use `uniform_` for continuous numbers between two values.

:::

:::warning[Gotchas]

- The one-argument form includes its argument as a possible value. `random_(3)` can return `0`, `1`, `2`, or `3`.
- `random_(5, 5)` raises `random_: to must be > from` because the upper end would be empty.
- It changes the tensor and returns the same tensor. It cannot run inside a captured `LewaTorch.Graph`.

:::

:::note[Note]

- The two-argument form excludes `to`. `random_(1, 4)` can return `1`, `2`, or `3`.

:::

### uniform_(from?, to?)

**Use case:** Fill a tensor with random numbers spread evenly between two bounds.

Every number from `from` up to, but not including, `to` is equally likely. `from` defaults to `0`, and `to` defaults to `1`. `from` must be less than or equal to `to`; otherwise it raises `uniform_: from must be <= to`.

```text
t:uniform_(from: number?, to: number?) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0, 0, 0, 0, 0, 0, 0 })
t:uniform_(0, 1)
local ok = true
for _, v in ipairs(t:to_table()) do
    if v < 0 or v >= 1 then
        ok = false
    end
end
print(ok) -- true
```

:::tip[Tip]

- Use `random_` for whole numbers and `normal_` for a bell curve.

:::

:::warning[Gotcha]

- It changes the tensor and returns the same tensor. It cannot run inside a captured `LewaTorch.Graph`.

:::

:::note[Notes]

- The range includes `from` and excludes `to`. The default range is `[0, 1)`.
- `from` and `to` can be equal. Then every element becomes that value.

:::

## Combine the methods

The sections above show each method by itself. These recipes mix the methods so you can see how they fit together.

### Clean scores and shift them

Make negative values zero with `relu`, then shift every value with `map`.

```lua
local x = LewaTorch.tensor({ { -2, 0, 3 }, { 1, -1, 2 } })
local clipped = x:relu()
local shifted = clipped:map(function(v)
    return v + 1
end)
print(table.concat(shifted:to_table(), " ")) -- 1 1 4 2 1 3
```

### Apply a random mask to values

Draw a random mask with `bernoulli_`, then combine it with data using `map2`. An element is kept when its mask value is `1` and dropped when it is `0`.

```lua
local x = LewaTorch.tensor({ 10, 20, 30, 40 })
local mask = LewaTorch.tensor({ 0, 0, 0, 0 })
mask:bernoulli_(0.5)

local dropped = mask:map2(x, function(m, v)
    return m * v
end)
local ok = true
for _, v in ipairs(dropped:to_table()) do
    if v ~= 0 and v ~= 10 and v ~= 20 and v ~= 30 and v ~= 40 then
        ok = false
    end
end
print(ok) -- true
```

Seed first with `LewaTorch.seed(42)` if you need the same mask on every run.

### Reuse the same buffer with in_place

Run `relu` through `in_place` so the result is written back into the original tensor.

```lua
local scores = LewaTorch.tensor({ -3, 2, -1, 4 })
scores:in_place(function(t)
    t:relu()
end)
print(table.concat(scores:to_table(), " ")) -- 0 2 0 4
```

### Custom math with an exact gradient

Use `map` with a derivative callback, then run a backward pass. The derivative of `v * v` is `2 * v`, so the gradient of `x * x` at `2` and `3` is `4` and `6`.

```lua
local x = LewaTorch.tensor({ 2, 3 }, { 2 }, true)
local y = x:map(function(v)
    return v * v
end, function(v)
    return 2 * v
end)
y:sum():backward()
print(table.concat(x.grad:to_table(), " ")) -- 4 6
```

See [Autograd](./autograd.md) for `backward` and `sum`.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `map_: inplace not allowed on requires_grad tensor` | You called `map_` on a tensor that tracks gradients. | Use `map`. |
| `map2: shape mismatch of {...}, expected {...}` | The two tensors have different shapes and different element counts. | Give both tensors the same shape or the same number of elements. `map2` does not broadcast. |
| A `map2` result looks wrong for two tensors of different shapes | The tensors have the same element count but different shapes, so `map2` paired elements in flat order. | Use tensors with the same shape when positions matter. |
| `Dimension out of range` from `softmax` or `log_softmax` | You passed `0` or a dimension outside `-t.ndim` to `t.ndim`. | Use a 1-based dimension, or a negative dimension from the end. |
| `view_as_complex: input must have last dimension of size 2` | The last dimension is not size `2`. | Build the tensor with pairs in the last dimension, or reshape the input first. |
| `softmax` or `sigmoid` gives rounded values | The tensor has an integer dtype. | Create the tensor with a floating-point dtype, such as `Float32` or `Float64`. |
| A gradient through `map` is slightly off | No derivative callback was given, so it used finite differences. | Pass `dfn` as the second argument to `map`. |
| `random_` returns an unexpected range | The one-argument form includes its argument; the two-argument form excludes `to`. | Use `random_(max)` for `0..max`, or `random_(from, to)` for `from..to-1`. |
| Random fills change on every run | No seed was set. | Call `LewaTorch.seed(n)` before the fill. |

## Next steps

- [Tensors](./tensors.md): tensor creation, shapes, indexing, and basic fields.
- [Basic math methods](./tensors-math-basic.md): `add`, `sub`, `mul`, `div`, powers, roots, and logs.
- [More math methods](./tensors-math-more.md): trigonometry, rounding, clamp, and special arithmetic.
- [Activations](./nn-activations.md): the full set of neural-network activation functions.
- [Autograd](./autograd.md): gradients, `backward`, and no-grad scopes.
- [Namespaces and Helpers](./namespaces.md): `fft`, `special`, complex-number helpers, and root math functions.
