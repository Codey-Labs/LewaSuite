---
description: "Call the LewaTorch root math helpers such as LewaTorch.abs, LewaTorch.round, LewaTorch.add, and LewaTorch.clamp on tensors, one helper at a time, with examples and gotchas."
---

# Root Math Helpers

The root math helpers are functions on the `LewaTorch` table. They do the same number work as the methods on a `Tensor`, but you call them with function syntax. For example, `LewaTorch.abs(x)` and `x:abs()` give the same result.

This page documents each root helper in its own section. It covers unary helpers (one input), binary helpers (two inputs), comparison and logic helpers, and bitwise helpers. Matrix helpers, shape helpers, and reductions have their own pages; see [Next steps](#next-steps).

:::info[Script setup]

Every example on this page assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## How root math helpers work

A tensor is a grid of numbers. Elementwise math applies the same rule to every number in the grid. `LewaTorch.abs(x)` takes the absolute value of each number in `x` and returns a new tensor with the same shape.

Keep these rules in mind:

- **Unary helpers need a `Tensor`.** A plain number raises an error such as `abs: expected a Tensor`. Wrap a number first: `LewaTorch.tensor({ -2 })`.
- **Binary helpers take a `Tensor` first.** The second input may be a `Tensor` or a plain number. A plain number applies to every element. Two tensors broadcast, which means a smaller shape is stretched to match the larger one.
- **The result is a new tensor.** The input is not changed. Methods with a trailing underscore, such as `x:add_(1)`, change a tensor in place; the root helpers do not.
- **A Tensor method often exists too.** Many sections link to the detailed Tensor method guide.

```lua
local x = LewaTorch.tensor({ -2, 0, 3 })
local y = LewaTorch.abs(x)
print(table.concat(y:to_table(), " ")) -- 2 0 3
print(x:get({ 1 }))                    -- -2 (x is not changed)
```

## Unary math helpers

A unary helper takes one tensor and returns a new tensor of the same shape. The sections below are in alphabetical order by function name.

### LewaTorch.abs(input)

**Use case:** Make every negative number positive.

`abs` returns the absolute value of each element. Use it for sizes and distances.

```text
LewaTorch.abs(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ -2, 0, 3 })
print(table.concat(LewaTorch.abs(x):to_table(), " ")) -- 2 0 3
```

:::warning[Gotcha]

- The input must be a `Tensor`. `LewaTorch.abs(-2)` raises `abs: expected a Tensor`.

:::

:::note[Note]

- Same as [Tensor:abs](./tensors-math-basic.md).

:::

### LewaTorch.acos(input)

**Use case:** Find the angle whose cosine is `x`.

`acos` is the inverse of `cos`. It returns an angle in radians. The input must be between `-1` and `1`.

```text
LewaTorch.acos(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
print(LewaTorch.acos(x):item()) -- 0
```

:::warning[Gotchas]

- An input outside `[-1, 1]` gives `NaN`.
- Angles are in radians, not degrees. Use [LewaTorch.rad2deg](#lewatorchrad2deginput) to convert.

:::

### LewaTorch.acosh(input)

**Use case:** Find the inverse of `cosh`.

`acosh` returns the number whose `cosh` is `x`. The input must be at least `1`.

```text
LewaTorch.acosh(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
print(LewaTorch.acosh(x):item()) -- 0
```

:::warning[Gotcha]

- An input below `1` gives `NaN`.

:::

### LewaTorch.asin(input)

**Use case:** Find the angle whose sine is `x`.

`asin` is the inverse of `sin`. It returns an angle in radians. The input must be between `-1` and `1`.

```text
LewaTorch.asin(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.asin(x):item()) -- 0
```

:::warning[Gotcha]

- An input outside `[-1, 1]` gives `NaN`.

:::

### LewaTorch.asinh(input)

**Use case:** Find the inverse of `sinh`.

`asinh` returns the number whose `sinh` is `x`. It accepts every real number.

```text
LewaTorch.asinh(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.asinh(x):item()) -- 0
```

### LewaTorch.atan(input)

**Use case:** Find the angle whose tangent is `x`.

`atan` is the inverse of `tan`. It returns an angle in radians between about `-1.5708` and `1.5708`.

```text
LewaTorch.atan(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.atan(x):item()) -- 0
```

### LewaTorch.atanh(input)

**Use case:** Find the inverse of `tanh`.

`atanh` returns the number whose `tanh` is `x`. The input must be between `-1` and `1`, not including the ends.

```text
LewaTorch.atanh(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.atanh(x):item()) -- 0
```

:::warning[Gotcha]

- At `1` or `-1` the result is infinite. Outside `[-1, 1]` it is `NaN`.

:::

### LewaTorch.ceil(input)

**Use case:** Round every number up to the next whole number.

`ceil` moves each value to the nearest whole number at or above it.

```text
LewaTorch.ceil(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1.2, -1.2 })
print(table.concat(LewaTorch.ceil(x):to_table(), " ")) -- 2 -1
```

:::warning[Gotcha]

- For a negative value such as `-1.2`, rounding up moves toward zero and gives `-1`.

:::

:::note[Note]

- Same as [Tensor:ceil](./tensors-math-more.md).

:::

### LewaTorch.cos(input)

**Use case:** Compute the cosine of an angle in radians.

`cos` takes an angle in radians and returns a value in `[-1, 1]`.

```text
LewaTorch.cos(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.cos(x):item()) -- 1
```

:::note[Note]

- Same as [Tensor:cos](./tensors-math-more.md).

:::

### LewaTorch.cosh(input)

**Use case:** Compute the hyperbolic cosine.

`cosh(x)` is `(e^x + e^-x) / 2`. It is always at least `1` and grows fast for large inputs.

```text
LewaTorch.cosh(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.cosh(x):item()) -- 1
```

### LewaTorch.deg2rad(input)

**Use case:** Convert degrees to radians.

`deg2rad` multiplies each value by `pi / 180`.

```text
LewaTorch.deg2rad(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 180 })
print(string.format("%.4f", LewaTorch.deg2rad(x):item())) -- 3.1416
```

:::note[Note]

- The source also accepts a plain number or a table, but the documented form takes a `Tensor`.

:::

### LewaTorch.exp(input)

**Use case:** Compute `e` raised to a power.

`exp(x)` is `e^x`, where `e` is about `2.71828`.

```text
LewaTorch.exp(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
print(string.format("%.4f", LewaTorch.exp(x):item())) -- 2.7183
```

:::tip[Tip]

- For `e^x - 1` near zero, see [LewaTorch.expm1](#lewatorchexpm1input).

:::

:::warning[Gotcha]

- Large inputs overflow to infinity.

:::

### LewaTorch.exp2(input)

**Use case:** Compute a power of two.

`exp2(x)` is `2^x`.

```text
LewaTorch.exp2(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 3 })
print(LewaTorch.exp2(x):item()) -- 8
```

### LewaTorch.expm1(input)

**Use case:** Compute `e^x - 1` for small `x`.

`expm1(x)` returns `e^x - 1`. Use it when `x` is close to zero and `exp(x) - 1` would lose precision.

```text
LewaTorch.expm1(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.expm1(x):item()) -- 0
```

:::warning[Gotcha]

- In this build, `expm1` is computed as `math.exp(x) - 1`. It is not a separate high-precision routine.

:::

:::note[Note]

- This helper exists only at the root table, not as a `Tensor` method.

:::

### LewaTorch.floor(input)

**Use case:** Round every number down to the previous whole number.

`floor` moves each value to the nearest whole number at or below it.

```text
LewaTorch.floor(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1.9, -1.2 })
print(table.concat(LewaTorch.floor(x):to_table(), " ")) -- 1 -2
```

:::note[Note]

- Same as [Tensor:floor](./tensors-math-more.md).

:::

### LewaTorch.frac(input)

**Use case:** Keep only the fractional part of each number.

`frac(x)` returns `x` minus its whole part. The sign follows `x`.

```text
LewaTorch.frac(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1.25, -2.5 })
print(table.concat(LewaTorch.frac(x):to_table(), " ")) -- 0.25 -0.5
```

:::note[Note]

- Same as [Tensor:frac](./tensors-math-more.md).

:::

### LewaTorch.frexp(input)

**Use case:** Split each number into a mantissa and an exponent.

`frexp` returns two tensors, `mantissa` and `exponent`, so that `x = mantissa * 2^exponent` and `mantissa` is in `[0.5, 1)` or `(-1, -0.5]`. Zero and non-finite inputs return their value as the mantissa and exponent `0`.

```text
LewaTorch.frexp(input: Tensor) -> (Tensor, Tensor)
```

```lua
local x = LewaTorch.tensor({ 8 })
local mantissa, exponent = LewaTorch.frexp(x)
print(string.format("%.1f", mantissa:item()), exponent:item()) -- 0.5 4
```

:::note[Notes]

- The exponent tensor has dtype `Int32`.
- The mantissa keeps the input dtype when the input is floating point; otherwise it is `Float32`.
- This helper exists only at the root table.

:::

### LewaTorch.gcd(input, other)

**Use case:** Find the greatest common divisor of two whole numbers.

`gcd` returns the largest positive whole number that divides both inputs.

```text
LewaTorch.gcd(input: Tensor, other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 12, 8 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local b = LewaTorch.tensor({ 6 }, { 1 }, false, LewaTorch.Enums.DType.Int64)
print(table.concat(LewaTorch.gcd(a, b):to_table(), " ")) -- 6 2
```

:::warning[Gotcha]

- Both inputs must have an integer dtype. A plain number such as `6` becomes a `Float32` tensor and fails with `gcd: inputs must have integer dtype`.

:::

:::note[Notes]

- Negative values are made positive before the divisor is found.
- This helper exists only at the root table.

:::

### LewaTorch.heaviside(input, values)

**Use case:** Turn numbers into a step: `0` for negative, `1` for positive.

`heaviside` returns `0` where `x < 0` and `1` where `x > 0`. Where `x == 0`, it returns `values`. `values` can be a number or a tensor.

```text
LewaTorch.heaviside(input: Tensor, values: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ -1, 0, 2 })
print(table.concat(LewaTorch.heaviside(x, 0.5):to_table(), " ")) -- 0 0.5 1
```

:::tip[Tip]

- Choose `values = 0`, `0.5`, or `1` to match the convention your formula needs.

:::

:::note[Note]

- The source also accepts a plain number or a table for `input`.

:::

### LewaTorch.isnan(input)

**Use case:** Find missing or unreadable values (`NaN`).

`isnan` returns a Boolean tensor: `1` where the value is `NaN` and `0` where it is not.

```text
LewaTorch.isnan(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 0 / 0, math.huge })
print(table.concat(LewaTorch.isnan(x):to_table(), " ")) -- 0 1 0
```

:::note[Note]

- `NaN` means "not a number". It appears after math such as `0 / 0` or `log` of a negative value.

:::

### LewaTorch.isinf(input)

**Use case:** Find values that are positive or negative infinity.

`isinf` returns `1` where the value is `math.huge` or `-math.huge`, and `0` otherwise.

```text
LewaTorch.isinf(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 0 / 0, math.huge })
print(table.concat(LewaTorch.isinf(x):to_table(), " ")) -- 0 0 1
```

### LewaTorch.isfinite(input)

**Use case:** Keep only values that are normal numbers.

`isfinite` returns `1` where the value is neither `NaN` nor infinite, and `0` otherwise.

```text
LewaTorch.isfinite(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 0 / 0, math.huge })
print(table.concat(LewaTorch.isfinite(x):to_table(), " ")) -- 1 0 0
```

### LewaTorch.isposinf(input)

**Use case:** Find only positive infinity.

`isposinf` returns `1` where the value equals `math.huge`, and `0` otherwise.

```text
LewaTorch.isposinf(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, math.huge, -math.huge })
print(table.concat(LewaTorch.isposinf(x):to_table(), " ")) -- 0 1 0
```

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.isneginf(input)

**Use case:** Find only negative infinity.

`isneginf` returns `1` where the value equals `-math.huge`, and `0` otherwise.

```text
LewaTorch.isneginf(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, math.huge, -math.huge })
print(table.concat(LewaTorch.isneginf(x):to_table(), " ")) -- 0 0 1
```

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.lcm(input, other)

**Use case:** Find the smallest whole number that both inputs divide.

`lcm` returns the least common multiple of two whole numbers. If either input is `0`, the result is `0`.

```text
LewaTorch.lcm(input: Tensor, other: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 12, 8 }, { 2 }, false, LewaTorch.Enums.DType.Int64)
local b = LewaTorch.tensor({ 6 }, { 1 }, false, LewaTorch.Enums.DType.Int64)
print(table.concat(LewaTorch.lcm(a, b):to_table(), " ")) -- 12 24
```

:::warning[Gotcha]

- Both inputs must have an integer dtype. A plain number becomes a `Float32` tensor and fails the integer check.

:::

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.ldexp(input, other)

**Use case:** Scale a number by a power of two.

`ldexp(x, e)` returns `x * 2^e`. Use it with the exponent from [frexp](#lewatorchfrexpinput) to rebuild a number.

```text
LewaTorch.ldexp(input: Tensor, other: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2 })
print(table.concat(LewaTorch.ldexp(x, 3):to_table(), " ")) -- 8 16
```

:::note[Notes]

- Non-finite inputs pass through unchanged.
- This helper exists only at the root table.

:::

### LewaTorch.log(input)

**Use case:** Compute the natural logarithm.

`log(x)` is the power to which `e` must be raised to get `x`. It is the inverse of [exp](#lewatorchexpinput).

```text
LewaTorch.log(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
print(LewaTorch.log(x):item()) -- 0
```

:::tip[Tip]

- The root form takes no base. For another base, use the in-place method `x:log_(base)`.

:::

:::warning[Gotcha]

- Inputs at or below `0` give `-inf` or `NaN`.

:::

### LewaTorch.log10(input)

**Use case:** Compute the base-10 logarithm.

`log10(x)` answers "10 to what power gives `x`?"

```text
LewaTorch.log10(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 100 })
print(LewaTorch.log10(x):item()) -- 2
```

### LewaTorch.log1p(input)

**Use case:** Compute `log(1 + x)` for small `x`.

`log1p` adds `1` to each value and takes the natural logarithm.

```text
LewaTorch.log1p(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.log1p(x):item()) -- 0
```

:::warning[Gotcha]

- Inputs below `-1` give `NaN`.

:::

### LewaTorch.log2(input)

**Use case:** Compute the base-2 logarithm.

`log2(x)` answers "2 to what power gives `x`?"

```text
LewaTorch.log2(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 4 })
print(LewaTorch.log2(x):item()) -- 2
```

### LewaTorch.neg(input)

**Use case:** Flip the sign of every number.

`neg` returns `-x` for each element.

```text
LewaTorch.neg(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, -2 })
print(table.concat(LewaTorch.neg(x):to_table(), " ")) -- -1 2
```

### LewaTorch.rad2deg(input)

**Use case:** Convert radians to degrees.

`rad2deg` multiplies each value by `180 / pi`.

```text
LewaTorch.rad2deg(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ math.pi })
print(string.format("%.4f", LewaTorch.rad2deg(x):item())) -- 180.0000
```

:::note[Note]

- The source also accepts a plain number or a table, but the documented form takes a `Tensor`.

:::

### LewaTorch.reciprocal(input)

**Use case:** Compute `1 / x` for each element.

`reciprocal` divides `1` by each value.

```text
LewaTorch.reciprocal(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2, 4 })
print(table.concat(LewaTorch.reciprocal(x):to_table(), " ")) -- 0.5 0.25
```

:::warning[Gotcha]

- A value of `0` gives infinity.

:::

### LewaTorch.relu(input)

**Use case:** Keep positive numbers and turn negative numbers into `0`.

`relu(x)` is `max(x, 0)`. Neural networks use it as an activation function. See [Activations](./nn-activations.md) for more.

```text
LewaTorch.relu(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ -2, 0, 3 })
print(table.concat(LewaTorch.relu(x):to_table(), " ")) -- 0 0 3
```

### LewaTorch.round(input, ndigits?, mode?)

**Use case:** Round numbers to a set number of decimal places.

`round` rounds each value to `ndigits` decimal places. `ndigits` defaults to `0` (whole numbers). Ties use the rounding mode `mode`, which defaults to half-to-even. Half-to-even sends `1.5` to `2` and `2.5` to `2`. `round` works on floating-point tensors only.

```text
LewaTorch.round(input: Tensor, ndigits: number?, mode: RoundMode?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1.5, 2.5 })
print(table.concat(LewaTorch.round(x):to_table(), " ")) -- 2 2
```

:::warning[Gotchas]

- An integer tensor raises `round: expects a floating-point tensor`.
- `ndigits` must be a whole number of decimal places.

:::

:::note[Notes]

- The other modes are `HalfToOdd`, `HalfDown`, `HalfAwayFromZero`, and `HalfTowardZero`. For example, `LewaTorch.round(x, 0, LewaTorch.Enums.RoundMode.HalfUp)` sends ties upward.
- Same as [Tensor:round](./tensors-math-more.md).

:::

### LewaTorch.rsqrt(input)

**Use case:** Compute `1 / sqrt(x)` in one step.

`rsqrt` returns the reciprocal of the square root.

```text
LewaTorch.rsqrt(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 4 })
print(LewaTorch.rsqrt(x):item()) -- 0.5
```

:::warning[Gotcha]

- A negative input gives `NaN`; `0` gives infinity.

:::

### LewaTorch.sigmoid(input)

**Use case:** Squash each number into the range `(0, 1)`.

`sigmoid(x)` is `1 / (1 + e^-x)`. It turns any number into a value that looks like a probability.

```text
LewaTorch.sigmoid(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.sigmoid(x):item()) -- 0.5
```

:::note[Note]

- Same as [Tensor:sigmoid](./tensors-math-misc.md).

:::

### LewaTorch.sign(input)

**Use case:** Turn numbers into `-1`, `0`, or `1`.

`sign` returns the sign of each value.

```text
LewaTorch.sign(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ -3, 0, 2 })
print(table.concat(LewaTorch.sign(x):to_table(), " ")) -- -1 0 1
```

### LewaTorch.signbit(input)

**Use case:** Check only the sign of a number.

`signbit` returns `1` for negative values and negative zero, and `0` for positive values and positive zero. Use it when `0` and `-0` must be told apart.

```text
LewaTorch.signbit(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ -1, 0, 2 })
print(table.concat(LewaTorch.signbit(x):to_table(), " ")) -- 1 0 0
```

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.sin(input)

**Use case:** Compute the sine of an angle in radians.

`sin` takes an angle in radians and returns a value in `[-1, 1]`.

```text
LewaTorch.sin(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.sin(x):item()) -- 0
```

### LewaTorch.sinh(input)

**Use case:** Compute the hyperbolic sine.

`sinh(x)` is `(e^x - e^-x) / 2`.

```text
LewaTorch.sinh(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.sinh(x):item()) -- 0
```

### LewaTorch.softmax(input, dim?)

**Use case:** Turn a row of numbers into probabilities that sum to `1`.

`softmax` exponentiates each value and divides by the sum along `dim`. `dim` defaults to the last dimension. The output has the same shape, and each row along `dim` sums to about `1`.

```text
LewaTorch.softmax(input: Tensor, dim: number?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 1 })
print(table.concat(LewaTorch.softmax(x):to_table(), " ")) -- 0.5 0.5
```

:::note[Notes]

- Rows that already contain very large numbers stay finite because the math subtracts the largest value internally.
- The root form is the same as [Tensor:softmax](./tensors-math-misc.md) and `NN.Activations.softmax`.

:::

### LewaTorch.log_softmax(input, dim?)

**Use case:** Get the log of softmax values.

`log_softmax` computes `softmax` and then the natural logarithm. It is more accurate than `log(softmax(x))` for very small probabilities. `dim` defaults to the last dimension.

```text
LewaTorch.log_softmax(input: Tensor, dim: number?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
print(LewaTorch.log_softmax(x):item()) -- 0
```

:::tip[Tip]

- Pair it with `nll_loss`; see [Losses](./nn-losses.md).

:::

### LewaTorch.softplus(input, beta?, threshold?)

**Use case:** A smooth version of `relu`.

`softplus(x)` is `log(1 + e^(beta * x)) / beta`. It is always positive and smooth. `beta` defaults to `1`. When `beta * x` is greater than `threshold` (default `20`), the result is just `x` to avoid overflow.

```text
LewaTorch.softplus(input: Tensor, beta: number?, threshold: number?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(string.format("%.4f", LewaTorch.softplus(x):item())) -- 0.6931
```

:::tip[Tip]

- Raise `beta` to make `softplus` closer to `relu`.

:::

### LewaTorch.sqrt(input)

**Use case:** Take the square root of every number.

`sqrt(x)` returns the number that, when multiplied by itself, gives `x`.

```text
LewaTorch.sqrt(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 4, 9 })
print(table.concat(LewaTorch.sqrt(x):to_table(), " ")) -- 2 3
```

:::warning[Gotcha]

- A negative input gives `NaN`.

:::

### LewaTorch.square(input)

**Use case:** Multiply each number by itself.

`square(x)` returns `x * x`.

```text
LewaTorch.square(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 3 })
print(LewaTorch.square(x):item()) -- 9
```

### LewaTorch.tan(input)

**Use case:** Compute the tangent of an angle in radians.

`tan(x)` is `sin(x) / cos(x)`.

```text
LewaTorch.tan(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.tan(x):item()) -- 0
```

:::warning[Gotcha]

- Near `pi / 2` the value becomes very large or infinite.

:::

:::note[Note]

- Same as [Tensor:tan](./tensors-math-more.md).

:::

### LewaTorch.tanh(input)

**Use case:** Squash each number into the range `(-1, 1)`.

`tanh(x)` is `sinh(x) / cosh(x)`. It is centered at `0`: `tanh(0)` is `0`.

```text
LewaTorch.tanh(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
print(LewaTorch.tanh(x):item()) -- 0
```

:::note[Note]

- Same as [Tensor:tanh](./tensors-math-more.md).

:::

### LewaTorch.trunc(input)

**Use case:** Remove the fractional part of each number.

`trunc` drops everything after the decimal point. It rounds toward zero.

```text
LewaTorch.trunc(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1.9, -1.9 })
print(table.concat(LewaTorch.trunc(x):to_table(), " ")) -- 1 -1
```

:::warning[Gotcha]

- For negative numbers, `trunc` and `floor` differ: `trunc(-1.9)` is `-1`, but `floor(-1.9)` is `-2`.

:::

:::note[Note]

- Same as [Tensor:trunc](./tensors-math-more.md).

:::

## Binary math helpers

A binary helper takes two inputs. Put the `Tensor` first and the `Tensor` or plain number second. A plain number applies to every element; two tensors broadcast.

### LewaTorch.add(input, other, alpha?)

**Use case:** Add a number or another tensor to every element.

`add` returns `input + alpha * other`. `alpha` defaults to `1`. `other` can be a `Tensor` or a number.

```text
LewaTorch.add(input: Tensor, other: Tensor | number, alpha: number?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
print(table.concat(LewaTorch.add(x, 1, 2):to_table(), " ")) -- 3 4 5
```

:::tip[Tip]

- This returns a new tensor. For an in-place add, use `x:add_(other)`.

:::

:::warning[Gotcha]

- `alpha` scales only `other`, not `input`. With no `alpha`, `LewaTorch.add(x, 10)` adds `10`.

:::

:::note[Note]

- Same as [Tensor:add](./tensors-math-basic.md).

:::

### LewaTorch.sub(input, other, alpha?)

**Use case:** Subtract a number or another tensor from every element.

`sub` returns `input - alpha * other`. `alpha` defaults to `1`. `other` can be a `Tensor` or a number.

```text
LewaTorch.sub(input: Tensor, other: Tensor | number, alpha: number?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 5, 6 })
print(table.concat(LewaTorch.sub(x, 2):to_table(), " ")) -- 3 4
```

:::warning[Gotcha]

- The order matters: `LewaTorch.sub(x, 2)` is `x - 2`, not `2 - x`.

:::

:::note[Note]

- Same as [Tensor:sub](./tensors-math-basic.md).

:::

### LewaTorch.mul(input, other)

**Use case:** Multiply every element by a number or another tensor.

`mul` multiplies matching elements. A number scales every element. Two tensors broadcast.

```text
LewaTorch.mul(input: Tensor, other: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2, 3 })
print(table.concat(LewaTorch.mul(x, 4):to_table(), " ")) -- 8 12
```

:::warning[Gotcha]

- `mul` is elementwise. For matrix multiplication, use [matmul](./namespaces-root-tensors.md).

:::

:::note[Note]

- Same as [Tensor:mul](./tensors-math-basic.md).

:::

### LewaTorch.div(input, other)

**Use case:** Divide every element by a number or another tensor.

`div` divides matching elements. `true_divide` is another name for the same function.

```text
LewaTorch.div(input: Tensor, other: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 8, 6 })
print(table.concat(LewaTorch.div(x, 2):to_table(), " ")) -- 4 3
```

:::warning[Gotcha]

- Division by `0` gives infinity or `NaN`.

:::

:::note[Notes]

- `true_divide` is another name for the same function; see [LewaTorch.true_divide](#lewatorchtrue_divideinput-other).
- Same as [Tensor:div](./tensors-math-basic.md).

:::

### LewaTorch.true_divide(input, other)

**Use case:** Divide every element by a number or another tensor.

`true_divide` is the same function as [div](#lewatorchdivinput-other). It returns `input / other` for each element. The name comes from languages where `/` on whole numbers is called true division.

```text
LewaTorch.true_divide(input: Tensor, other: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 8, 6 })
print(table.concat(LewaTorch.true_divide(x, 2):to_table(), " ")) -- 4 3
```

:::note[Note]

- `LewaTorch.true_divide(x, 2)` and `LewaTorch.div(x, 2)` are the same function.

:::

### LewaTorch.pow(input, exponent)

**Use case:** Raise every element to a power.

`pow` returns `input ^ exponent`. `exponent` can be a number or a tensor.

```text
LewaTorch.pow(input: Tensor, exponent: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
print(table.concat(LewaTorch.pow(x, 2):to_table(), " ")) -- 1 4 9
```

:::warning[Gotchas]

- The base must be a `Tensor`. `LewaTorch.pow(2, 3)` fails.
- For integer tensors, use whole non-negative exponents. Negative fractional powers of integer tensors raise an error in the Tensor method.

:::

:::note[Note]

- Same as [Tensor:pow](./tensors-math-basic.md).

:::

### LewaTorch.atan2(y, x)

**Use case:** Find the angle of a direction from its two parts.

`atan2(y, x)` returns the angle in radians whose tangent is `y / x`. It uses the signs of both inputs to pick the correct quarter of the circle, so `atan2(1, 1)` and `atan2(-1, -1)` differ.

```text
LewaTorch.atan2(y: Tensor, x: Tensor | number) -> Tensor
```

```lua
local y = LewaTorch.tensor({ 1 })
print(string.format("%.4f", LewaTorch.atan2(y, 1):item())) -- 0.7854
```

:::warning[Gotchas]

- The first input is `y` and the second is `x`.
- The first input must be a `Tensor`.

:::

:::note[Note]

- Same as [Tensor:atan2](./tensors-math-more.md).

:::

### LewaTorch.hypot(a, b)

**Use case:** Find the length of a right triangle from its two sides.

`hypot(a, b)` returns `sqrt(a * a + b * b)`.

```text
LewaTorch.hypot(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 3 })
print(LewaTorch.hypot(a, 4):item()) -- 5
```

:::warning[Gotchas]

- The first input must be a `Tensor`.
- The source computes `a * a + b * b` directly, so very large values can overflow to infinity before the square root.

:::

:::note[Note]

- Same as [Tensor:hypot](./tensors-math-more.md).

:::

### LewaTorch.logaddexp(a, b)

**Use case:** Compute `log(e^a + e^b)` without overflow.

`logaddexp` adds two numbers after exponentiating them, in a mathematically stable way. Use it to combine log-probabilities.

```text
LewaTorch.logaddexp(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 0 })
print(string.format("%.4f", LewaTorch.logaddexp(a, 0):item())) -- 0.6931
```

:::warning[Gotcha]

- The first input must be a `Tensor`.

:::

:::note[Note]

- Plain `log(exp(a) + exp(b))` overflows when `a` or `b` is large; this helper does not.

:::

### LewaTorch.logaddexp2(a, b)

**Use case:** Compute `log2(2^a + 2^b)` without overflow.

`logaddexp2` is the base-2 version of [logaddexp](#lewatorchlogaddexpa-b).

```text
LewaTorch.logaddexp2(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 0 })
print(LewaTorch.logaddexp2(a, 0):item()) -- 1
```

:::warning[Gotcha]

- The first input must be a `Tensor`.

:::

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.maximum(a, b)

**Use case:** Pick the larger of two values at each position.

`maximum` compares two inputs element by element and returns the larger value.

```text
LewaTorch.maximum(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2, 5, 1 })
print(table.concat(LewaTorch.maximum(x, 3):to_table(), " ")) -- 3 5 3
```

:::tip[Tip]

- If a value may be `NaN`, use [fmax](#lewatorchfmaxa-b) or [fmin](#lewatorchfmina-b); they return the other input when one input is `NaN`.

:::

:::warning[Gotcha]

- `maximum` compares two inputs. To find the largest value inside one tensor, use the reduction `LewaTorch.max`; see [Root reductions](./namespaces-root-reductions.md).

:::

:::note[Note]

- Same as [Tensor:maximum](./tensors-math-more.md).

:::

### LewaTorch.minimum(a, b)

**Use case:** Pick the smaller of two values at each position.

`minimum` compares two inputs element by element and returns the smaller value.

```text
LewaTorch.minimum(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2, 5, 1 })
print(table.concat(LewaTorch.minimum(x, 3):to_table(), " ")) -- 2 3 1
```

:::tip[Tip]

- To find the smallest value inside one tensor, use the reduction `LewaTorch.min`; see [Root reductions](./namespaces-root-reductions.md).

:::

:::note[Note]

- Same as [Tensor:minimum](./tensors-math-more.md).

:::

### LewaTorch.maximum_tensor(a, b)

**Use case:** Compare two tensors when both sides must be tensors.

`maximum_tensor` is like [maximum](#lewatorchmaximuma-b), but both inputs must be tensors.

```text
LewaTorch.maximum_tensor(a: Tensor, b: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 2, 5 })
local b = LewaTorch.tensor({ 3, 1 })
print(table.concat(LewaTorch.maximum_tensor(a, b):to_table(), " ")) -- 3 5
```

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.fmax(a, b)

**Use case:** Pick the larger value and ignore `NaN`.

`fmax` returns the larger input at each position. When one input is `NaN`, it returns the other input.

```text
LewaTorch.fmax(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2, 5 })
print(table.concat(LewaTorch.fmax(x, 3):to_table(), " ")) -- 3 5
```

:::warning[Gotcha]

- The first input must be a `Tensor`.

:::

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.fmin(a, b)

**Use case:** Pick the smaller value and ignore `NaN`.

`fmin` returns the smaller input at each position. When one input is `NaN`, it returns the other input.

```text
LewaTorch.fmin(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2, 5 })
print(table.concat(LewaTorch.fmin(x, 3):to_table(), " ")) -- 2 3
```

:::warning[Gotcha]

- The first input must be a `Tensor`.

:::

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.fmod(a, b)

**Use case:** Find the remainder after division with the sign of the dividend.

`fmod(a, b)` returns the remainder whose sign follows `a`.

```text
LewaTorch.fmod(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 7, -7 })
print(table.concat(LewaTorch.fmod(x, 3):to_table(), " ")) -- 1 -1
```

:::note[Notes]

- Compare with [remainder](#lewatorchremaindera-b), whose sign follows the divisor `b`.
- Same as [Tensor:fmod](./tensors-math-more.md).

:::

### LewaTorch.remainder(a, b)

**Use case:** Find the remainder whose sign follows the divisor.

`remainder(a, b)` returns `a - b * floor(a / b)`. The result has the sign of `b`.

```text
LewaTorch.remainder(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 7, -7 })
print(table.concat(LewaTorch.remainder(x, 3):to_table(), " ")) -- 1 2
```

:::note[Notes]

- Compare with [fmod](#lewatorchfmoda-b), whose sign follows `a`.
- Same as [Tensor:remainder](./tensors-math-more.md).

:::

### LewaTorch.copysign(a, b)

**Use case:** Copy the magnitude of one value and the sign of another.

`copysign(a, b)` returns the absolute value of `a` with the sign of `b`.

```text
LewaTorch.copysign(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 3, 4 })
local b = LewaTorch.tensor({ -1, 1 })
print(table.concat(LewaTorch.copysign(a, b):to_table(), " ")) -- -3 4
```

:::note[Note]

- Same as [Tensor:copysign](./tensors-math-more.md).

:::

### LewaTorch.nextafter(a, b)

**Use case:** Step one representable number toward another value.

`nextafter(a, b)` returns the next number after `a` in the direction of `b`. If `a` equals `b`, it returns `b`.

```text
LewaTorch.nextafter(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1 }, { 1 }, false, LewaTorch.Enums.DType.Float64)
print(LewaTorch.nextafter(a, 2):item() > 1) -- true
```

:::warning[Gotchas]

- This helper uses a fixed double-precision step, `2.220446049250313e-16 * max(|a|, 1)`, not a step based on the tensor dtype. With a `Float32` tensor that step is usually too small to change the stored value; use a `Float64` tensor to see the step.
- The first input must be a `Tensor`.

:::

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.floor_divide(a, b)

**Use case:** Divide and round down to a whole number.

`floor_divide(a, b)` returns `math.floor(a / b)`.

```text
LewaTorch.floor_divide(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 7, -7 })
print(table.concat(LewaTorch.floor_divide(x, 2):to_table(), " ")) -- 3 -4
```

:::warning[Gotcha]

- The first input must be a `Tensor`.

:::

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.clamp(input, min?, max?)

**Use case:** Keep values inside a range.

`clamp` limits each value to `[min, max]`. A missing bound leaves that side unchanged. Bounds can be numbers or tensors. `clip` is another name for the same function.

```text
LewaTorch.clamp(input: Tensor, min: Tensor | number?, max: Tensor | number?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ -2, 0.5, 3 })
print(table.concat(LewaTorch.clamp(x, 0, 2):to_table(), " ")) -- 0 0.5 2
```

:::tip[Tips]

- To leave one side open, pass `nil` for that bound. For example, `LewaTorch.clamp(x, 0)` leaves the upper side unchanged and gives `0 0.5 3`.
- Use [clamp_min](#lewatorchclamp_mininput-min) or [clamp_max](#lewatorchclamp_maxinput-max) when you only need one bound.

:::

:::warning[Gotcha]

- The Tensor method requires both bounds; the root helper allows omitted bounds.

:::

:::note[Notes]

- `LewaTorch.clamp(x, 0, 2)` and `LewaTorch.clip(x, 0, 2)` are the same call.
- Same as [Tensor:clamp](./tensors-math-more.md).

:::

### LewaTorch.clamp_min(input, min)

**Use case:** Raise small values up to a floor.

`clamp_min` returns `max(input, min)`.

```text
LewaTorch.clamp_min(input: Tensor, min: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ -2, 1, 5 })
print(table.concat(LewaTorch.clamp_min(x, 0):to_table(), " ")) -- 0 1 5
```

:::note[Notes]

- Same result as [clamp](#lewatorchclampinput-min-max) with no upper bound.
- This helper exists only at the root table.

:::

### LewaTorch.clamp_max(input, max)

**Use case:** Lower large values down to a ceiling.

`clamp_max` returns `min(input, max)`.

```text
LewaTorch.clamp_max(input: Tensor, max: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ -2, 1, 5 })
print(table.concat(LewaTorch.clamp_max(x, 2):to_table(), " ")) -- -2 1 2
```

:::note[Notes]

- Same result as [clamp](#lewatorchclampinput-min-max) with no lower bound.
- This helper exists only at the root table.

:::

### LewaTorch.lerp(start, endValue, weight)

**Use case:** Blend between two values by a weight.

`lerp(start, endValue, weight)` returns `start + (endValue - start) * weight`. A weight of `0` gives `start`; a weight of `1` gives `endValue`.

```text
LewaTorch.lerp(start: Tensor, endValue: Tensor | number, weight: Tensor | number) -> Tensor
```

```lua
local start = LewaTorch.tensor({ 0, 10 })
print(table.concat(LewaTorch.lerp(start, 20, 0.25):to_table(), " ")) -- 5 12.5
```

:::warning[Gotcha]

- `start` must be a `Tensor`. If `weight` is a `Tensor`, then `endValue` must also be a `Tensor`.

:::

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.addcmul(input, t1, t2, value?)

**Use case:** Add a scaled product of two tensors to a tensor.

`addcmul` returns `input + value * t1 * t2`. `value` defaults to `1`.

```text
LewaTorch.addcmul(input: Tensor, t1: Tensor, t2: Tensor, value: number?) -> Tensor
```

```lua
local input = LewaTorch.tensor({ 10, 20 })
local t1 = LewaTorch.tensor({ 2, 3 })
local t2 = LewaTorch.tensor({ 4, 5 })
print(table.concat(LewaTorch.addcmul(input, t1, t2):to_table(), " ")) -- 18 35
```

:::warning[Gotcha]

- All three tensor inputs must be tensors. `value` is a number.

:::

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.addcdiv(input, t1, t2, value?)

**Use case:** Add a scaled quotient of two tensors to a tensor.

`addcdiv` returns `input + value * t1 / t2`. `value` defaults to `1`.

```text
LewaTorch.addcdiv(input: Tensor, t1: Tensor, t2: Tensor, value: number?) -> Tensor
```

```lua
local input = LewaTorch.tensor({ 10, 20 })
local t1 = LewaTorch.tensor({ 2, 4 })
local t2 = LewaTorch.tensor({ 4, 2 })
print(table.concat(LewaTorch.addcdiv(input, t1, t2):to_table(), " ")) -- 10.5 22
```

:::warning[Gotcha]

- A zero in `t2` gives infinity or `NaN`.

:::

:::note[Note]

- This helper exists only at the root table.

:::

## Comparison and logic helpers

These helpers compare values. A comparison returns a Boolean tensor (`1` for true and `0` for false when shown with `to_table`). `equal`, `isclose`, and `allclose` are described in this section too; `isclose` returns a Boolean tensor, while `equal` and `allclose` return one Lua boolean.

### LewaTorch.where(condition, input?, other?)

**Use case:** Pick values from two choices based on a condition.

With three arguments, `where` returns `input` where `condition` is nonzero and `other` where it is zero. With only `condition`, it returns the coordinates of the nonzero entries as an `Int64` tensor with shape `{count, ndim}`.

```text
LewaTorch.where(condition: Tensor, input: Tensor?, other: Tensor | number?) -> Tensor
```

```lua
local condition = LewaTorch.tensor({ 1, 0 })
local x = LewaTorch.tensor({ 4, 5 })
local y = LewaTorch.tensor({ 9, 8 })
print(table.concat(LewaTorch.where(condition, x, y):to_table(), " ")) -- 4 8
```

:::tip[Tip]

- The one-argument form is useful for finding positions of nonzero entries; the coordinates are 1-based.

:::

:::warning[Gotcha]

- `condition` and `input` must be tensors. `other` can be a number or a tensor.

:::

:::note[Notes]

- Shapes broadcast to a common shape.
- Same as [Tensor:where](./tensors-selection.md).

:::

### LewaTorch.isclose(input, other, rtol?, atol?, equal_nan?)

**Use case:** Check whether pairs of values are close within a tolerance.

`isclose` returns a Boolean tensor that is true when `|input - other| <= atol + rtol * |other|`. Defaults are `rtol = 1e-5` and `atol = 1e-8`. When `equal_nan` is `true`, two `NaN` values count as close.

```text
LewaTorch.isclose(input: Tensor, other: Tensor, rtol: number?, atol: number?, equal_nan: boolean?) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 1, 2.001 })
print(table.concat(LewaTorch.isclose(a, b, 1e-3, 1e-3):to_table(), " ")) -- 1 1
```

:::warning[Gotcha]

- Both `input` and `other` must be tensors. For one summary answer over a whole tensor, use [allclose](#lewatorchallcloseinput-other-rtol-atol-equal_nan).

:::

:::note[Notes]

- The tolerance test uses `|other|` on the right side of the formula, as the source shows.
- Same as [Tensor:isclose](./tensors-selection.md).

:::

### LewaTorch.allclose(input, other, rtol?, atol?, equal_nan?)

**Use case:** Check whether two whole tensors match within a tolerance.

`allclose` returns `true` when `input` and `other` have the same shape and every pair passes the `isclose` test. Otherwise it returns `false`. Defaults are `rtol = 1e-5` and `atol = 1e-8`; `equal_nan = true` treats `NaN` pairs as equal.

```text
LewaTorch.allclose(input: Tensor, other: Tensor, rtol: number?, atol: number?, equal_nan: boolean?) -> boolean
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 1, 2.001 })
print(LewaTorch.allclose(a, b, 1e-3, 1e-3)) -- true
```

:::warning[Gotchas]

- A shape or element-count mismatch returns `false` instead of raising an error.
- The first argument must be a `Tensor`; the second must also be a `Tensor`.

:::

:::note[Note]

- This helper exists only at the root table; the Tensor method `:allclose` accepts fewer arguments.

:::

### LewaTorch.equal(a, b)

**Use case:** Check whether two tensors have exactly the same shape and values.

`equal` returns `true` when both arguments are tensors with the same shape and the same values, and `false` otherwise. It does not allow a tolerance.

```text
LewaTorch.equal(a: Tensor, b: Tensor) -> boolean
```

```lua
local a = LewaTorch.tensor({ 1, 2 })
local b = LewaTorch.tensor({ 1, 2 })
print(LewaTorch.equal(a, b)) -- true
```

:::tip[Tip]

- This is an exact comparison. For a tolerance, use [allclose](#lewatorchallcloseinput-other-rtol-atol-equal_nan).

:::

:::warning[Gotchas]

- Passing a plain number returns `false`, not an error.
- `NaN` is not equal to `NaN`, so tensors with `NaN` values return `false`.

:::

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.eq(input, other)

**Use case:** Mark values that equal a target.

`eq` returns a Boolean tensor that is `1` where `input` equals `other` and `0` elsewhere. `other` can be a number or a tensor of the same dtype.

```text
LewaTorch.eq(input: Tensor, other: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
print(table.concat(LewaTorch.eq(x, 2):to_table(), " ")) -- 0 1 0
```

:::warning[Gotcha]

- When `other` is a tensor, both tensors must have the same dtype; otherwise the call raises `eq: dtype mismatch`.

:::

:::note[Note]

- Same as [Tensor:eq](./tensors-selection.md).

:::

### LewaTorch.ne(input, other)

**Use case:** Mark values that differ from a target.

`ne` returns a Boolean tensor that is `1` where `input` does not equal `other` and `0` elsewhere.

```text
LewaTorch.ne(input: Tensor, other: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
print(table.concat(LewaTorch.ne(x, 2):to_table(), " ")) -- 1 0 1
```

:::warning[Gotcha]

- Tensor inputs must have the same dtype, or the call raises `ne: dtype mismatch`.

:::

:::note[Note]

- Same as [Tensor:ne](./tensors-selection.md).

:::

### LewaTorch.lt(input, other)

**Use case:** Mark values that are less than a target.

`lt` returns `1` where `input < other` and `0` elsewhere.

```text
LewaTorch.lt(input: Tensor, other: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
print(table.concat(LewaTorch.lt(x, 2):to_table(), " ")) -- 1 0 0
```

:::warning[Gotcha]

- Tensor inputs must have the same dtype, or the call raises `lt: dtype mismatch`.

:::

:::note[Note]

- Same as [Tensor:lt](./tensors-selection.md).

:::

### LewaTorch.le(input, other)

**Use case:** Mark values that are less than or equal to a target.

`le` returns `1` where `input <= other` and `0` elsewhere.

```text
LewaTorch.le(input: Tensor, other: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
print(table.concat(LewaTorch.le(x, 2):to_table(), " ")) -- 1 1 0
```

:::note[Note]

- Same as [Tensor:le](./tensors-selection.md).

:::

### LewaTorch.gt(input, other)

**Use case:** Mark values that are greater than a target.

`gt` returns `1` where `input > other` and `0` elsewhere.

```text
LewaTorch.gt(input: Tensor, other: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
print(table.concat(LewaTorch.gt(x, 2):to_table(), " ")) -- 0 0 1
```

:::note[Note]

- Same as [Tensor:gt](./tensors-selection.md).

:::

### LewaTorch.ge(input, other)

**Use case:** Mark values that are greater than or equal to a target.

`ge` returns `1` where `input >= other` and `0` elsewhere.

```text
LewaTorch.ge(input: Tensor, other: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
print(table.concat(LewaTorch.ge(x, 2):to_table(), " ")) -- 0 1 1
```

:::note[Note]

- Same as [Tensor:ge](./tensors-selection.md).

:::

### LewaTorch.logical_and(a, b)

**Use case:** Keep a position only when both inputs are nonzero.

`logical_and` returns `1` when both `a` and `b` are nonzero, and `0` otherwise. It treats any nonzero value as true.

```text
LewaTorch.logical_and(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 0, 1, 2 })
print(table.concat(LewaTorch.logical_and(a, 1):to_table(), " ")) -- 0 1 1
```

:::warning[Gotcha]

- The first input must be a `Tensor`; the second may be a number or a tensor.

:::

:::note[Notes]

- The output dtype follows normal promotion (or the tensor dtype when `b` is a number).
- This helper exists only at the root table.

:::

### LewaTorch.logical_or(a, b)

**Use case:** Keep a position when at least one input is nonzero.

`logical_or` returns `1` when either `a` or `b` is nonzero, and `0` when both are zero.

```text
LewaTorch.logical_or(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 0, 0, 1 })
print(table.concat(LewaTorch.logical_or(a, 0):to_table(), " ")) -- 0 0 1
```

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.logical_xor(a, b)

**Use case:** Keep a position only when exactly one input is nonzero.

`logical_xor` returns `1` when one input is nonzero and the other is zero, and `0` otherwise.

```text
LewaTorch.logical_xor(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 0, 1, 1 })
print(table.concat(LewaTorch.logical_xor(a, 1):to_table(), " ")) -- 1 0 0
```

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.logical_not(input)

**Use case:** Flip true and false.

`logical_not` returns `1` where the input is zero and `0` where the input is nonzero.

```text
LewaTorch.logical_not(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0, 1, 2 })
print(table.concat(LewaTorch.logical_not(x):to_table(), " ")) -- 1 0 0
```

:::note[Note]

- This helper exists only at the root table.

:::

## Bitwise helpers

Bitwise helpers work on the binary digits of whole numbers. For example, `6` is `110` in binary and `3` is `011`, so `6 AND 3` is `010`, which is `2`. The source converts values to signed 32-bit integers for `bitwise_and`, `bitwise_or`, and `bitwise_xor` by taking `math.floor(x)` and wrapping it. The shift helpers use ordinary number math. Pass whole numbers for clear results.

### LewaTorch.bitwise_and(a, b)

**Use case:** Keep only the binary bits that both inputs share.

`bitwise_and` returns the bit-by-bit AND of the two inputs.

```text
LewaTorch.bitwise_and(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 6, 5 })
print(table.concat(LewaTorch.bitwise_and(x, 3):to_table(), " ")) -- 2 1
```

:::note[Notes]

- Operands are converted to signed 32-bit integers with `math.floor` and a wrap.
- This helper exists only at the root table as `bitwise_and` (not `and`).

:::

### LewaTorch.bitwise_or(a, b)

**Use case:** Keep every binary bit that either input has.

`bitwise_or` returns the bit-by-bit OR of the two inputs.

```text
LewaTorch.bitwise_or(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 6, 5 })
print(table.concat(LewaTorch.bitwise_or(x, 3):to_table(), " ")) -- 7 7
```

:::note[Notes]

- Operands are converted to signed 32-bit integers with `math.floor` and a wrap.
- This helper exists only at the root table as `bitwise_or`.

:::

### LewaTorch.bitwise_xor(a, b)

**Use case:** Keep only the binary bits that differ between the inputs.

`bitwise_xor` returns the bit-by-bit exclusive OR of the two inputs.

```text
LewaTorch.bitwise_xor(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 6, 5 })
print(table.concat(LewaTorch.bitwise_xor(x, 3):to_table(), " ")) -- 5 6
```

:::note[Notes]

- Operands are converted to signed 32-bit integers with `math.floor` and a wrap.
- This helper exists only at the root table as `bitwise_xor`.

:::

### LewaTorch.bitwise_left_shift(a, b)

**Use case:** Shift binary bits to higher positions, which multiplies by a power of two.

`bitwise_left_shift(a, b)` returns `math.floor(a) * 2^math.floor(b)`.

```text
LewaTorch.bitwise_left_shift(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2 })
print(table.concat(LewaTorch.bitwise_left_shift(x, 3):to_table(), " ")) -- 8 16
```

:::warning[Gotcha]

- The shift uses ordinary number math, not a 32-bit wrap.

:::

:::note[Note]

- This helper exists only at the root table.

:::

### LewaTorch.bitwise_right_shift(a, b)

**Use case:** Shift binary bits to lower positions, which divides by a power of two.

`bitwise_right_shift(a, b)` returns `math.floor(math.floor(a) / 2^math.floor(b))`.

```text
LewaTorch.bitwise_right_shift(a: Tensor, b: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 8, 9 })
print(table.concat(LewaTorch.bitwise_right_shift(x, 2):to_table(), " ")) -- 2 2
```

:::note[Notes]

- Negative values round toward negative infinity because of the outer `math.floor`.
- This helper exists only at the root table.

:::

### LewaTorch.bitwise_not(input)

**Use case:** Flip every binary bit inside a whole number.

`bitwise_not` returns `-1 - math.floor(x)` for each element.

```text
LewaTorch.bitwise_not(input: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 5, 0 })
print(table.concat(LewaTorch.bitwise_not(x):to_table(), " ")) -- -6 -1
```

:::note[Note]

- This helper exists only at the root table.

:::

## Combine the methods

The individual sections above each use one helper. The recipes below mix helpers and Tensor methods.

### Clamp, score, and mask

This recipe keeps scores inside a range and then replaces negative values with `0`.

```lua
local scores = LewaTorch.tensor({ -3, 0.5, 4, -1, 2 })
local clamped = LewaTorch.clamp(scores, -2, 2)
local mask = LewaTorch.ge(clamped, 0)
local masked = LewaTorch.where(mask, clamped, 0)
print(table.concat(clamped:to_table(), " ")) -- -2 0.5 2 -1 2
print(table.concat(mask:to_table(), " "))    -- 0 1 1 0 1
print(table.concat(masked:to_table(), " "))  -- 0 0.5 2 0 2
```

### Softmax and log

This recipe turns logits into probabilities and then takes their log.

```lua
local logits = LewaTorch.tensor({ { 1, 1 }, { 1, 3 } })
local probabilities = LewaTorch.softmax(logits, 2)
local logProbabilities = LewaTorch.log_softmax(logits, 2)
print(table.concat(probabilities[{ 1 }]:to_table(), " ")) -- 0.5 0.5
print(string.format("%.4f", logProbabilities:get({ 2, 2 }))) -- -0.1269
```

### Convert degrees, take sine, and scale

```lua
local angles = LewaTorch.tensor({ 0, 90, 180 })
local radians = LewaTorch.deg2rad(angles)
local scaled = LewaTorch.mul(LewaTorch.sin(radians), 2)
print(string.format("%.4f", scaled:get({ 1 }))) -- 0.0000
print(string.format("%.4f", scaled:get({ 2 }))) -- 2.0000
```

### Compare and clean

```lua
local a = LewaTorch.tensor({ 1, 2, 3 })
local b = LewaTorch.tensor({ 1, 2.001, 3 })
local close = LewaTorch.isclose(a, b, 1e-2, 1e-2)
print(LewaTorch.allclose(a, b, 1e-2, 1e-2)) -- true
print(table.concat(close:to_table(), " "))    -- 1 1 1
local cleaned = LewaTorch.where(close, a, 0)
print(table.concat(cleaned:to_table(), " ")) -- 1 2 3
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `abs: expected a Tensor` | A plain number was passed to a unary helper. | Wrap it: `LewaTorch.abs(LewaTorch.tensor({ -2 }))`. |
| `binary: expected a Tensor` | A plain number was passed first to a binary helper. | Put the tensor first: `LewaTorch.atan2(y, 1)`, not `LewaTorch.atan2(1, y)`. |
| `eq: dtype mismatch` | Two comparison tensors have different dtypes. | Cast one tensor first, or compare with a plain number. |
| `gcd: inputs must have integer dtype` | A `gcd` or `lcm` input is a `Float32` tensor or a plain number. | Create both tensors with an integer dtype such as `Int64`. |
| `round: expects a floating-point tensor` | `round` was called on an integer tensor. | Convert to a floating dtype first with `:to(...)`. |
| Original tensor changed unexpectedly | Root helpers return a new tensor, but a shared view can still change. | Use the returned value and avoid in-place methods when unclear. |
| `maximum` gives a single value instead of elementwise results | `LewaTorch.max` was used; it is a reduction. | Use `maximum` for elementwise comparison and `max` for a reduction. |
| Bitwise result is not the expected bit pattern | Bitwise `and`/`or`/`xor` convert operands to signed 32-bit integers first. | Pass whole numbers in the 32-bit range. |

## Next steps

- [Root tensor helpers](./namespaces-root-tensors.md): shape, creation, dtype, and indexing helpers at the root table.
- [Root reductions](./namespaces-root-reductions.md): `sum`, `mean`, `max`, `min`, and other reductions.
- [Namespaces hub](./namespaces.md): all helper namespaces.
- [Tensors](./tensors.md): tensor creation, indexing, and the method forms of this math.
- [Reference](./reference.md): complete list of root helper names.
