---
description: "Use LewaTorch tensor methods for angles, trigonometry, hyperbolic values, rounding, clamping, and special elementwise math."
---

# Math Methods: Angles, Rounding, Limits, and Special Helpers

This page covers the tensor methods that work with angles, rounding, limits, and special elementwise math. It builds on [Tensors](./tensors.md). Read that page first if you do not know what a tensor, a shape, or an element is.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

Every example also assumes a basic tensor input made with `LewaTorch.tensor({ ... })`, which is explained in [Tensors](./tensors.md).

:::

Each method also has a root-function form, such as `LewaTorch.sin(t)`. See [Namespaces and Helpers](./namespaces.md) for the root function lists.

All methods on this page return a new tensor, except `clamp_`, which changes the tensor in place and returns the same tensor.

## Angles and trigonometry

An angle can be measured in **degrees** or in **radians**. A full turn is `360` degrees, which is the same as `2 * pi` radians, where `pi` is about `3.14159`. The trigonometric methods on tensors use **radians**. Use `deg2rad` to convert degrees to radians, and `rad2deg` to convert radians back to degrees.

The trigonometric methods keep the dtype of the input tensor. A tensor made with `LewaTorch.tensor({ ... })` has dtype `Float32`, so fractional results are safe. An integer tensor can store only whole numbers, so do not use integer tensors when you need fractional results.

### sin()

**Use case:** Find the sine of each angle. You often need this for waves, rotations, and periodic patterns.

`sin` takes each element as an angle in radians and returns its sine. The result is always between `-1` and `1`.

```text
t:sin() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, math.pi / 2 })
print(table.concat(t:sin():to_table(), " ")) -- 0 1
```

:::warning[Gotcha]

- The input is in radians, not degrees. Call `deg2rad()` first if you have degrees.

:::

:::note[Note]

- `sin(math.pi / 2)` is `1`, because `math.pi / 2` radians is a quarter turn.

:::

### cos()

**Use case:** Find the cosine of each angle. Use it with `sin` to describe the position of a point on a circle.

`cos` takes each element as an angle in radians and returns its cosine. The result is always between `-1` and `1`.

```text
t:cos() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, math.pi })
print(table.concat(t:cos():to_table(), " ")) -- 1 -1
```

:::warning[Gotcha]

- The input is in radians, not degrees.

:::

:::note[Note]

- At angle `0`, `cos` returns `1`. At a quarter turn (`math.pi / 2` radians), the exact cosine is `0`.

:::

### tan()

**Use case:** Find the tangent of each angle. It is the ratio of `sin` to `cos`.

`tan` takes each element as an angle in radians and returns its tangent.

```text
t:tan() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0 })
print(table.concat(t:tan():to_table(), " ")) -- 0
```

:::warning[Gotchas]

- The tangent grows without limit near a quarter turn (`math.pi / 2`). Avoid angles close to that point when you need stable numbers.
- The input is in radians.

:::

### asin()

**Use case:** Find the angle whose sine is a given value. This is the inverse of `sin`.

`asin` returns each angle in radians. The input must be between `-1` and `1`, because no angle has a sine outside that range.

```text
t:asin() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 1 })
local out = t:asin()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 0 1.5708
```

:::warning[Gotchas]

- The result is in radians. Use `rad2deg()` to turn it into degrees.
- Values outside `[-1, 1]` do not have a real answer and give NaN ("not a number").

:::

### acos()

**Use case:** Find the angle whose cosine is a given value. This is the inverse of `cos`.

`acos` returns each angle in radians. The input must be between `-1` and `1`.

```text
t:acos() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 0 })
local out = t:acos()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 0 1.5708
```

:::warning[Gotcha]

- Values outside `[-1, 1]` give NaN.

:::

:::note[Note]

- `acos(1)` is `0` radians. `acos(0)` is a quarter turn, `math.pi / 2` radians.

:::

### atan()

**Use case:** Find the angle whose tangent is a given value. This is the inverse of `tan`.

`atan` accepts any number and returns the angle in radians in the range `-math.pi / 2` to `math.pi / 2`.

```text
t:atan() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 1 })
local out = t:atan()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 0 0.7854
```

:::warning[Gotcha]

- `atan` returns a value between `-math.pi / 2` and `math.pi / 2`. To get the full circle, use `atan2`.

:::

:::note[Note]

- `atan(1)` is `math.pi / 4` radians, which is `45` degrees.

:::

### atan2(other)

**Use case:** Find the angle of a point from its two coordinates. Use this instead of `atan` when the signs of both numbers matter.

`atan2` treats the tensor as the `y` coordinate and `other` as the `x` coordinate. It returns the angle in radians in the range `-math.pi` to `math.pi`. `other` can be a tensor or a number.

```text
t:atan2(other: Tensor | number) -> Tensor
```

```lua
local y = LewaTorch.tensor({ 1, 1 })
local x = LewaTorch.tensor({ 1, -1 })
local out = y:atan2(x)
print(string.format("%.4f %.4f", out:to_table()[1], out:to_table()[2])) -- 0.7854 2.3562
```

:::warning[Gotchas]

- The receiver is the `y` value and the argument is the `x` value. Swap them and you get a different angle.
- The result is in radians. Use `rad2deg()` to turn it into degrees.

:::

### sinc()

**Use case:** Handle a wave shape that is safe to divide at zero. The normalized sinc function appears in signal processing.

`sinc` returns `sin(pi * x) / (pi * x)`, with the special rule `sinc(0) = 1`. The input is treated as multiples of `pi`. In exact math, `sinc` is `0` at every nonzero whole number.

```text
t:sinc() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0.5 })
local out = t:sinc()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 1 0.6366
```

:::warning[Gotcha]

- This is the normalized sinc. It uses `pi * x`, not plain `x`.

:::

:::note[Note]

- `sinc(0)` returns `1` by definition, so you can pass zero without dividing by zero.

:::

### sinh()

**Use case:** Compute the hyperbolic sine. Hyperbolic functions are built from the exponential function `exp` and describe curves that grow quickly.

`sinh(x)` is `(exp(x) - exp(-x)) / 2`.

```text
t:sinh() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 1 })
local out = t:sinh()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 0 1.1752
```

:::warning[Gotcha]

- Large values grow fast. Watch for infinity when the input is very large.

:::

### cosh()

**Use case:** Compute the hyperbolic cosine. It describes a hanging chain shape and appears in probability math.

`cosh(x)` is `(exp(x) + exp(-x)) / 2`. `cosh(0)` is `1`, and the result is never negative.

```text
t:cosh() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 1 })
local out = t:cosh()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 1 1.5431
```

:::warning[Gotcha]

- Large values grow fast and can become infinity.

:::

:::note[Note]

- `cosh(x)` is always at least `1`.

:::

### tanh()

**Use case:** Squash any number into the range `-1` to `1`. It is a common choice for neural-network activation functions.

`tanh(x)` is `sinh(x) / cosh(x)`. Positive values move toward `1`, negative values move toward `-1`, and `tanh(0)` is `0`.

```text
t:tanh() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 1 })
local out = t:tanh()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 0 0.7616
```

:::note[Notes]

- The output stays between `-1` and `1` for every input.
- For very large positive or negative inputs, the output gets very close to `1` or `-1`.

:::

### asinh()

**Use case:** Undo `sinh`. Use it to find the value whose hyperbolic sine you know.

`asinh` returns the inverse hyperbolic sine of each element. It accepts any number.

```text
t:asinh() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 1 })
local out = t:asinh()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 0 0.8814
```

:::note[Note]

- `asinh(0)` is `0`. Unlike `acosh` and `atanh`, any input is valid.

:::

### acosh()

**Use case:** Undo `cosh`. Use it when you know a hyperbolic cosine value and need the original number.

`acosh` returns the inverse hyperbolic cosine. The input must be at least `1`, because `cosh` is never less than `1`.

```text
t:acosh() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2 })
local out = t:acosh()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 0 1.3170
```

:::warning[Gotcha]

- Inputs less than `1` give NaN.

:::

:::note[Note]

- `acosh(1)` is `0`.

:::

### atanh()

**Use case:** Undo `tanh`. Use it when you need the input that produced a `tanh` value.

`atanh` returns the inverse hyperbolic tangent. The input must be between `-1` and `1`, and the ends are not included.

```text
t:atanh() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 0.5 })
local out = t:atanh()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 0 0.5493
```

:::warning[Gotchas]

- Inputs outside `(-1, 1)` give NaN or infinity. In particular, `atanh(1)` gives infinity.
- Keep inputs strictly between `-1` and `1`.

:::

### deg2rad()

**Use case:** Convert an angle from degrees to radians before you call a trigonometric method.

`deg2rad` multiplies each element by `pi / 180`. A full turn of `360` degrees becomes `2 * pi` radians.

```text
t:deg2rad() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 90 })
local out = t:deg2rad()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 0 1.5708
```

:::warning[Gotcha]

- Do not convert twice. `90` degrees becomes `90 * pi / 180` radians, not `90 * pi`.

:::

:::note[Note]

- `math.pi` is available in Luau if you prefer to write radians directly.

:::

### rad2deg()

**Use case:** Convert a result in radians back to degrees so it is easier to read.

`rad2deg` multiplies each element by `180 / pi`. A quarter turn of `math.pi / 2` radians becomes `90` degrees.

```text
t:rad2deg() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 0, 1 })
local out = t:rad2deg()
print(out:to_table()[1], string.format("%.4f", out:to_table()[2])) -- 0 57.2958
```

:::note[Note]

- The result is a plain number of degrees. It does not add a degree symbol.

:::

## Rounding

Rounding methods move numbers to nearby whole numbers or nearest decimal places. Each method treats positive and negative numbers in its own way. Check the description before you pick one.

### floor()

**Use case:** Round each value down to the nearest whole number, toward negative infinity.

`floor` moves every value to the largest whole number that is less than or equal to it. So `1.5` becomes `1`, and `-1.5` becomes `-2`.

```text
t:floor() -> Tensor
```

```lua
local t = LewaTorch.tensor({ -1.5, 1.5 })
print(table.concat(t:floor():to_table(), " ")) -- -2 1
```

:::warning[Gotcha]

- `floor` moves negative values away from zero. `-1.5` becomes `-2`, not `-1`.

:::

### ceil()

**Use case:** Round each value up to the nearest whole number, toward positive infinity.

`ceil` moves every value to the smallest whole number that is greater than or equal to it. So `1.5` becomes `2`, and `-1.5` becomes `-1`.

```text
t:ceil() -> Tensor
```

```lua
local t = LewaTorch.tensor({ -1.5, 1.5 })
print(table.concat(t:ceil():to_table(), " ")) -- -1 2
```

:::warning[Gotcha]

- `ceil` moves negative values toward zero. `-1.5` becomes `-1`, not `-2`.

:::

### trunc()

**Use case:** Remove the fractional part of each value without rounding. It moves toward zero.

`trunc` drops everything after the decimal point. So `1.9` becomes `1`, and `-1.9` becomes `-1`.

```text
t:trunc() -> Tensor
```

```lua
local t = LewaTorch.tensor({ -1.5, 1.5 })
print(table.concat(t:trunc():to_table(), " ")) -- -1 1
```

:::warning[Gotcha]

- This is not the same as `floor` for negative values. `floor(-1.5)` is `-2`, and `trunc(-1.5)` is `-1`.

:::

### frac()

**Use case:** Keep only the fractional part of each value.

`frac(x)` is `x` minus its truncated whole part. The sign follows the input, so the fraction of `-1.5` is `-0.5` and the fraction of `1.5` is `0.5`.

```text
t:frac() -> Tensor
```

```lua
local t = LewaTorch.tensor({ -1.5, 1.5 })
print(table.concat(t:frac():to_table(), " ")) -- -0.5 0.5
```

:::warning[Gotcha]

- The result keeps the sign of the input. It is not always positive.

:::

:::note[Note]

- The result is always between `-1` and `1`, exclusive.

:::

### round(ndigits?, mode?)

**Use case:** Round values to the nearest whole number or to a chosen number of decimal places. Use it when you need a specific tie rule.

`round` rounds a floating-point tensor. By default, it rounds to `0` decimal places and breaks ties with the "half to even" rule. A **tie** is a value exactly halfway between two whole numbers, such as `2.5`. Half to even picks the even neighbor, so `2.5` becomes `2` and `1.5` becomes `2`.

```text
t:round(ndigits?: number, mode?: RoundMode) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1.5, 2.5 })
print(table.concat(t:round():to_table(), " ")) -- 2 2
```

Pass a `RoundMode` value as the second argument to change the tie rule:

```lua
local t = LewaTorch.tensor({ 1.5, 2.5 })
local halfUp = LewaTorch.Enums.RoundMode.HalfUp
print(table.concat(t:round(0, halfUp):to_table(), " ")) -- 2 3
```

The `RoundMode` values are:

| Mode | Rule at a tie | `2.5` becomes | `-2.5` becomes |
| --- | --- | --- | --- |
| `HalfToEven` | Pick the even neighbor. This is the default. | `2` | `-2` |
| `HalfToOdd` | Pick the odd neighbor. | `3` | `-3` |
| `HalfUp` | Move toward positive infinity. | `3` | `-2` |
| `HalfDown` | Move toward negative infinity. | `2` | `-3` |
| `HalfAwayFromZero` | Move away from zero. | `3` | `-3` |
| `HalfTowardZero` | Move toward zero. | `2` | `-2` |

`ndigits` sets how many decimal places to keep. A positive number keeps digits after the decimal point. A negative number rounds to the left of the decimal point, such as tens or hundreds:

```lua
local t = LewaTorch.tensor({ 123.6 })
print(table.concat(t:round(-1):to_table(), " ")) -- 120
```

:::warning[Gotchas]

- `round` works on floating-point tensors only. An integer or boolean tensor raises an error that starts with `round: expects a floating-point tensor`.
- `ndigits` must be a whole number. A fraction such as `1.5` raises an error.
- An unknown mode raises an error that lists the valid mode names.

:::

:::note[Note]

- `round` does not change the dtype. A `Float32` input gives a `Float32` output.

:::

## Limits and elementwise choices

These methods keep values inside a range, or pick one of two numbers at each position.

### clamp(min, max)

**Use case:** Keep every value inside a range. Values below `min` become `min`, and values above `max` become `max`.

`clamp` returns a new tensor. Both `min` and `max` must be numbers, and `min` must be less than or equal to `max`.

```text
t:clamp(min: number, max: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ -1, 0.5, 3 })
print(table.concat(t:clamp(0, 2):to_table(), " ")) -- 0 0.5 2
```

:::warning[Gotchas]

- Both bounds are required and must be numbers. To change only one side, use `clamp_` and pass `nil` for the other side.
- If `min` is greater than `max`, the call raises an error.

:::

### clamp_(min?, max?)

**Use case:** Limit values in an existing tensor without making a new one. This is useful for buffers that you reuse.

`clamp_` changes the tensor in place and returns the same tensor. You can omit `min` or `max`. A missing bound leaves that side unchanged.

```text
t:clamp_(min?: number, max?: number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ -1, 0.5, 3 })
t:clamp_(nil, 1)
print(table.concat(t:to_table(), " ")) -- -1 0.5 1
```

:::warning[Gotchas]

- The out-of-place `clamp` requires both bounds. This in-place form is the one that allows one bound.
- Do not use it on a tensor that records gradients. In-place changes raise during training. Use `clamp` instead.
- Like `clamp`, it raises an error when `min` is greater than `max`.

:::

:::note[Note]

- `nil` means "no limit on this side". `t:clamp_(nil, 1)` has no lower limit.

:::

### maximum(other)

**Use case:** Pick the larger of two values at each position. For example, keep the positive values of a result and turn negatives into a floor value.

`maximum` compares the tensor with `other` element by element and returns the larger value from each pair. `other` can be a tensor with a compatible shape or a single number.

```text
t:maximum(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 5, 3 })
local other = LewaTorch.tensor({ 4, 2, 3 })
print(table.concat(t:maximum(other):to_table(), " ")) -- 4 5 3
```

:::warning[Gotcha]

- If a value can be NaN, check it first with `isnan`. Do not rely on the result of a comparison with NaN.

:::

:::note[Notes]

- A single number works too: `t:maximum(2)` turns every value below `2` into `2`.
- Shapes broadcast with the same rules as `+`. See [Tensors](./tensors.md) for broadcasting.
- Mixed dtypes are promoted to a common dtype before the comparison.

:::

### minimum(other)

**Use case:** Pick the smaller of two values at each position. For example, cap a result at a ceiling value.

`minimum` compares the tensor with `other` element by element and returns the smaller value from each pair. `other` can be a tensor with a compatible shape or a single number.

```text
t:minimum(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 5, 3 })
local other = LewaTorch.tensor({ 4, 2, 3 })
print(table.concat(t:minimum(other):to_table(), " ")) -- 1 2 3
```

:::warning[Gotchas]

- `minimum` picks the smaller value, and `minimum` with a number is not the same as `clamp` with one bound. `clamp` also needs a lower bound.
- If a value can be NaN, check it first with `isnan`.

:::

:::note[Note]

- A single number works too: `t:minimum(2)` turns every value above `2` into `2`.

:::

## Special arithmetic helpers

These methods cover signed zeros, vector lengths, stable sums, remainders, and powers of two.

### copysign(other)

**Use case:** Give a value the sign of another value. For example, apply the direction of a force to a speed.

`copysign` keeps the size of each value in the tensor, but takes the sign from `other`. `other` can be a tensor or a number.

```text
t:copysign(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 3, -4 })
local other = LewaTorch.tensor({ -1, 1 })
print(table.concat(t:copysign(other):to_table(), " ")) -- -3 4
```

:::warning[Gotcha]

- The sign of `other` matters, including negative zero. `-0` counts as a negative sign.

:::

:::note[Note]

- The result is always positive or negative `abs(self)`. It never changes the size unless the sign flips it.

:::

### hypot(other)

**Use case:** Find the length of a 2-D vector from its two parts. It avoids overflow when the parts are very large.

`hypot(a, b)` returns `sqrt(a * a + b * b)`. `other` can be a tensor or a number.

```text
t:hypot(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 3, 5 })
local other = LewaTorch.tensor({ 4, 12 })
print(table.concat(t:hypot(other):to_table(), " ")) -- 5 13
```

:::note[Notes]

- `hypot(3, 4)` is `5`, the length of the 3-4-5 right triangle.
- Shapes broadcast like `+`. A scalar works: `t:hypot(4)` pairs every element with `4`.

:::

### logaddexp(other)

**Use case:** Add two numbers that are stored as logarithms, without overflow. Use it when you work with log probabilities.

`logaddexp(a, b)` returns `log(exp(a) + exp(b))`. It computes the result in a stable way, so large inputs do not overflow to infinity.

```text
t:logaddexp(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1000 })
local other = LewaTorch.tensor({ 1000 })
local out = t:logaddexp(other)
print(string.format("%.4f", out:to_table()[1])) -- 1000.6931
```

:::note[Notes]

- `logaddexp(1000, 1000)` is `1000 + log(2)`. A plain `exp(1000)` would overflow.
- `other` can be a tensor or a number. Shapes broadcast.

:::

### fmod(other)

**Use case:** Find the remainder after division with the sign of the first number (the dividend). This is the remainder style used by many programming languages.

`fmod(a, b)` returns `a - b * trunc(a / b)`. The result keeps the sign of `a`.

```text
t:fmod(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ -5, 5 })
local other = LewaTorch.tensor({ 3, 3 })
print(table.concat(t:fmod(other):to_table(), " ")) -- -2 2
```

:::tip[Tip]

- Use `remainder` if you want the sign of the divisor instead.

:::

:::warning[Gotchas]

- `fmod(-5, 3)` is `-2`. The result has the sign of the dividend `-5`.
- A zero divisor gives NaN.

:::

### remainder(other)

**Use case:** Find the remainder after division with the sign of the second number (the divisor). This matches the common math convention for remainders.

`remainder(a, b)` returns `a - b * floor(a / b)`. The result keeps the sign of `b`.

```text
t:remainder(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ -5, 5 })
local other = LewaTorch.tensor({ 3, 3 })
print(table.concat(t:remainder(other):to_table(), " ")) -- 1 2
```

:::tip[Tip]

- Use `fmod` if you want the sign of the dividend instead.

:::

:::warning[Gotchas]

- `remainder(-5, 3)` is `1`. The result has the sign of the divisor `3`.
- A zero divisor gives NaN.

:::

### heaviside(values)

**Use case:** Make a step function. It turns negative values into `0`, positive values into `1`, and gives you a choice at exactly zero.

`heaviside` returns `0` for negative values and `1` for positive values. At exactly `0`, it returns `values`. `values` is required and can be a number or a tensor.

```text
t:heaviside(values: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ -2, 0, 3 })
print(table.concat(t:heaviside(0.5):to_table(), " ")) -- 0 0.5 1
```

:::tip[Tip]

- A tensor for `values` broadcasts to the shape of `t`. Use different values to control the point at zero.

:::

:::warning[Gotcha]

- `values` has no default. You must pass it, even if you use the usual value `0`.

:::

### ldexp(other)

**Use case:** Scale a number by a power of two. It is the inverse of taking the exponent of a floating-point number.

`ldexp(a, e)` returns `a * 2 ^ e`. The exponent `e` comes from `other` and is rounded to the nearest whole number before use.

```text
t:ldexp(other: Tensor | number) -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2 })
print(table.concat(t:ldexp(3):to_table(), " ")) -- 8 16
```

:::warning[Gotchas]

- The exponent is rounded to the nearest whole number with a half-up rule. Use whole numbers for predictable results.
- Very large exponents give infinity, and very small exponents give `0`.

:::

:::note[Note]

- `ldexp(x, 3)` multiplies by `8`, and `ldexp(x, -1)` divides by `2`.

:::

## Combine the methods

The examples on this page use one method at a time. Now that you know each method, you can chain them.

### Convert degrees to radians and take the sine

```lua
local degrees = LewaTorch.tensor({ 0, 30, 90 })
local radians = degrees:deg2rad()
local values = radians:sin()
for i = 1, values.numel do
    print(string.format("%.4f", values:to_table()[i])) -- 0.0000, 0.5000, 1.0000
end
```

### Clamp values and round to whole numbers

```lua
local x = LewaTorch.tensor({ -3.2, 1.7, 7.8 })
local limited = x:clamp(-1, 5)
local rounded = limited:round()
print(table.concat(rounded:to_table(), " ")) -- -1 2 5
```

### Compare fmod and remainder

```lua
local a = LewaTorch.tensor({ -5, 5, -4, 4 })
local b = LewaTorch.tensor({ 3, 3, 3, 3 })
print(table.concat(a:fmod(b):to_table(), " "))      -- -2 2 -1 1
print(table.concat(a:remainder(b):to_table(), " ")) -- 1 2 2 1
```

### Get an angle in degrees from two coordinates

```lua
local y = LewaTorch.tensor({ 1 })
local x = LewaTorch.tensor({ 1 })
local radians = y:atan2(x)
local degrees = radians:rad2deg()
print(string.format("%.1f", degrees:to_table()[1])) -- 45.0
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| The sine result is not what you expect | The angle is in degrees, but `sin` expects radians. | Call `deg2rad()` on the angles first. |
| `clamp` raises an error about `min` and `max` | One bound is missing, or `min` is greater than `max`. | Pass two numbers with `min <= max`. Use `clamp_(nil, high)` or `clamp_(low, nil)` for one side. |
| `round` raises `round: expects a floating-point tensor` | The input has an integer or boolean dtype. | Use a floating-point tensor, such as the default from `LewaTorch.tensor({ ... })`. |
| `round(2.5)` gives `2`, not `3` | The default tie rule is half to even. | Pass a `RoundMode`, such as `LewaTorch.Enums.RoundMode.HalfUp`. |
| `fmod(-5, 3)` and `remainder(-5, 3)` give different signs | `fmod` keeps the sign of the dividend, and `remainder` keeps the sign of the divisor. | Pick the one that matches your rule. |
| `atan2` returns an angle in the wrong quadrant | The receiver was treated as `x` and the argument as `y` by mistake. | Call `y:atan2(x)`: the receiver is `y`. |
| `asin(2)` returns NaN | `asin` and `acos` accept only values from `-1` to `1`. | Limit the input first with `clamp(-1, 1)` before you call `asin` or `acos`. |
| `atanh(1)` returns infinity | `atanh` accepts only values strictly between `-1` and `1`. | Clamp to a value inside the range, such as `clamp(-0.999, 0.999)`. |
| A trig method on an integer tensor loses fractions | Integer tensors store only whole numbers. | Create the input as a floating-point tensor. |

## Next steps

- [Tensors](./tensors.md): tensor creation, shapes, dtypes, and fields.
- [Basic math methods](./tensors-math-basic.md): addition, multiplication, powers, exponentials, and logarithms.
- [Reductions](./tensors-reductions.md): sums, means, maximums, and other ways to reduce a tensor.
