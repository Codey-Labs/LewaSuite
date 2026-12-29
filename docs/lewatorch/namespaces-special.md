---
description: "Use every LewaTorch special function: error functions, gamma functions, Bessel functions, and each related function with its own example and tips."
---

# Special Functions

`LewaTorch.special` holds math functions that come from probability, statistics, and physics. Many formulas in those areas use one of these functions by name. You do not need to memorize them. Find the function the formula asks for, read its subsection, and call it.

:::info[Script setup]

Every example on this page assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

These rules hold for most functions in this page:

- The input is a `Tensor`, not a plain number. Wrap a number first: `LewaTorch.tensor({ 1 })`.
- The result is a new `Tensor` with the same shape as the input.
- The result keeps the input dtype. Use a floating-point tensor (the default `Float32` or `Float64`) for results with decimals. An integer tensor keeps its integer dtype and drops the decimal part.
- Most functions record gradients, so they work inside autograd graphs. `betainc` does not support gradients.
- Many functions also have a root alias, for example `LewaTorch.erf(x)`. Each subsection says when a root alias exists.

## Error and normal functions

These functions come from the bell curve (the normal distribution) and from the error function. They are common in statistics and in loss functions.

### erf(x)

**Use case:** Compute the error function, which measures the probability area under the bell curve from `0` to `x`.

`erf(x)` returns a number between `-1` and `1`. `erf(0)` is `0`, and large positive inputs approach `1`. The library uses the Abramowitz-Stegun 7.1.26 approximation (error below `1.5e-7`).

```text
LewaTorch.special.erf(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.erf(x)
print(string.format("%.4f", y:item())) -- 0.8427
```

:::tip[Tip]

- Work in `Float32` or `Float64`. Results with decimals need a floating-point dtype.

:::

:::note[Notes]

- Root alias: `LewaTorch.erf(x)`.
- For very large positive values (`x >= 6`), the function returns `1`. For very large negative values, it returns `-1`.

:::

### erfc(x)

**Use case:** Compute the complementary error function `1 - erf(x)`, which is more accurate than `1 - erf(x)` for large positive `x`.

`erfc(x)` returns values between `0` and `2`. Use it when you need the tail probability of a normal distribution.

```text
LewaTorch.special.erfc(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.erfc(x)
print(string.format("%.4f", y:item())) -- 0.1573
```

:::note[Notes]

- Root alias: `LewaTorch.erfc(x)`.
- For large positive `x`, the function uses an asymptotic tail formula to avoid cancellation.

:::

### erfinv(x)

**Use case:** Compute the inverse error function. Given a value `y` in `[-1, 1]`, it returns the `x` such that `erf(x) = y`.

Use it when you need to convert a probability into a value on the number line, such as for the inverse normal CDF.

```text
LewaTorch.special.erfinv(x: Tensor) -> Tensor
```

```lua
local y = LewaTorch.tensor({ 0.5 })
local x = LewaTorch.special.erfinv(y)
print(string.format("%.4f", x:item())) -- 0.4769
```

:::warning[Gotcha]

- The input must be in `[-1, 1]`. Other values raise an error.

:::

:::note[Notes]

- Root alias: `LewaTorch.erfinv(x)`.
- `erfinv(1)` returns positive infinity, and `erfinv(-1)` returns negative infinity.

:::

### ndtr(x)

**Use case:** Compute the cumulative distribution function (CDF) of the standard normal distribution, which is the probability that a standard normal value is at most `x`.

`ndtr(x)` returns a value between `0` and `1`. `ndtr(0)` is `0.5`, and `ndtr(1)` is about `0.8413`.

```text
LewaTorch.special.ndtr(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local p = LewaTorch.special.ndtr(x)
print(string.format("%.4f", p:item())) -- 0.8413
```

:::tip[Tip]

- Use `ndtr` when you need a probability. Use `ndtri` when you go the other way.

:::

:::note[Note]

- Root alias: `LewaTorch.ndtr(x)`.

:::

### ndtri(p)

**Use case:** Compute the inverse of `ndtr`. Given a probability `p`, return the standard normal value whose CDF is `p`.

This is also called the normal quantile function. For example, `ndtri(0.975)` is about `1.96`, the value used in a 95% confidence interval.

```text
LewaTorch.special.ndtri(p: Tensor) -> Tensor
```

```lua
local p = LewaTorch.tensor({ 0.975 })
local x = LewaTorch.special.ndtri(p)
print(string.format("%.2f", x:item())) -- 1.96
```

:::warning[Gotcha]

- A value outside `[0, 1]` or `NaN` returns `NaN`.

:::

:::note[Notes]

- Root alias: `LewaTorch.ndtri(p)`.
- `ndtri(0)` returns negative infinity, and `ndtri(1)` returns positive infinity.

:::

### erfcx(x)

**Use case:** Compute the scaled complementary error function `exp(x^2) * erfc(x)`, which stays finite when `x` is large and positive.

`erfc(x)` becomes tiny for large `x`, so a formula that multiplies it by a large exponential needs a stable scaled form.

```text
LewaTorch.special.erfcx(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.erfcx(x)
print(string.format("%.4f", y:item())) -- 0.4276
```

:::note[Notes]

- Root alias: `LewaTorch.erfcx(x)`.
- `erfcx(0)` is `1`.

:::

### log_ndtr(x)

**Use case:** Compute the logarithm of the standard normal CDF. Use it when the probability is so small that its log is more useful than the probability itself.

`log_ndtr(x)` equals `log(ndtr(x))`. For negative `x`, the result can be a large negative number without underflow.

```text
LewaTorch.special.log_ndtr(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
local y = LewaTorch.special.log_ndtr(x)
print(string.format("%.4f", y:item())) -- -0.6931
```

:::warning[Gotcha]

- For very negative `x`, the probability rounds to `0`, and this function returns negative infinity.

:::

:::note[Note]

- Root alias: `LewaTorch.log_ndtr(x)`.

:::

## Gamma and related functions

The gamma function extends factorials to real numbers. For a whole number `n`, `Gamma(n) = (n - 1)!`. The functions here are common in probability distributions.

### lgamma(x)

**Use case:** Compute the natural logarithm of the absolute value of the gamma function, `log(|Gamma(x)|)`.

Use `lgamma` instead of `log(Gamma(x))` when `Gamma(x)` would be too large to store.

```text
LewaTorch.special.lgamma(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 5 })
local y = LewaTorch.special.lgamma(x)
print(string.format("%.4f", y:item())) -- 3.1781
```

:::warning[Gotcha]

- Non-positive whole numbers (poles) raise an error.

:::

:::note[Notes]

- Root alias: `LewaTorch.lgamma(x)`.
- `gammaln` is another name for the same function.

:::

### gammaln(x)

**Use case:** Compute the log gamma function. This function is an alias of `lgamma`.

`gammaln(x)` returns the same values as `lgamma(x)`. The name matches code that uses `gammaln` for the log gamma function.

```text
LewaTorch.special.gammaln(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 3 })
local y = LewaTorch.special.gammaln(x)
print(string.format("%.4f", y:item())) -- 0.6931
```

:::note[Notes]

- Root alias: `LewaTorch.gammaln(x)`.
- `gammaln(3) = log(2!) = log(2)`.

:::

### digamma(x)

**Use case:** Compute the digamma function, which is the derivative of `lgamma`. Also called `psi`.

The digamma function is written `psi(x)` or `digamma(x)`. It appears in formulas for distributions such as the Dirichlet and Beta distributions.

```text
LewaTorch.special.digamma(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.digamma(x)
print(string.format("%.4f", y:item())) -- -0.5772
```

:::warning[Gotcha]

- Non-positive whole numbers raise an error.

:::

:::note[Notes]

- Root alias: `LewaTorch.digamma(x)`.
- `psi` is another name for the same function.

:::

### psi(x)

**Use case:** Compute the digamma function. This function is an alias of `digamma`.

`psi(x)` returns the same values as `digamma(x)`.

```text
LewaTorch.special.psi(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2 })
local y = LewaTorch.special.psi(x)
print(string.format("%.4f", y:item())) -- 0.4228
```

:::note[Notes]

- Root alias: `LewaTorch.psi(x)`.
- `psi(2) = 1 - 0.5772...`, so the value is about `0.4228`.

:::

### polygamma(n, x)

**Use case:** Compute the polygamma function of order `n`, which is the `n`-th derivative of the digamma function.

Order `0` is the digamma function itself. Order `1` is the trigamma function, and order `2` is the tetragamma function.

```text
LewaTorch.special.polygamma(n: number, x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.polygamma(1, x)
print(string.format("%.4f", y:item())) -- 1.6449
```

:::warning[Gotchas]

- `n` must be a non-negative whole number.
- For `n >= 1`, positive inputs are supported. Negative inputs raise an error, and non-positive whole numbers are poles.

:::

:::note[Note]

- Root alias: `LewaTorch.polygamma(n, x)`.

:::

### gammainc(a, x)

**Use case:** Compute the regularized lower incomplete gamma function `P(a, x)`. It returns a probability between `0` and `1`.

In probability, this is the CDF of a gamma distribution. `a` is the shape and `x` is the value.

```text
LewaTorch.special.gammainc(a: Tensor, x: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1 })
local x = LewaTorch.tensor({ 1 })
local p = LewaTorch.special.gammainc(a, x)
print(string.format("%.4f", p:item())) -- 0.6321
```

:::warning[Gotchas]

- Both arguments must be `Tensor` values.
- `a` must be greater than `0`, and `x` must be `0` or greater.

:::

:::note[Note]

- The two arguments broadcast to a common shape.

:::

### gammaincc(a, x)

**Use case:** Compute the regularized upper incomplete gamma function `Q(a, x)`. It equals `1 - gammainc(a, x)`.

In probability, this is the survival function of a gamma distribution.

```text
LewaTorch.special.gammaincc(a: Tensor, x: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1 })
local x = LewaTorch.tensor({ 1 })
local q = LewaTorch.special.gammaincc(a, x)
print(string.format("%.4f", q:item())) -- 0.3679
```

:::warning[Gotchas]

- Both arguments must be `Tensor` values.
- `a` must be greater than `0`, and `x` must be `0` or greater.

:::

### gammaincinv(a, p)

**Use case:** Compute the inverse of `gammainc` with respect to `x`. Given a probability `p`, return the `x` where the lower incomplete gamma equals `p`.

Use it to get a quantile of a gamma distribution.

```text
LewaTorch.special.gammaincinv(a: Tensor, p: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1 })
local p = LewaTorch.tensor({ 0.5 })
local x = LewaTorch.special.gammaincinv(a, p)
print(string.format("%.4f", x:item())) -- 0.6931
```

:::warning[Gotchas]

- Both arguments must be `Tensor` values.
- `a` must be greater than `0`. `p` must be in `[0, 1]`.

:::

:::note[Note]

- `p = 0` returns `0`, and `p = 1` returns positive infinity.

:::

### gammainccinv(a, q)

**Use case:** Compute the inverse of `gammaincc` with respect to `x`. Given a survival probability `q`, return the matching `x`.

```text
LewaTorch.special.gammainccinv(a: Tensor, q: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 1 })
local q = LewaTorch.tensor({ 0.5 })
local x = LewaTorch.special.gammainccinv(a, q)
print(string.format("%.4f", x:item())) -- 0.6931
```

:::warning[Gotchas]

- Both arguments must be `Tensor` values.
- `a` must be greater than `0`. `q` must be in `[0, 1]`.

:::

:::note[Note]

- `q = 0` returns positive infinity, and `q = 1` returns `0`.

:::

### multigammaln(a, d)

**Use case:** Compute the multivariate log gamma function, which is the log of the multivariate gamma distribution normalizer.

The result is the sum of `lgamma` values over `d` dimensions. Use it in formulas for the `MultivariateNormal` and `Dirichlet` distributions.

```text
LewaTorch.special.multigammaln(a: Tensor, d: number) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 2 })
local y = LewaTorch.special.multigammaln(a, 2)
print(string.format("%.4f", y:item())) -- -0.1208
```

:::warning[Gotchas]

- `d` must be a positive whole number (`1`, `2`, `3`, ...).
- `a` must be greater than `(d - 1) / 2`.

:::

:::note[Note]

- The result keeps the shape of `a`.

:::

## Beta function

### betainc(a, b, x)

**Use case:** Compute the regularized incomplete beta function. It returns a probability between `0` and `1`.

In probability, this is the CDF of a Beta distribution with shape parameters `a` and `b` at value `x`. For whole-number shapes it also describes binomial probabilities.

```text
LewaTorch.special.betainc(a: Tensor, b: Tensor, x: Tensor) -> Tensor
```

```lua
local a = LewaTorch.tensor({ 2 })
local b = LewaTorch.tensor({ 1 })
local x = LewaTorch.tensor({ 0.5 })
local p = LewaTorch.special.betainc(a, b, x)
print(string.format("%.4f", p:item())) -- 0.2500
```

:::warning[Gotchas]

- All three arguments must be `Tensor` values and must broadcast to a common shape.
- `a` and `b` must be greater than `0`. `x` must be in `[0, 1]`.
- `betainc` does not support autograd. A call with an input that requires gradients raises an error. Detach the input or call it inside `LewaTorch.with_no_grad`.

:::

## Bessel and Airy functions

These functions come from physics equations about waves and heat. `J` functions are Bessel functions of the first kind. `Y` functions are of the second kind. `I` and `K` functions are modified Bessel functions. You only need them if a formula names them.

### bessel_j0(x)

**Use case:** Compute the Bessel function of the first kind of order zero.

It is the standard `J0(x)` function. It equals `1` at `x = 0` and oscillates as `x` grows.

```text
LewaTorch.special.bessel_j0(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.bessel_j0(x)
print(string.format("%.4f", y:item())) -- 0.7652
```

:::warning[Gotcha]

- The derivative is computed numerically, so gradients are approximate.

:::

:::note[Note]

- This function uses a series for small inputs and an asymptotic formula for large inputs.

:::

### bessel_j1(x)

**Use case:** Compute the Bessel function of the first kind of order one.

It equals `0` at `x = 0` and oscillates as `x` grows.

```text
LewaTorch.special.bessel_j1(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.bessel_j1(x)
print(string.format("%.4f", y:item())) -- 0.4401
```

:::warning[Gotcha]

- The derivative is computed numerically, so gradients are approximate.

:::

### bessel_y0(x)

**Use case:** Compute the Bessel function of the second kind of order zero.

This function has a singularity at `x = 0`. It is defined only for positive inputs.

```text
LewaTorch.special.bessel_y0(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.bessel_y0(x)
print(string.format("%.4f", y:item())) -- 0.0883
```

:::warning[Gotchas]

- The input must be greater than `0`. Other values raise an error.
- The derivative is computed numerically, so gradients are approximate.

:::

### bessel_y1(x)

**Use case:** Compute the Bessel function of the second kind of order one.

This function is defined only for positive inputs and goes to negative infinity as `x` approaches `0`.

```text
LewaTorch.special.bessel_y1(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.bessel_y1(x)
print(string.format("%.4f", y:item())) -- -0.7812
```

:::warning[Gotchas]

- The input must be greater than `0`. Other values raise an error.
- The derivative is computed numerically, so gradients are approximate.

:::

### modified_bessel_i0(x)

**Use case:** Compute the modified Bessel function of the first kind of order zero, `I0(x)`.

`I0(x)` grows quickly as `x` grows. It equals `1` at `x = 0`.

```text
LewaTorch.special.modified_bessel_i0(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.modified_bessel_i0(x)
print(string.format("%.4f", y:item())) -- 1.2661
```

:::warning[Gotcha]

- For large inputs the result can overflow to infinity.

:::

:::note[Note]

- This function returns the same values as `special.i0`.

:::

### modified_bessel_i1(x)

**Use case:** Compute the modified Bessel function of the first kind of order one, `I1(x)`.

`I1(x)` equals `0` at `x = 0` and keeps the sign of `x`.

```text
LewaTorch.special.modified_bessel_i1(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.modified_bessel_i1(x)
print(string.format("%.4f", y:item())) -- 0.5652
```

:::warning[Gotcha]

- For large inputs the result can overflow to infinity.

:::

:::note[Note]

- This function returns the same values as `special.i1`.

:::

### modified_bessel_k0(x)

**Use case:** Compute the modified Bessel function of the second kind of order zero, `K0(x)`.

`K0(x)` is defined only for positive inputs and grows as `x` approaches `0`.

```text
LewaTorch.special.modified_bessel_k0(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.modified_bessel_k0(x)
print(string.format("%.4f", y:item())) -- 0.4210
```

:::warning[Gotchas]

- The input must be greater than `0`. Other values raise an error.
- The derivative is computed numerically, so gradients are approximate.

:::

### modified_bessel_k1(x)

**Use case:** Compute the modified Bessel function of the second kind of order one, `K1(x)`.

`K1(x)` is defined only for positive inputs.

```text
LewaTorch.special.modified_bessel_k1(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.modified_bessel_k1(x)
print(string.format("%.4f", y:item())) -- 0.6019
```

:::warning[Gotchas]

- The input must be greater than `0`. Other values raise an error.
- The derivative is computed numerically, so gradients are approximate.

:::

### scaled_modified_bessel_k0(x)

**Use case:** Compute the exponentially scaled modified Bessel function of the second kind of order zero, `exp(x) * K0(x)`.

`K0(x)` becomes very small for large `x`. The scaled form stays in a normal range.

```text
LewaTorch.special.scaled_modified_bessel_k0(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.scaled_modified_bessel_k0(x)
print(string.format("%.4f", y:item())) -- 1.1445
```

:::warning[Gotchas]

- The scaling factor is `exp(x)`, so this is not the same value as `K0(x)`.
- The input must be greater than `0`.

:::

### scaled_modified_bessel_k1(x)

**Use case:** Compute the exponentially scaled modified Bessel function of the second kind of order one, `exp(x) * K1(x)`.

```text
LewaTorch.special.scaled_modified_bessel_k1(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.scaled_modified_bessel_k1(x)
print(string.format("%.4f", y:item())) -- 1.6362
```

:::warning[Gotchas]

- The scaling factor is `exp(x)`, so this is not the same value as `K1(x)`.
- The input must be greater than `0`.

:::

### spherical_bessel_j0(x)

**Use case:** Compute the spherical Bessel function of the first kind of order zero, `sin(x) / x`.

It equals `1` at `x = 0`.

```text
LewaTorch.special.spherical_bessel_j0(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.spherical_bessel_j0(x)
print(string.format("%.4f", y:item())) -- 0.8415
```

:::warning[Gotcha]

- The derivative is computed numerically, so gradients are approximate.

:::

:::note[Note]

- At `x = 0` the function returns `1` and does not divide by zero.

:::

### airy_ai(x)

**Use case:** Compute the Airy function `Ai(x)`, which appears in optics and quantum physics.

The function oscillates for negative `x` and decays for positive `x`. `Ai(0)` is about `0.3550`.

```text
LewaTorch.special.airy_ai(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
local y = LewaTorch.special.airy_ai(x)
print(string.format("%.4f", y:item())) -- 0.3550
```

:::warning[Gotcha]

- The derivative is computed numerically, so gradients are approximate.

:::

:::note[Note]

- The library uses a power series up to `|x| <= 10` and asymptotic formulas beyond that range.

:::

## Other special functions

### i0(x)

**Use case:** Compute the modified Bessel function of the first kind of order zero, `I0(x)`.

This is the short name for `modified_bessel_i0`.

```text
LewaTorch.special.i0(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.i0(x)
print(string.format("%.4f", y:item())) -- 1.2661
```

:::note[Notes]

- Root alias: `LewaTorch.i0(x)`.
- `i0(0)` is `1`.

:::

### i1(x)

**Use case:** Compute the modified Bessel function of the first kind of order one, `I1(x)`.

This is the short name for `modified_bessel_i1`.

```text
LewaTorch.special.i1(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.i1(x)
print(string.format("%.4f", y:item())) -- 0.5652
```

:::note[Notes]

- Root alias: `LewaTorch.i1(x)`.
- `i1(0)` is `0`.

:::

### i0e(x)

**Use case:** Compute the exponentially scaled modified Bessel function `exp(-|x|) * I0(x)`.

The scaling keeps the value finite for large `x`, because `I0(x)` grows like `exp(x)`.

```text
LewaTorch.special.i0e(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.i0e(x)
print(string.format("%.4f", y:item())) -- 0.4658
```

:::warning[Gotcha]

- The derivative is computed numerically, so gradients are approximate.

:::

:::note[Note]

- `i0e(0)` is `1`.

:::

### i1e(x)

**Use case:** Compute the exponentially scaled modified Bessel function `exp(-|x|) * I1(x)`.

```text
LewaTorch.special.i1e(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.i1e(x)
print(string.format("%.4f", y:item())) -- 0.2079
```

:::warning[Gotcha]

- The derivative is computed numerically, so gradients are approximate.

:::

:::note[Note]

- `i1e(0)` is `0`.

:::

### sinc(x)

**Use case:** Compute the normalized sinc function `sin(pi * x) / (pi * x)`.

This form is common in signal processing. It equals `1` at `x = 0` and `0` at every non-zero whole number.

```text
LewaTorch.special.sinc(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0.5 })
local y = LewaTorch.special.sinc(x)
print(string.format("%.4f", y:item())) -- 0.6366
```

:::warning[Gotcha]

- This is the normalized sinc with `pi`. It is not `sin(x) / x`.

:::

:::note[Notes]

- Root alias: `LewaTorch.sinc(x)`.
- The function handles `x = 0` without dividing by zero.

:::

### logit(x, eps?)

**Use case:** Compute the inverse of the sigmoid function, `log(x / (1 - x))`. Use it to turn a probability into an unbounded number.

This is the opposite of `expit`. Options for `eps` clamp the input first so that the result stays finite.

```text
LewaTorch.special.logit(x: Tensor, eps: number?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0.25 })
local y = LewaTorch.special.logit(x)
print(string.format("%.4f", y:item())) -- -1.0986
```

:::note[Notes]

- Root alias: `LewaTorch.logit(x, eps?)`.
- When you pass `eps > 0`, the input is clamped to `[eps, 1 - eps]` before the formula runs.
- `x <= 0` returns negative infinity, and `x >= 1` returns positive infinity (when `eps` is not set).

:::

### expit(x)

**Use case:** Compute the logistic sigmoid, `1 / (1 + exp(-x))`. Use it to turn any number into a probability between `0` and `1`.

This is the inverse of `logit`. It is the same math as `sigmoid`.

```text
LewaTorch.special.expit(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2 })
local p = LewaTorch.special.expit(x)
print(string.format("%.4f", p:item())) -- 0.8808
```

:::note[Notes]

- Root alias: `LewaTorch.expit(x)`.
- `expit(0)` is `0.5`.
- The function uses separate formulas for positive and negative inputs to avoid overflow.

:::

### xlogy(x, y)

**Use case:** Compute `x * log(y)` and return `0` when `x` is `0`. This is common in cross-entropy loss, where `0 * log(0)` should count as `0`.

```text
LewaTorch.special.xlogy(x: Tensor, y: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2 })
local y = LewaTorch.tensor({ 0.5 })
local out = LewaTorch.special.xlogy(x, y)
print(string.format("%.4f", out:item())) -- -1.3863
```

:::warning[Gotchas]

- `x` must be a `Tensor`. `y` can be a `Tensor` or a plain number.
- When `x ~= 0`, `y` must be greater than `0`, or the function raises an error.

:::

:::note[Notes]

- Root alias: `LewaTorch.xlogy(x, y)`.
- When `x == 0`, the result is `0` even if `y = 0`.

:::

### xlog1py(x, y)

**Use case:** Compute `x * log(1 + y)` and return `0` when `x` is `0`. This avoids precision loss when `y` is close to zero.

It is the `xlogy` form of `log1p`.

```text
LewaTorch.special.xlog1py(x: Tensor, y: Tensor | number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2 })
local y = LewaTorch.tensor({ 0.5 })
local out = LewaTorch.special.xlog1py(x, y)
print(string.format("%.4f", out:item())) -- 0.8109
```

:::warning[Gotchas]

- `x` must be a `Tensor`. `y` can be a `Tensor` or a plain number.
- When `x ~= 0`, `y` must be greater than `-1`, or the function raises an error.

:::

:::note[Note]

- Root alias: `LewaTorch.xlog1py(x, y)`.

:::

### entr(x)

**Use case:** Compute the entropy contribution `-x * log(x)` for a probability `x`. It is used in information theory and KL divergence formulas.

The function returns `0` at `x = 0`. For negative `x`, it returns negative infinity.

```text
LewaTorch.special.entr(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0.5 })
local y = LewaTorch.special.entr(x)
print(string.format("%.4f", y:item())) -- 0.3466
```

:::tip[Tip]

- Pass probabilities, not logits.

:::

:::note[Notes]

- Root alias: `LewaTorch.entr(x)`.
- `entr(0)` is `0`. Negative inputs return negative infinity.

:::

### softplus(x, beta?, threshold?)

**Use case:** Compute the smooth version of ReLU, `log(1 + exp(beta * x)) / beta`. Use it where a positive output is needed and a smooth curve is better than `relu`.

The default `beta` is `1`, which gives `log(1 + exp(x))`. The default `threshold` is `20`. When `beta * x > threshold`, the function returns `x` to avoid overflow.

```text
LewaTorch.special.softplus(x: Tensor, beta: number?, threshold: number?) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 0 })
local y = LewaTorch.special.softplus(x)
print(string.format("%.4f", y:item())) -- 0.6931
```

:::warning[Gotchas]

- `beta` must not be `0`.
- For large values above the threshold, the output is `x` and not the exact softplus value.

:::

### zeta(s)

**Use case:** Compute the Riemann zeta function for a real number `s > 1`.

It is used in probability formulas and in number theory. `zeta(2)` is about `1.6449`.

```text
LewaTorch.special.zeta(s: Tensor) -> Tensor
```

```lua
local s = LewaTorch.tensor({ 2 })
local y = LewaTorch.special.zeta(s)
print(string.format("%.4f", y:item())) -- 1.6449
```

:::warning[Gotcha]

- Only real inputs greater than `1` are supported. Other inputs raise an error.

:::

:::note[Note]

- Root alias: `LewaTorch.zeta(s)`.

:::

### log1p(x)

**Use case:** Compute `log(1 + x)` accurately when `x` is close to zero.

It is the special-namespace form of the tensor method `log1p`. It works through the tensor method and keeps gradients.

```text
LewaTorch.special.log1p(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.log1p(x)
print(string.format("%.4f", y:item())) -- 0.6931
```

:::warning[Gotcha]

- The input must be greater than `-1`.

:::

:::note[Note]

- The root table has its own `LewaTorch.log1p` helper. See [Root math helpers](./namespaces-root-math.md).

:::

### expm1(x)

**Use case:** Compute `exp(x) - 1`. Use it when you want the change from `exp` without the `+1` offset.

The result is `0` at `x = 0`, and it keeps the sign of `x`.

```text
LewaTorch.special.expm1(x: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1 })
local y = LewaTorch.special.expm1(x)
print(string.format("%.4f", y:item())) -- 1.7183
```

:::warning[Gotcha]

- This function computes `math.exp(x) - 1` directly. For `x` very close to zero, that subtraction can lose precision.

:::

:::note[Note]

- The root table has its own `LewaTorch.expm1` helper. See [Root math helpers](./namespaces-root-math.md).

:::

## Combine the methods

These recipes mix special functions with basic tensor creation and display helpers. They show typical uses.

### Normal probability from a z-score

`ndtr` turns a standard normal value into a probability. `erfc` can do the same job from the other side.

```lua
local z = LewaTorch.tensor({ 1.96 })
local upperTail = LewaTorch.special.ndtr(LewaTorch.special.neg(z))
print(string.format("%.4f", upperTail:item())) -- 0.0250
```

### Softmax with log-sum-exp and entr

Entropy of a small probability table uses `entr` on each probability.

```lua
local p = LewaTorch.tensor({ 0.25, 0.75 })
local terms = LewaTorch.special.entr(p)
print(string.format("%.4f", terms:sum():item())) -- 0.5623
```

### Log likelihood of a normal distribution

A normal log density needs `log_ndtr` only for the tail, but the standard density uses `lgamma` through the normalizer for the gamma family. For the bell curve itself, combine `log` with arithmetic.

```lua
local x = LewaTorch.tensor({ 0 })
local density = LewaTorch.exp(LewaTorch.special.log_ndtr(x))
print(string.format("%.4f", density:item())) -- 0.5000
```

### Gamma distribution CDF and quantile

`gammainc` gives a CDF value. `gammaincinv` goes back to the value.

```lua
local a = LewaTorch.tensor({ 2 })
local x = LewaTorch.tensor({ 1 })
local p = LewaTorch.special.gammainc(a, x)
local back = LewaTorch.special.gammaincinv(a, p)
print(string.format("%.4f", back:item())) -- 1.0000
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `expected a Tensor` | A plain number was passed where a `Tensor` is required. | Wrap it: `LewaTorch.tensor({ 1 })`. |
| A decimal result is rounded | The input tensor has an integer dtype. | Create the input with the default `Float32` or with `Float64`. |
| `special.betainc: backward is not implemented...` | `betainc` was called on a tensor that requires gradients. | Detach the input or call it under `LewaTorch.with_no_grad`. |
| `special.zeta` error | `s` is `<= 1` or not a real number. | Pass values greater than `1`. |
| `special.bessel_y0` or `special.modified_bessel_k0` error | The input is not greater than `0`. | Pass positive inputs only. |
| `special.multigammaln` error | `d` is not a positive whole number, or `a` is too small. | Use a positive whole `d` and `a > (d - 1) / 2`. |

## Next steps

- [Namespaces hub](./namespaces.md): what each helper namespace is for.
- [FFT and signal](./namespaces-fft-signal.md): Fourier transforms, windows, and STFT.
- [Linear algebra namespace](./namespaces-linalg.md): matrix decompositions and solves.
- [Reference](./reference.md): the complete namespace function list.
