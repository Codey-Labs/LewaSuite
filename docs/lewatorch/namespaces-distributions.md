---
description: "Use LewaTorch probability distributions, constraints, and transforms: one subsection for each distribution, method, constraint, and transform, with plain-language examples."
---

# Probability Distributions, Constraints, and Transforms

This page covers three related helper tables:

| Table | What it holds |
| --- | --- |
| `LewaTorch.distributions` | Objects that describe a random result, such as the height of a person or the roll of a die. |
| `LewaTorch.constraints` | Objects that answer one yes/no question: "Is this value allowed?" |
| `LewaTorch.transforms` | Reversible math functions that move values from one range to another. |

You do not need to know probability theory before reading this page. Every term is explained in plain words.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Start here: plain words for probability

**Distribution.** A distribution is a rule that says how likely each value is. For example, a fair coin has two outcomes: heads and tails. Each has probability `0.5`. The `Bernoulli` distribution with `probs = 0.5` describes that coin.

A distribution object does not hold one fixed result. It holds the settings of the rule, called **parameters**. You call a method on it to get a sample, a probability, or a summary number.

**Sample.** A sample is one random result drawn from the rule. `d:sample()` draws one result. `d:sample({ 4 })` draws four results and returns them in a tensor with shape `{4}`.

Most distributions accept a number or a `Tensor` for each parameter. If a parameter is a tensor with shape `{3}`, the distribution describes three independent rules at the same time. The shape `{3}` is the **batch shape**. One result from one rule is the **event shape**. For a normal distribution the event shape is empty `{}`, because one result is one number. For a `Dirichlet` with three categories the event shape is `{3}`, because one result is a list of three numbers.

**Probability and log probability.** The probability of a value is a number from `0` to `1`. Many probabilities are very small, so LewaTorch also reports the natural logarithm of the probability, called the **log probability**. Adding log probabilities is easier and more stable than multiplying tiny probabilities. `d:log_prob(value)` returns a tensor.

**Mean, variance, and standard deviation.** The mean is the average value you expect over many samples. The **variance** says how spread out the samples are: a small variance means the values stay near the mean. The **standard deviation** is the square root of the variance, so it has the same units as the values. `d:mean()`, `d:variance()`, and `d:stddev()` return tensors.

**Entropy and CDF.** Entropy measures how uncertain the distribution is. A wide distribution has high entropy; a rule that always returns one value has entropy `0`.

The **CDF** (cumulative distribution function) gives the probability that a sample is less than or equal to a value: `d:cdf(x)`.

**Tensor results and random numbers.**

- `d:mean()`, `d:variance()`, `d:log_prob(x)`, and `d:entropy()` return a `Tensor`, even when the parameters are plain numbers. In that case the result has shape `{}` (one value) and you read it with `:item()`.
- Sampling uses Luau's `math.random`. Call `LewaTorch.seed(n)` before sampling when you need repeatable results.
- Samples are plain random tensors. They do not carry gradient history, and `rsample` does not add any. See [Autograd](./autograd.md) if you have not met gradients yet.

## Which distribution should I use?

| If you need... | Use | Notes |
| --- | --- | --- |
| A bell-shaped value that can be any number | [`Normal`](#normalloc-scale) | The most common choice. |
| A value between two fixed ends | [`Uniform`](#uniformlow-high) | Every value in the range has equal chance. |
| A yes/no result | [`Bernoulli`](#bernoulliprobs) | Returns `0` or `1`. |
| One choice from a list of classes | [`Categorical`](#categoricalprobsorlogits-maybelogits) | Sample returns a 0-based class index. |
| A wait time or a positive amount | [`Exponential`](#exponentialrate) | Rate is the number of events per unit. |
| A probability between 0 and 1 | [`Beta`](#betaconcentration1-concentration0) | Often used to model a chance. |
| A positive amount with a shape | [`Gamma`](#gammaconcentration-rate) | Generalizes `Exponential`. |
| A value with sharp peaks and heavy tails | [`Laplace`](#laplaceloc-scale) or [`Cauchy`](#cauchyloc-scale) | `Cauchy` has no finite mean. |
| A squared sum of normal values | [`Chi2`](#chi2df) | Built from `Gamma`. |
| A heavy-tailed near-normal value | [`StudentT`](#studenttdf) | Controlled by `df`. |
| A count of events | [`Poisson`](#poissonrate) | Non-negative whole numbers. |
| Counts over several categories | [`Multinomial`](#multinomialtotal_count-probsorlogits) | Sum of counts equals `total_count`. |
| Several correlated numbers at once | [`MultivariateNormal`](#multivariatenormalloc-covariance) | One draw is a vector. |
| A list of positive numbers that sums to 1 | [`Dirichlet`](#dirichletconcentration) | Often used for proportions. |
| A distribution with independent events collapsed | [`Independent`](#independentbase-reinterpreted_batch_ndims) | Wraps another distribution. |

## Distributions

Each class in `LewaTorch.distributions` can be built with `Dist.new(...)` or by calling the class table like a function: `Dist(...)`. Both forms are the same constructor.

Every distribution inherits these methods from the base class: `sample`, `rsample`, `log_prob`, `entropy`, `cdf`, `mean`, `variance`, `stddev`, `batch_shape`, and `event_shape`. A class that does not support a method raises an error with the text `<Name>.<method> is not implemented`. Each class below lists the methods it supports in practice. The shared method rules are in [Distribution methods](#distribution-methods).

### Distribution

**Use case:** The common base table for all distributions. Use it to check whether a value is a distribution, or to extend the set with your own class.

`LewaTorch.distributions.Distribution` is the shared base class. Its methods raise `"<Name>.<method> is not implemented"` until a class overrides them. The field `has_rsample` is `false` on the base class. `stddev` works for every class that implements `variance`.

```text
LewaTorch.distributions.Distribution -> table
d.has_rsample -> boolean
```

```lua
local D = LewaTorch.distributions
local base = D.Distribution
print(base.has_rsample) -- false
```

:::warning[Gotchas]

- Calling a base method directly raises an error. Build a real distribution such as `Normal` instead.
- `d:stddev()` calls `d:variance()` and takes the square root of every value. If a class has no variance, `stddev` raises the same error as `variance`.

:::

### Normal(loc?, scale?)

**Use case:** Describe a value that clusters around a center with a bell-shaped spread, such as measurement noise or the starting weights of a layer.

`loc` is the center (the mean) and `scale` is the standard deviation. `loc` defaults to `0` and `scale` defaults to `1`. `scale` must be greater than `0`. Both accept a number or a `Tensor`, and the shapes broadcast on the right.

Supported methods: `sample`, `rsample`, `log_prob`, `cdf`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `true`.

```text
LewaTorch.distributions.Normal.new(loc: number | Tensor?, scale: number | Tensor?) -> Distribution
LewaTorch.distributions.Normal(loc?, scale?) -> Distribution
```

```lua
local d = LewaTorch.distributions.Normal.new(0, 1)
print(string.format("%.4f", d:log_prob(0):item())) -- -0.9189
print(string.format("%.4f", d:entropy():item()))   -- 1.4189
print(string.format("%.4f", d:cdf(0):item()))      -- 0.5000
```

:::warning[Gotcha]

- A `scale` of `0` or a negative number raises `Normal scale must be > 0`.

:::

:::note[Note]

- `loc` can be a tensor to describe several independent normal values at once. For example, `Normal.new(LewaTorch.tensor({ 0, 10 }), 1)` has batch shape `{2}`.

:::

### Uniform(low?, high?)

**Use case:** Describe a value that can be anywhere between two fixed ends with equal chance, such as a random angle from `0` to `2 * math.pi`.

`low` defaults to `0` and `high` defaults to `1`. Both bounds must be finite, and `high` must be greater than `low`. The distribution is continuous: values between the bounds can have any fraction.

Supported methods: `sample`, `rsample`, `log_prob`, `cdf`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `true`.

```text
LewaTorch.distributions.Uniform.new(low: number | Tensor?, high: number | Tensor?) -> Distribution
```

```lua
local d = LewaTorch.distributions.Uniform.new(0, 4)
print(d:mean():item(), string.format("%.4f", d:variance():item())) -- 2 1.3333
print(string.format("%.4f", d:entropy():item()))                   -- 1.3863
print(string.format("%.4f", d:cdf(1):item()))                      -- 0.2500
```

:::warning[Gotchas]

- `high <= low` raises `Uniform: high must be greater than low`.
- A NaN or an infinite bound raises `Uniform: low and high must be finite`.

:::

:::note[Note]

- `log_prob(x)` returns `-math.huge` outside the range `[low, high]`.

:::

### Bernoulli(probs)

**Use case:** Describe a yes/no result that is true with probability `p`, such as a coin flip or a binary label.

`probs` is the chance of a `1`. It must be in `[0, 1]`. If you pass `nil`, the chance is `0.5`. You can pass a table instead of a number: `{ probs = p }` or `{ logits = z }`. With `logits`, the value is first passed through the sigmoid function to become a probability.

Supported methods: `sample`, `log_prob`, `cdf`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `false`.

```text
LewaTorch.distributions.Bernoulli.new(probs: number | Tensor | { probs: number | Tensor } | { logits: number | Tensor }?) -> Distribution
```

```lua
local d = LewaTorch.distributions.Bernoulli.new(0.25)
print(d:mean():item(), d:variance():item())                -- 0.25 0.1875
print(string.format("%.4f", d:log_prob(1):item()))         -- -1.3863
print(string.format("%.4f", d:log_prob(0):item()))         -- -0.2877
```

:::tip[Tip]

- Use `{ logits = z }` when you already have raw scores from a model. It avoids converting the scores to probabilities yourself.

:::

:::warning[Gotchas]

- A probability outside `[0, 1]` raises `Bernoulli probs must be in [0, 1]`.
- `sample` returns a `0` or a `1` with the same dtype as the parameter (Float32 by default), not a `Bool` tensor.

:::

### Categorical(probsOrLogits, maybeLogits?)

**Use case:** Pick one class from a list, such as the next word from a vocabulary or the class of an image.

Pass a 1-D tensor `[C]` of class probabilities or a 2-D tensor `[B, C]` for `B` separate choices. The values do not need to sum to `1` already: the constructor divides each row by its sum. Negative values or a zero sum raise an error. You can also pass `{ probs = ... }`, `{ logits = ... }`, or set `maybeLogits = true` to treat the input as raw scores. Logits are made stable before the softmax step.

Supported methods: `sample`, `log_prob`, `entropy`, `batch_shape`, `event_shape`. `has_rsample` is `false`. There is no `mean`, `variance`, or `cdf`.

```text
LewaTorch.distributions.Categorical.new(probsOrLogits: Tensor | {number}, maybeLogits: boolean?) -> Distribution
```

```lua
local d = LewaTorch.distributions.Categorical.new({ 0.25, 0.75 })
print(string.format("%.4f", d:log_prob(1):item())) -- -0.2877
local x = d:sample({ 4 })
print(table.concat(x.shape, " ")) -- 4
print(x.dtype)                    -- LewaTorch.DType.Int64
```

:::warning[Gotchas]

- Category indices are **0-based**. `sample` returns `0` for the first class and `C - 1` for the last class. This differs from tensor indexing, which is 1-based.
- `log_prob(value)` requires a whole number from `0` to `C - 1`. Other values raise `Categorical.log_prob: invalid category index`.
- Probabilities are renormalized by their row sum. If the row sum is `0`, the constructor raises `Categorical: probs must sum to a positive value`.

:::

:::note[Note]

- `sample` returns an `Int64` tensor. The result shape is the sample shape followed by the batch shape.

:::

### Exponential(rate?)

**Use case:** Describe a wait time between events, such as time between arrivals in a queue.

`rate` is the number of events per unit and defaults to `1`. It must be greater than `0`. The mean wait is `1 / rate`.

Supported methods: `sample`, `log_prob`, `cdf`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `false`.

```text
LewaTorch.distributions.Exponential.new(rate: number | Tensor?) -> Distribution
```

```lua
local d = LewaTorch.distributions.Exponential.new(2)
print(d:mean():item(), d:variance():item())         -- 0.5 0.25
print(string.format("%.4f", d:entropy():item()))    -- 0.3069
print(string.format("%.4f", d:cdf(1):item()))       -- 0.8647
```

:::warning[Gotcha]

- `rate <= 0` raises `Exponential rate must be > 0`.

:::

:::note[Notes]

- `log_prob(x)` returns `-math.huge` for negative values.
- `cdf(x)` returns `0` for `x <= 0`.

:::

### Beta(concentration1, concentration0)

**Use case:** Describe a probability between `0` and `1` when you have counts of successes and failures. For example, `Beta(2, 5)` says you saw 2 successes and 5 failures before.

Both parameters must be greater than `0`. The constructor takes two arguments; there are no defaults. The mean is `concentration1 / (concentration1 + concentration0)`.

Supported methods: `sample`, `rsample`, `log_prob`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `true`. There is no `cdf`.

```text
LewaTorch.distributions.Beta.new(concentration1: number | Tensor, concentration0: number | Tensor) -> Distribution
```

```lua
local d = LewaTorch.distributions.Beta.new(2, 5)
print(string.format("%.4f", d:mean():item()))     -- 0.2857
print(string.format("%.4f", d:variance():item())) -- 0.0255
```

:::warning[Gotchas]

- A value `<= 0` for either concentration raises `Beta concentration1 must be > 0` or `Beta concentration0 must be > 0`.
- Both parameters must be passed. Unlike `Gamma`, the rate has no default.

:::

:::note[Note]

- `log_prob(x)` returns `-math.huge` outside `[0, 1]`. At the exact endpoints `0` and `1`, the result depends on whether the matching concentration is below, equal to, or above `1`.

:::

### Gamma(concentration, rate?)

**Use case:** Describe a positive amount that is a sum of many small waits, such as the total time for several events.

`concentration` (sometimes called shape) must be greater than `0`. `rate` defaults to `1` and must also be greater than `0`. The mean is `concentration / rate` and the variance is `concentration / rate^2`.

Supported methods: `sample`, `rsample`, `log_prob`, `cdf`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `true`.

```text
LewaTorch.distributions.Gamma.new(concentration: number | Tensor, rate: number | Tensor?) -> Distribution
```

```lua
local d = LewaTorch.distributions.Gamma.new(2, 4)
print(d:mean():item(), d:variance():item()) -- 0.5 0.125
```

:::warning[Gotchas]

- `concentration <= 0` or `rate <= 0` raises a message ending in `must be > 0`.
- `rate` here is a rate, not a scale. A larger `rate` makes the values smaller.
- At `x = 0`, `log_prob(0)` is `math.huge` when `concentration < 1`, finite when `concentration == 1`, and `-math.huge` when `concentration > 1`.

:::

### Laplace(loc?, scale?)

**Use case:** Describe a value with a sharp peak at the center and heavier tails than a normal distribution, such as an error that is often small but sometimes large.

`loc` is the center and defaults to `0`. `scale` defaults to `1` and must be greater than `0`. The mean is `loc` and the variance is `2 * scale^2`.

Supported methods: `sample`, `log_prob`, `cdf`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `false`.

```text
LewaTorch.distributions.Laplace.new(loc: number | Tensor?, scale: number | Tensor?) -> Distribution
```

```lua
local d = LewaTorch.distributions.Laplace.new(0, 1)
print(d:mean():item(), d:variance():item())      -- 0 2
print(string.format("%.4f", d:log_prob(0):item())) -- -0.6931
print(string.format("%.4f", d:entropy():item()))   -- 1.6931
```

:::warning[Gotchas]

- `scale <= 0` raises `Laplace scale must be > 0`.
- `rsample` is not available, because `has_rsample` is `false`.

:::

### Cauchy(loc?, scale?)

**Use case:** Describe a value with very heavy tails and no stable average, such as the ratio of two normal values.

`loc` defaults to `0` and is the center of the peak. `scale` defaults to `1` and must be greater than `0`. A Cauchy distribution has no finite mean or variance, so `mean()` and `variance()` raise errors. The entropy is defined and equals `log(4 * pi * scale)`.

Supported methods: `sample`, `rsample`, `log_prob`, `cdf`, `entropy`, `stddev` (only if you do not need the value; it calls `variance` and raises), `batch_shape`, `event_shape`. In practice, use `sample`, `log_prob`, `cdf`, `entropy`, `batch_shape`, and `event_shape`. `has_rsample` is `true`.

```text
LewaTorch.distributions.Cauchy.new(loc: number | Tensor?, scale: number | Tensor?) -> Distribution
```

```lua
local d = LewaTorch.distributions.Cauchy.new(0, 1)
print(string.format("%.4f", d:cdf(0):item()))     -- 0.5000
print(string.format("%.4f", d:entropy():item()))  -- 2.5310
print(string.format("%.4f", d:log_prob(0):item())) -- -1.1447
```

:::warning[Gotchas]

- `d:mean()` raises `Cauchy.mean is not implemented`. `d:variance()` and `d:stddev()` raise the same way.
- A Cauchy sample can be extremely far from `loc`, much more often than a normal sample.
- `scale <= 0` raises `Cauchy scale must be > 0`.

:::

### Chi2(df)

**Use case:** Describe a sum of squared normal values, such as a test statistic in statistics.

`df` is the degrees of freedom and must be greater than `0`. `Chi2(df)` is built as `Gamma(df / 2, rate = 0.5)`. The mean is `df` and the variance is `2 * df`.

Supported methods: `sample`, `rsample`, `log_prob`, `cdf`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `true`.

```text
LewaTorch.distributions.Chi2.new(df: number | Tensor) -> Distribution
```

```lua
local d = LewaTorch.distributions.Chi2.new(4)
print(d:mean():item(), d:variance():item()) -- 4 8
```

:::warning[Gotcha]

- `df <= 0` raises `Chi2 df must be > 0`.

:::

:::note[Note]

- `Chi2` forwards every method to an internal `Gamma` with half the degrees of freedom and rate `0.5`.

:::

### StudentT(df)

**Use case:** Describe a value that looks like a normal distribution but has heavier tails, often used when the spread is uncertain.

`df` is the degrees of freedom and must be greater than `0`. Small `df` gives heavier tails. The mean is `0` only when `df > 1`; otherwise the mean is NaN. The variance is `df / (df - 2)` when `df > 2`, infinite when `1 < df <= 2`, and NaN otherwise.

Supported methods: `sample`, `rsample`, `log_prob`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `true`. There is no `cdf`.

```text
LewaTorch.distributions.StudentT.new(df: number | Tensor) -> Distribution
```

```lua
local d = LewaTorch.distributions.StudentT.new(3)
print(d:mean():item(), d:variance():item()) -- 0 3
```

:::warning[Gotchas]

- `df <= 0` raises `StudentT df must be > 0`.
- For `df = 1`, `mean()` returns NaN. For `df = 2`, `variance()` returns `math.huge`. Check `df` before you use those values.
- `cdf` is not implemented.

:::

### Poisson(rate)

**Use case:** Describe a count of independent events in a fixed time, such as the number of messages in an hour.

`rate` is the average number of events and must be greater than or equal to `0`. Both `mean()` and `variance()` equal `rate`.

Supported methods: `sample`, `log_prob`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `false`. There is no `cdf` and no `entropy`.

```text
LewaTorch.distributions.Poisson.new(rate: number | Tensor) -> Distribution
```

```lua
local d = LewaTorch.distributions.Poisson.new(3)
print(d:mean():item(), d:variance():item())        -- 3 3
print(string.format("%.4f", d:log_prob(2):item())) -- -1.4959
```

:::warning[Gotchas]

- A negative `rate` raises `Poisson rate must be >= 0`. A zero rate is allowed and always gives `0`.
- `d:sample()` returns a tensor of whole numbers stored in a floating dtype. Use `:long()` yourself if you need an integer dtype. (See [Tensors](./tensors.md).)
- `cdf` and `entropy` are not implemented and raise errors.

:::

:::note[Note]

- `log_prob(x)` returns `-math.huge` for negative `x`. For `rate == 0`, it returns `0` only when `x == 0`.

:::

### Multinomial(total_count, probsOrLogits)

**Use case:** Count how many results fall in each category after a fixed number of tries, such as how many times each face appears in 10 die rolls.

`total_count` is a non-negative whole number and can be a number or a `Tensor`. The second argument is a 1-D `[C]` or 2-D `[B, C]` tensor of probabilities, or you can pass a table `{ total_count = n, probs = ... }` or `{ total_count = n, logits = ... }`. Probabilities are renormalized per row, as in `Categorical`. The event shape is `{C}`: one draw is a list of `C` counts that sums to `total_count`.

Supported methods: `sample`, `log_prob`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `false`. There is no `cdf` and no `entropy`.

```text
LewaTorch.distributions.Multinomial.new(total_count: number | Tensor, probsOrLogits: Tensor | {number} | { probs?: Tensor, logits?: Tensor }) -> Distribution
```

```lua
local d = LewaTorch.distributions.Multinomial.new(4, { 0.25, 0.75 })
print(table.concat(d:mean():to_table(), " ")) -- 1 3
print(table.concat(d:event_shape(), " "))     -- 2
print(string.format("%.4f", d:log_prob(LewaTorch.tensor({ 1, 3 })):item())) -- -0.8630
```

:::warning[Gotchas]

- `total_count` must be a non-negative integer. A fraction or a negative number raises `Multinomial total_count must be a non-negative integer`.
- `log_prob(value)` expects a `Tensor` whose last dimension equals the number of categories. Counts must be non-negative and must not sum to more than `total_count`.
- `sample` returns counts as a floating dtype (`Float32` by default), not `Int64`.

:::

### MultivariateNormal(loc, covariance)

**Use case:** Describe several numbers that move together, such as the height and weight of a person. One draw is a vector of `D` numbers.

`loc` is a 1-D vector of length `D` (a `Tensor` or a table). Pass the covariance in one of three ways:

- As a second argument table: `{ covariance_matrix = Sigma }`, `{ precision_matrix = P }`, or `{ scale_tril = L }`.
- As separate positional arguments: `new(loc, covariance, precision, scale_tril)` with only one set.
- Pass nothing after `loc` to get the identity covariance.

Exactly one matrix may be given. The covariance matrix must be symmetric and positive definite; the constructor checks this and raises if it is not. `scale_tril` must be lower triangular with a positive diagonal. The event shape is `{D}` and the batch shape is `{}` (this class does not broadcast batches).

Supported methods: `sample`, `rsample`, `log_prob`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `true`. There is no `cdf`. `variance()` returns only the diagonal variances, a tensor with shape `{D}`.

```text
LewaTorch.distributions.MultivariateNormal.new(loc: Tensor | {number}, covariance_matrix?: Tensor, precision_matrix?: Tensor, scale_tril?: Tensor) -> Distribution
```

```lua
local d = LewaTorch.distributions.MultivariateNormal.new(
    LewaTorch.tensor({ 0, 0 }),
    { covariance_matrix = LewaTorch.tensor({ { 2, 0 }, { 0, 3 } }) }
)
print(table.concat(d:event_shape(), " "))            -- 2
print(table.concat(d:variance():to_table(), " "))    -- 2 3
print(string.format("%.4f", d:entropy():item()))     -- 2.7338
```

:::warning[Gotchas]

- Passing more than one matrix raises `MultivariateNormal: pass only one of covariance_matrix, precision_matrix, scale_tril`.
- A singular or non-symmetric matrix raises an error from the constructor.
- `log_prob(value)` requires the last dimension of `value` to equal `D`. It returns a tensor with the leading dimensions.

:::

:::note[Note]

- The dtype is `Float64` when `loc` or a matrix is `Float64`; otherwise it is `Float32`.

:::

### Dirichlet(concentration)

**Use case:** Describe a list of positive fractions that sums to `1`, such as the share of each category in a survey.

`concentration` is a 1-D tensor `[K]` or a 2-D tensor `[B, K]` of positive values. It cannot be a plain number. The event shape is `{K}`. One draw is a tensor of `K` positive values whose sum is `1`.

Supported methods: `sample`, `rsample`, `log_prob`, `entropy`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. `has_rsample` is `true`. There is no `cdf`.

```text
LewaTorch.distributions.Dirichlet.new(concentration: Tensor | {number}) -> Distribution
```

```lua
local d = LewaTorch.distributions.Dirichlet.new({ 1, 1, 2 })
local vals = d:mean():to_table()
print(string.format("%.2f %.2f %.2f", vals[1], vals[2], vals[3])) -- 0.25 0.25 0.50
print(table.concat(d:event_shape(), " "))                          -- 3
```

:::warning[Gotchas]

- `concentration` must have rank 1 or 2. Other ranks raise `Dirichlet: concentration must be 1-D [K] or 2-D [B, K]`.
- Every concentration must be greater than `0`; otherwise the constructor raises `Dirichlet concentration must be > 0`.
- `log_prob(value)` requires the last dimension of `value` to equal `K`. Its leading dimensions broadcast with the batch shape.

:::

### Independent(base, reinterpreted_batch_ndims?)

**Use case:** Wrap another distribution and treat several independent values as one combined result, for example two independent normal values viewed as one 2-D vector.

`base` must be a distribution object (a table with `sample` and `log_prob` methods). `reinterpreted_batch_ndims` defaults to `1` when it is `nil`. It must be a whole number from `0` up to the number of batch dimensions of `base`.

`Independent` moves the last `reinterpreted_batch_ndims` batch dimensions into the event shape, and adds the log probabilities of those dimensions together.

Supported methods: `sample`, `rsample`, `log_prob`, `entropy`, `mean`, `variance`, `cdf` (delegates to the base; raises if the base has no `cdf`), `batch_shape`, `event_shape`. `has_rsample` is copied from the base.

```text
LewaTorch.distributions.Independent.new(base: Distribution, reinterpreted_batch_ndims: number?) -> Distribution
```

```lua
local base = LewaTorch.distributions.Normal.new(LewaTorch.tensor({ 0, 0 }), 1)
local d = LewaTorch.distributions.Independent.new(base, 1)
print(table.concat(d:event_shape(), " "))                    -- 2
print(string.format("%.4f", d:log_prob(0):item()))           -- -1.8379
```

:::warning[Gotchas]

- `reinterpreted_batch_ndims` greater than the base batch rank raises `Independent: reinterpreted_batch_ndims exceeds the base batch dims`.
- A negative or non-integer value raises `Independent: reinterpreted_batch_ndims must be a non-negative integer`.
- `log_prob(value)` does not reshape `value`. It calls the base `log_prob` and sums over the last dimensions. Pass a value with the shape the base expects.

:::

:::note[Note]

- `mean()` and `variance()` return the base results unchanged; they do not add dimensions.

:::

## Distribution methods

These methods are shared by the distribution classes. Each class lists which methods it supports. The examples use a small distribution as setup because a method belongs to a distribution object.

### sample(sampleShape?)

**Use case:** Draw one or more random results from the distribution.

`sampleShape` is optional. It can be a number or a table of non-negative whole numbers, and it gives the number of independent draws. A number `n` means the same as `{ n }`. Each draw adds a dimension before the batch shape. For a distribution with scalar parameters, a draw with shape `{ 4 }` has shape `{4}`; for a batch shape `{3}`, a draw with shape `{ 4 }` has shape `{ 4, 3 }`.

```text
d:sample(sampleShape?: number | {number}) -> Tensor
```

```lua
local d = LewaTorch.distributions.Normal.new(0, 1)
local x = d:sample({ 4 })
print(table.concat(x.shape, " ")) -- 4
print(x.dtype)                    -- LewaTorch.DType.Float32
```

:::tip[Tip]

- `sample` uses `math.random`. Call `LewaTorch.seed(n)` first to make results repeatable.

:::

:::warning[Gotcha]

- A negative or fractional sample shape raises `sample_shape must contain non-negative integers`.

:::

:::note[Notes]

- `Categorical` returns `Int64` indices; most other classes return a floating dtype taken from the parameters.
- For `MultivariateNormal`, a sample with shape `{ 3 }` has shape `{ 3, D }`. For `Dirichlet`, a sample with shape `{ 3 }` has shape `{ 3, K }`.

:::

### rsample(sampleShape?)

**Use case:** Draw a sample when the distribution advertises that it supports `rsample`. Use `sample` for normal use.

`rsample` exists on every distribution, but it only works when `has_rsample` is `true`. In this build it calls `sample` directly. It does not attach gradient history to the sampled values.

Classes with `has_rsample = true`: `Normal`, `Uniform`, `Cauchy`, `Beta`, `Gamma`, `Chi2`, `StudentT`, `MultivariateNormal`, `Dirichlet`, and `Independent` when its base has it. The other classes raise an error.

```text
d:rsample(sampleShape?: number | {number}) -> Tensor
```

```lua
local d = LewaTorch.distributions.Normal.new(0, 1)
local x = d:rsample(2)
print(table.concat(x.shape, " ")) -- 2
```

:::warning[Gotchas]

- On a class without support, the error is `<Name> does not implement rsample`, for example `Bernoulli does not implement rsample`.
- `rsample` and `sample` return the same kind of plain tensor. Do not expect gradients from the sampled values.

:::

### log_prob(value)

**Use case:** Measure how likely a value is under the distribution, on a log scale. Use it to score predictions or to compare distributions.

`value` is a number or a tensor. It broadcasts with the distribution parameters. The result is a `Tensor` with the broadcast shape. Higher (less negative) values mean the value is more likely.

```text
d:log_prob(value: number | Tensor) -> Tensor
```

```lua
local d = LewaTorch.distributions.Normal.new(0, 1)
print(string.format("%.4f", d:log_prob(0):item())) -- -0.9189
local v = d:log_prob(LewaTorch.tensor({ 0, 1 }))
print(table.concat(v.shape, " ")) -- 2
```

:::warning[Gotchas]

- Some classes restrict `value`: `Categorical` needs a 0-based whole category index, `Multinomial` needs counts, `MultivariateNormal` needs the last dimension `D`, and `Dirichlet` needs the last dimension `K`.
- Values outside the support often return `-math.huge` instead of an error. Examples: a negative value in `Exponential`, or a value above `high` in `Uniform`.

:::

:::note[Note]

- `log_prob` returns a tensor even when you pass a plain number.

:::

### entropy()

**Use case:** Measure how uncertain the distribution is, in natural units. A wider, less predictable distribution has higher entropy.

Returns a `Tensor` with the batch shape. When the parameters are plain numbers, the result has shape `{}` and you read it with `:item()`.

```text
d:entropy() -> Tensor
```

```lua
local d = LewaTorch.distributions.Normal.new(0, 1)
print(string.format("%.4f", d:entropy():item())) -- 1.4189
```

:::warning[Gotcha]

- `Poisson` and `Multinomial` do not implement `entropy`. Calling `entropy` on them raises `<Name>.entropy is not implemented`.

:::

:::note[Notes]

- `Cauchy` has an entropy value even though its mean does not exist.
- The result has the batch shape. A distribution with scalar parameters gives a 0-D tensor.

:::

### cdf(value)

**Use case:** Answer "what is the probability that a random result is less than or equal to this value?" This is the cumulative distribution function.

`value` is a number or a tensor and broadcasts with the parameters. The result is a `Tensor` with values from `0` to `1`.

```text
d:cdf(value: number | Tensor) -> Tensor
```

```lua
local d = LewaTorch.distributions.Normal.new(0, 1)
print(string.format("%.4f", d:cdf(0):item())) -- 0.5000
print(string.format("%.4f", d:cdf(1):item())) -- 0.8413
```

:::warning[Gotcha]

- Implemented for `Normal`, `Uniform`, `Bernoulli`, `Exponential`, `Laplace`, `Cauchy`, `Gamma`, `Chi2`, and `Independent` (when the base has it). `Beta`, `StudentT`, `Poisson`, `Categorical`, `Multinomial`, `MultivariateNormal`, and `Dirichlet` raise `<Name>.cdf is not implemented`.

:::

:::note[Note]

- For `Gamma` with a plain small value, `cdf(x)` returns `0` when `x <= 0`.

:::

### mean()

**Use case:** Read the expected average value of the distribution without sampling.

Returns a `Tensor`. For a scalar parameter the shape is `{}`. For a tensor parameter the shape is the batch shape. `MultivariateNormal` returns the mean vector with shape `{D}`. `Dirichlet` returns shape `{..., K}`. `Multinomial` returns shape `{..., C}`.

```text
d:mean() -> Tensor
```

```lua
local d = LewaTorch.distributions.Normal.new(2, 1)
print(d:mean():item()) -- 2
```

:::tip[Tip]

- `mean` always returns a tensor. Use `:item()` to read a single number.

:::

:::warning[Gotchas]

- `Categorical` and `Cauchy` do not implement `mean` and raise errors.
- `StudentT` returns NaN when `df <= 1`.

:::

### variance()

**Use case:** Read how spread out the distribution is, without sampling.

Returns a `Tensor` with the same shape rules as `mean`. `MultivariateNormal` returns only the diagonal variances, shape `{D}`.

```text
d:variance() -> Tensor
```

```lua
local d = LewaTorch.distributions.Normal.new(0, 3)
print(d:variance():item()) -- 9
```

:::warning[Gotchas]

- `Categorical` and `Cauchy` do not implement `variance` and raise errors.
- `StudentT` returns `math.huge` when `1 < df <= 2` and NaN when `df <= 1`.

:::

### stddev()

**Use case:** Read the standard deviation, which is the square root of the variance and has the same units as the values.

This method is inherited from the base class. It calls `d:variance()` and takes the square root of every element.

```text
d:stddev() -> Tensor
```

```lua
local d = LewaTorch.distributions.Normal.new(0, 3)
print(d:stddev():item()) -- 3
```

:::warning[Gotchas]

- For `StudentT`, `stddev()` returns `math.huge` or NaN when `df` is too small, because `variance()` does.
- If `variance()` is not implemented, `stddev()` raises the same error.

:::

### batch_shape()

**Use case:** Find the shape of the independent parameter groups. Use it when you build code that must know how many distributions are being tracked at once.

Returns a copy of the batch shape table. A distribution with scalar parameters has batch shape `{}`.

```text
d:batch_shape() -> {number}
```

```lua
local loc = LewaTorch.tensor({ 1, 2, 3 })
local d = LewaTorch.distributions.Normal.new(loc, 1)
print(table.concat(d:batch_shape(), " ")) -- 3
```

:::note[Notes]

- The returned table is a copy. Changing it does not change the distribution.
- `Independent` removes the last `reinterpreted_batch_ndims` dimensions from the batch shape and moves them to the event shape.

:::

### event_shape()

**Use case:** Find the shape of one result from the distribution. For example, a `Dirichlet` with 3 categories has event shape `{3}`.

Returns a copy of the event shape table. Most distributions have event shape `{}`.

```text
d:event_shape() -> {number}
```

```lua
local d = LewaTorch.distributions.Dirichlet.new(LewaTorch.tensor({ 1, 1, 1 }))
print(table.concat(d:event_shape(), " ")) -- 3
```

:::note[Notes]

- A sample has shape `sample_shape + batch_shape + event_shape`.
- For `MultivariateNormal`, the event shape is `{D}`. For `Dirichlet`, it is `{K}`. For `Multinomial`, it is `{C}`.
- The table is a copy. Changing it does not change the distribution.

:::

## Constraints

A constraint is an object with one method, `check(value)`, that returns `true` or `false`. It answers a simple question: is this value allowed?

A constraint accepts a number, a boolean, a tensor, or a nested table. A table is converted to a tensor first. If the conversion fails, `check` returns `false`. Each constraint has an `event_dim` field that says how many trailing tensor dimensions the constraint expects. For example, `constraints.simplex` has `event_dim = 1` because it checks the last dimension.

Constraints do not change the value and do not raise errors for a failed check. A few constructors raise when their own bounds are invalid.

Local constraints are values, not tables you call:

```lua
local c = LewaTorch.constraints.positive
print(c:check(2)) -- true
```

Do not call the constraint table without the colon. Use `c:check(value)`.

### constraints.boolean

**Use case:** Check that every value is `0` or `1` (or the boolean values `false` and `true`).

```text
LewaTorch.constraints.boolean -> Constraint
```

```lua
local c = LewaTorch.constraints.boolean
print(c:check(0))     -- true
print(c:check(2))     -- false
print(c:check(true))  -- true
```

:::note[Notes]

- `event_dim` is `0`.
- Other whole numbers such as `2` or `-1` return `false`.

:::

### constraints.real

**Use case:** Check that every value is a real number. Use it to reject NaN values.

```text
LewaTorch.constraints.real -> Constraint
```

```lua
local c = LewaTorch.constraints.real
print(c:check(math.huge))      -- true
print(c:check(0 / 0))          -- false
```

:::warning[Gotcha]

- `real` rejects only NaN. Positive and negative infinity pass the check.

:::

:::note[Note]

- `event_dim` is `0`.

:::

### constraints.positive

**Use case:** Check that every value is strictly greater than `0`, for example a rate or a standard deviation.

```text
LewaTorch.constraints.positive -> Constraint
```

```lua
local c = LewaTorch.constraints.positive
print(c:check(1)) -- true
print(c:check(0)) -- false
```

:::warning[Gotcha]

- Zero fails. Use `nonnegative` when zero is allowed.

:::

:::note[Note]

- `event_dim` is `0`.

:::

### constraints.nonnegative

**Use case:** Check that every value is greater than or equal to `0`, for example a count or a rate that may be zero.

```text
LewaTorch.constraints.nonnegative -> Constraint
```

```lua
local c = LewaTorch.constraints.nonnegative
print(c:check(0))  -- true
print(c:check(-1)) -- false
```

:::note[Note]

- `event_dim` is `0`.

:::

### constraints.unit_interval

**Use case:** Check that every value lies between `0` and `1` including both ends, for example a probability.

```text
LewaTorch.constraints.unit_interval -> Constraint
```

```lua
local c = LewaTorch.constraints.unit_interval
print(c:check(1))   -- true
print(c:check(1.5)) -- false
```

:::note[Notes]

- `event_dim` is `0`.
- Both `0` and `1` pass.

:::

### constraints.simplex

**Use case:** Check that each row of a tensor is non-negative and sums to `1`, for example a list of class probabilities.

```text
LewaTorch.constraints.simplex -> Constraint
```

```lua
local c = LewaTorch.constraints.simplex
print(c:check(LewaTorch.tensor({ 0.25, 0.75 }))) -- true
print(c:check(LewaTorch.tensor({ 0.5, 0.2 })))   -- false
```

:::warning[Gotcha]

- The value must be a tensor or a nested table. A plain number returns `false`.

:::

:::note[Notes]

- The sum is compared with `1` using a tolerance of `1e-4`.
- `event_dim` is `1`. For a 2-D tensor, each row is checked.

:::

### constraints.symmetric

**Use case:** Check that a square 2-D matrix equals its transpose, for example a covariance matrix.

```text
LewaTorch.constraints.symmetric -> Constraint
```

```lua
local c = LewaTorch.constraints.symmetric
local m = LewaTorch.tensor({ { 1, 2 }, { 2, 3 } })
print(c:check(m)) -- true
```

:::warning[Gotcha]

- The value must be 2-D and square. Other shapes return `false`.

:::

:::note[Notes]

- The comparison uses a relative tolerance of `1e-5`.
- `event_dim` is `2`.

:::

### constraints.lower_cholesky

**Use case:** Check that a square 2-D matrix is lower triangular with a positive diagonal, for example a Cholesky factor of a covariance matrix.

```text
LewaTorch.constraints.lower_cholesky -> Constraint
```

```lua
local c = LewaTorch.constraints.lower_cholesky
print(c:check(LewaTorch.tensor({ { 1, 0 }, { 2, 1 } }))) -- true
print(c:check(LewaTorch.tensor({ { 1, 1 }, { 0, 1 } }))) -- false
```

:::warning[Gotchas]

- The matrix must be 2-D and square with at least one row.
- Entries above the diagonal must have absolute value at most `1e-6`.
- Every diagonal entry must be greater than `0`. A zero diagonal fails.

:::

:::note[Note]

- `event_dim` is `2`.

:::

### constraints.greater_than(lower)

**Use case:** Check that every value is strictly greater than a lower bound, for example values that must stay above a small number.

`lower` is a number or a tensor. Values must be strictly greater than `lower`; equality fails. The comparison broadcasts.

```text
LewaTorch.constraints.greater_than(lower: number | Tensor) -> Constraint
```

```lua
local c = LewaTorch.constraints.greater_than(0)
print(c:check(1)) -- true
print(c:check(0)) -- false
print(c.lower_bound) -- 0
```

:::warning[Gotcha]

- A NaN number for `lower` raises `greater_than lower must not be NaN`.

:::

:::note[Notes]

- The bound is stored in `c.lower_bound`.
- `event_dim` is `0`.
- The constructor accepts a tensor bound. `check` then compares elementwise and broadcasts.

:::

### constraints.interval(lower, upper)

**Use case:** Check that every value is strictly between two bounds.

`lower` and `upper` are numbers or tensors. The check is strict: a value equal to either bound fails.

```text
LewaTorch.constraints.interval(lower: number | Tensor, upper: number | Tensor) -> Constraint
```

```lua
local c = LewaTorch.constraints.interval(0, 1)
print(c:check(0.5)) -- true
print(c:check(0))   -- false
```

:::warning[Gotcha]

- When both bounds are numbers, the constructor raises `constraints.interval: lower must be less than upper` if `lower >= upper`.

:::

:::note[Notes]

- The bounds are stored in `c.lower_bound` and `c.upper_bound`.
- `event_dim` is `0`.
- The bounds are strict. A value equal to `lower` or `upper` returns `false`.

:::

### constraints.independent(constraint, reinterpreted_batch_ndims?)

**Use case:** Wrap a constraint and report an increased `event_dim`, so the constraint matches a tensor whose extra dimensions are treated as one event.

`constraint` is an existing constraint object. `reinterpreted_batch_ndims` defaults to `1` when `nil`. This wrapper does not change which values pass the check; it only delegates to the base check and adds the extra dimensions to `event_dim`.

```text
LewaTorch.constraints.independent(constraint: Constraint, reinterpreted_batch_ndims: number?) -> Constraint
```

```lua
local base = LewaTorch.constraints.positive
local c = LewaTorch.constraints.independent(base, 2)
print(c.event_dim, c:check(2)) -- 2 true
print(c.base_constraint == base) -- true
```

:::warning[Gotchas]

- A bad first argument raises `constraints.independent: expected a constraint`.
- A negative or non-integer count raises `constraints.independent: reinterpreted_batch_ndims must be a non-negative integer`.
- The check is the base check. It does not slice or reshape the value.

:::

:::note[Note]

- `event_dim` equals `base.event_dim + reinterpreted_batch_ndims`. The base object is stored in `c.base_constraint`.

:::

### check(value)

**Use case:** Ask whether a value is allowed by a constraint. Every constraint object has this method.

`value` can be a number, a boolean, a tensor, or a nested table. A tensor passes only when every element passes. A table is converted to a tensor first.

```text
c:check(value: number | boolean | Tensor | {number}) -> boolean
```

```lua
local c = LewaTorch.constraints.unit_interval
print(c:check(LewaTorch.tensor({ 0.25, 0.5 }))) -- true
print(c:check(LewaTorch.tensor({ 0.25, 2 })))   -- false
print(c:check("text"))                          -- false
```

:::warning[Gotchas]

- Always call `check` with the colon: `c:check(value)`. The method takes the constraint itself as the first argument.
- `check` returns a plain boolean, not a tensor.
- A value whose type is not a number, boolean, table, or tensor returns `false`.

:::

## Transforms

A transform is a reversible function between two ranges. Each transform object has the same three methods:

- `forward(x)` maps a value from the first range to the second range.
- `inverse(y)` maps a value back to the first range.
- `log_abs_det_jacobian(x, y)` says how much `forward` stretches or shrinks volume near `x`, on a log scale. It is used when changing variables in a probability calculation.

`x` and `y` can be numbers or tensors. A number returns a number. A tensor returns a new tensor, and the input tensor is not changed. Every transform class can be built with `.new(...)` or by calling the class table like a function.

### IdentityTransform()

**Use case:** Return the value unchanged. Use it as a placeholder when a transform is required but no change is wanted.

`forward(x)` returns `x`, `inverse(y)` returns `y`, and `log_abs_det_jacobian(x, y)` returns `0`.

```text
LewaTorch.transforms.IdentityTransform.new() -> Transform
```

```lua
local tr = LewaTorch.transforms.IdentityTransform.new()
print(tr:forward(5))                      -- 5
print(tr:log_abs_det_jacobian(5, 5))      -- 0
```

:::note[Note]

- The transform has no arguments and no state.

:::

### ExpTransform()

**Use case:** Map a real number to a positive number by computing `exp(x)`. Use it when a model works in logs but a value must stay above zero.

`forward(x)` computes `math.exp(x)`. `inverse(y)` requires `y > 0` and computes `math.log(y)`. `log_abs_det_jacobian(x, y)` returns `math.log(y)`.

```text
LewaTorch.transforms.ExpTransform.new() -> Transform
```

```lua
local tr = LewaTorch.transforms.ExpTransform.new()
print(tr:forward(0))                      -- 1
print(tr:inverse(1))                      -- 0
print(tr:log_abs_det_jacobian(0, 1))      -- 0
```

:::warning[Gotchas]

- `inverse(y)` raises `ExpTransform.inverse: value must be > 0` when `y <= 0`.
- `forward` can overflow to `math.huge` for very large inputs.

:::

### SigmoidTransform()

**Use case:** Map a real number to a value between `0` and `1`. Use it when a value must be a probability.

`forward(x)` computes `1 / (1 + exp(-x))`. `inverse(y)` requires `0 < y < 1` and computes `log(y / (1 - y))`. `log_abs_det_jacobian(x, y)` returns `log(y) + log(1 - y)`.

```text
LewaTorch.transforms.SigmoidTransform.new() -> Transform
```

```lua
local tr = LewaTorch.transforms.SigmoidTransform.new()
print(tr:forward(0))                                      -- 0.5
print(tr:inverse(0.5))                                    -- 0
print(string.format("%.4f", tr:log_abs_det_jacobian(0, 0.5))) -- -1.3863
```

:::warning[Gotchas]

- `inverse(y)` raises `SigmoidTransform.inverse: value must be in (0, 1)` when `y` is outside that open range.
- Values `0` and `1` themselves are rejected by `inverse`.

:::

### TanhTransform()

**Use case:** Map a real number to a value between `-1` and `1`, for example to keep a value bounded.

`forward(x)` computes `math.tanh(x)`. `inverse(y)` requires `-1 < y < 1` and computes `0.5 * log((1 + y) / (1 - y))`. `log_abs_det_jacobian(x, y)` returns `log(1 - y * y)`.

```text
LewaTorch.transforms.TanhTransform.new() -> Transform
```

```lua
local tr = LewaTorch.transforms.TanhTransform.new()
print(tr:forward(0))                      -- 0
print(tr:inverse(0))                      -- 0
print(tr:log_abs_det_jacobian(0, 0))      -- 0
```

:::warning[Gotcha]

- `inverse(y)` raises `TanhTransform.inverse: value must be in (-1, 1)` when `y` is outside that open range.

:::

### SoftplusTransform()

**Use case:** Map a real number to a positive number with a smooth function. It behaves like `exp(x)` for very negative inputs and like `x` for large positive inputs.

`forward(x)` computes `log(1 + exp(x))` with guards for very large and very small inputs. `inverse(y)` requires `y > 0` and computes `y + log(1 - exp(-y))`. `log_abs_det_jacobian(x, y)` returns `log(1 - exp(-y))`.

```text
LewaTorch.transforms.SoftplusTransform.new() -> Transform
```

```lua
local tr = LewaTorch.transforms.SoftplusTransform.new()
print(string.format("%.4f", tr:forward(0)))   -- 0.6931
print(string.format("%.4f", tr:inverse(1)))   -- 0.5413
```

:::warning[Gotcha]

- `inverse(y)` raises `SoftplusTransform.inverse: value must be > 0` when `y <= 0`.

:::

:::note[Note]

- `log_abs_det_jacobian(x, y)` uses only `y`. It returns `-math.huge` when `y <= 0` and `0` when `y > 30`.

:::

### AffineTransform(loc?, scale?, event_dim?)

**Use case:** Scale and shift a value. The forward map is `loc + scale * x`, and the inverse is `(y - loc) / scale`.

`loc` defaults to `0` and `scale` defaults to `1`. `scale` must not be `0`. `event_dim` defaults to `0` and is stored as a field for code that tracks event dimensions. `loc` and `scale` can be numbers or tensors.

```text
LewaTorch.transforms.AffineTransform.new(loc?: number | Tensor, scale?: number | Tensor, event_dim?: number) -> Transform
```

```lua
local tr = LewaTorch.transforms.AffineTransform.new(2, 3)
print(tr:forward(1))                              -- 5
print(tr:inverse(5))                              -- 1
print(string.format("%.4f", tr:log_abs_det_jacobian(1, 5))) -- 1.0986
```

:::warning[Gotcha]

- A zero `scale` raises `AffineTransform: scale must be non-zero`.

:::

:::note[Notes]

- `log_abs_det_jacobian(x, y)` returns `log(abs(scale))`, which does not depend on `x` or `y`.
- A negative `scale` is allowed. The absolute value is used in the log term.

:::

### ComposeTransform(parts)

**Use case:** Chain several transforms into one. The forward pass applies the parts in order, and the inverse pass applies them in reverse order.

`parts` is a table of transform objects. Each part must have `forward`, `inverse`, and `log_abs_det_jacobian` methods. The constructor stores a copy of the table.

```text
LewaTorch.transforms.ComposeTransform.new(parts: {Transform}) -> Transform
```

```lua
local T = LewaTorch.transforms
local tr = T.ComposeTransform.new({
    T.ExpTransform.new(),
    T.AffineTransform.new(1, 2),
})
print(tr:forward(0))                                      -- 3
print(tr:inverse(3))                                      -- 1
print(string.format("%.4f", tr:log_abs_det_jacobian(0, 3))) -- 0.6931
```

:::warning[Gotchas]

- A non-table first argument raises `ComposeTransform: parts must be a table of transforms`.
- A bad part raises `ComposeTransform: part <i> is not a transform`.

:::

:::note[Notes]

- `log_abs_det_jacobian(x, y)` adds the log terms of every part. It computes each intermediate value itself, so the `y` argument is not used to skip steps.
- An empty `parts` table behaves like the identity transform and gives a log term of `0`.

:::

### forward(x)

**Use case:** Map a value from the transform's input range to its output range. Every transform has this method.

`x` is a number or a tensor. A number returns a number. A tensor returns a new tensor with the same shape and dtype; the input is not changed. The exact map depends on the transform class.

```text
tr:forward(x: number | Tensor) -> number | Tensor
```

```lua
local tr = LewaTorch.transforms.SigmoidTransform.new()
local x = LewaTorch.tensor({ 0, 0 })
local y = tr:forward(x)
local vals = y:to_table()
print(string.format("%.4f %.4f", vals[1], vals[2])) -- 0.5000 0.5000
```

:::warning[Gotcha]

- For `ExpTransform`, large positive inputs can produce `math.huge`.

:::

:::note[Notes]

- For `AffineTransform`, `loc` and `scale` broadcast with `x` using tensor broadcasting rules.
- For `ComposeTransform`, parts run from `1` to the last part.

:::

### inverse(y)

**Use case:** Undo `forward` and return a value to the original range.

`y` is a number or a tensor. A number returns a number. A tensor returns a new tensor. Several transforms check that `y` is inside their allowed domain and raise an error otherwise.

```text
tr:inverse(y: number | Tensor) -> number | Tensor
```

```lua
local tr = LewaTorch.transforms.AffineTransform.new(2, 3)
print(tr:inverse(5)) -- 1
```

:::warning[Gotcha]

- Domain errors: `ExpTransform` needs `y > 0`, `SigmoidTransform` needs `0 < y < 1`, `TanhTransform` needs `-1 < y < 1`, and `SoftplusTransform` needs `y > 0`.

:::

:::note[Notes]

- `IdentityTransform`, `AffineTransform`, and `ComposeTransform` accept any number or tensor.
- For `ComposeTransform`, parts run from the last part back to the first.

:::

### log_abs_det_jacobian(x, y)

**Use case:** Measure how much `forward` stretches or shrinks a small region around `x`, on a log scale. Use it when you change a variable in a density.

`x` is the input and `y` is the output, usually `y = tr:forward(x)`. Both can be numbers or tensors. The result has the same type and shape as the inputs after broadcasting. A value of `0` means no volume change; a positive value means stretching; a negative value means shrinking.

```text
tr:log_abs_det_jacobian(x: number | Tensor, y: number | Tensor) -> number | Tensor
```

```lua
local tr = LewaTorch.transforms.AffineTransform.new(0, 2)
print(string.format("%.4f", tr:log_abs_det_jacobian(0, 0))) -- 0.6931
```

:::tip[Tip]

- Most transforms read only `y`: `ExpTransform` uses `log(y)`, `SigmoidTransform` uses `log(y) + log(1 - y)`, `TanhTransform` uses `log(1 - y * y)`, and `SoftplusTransform` uses `log(1 - exp(-y))`. Pass the real output as `y`.

:::

:::note[Notes]

- `IdentityTransform` returns `0` and `AffineTransform` returns `log(abs(scale))`.
- `ComposeTransform` adds the values of its parts at the intermediate points.

:::

## Combine the methods

The recipes below use several of the methods from this page together. Each one is standalone.

### Recipe: Summary numbers for a normal distribution

```lua
local N = LewaTorch.distributions.Normal.new(10, 2)
print(string.format("%.4f", N:mean():item()))    -- 10.0000
print(string.format("%.4f", N:variance():item())) -- 4.0000
print(string.format("%.4f", N:stddev():item()))  -- 2.0000
print(string.format("%.4f", N:cdf(10):item()))   -- 0.5000
```

The mean is the center, the variance is the square of the scale, and the CDF at the center is `0.5`.

### Recipe: Two independent normal values as one event

```lua
local base = LewaTorch.distributions.Normal.new(LewaTorch.tensor({ 0, 0 }), 1)
local pair = LewaTorch.distributions.Independent.new(base, 1)
local value = LewaTorch.tensor({ 0, 0 })
print(string.format("%.4f", base:log_prob(0):get({ 1 }))) -- -0.9189
print(string.format("%.4f", pair:log_prob(value):item())) -- -1.8379
```

The base gives one log probability per entry. `Independent` adds the two values together into one event log probability.

### Recipe: Check a probability and move it with a transform

```lua
local tr = LewaTorch.transforms.SigmoidTransform.new()
local prob = 0.5
local c = LewaTorch.constraints.unit_interval
print(c:check(prob))                         -- true
local z = tr:inverse(prob)
print(string.format("%.4f", z))             -- 0.0000
print(string.format("%.4f", tr:log_abs_det_jacobian(z, prob))) -- -1.3863
```

`inverse` turns the probability `0.5` into the raw score `0`. The log term says the sigmoid shrinks volume by `log(0.25)` near that point.

### Recipe: Sample from a Dirichlet and check the result

```lua
LewaTorch.seed(7)
local d = LewaTorch.distributions.Dirichlet.new({ 1, 1, 1 })
local x = d:sample()
print(table.concat(x.shape, " "))                       -- 3
print(LewaTorch.constraints.simplex:check(x))           -- true
print(table.concat(d:event_shape(), " "))               -- 3
```

Each sample is a list of three positive numbers that sums to `1`, so the simplex constraint accepts it.

### Recipe: Draw a transform chain back and forth

```lua
local T = LewaTorch.transforms
local tr = T.ComposeTransform.new({
    T.SigmoidTransform.new(),
    T.AffineTransform.new(0, 2),
})
local v = 0
local out = tr:forward(v)
print(string.format("%.4f", out))               -- 1.0000
print(string.format("%.4f", tr:inverse(out)))   -- 0.0000
```

The chain maps `0` to `0.5` and then to `1`. The inverse walks back through both parts.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Categorical.log_prob: invalid category index` | Category indices are 0-based and must be whole numbers. | Use `0` for the first class, not `1`. |
| `Bernoulli does not implement rsample` | The class has `has_rsample = false`. | Use `sample` instead. |
| `Cauchy.mean is not implemented` | A Cauchy distribution has no finite mean. | Use `cdf`, `entropy`, or `sample` with median-style summaries. |
| `Uniform: high must be greater than low` | The `high` argument is equal to or below `low`. | Swap the bounds or fix the values. |
| `Normal scale must be > 0` | A scale or rate is zero or negative. | Pass a positive number. |
| `SigmoidTransform.inverse: value must be in (0, 1)` | The value is at or outside the open range. | Pass values strictly between `0` and `1`. |
| `constraints.interval` check fails at a bound | The interval check is strict. | Keep values strictly between the bounds. |
| `mean()` returns a table but you expected a number | Every summary method returns a tensor. | Read one value with `:item()`. |
| Samples change between runs | Sampling uses `math.random`. | Call `LewaTorch.seed(n)` once before sampling. |
| `table.concat(d:batch_shape(), " ")` is empty | The batch shape is `{}`, which is normal for scalar parameters. | Use a tensor parameter for a non-empty batch shape. |

## Next steps

- [Namespaces hub](./namespaces.md): the other helper tables.
- [Random numbers](./namespaces-random.md): seeds, random tensor factories, and random fills.
- [Tensors](./tensors.md): tensor creation, shapes, and display helpers.
- [Reference](./reference.md): the full namespace list and signatures.
