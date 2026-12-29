---
description: "Use LewaTorch.random and the root seed and draw helpers: seeds, random tensors, and random draws, with plain-language explanations, one function per section, examples, and gotchas."
---

# Random Numbers

This page documents every function in `LewaTorch.random`. It also documents three related root helpers: `LewaTorch.setSeed`, `LewaTorch.getSeed`, and `LewaTorch.poisson`. These functions build tensors filled with numbers from a pseudo-random generator: a recipe that produces numbers that look random, but repeat exactly when you start from the same seed.

You do not need to know probability to read this page. Each section explains the idea in plain words first.

:::info[Script setup]

Every example on this page assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Start here: seeds and common value shapes

Most functions in this namespace draw from the Luau generator through `math.random`. Seeding it with a seed makes a run repeatable.

- A **seed** is a whole number from `0` to `2147483647`. Start from the same seed and make the same calls, and you get the same numbers in the same order. Use a seed when you test code or when you need to repeat a bug exactly.
- `manual_seed(n)` sets a seed you choose. `seed()` picks a new seed and returns it, so you can write it in a log and use it later.
- The namespace has two common value shapes:
  - **Uniform** values in `[0, 1)`: every value has the same chance. `0` is possible and `1` is not.
  - **Normal** values (a bell curve): values cluster around a center called the mean, and spread out according to a number called the standard deviation (or std). Values can be negative, and values far from the mean still happen.
- **Integer range** values are whole numbers from `low` to `high - 1`. The upper bound `high` is not included.
- Most functions return a `Float32` tensor by default. `randint` returns `Int64` by default. The `*_like` functions copy the dtype of the input tensor unless you pass a different dtype in the options table. Functions that take `opts` accept a table such as `{ dtype = "float64" }` or a dtype value directly.

`manual_seed` also seeds LewaTorch's internal random generator, in addition to Luau's `math.random`. The root function `LewaTorch.seed(n)` does the same two seedings. It is an alias of `LewaTorch.setSeed(n)`, which also stores the seed number so `LewaTorch.getSeed()` can return it later. The namespace seed value (`random.initial_seed()`) and the root seed value (`LewaTorch.getSeed()`) are separate values.

`LewaTorch.poisson` is a root-only draw helper. It draws whole-number counts from a Poisson distribution and is documented in this page's [Random draws and fills](#random-draws-and-fills) section.

## Seeding and state functions

### manual_seed(n)

**Use case:** Start a repeatable run from a seed number that you choose.

`LewaTorch.random.manual_seed` sets the Luau random generator and the internal LewaTorch random generator to `n`. It also stores `n` as the saved seed value, which `initial_seed()` and `get_rng_state()` return later.

```text
random.manual_seed(n: number) -> ()
```

```lua
local ok = pcall(LewaTorch.random.manual_seed, 42)
print(ok) -- true
```

:::warning[Gotchas]

- `n` must be a whole number in `0..2147483647`. Any other value raises `manual_seed: expected an integer in 0..2147483647`.
- It affects everything in the same Luau VM that uses `math.random`, including code outside LewaTorch.
- The root function `LewaTorch.seed(n)` also seeds both generators, but it does not update the saved seed value returned by `random.initial_seed()` and `random.get_rng_state()`. Use `manual_seed` when you need to read that value back.

:::

:::note[Note]

- The root alias `LewaTorch.manual_seed` is the same function.

:::

### seed()

**Use case:** Let LewaTorch pick a new seed, seed the generators with it, and return the seed so you can record it.

`LewaTorch.random.seed` takes no arguments. It draws a whole number from `0` to `2147483647` with `math.random`, reseeds both generators with it, stores it as the saved seed, and returns it.

```text
random.seed() -> number
```

```lua
local s = LewaTorch.random.seed()
print(type(s)) -- number
```

:::tip[Tip]

- The result is a number in `0..2147483647`. Write it in your log if you want to repeat the run with `manual_seed(s)` later.

:::

:::note[Note]

- This function takes no argument. The root function `LewaTorch.seed(n)` sets a seed you give it.

:::

### initial_seed()

**Use case:** Read the seed value that the last seeding call stored.

`LewaTorch.random.initial_seed` returns the saved seed number. It starts at `0` before any seeding call. `manual_seed`, `seed`, and `set_rng_state` update it.

```text
random.initial_seed() -> number
```

```lua
local seedValue = LewaTorch.random.initial_seed()
print(type(seedValue)) -- number
```

:::warning[Gotcha]

- This returns the saved seed value, not the current position in the number sequence.

:::

:::note[Note]

- The root alias `LewaTorch.initial_seed` is the same function.

:::

### get_rng_state()

**Use case:** Save the stored seed value so you can restore it later.

`LewaTorch.random.get_rng_state` returns the same saved seed number as `initial_seed()`.

```text
random.get_rng_state() -> number
```

```lua
local state = LewaTorch.random.get_rng_state()
print(type(state)) -- number
```

:::tip[Tip]

- Pass the value to `set_rng_state` or `manual_seed` to start from it again.

:::

:::warning[Gotcha]

- The value is only a seed number, not the full internal state of the generator.

:::

:::note[Note]

- The root alias `LewaTorch.get_rng_state` is the same function.

:::

### set_rng_state(v)

**Use case:** Restore the Luau random generator from a state number saved by `get_rng_state()`.

`LewaTorch.random.set_rng_state` accepts a value. When `v` is a number, it calls `math.randomseed(v)` and stores `v` as the saved seed value. When `v` is not a number, it does nothing and raises no error.

```text
random.set_rng_state(v: any) -> ()
```

```lua
local ok = pcall(LewaTorch.random.set_rng_state, 42)
print(ok) -- true
```

:::warning[Gotchas]

- A non-number value is ignored without an error. Check the value yourself before you pass it.
- The number is not checked as a whole number or as a range. Prefer a seed value that came from `get_rng_state()` or `manual_seed()`.
- It does not reseed the internal LewaTorch generator. Use `manual_seed` when you need to reseed both generators.

:::

:::note[Note]

- The root alias `LewaTorch.set_rng_state` is the same function.

:::

### LewaTorch.setSeed(n)

**Use case:** Seed both random generators from the root table and store the seed so `LewaTorch.getSeed()` can report it.

`LewaTorch.setSeed` checks that `n` is a whole number from `0` to `2147483647`. Then it calls `math.randomseed(n)` and seeds LewaTorch's internal random generator with `n`. It also stores `n` as the root seed value. `LewaTorch.seed(n)` is an alias that calls `LewaTorch.setSeed(n)`.

```text
LewaTorch.setSeed(n: number) -> ()
```

```lua
local ok = pcall(LewaTorch.setSeed, 42)
print(ok) -- true
```

:::warning[Gotchas]

- Any value other than a whole number in `0..2147483647` raises `LewaTorch.setSeed n must be an integer in 0..2147483647, got <value>`.
- It affects everything in the same Luau VM that uses `math.random`, including code outside LewaTorch.
- The root saved seed is separate from the namespace saved seed. `LewaTorch.setSeed(n)` updates `LewaTorch.getSeed()`, but it does not change the value returned by `LewaTorch.random.initial_seed()` or `LewaTorch.random.get_rng_state()`. Those functions read the value saved by `LewaTorch.random.manual_seed`, `LewaTorch.random.seed`, or `LewaTorch.random.set_rng_state`.

:::

:::note[Note]

- `LewaTorch.seed(n)` is the same function.

:::

### LewaTorch.getSeed()

**Use case:** Read the seed number that the last `LewaTorch.setSeed` or `LewaTorch.seed` call stored.

`LewaTorch.getSeed` takes no arguments and returns the root saved seed value. It returns `nil` until code calls `LewaTorch.setSeed` or `LewaTorch.seed`. Write the result in a log if you want to repeat a run.

```text
LewaTorch.getSeed() -> number?
```

```lua
LewaTorch.setSeed(7)
print(LewaTorch.getSeed()) -- 7
```

:::tip[Tip]

- To repeat a run, pass the returned number to `LewaTorch.setSeed` or `LewaTorch.seed`.

:::

:::warning[Gotchas]

- It returns `nil` before the first `LewaTorch.setSeed` or `LewaTorch.seed` call.
- It only reads the root saved seed. `LewaTorch.random.manual_seed`, `LewaTorch.random.seed`, and `LewaTorch.random.set_rng_state` do not change this value. Use `LewaTorch.random.initial_seed()` or `LewaTorch.random.get_rng_state()` to read their value.

:::

## Random tensor factories

### rand(shape, opts?)

**Use case:** Create a tensor filled with uniform random values in `[0, 1)`.

`LewaTorch.random.rand` builds one `math.random()` value for each position in the shape. Each value is at least `0` and less than `1`. The default dtype is `Float32`. Pass an options table such as `{ dtype = "float64" }`, or a dtype name or `Enums.DType` value, after the shape to change it.

```text
random.rand(shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
```

```lua
local x = LewaTorch.random.rand({ 2, 3 })
print(table.concat(x.shape, " ")) -- 2 3
print(x.dtype) -- LewaTorch.DType.Float32
```

:::tip[Tips]

- Call `manual_seed` first when you need the same values on every run.
- Use a floating dtype. The values are fractions between `0` and `1`.

:::

:::warning[Gotcha]

- The upper bound is not included: values never reach `1`.

:::

### randn(shape, opts?)

**Use case:** Create a tensor filled with normal (bell-curve) random values with mean `0` and standard deviation `1`.

`LewaTorch.random.randn` builds normal values in pairs from `math.random` and stores them in the given shape. The default dtype is `Float32`. Pass an options table or a dtype after the shape to change it.

```text
random.randn(shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
```

```lua
local x = LewaTorch.random.randn({ 2, 2 }, { dtype = "float64" })
print(table.concat(x.shape, " ")) -- 2 2
print(x.dtype) -- LewaTorch.DType.Float64
```

:::tip[Tip]

- Call `manual_seed` first when you need the same values on every run.

:::

:::note[Notes]

- Values can be negative. Most are close to `0`, and values near `2` or `-2` are less common but normal.
- The default dtype is `Float32`.

:::

### randint(low, high, shape?, opts?)

**Use case:** Create a tensor filled with whole numbers from `low` to `high - 1`.

`LewaTorch.random.randint` draws whole numbers with `math.random(low, high - 1)`. You can omit `low`: the call `randint(high, shape?, opts?)` uses `low = 0`. The default dtype is `Int64`.

```text
random.randint(high: number, shape?: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
random.randint(low: number, high: number, shape?: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
```

```lua
local ids = LewaTorch.random.randint(1, 5, { 4 })
local values = ids:to_table()
print(table.concat(ids.shape, " ")) -- 4
print(ids.dtype) -- LewaTorch.DType.Int64
print(values[1] >= 1 and values[1] < 5) -- true
```

:::warning[Gotchas]

- `high` is not included. `randint(1, 5)` gives `1`, `2`, `3`, or `4`.
- The bounds must be whole numbers, and `high` must be greater than `low`. A bad type raises `randint needs numeric bounds with high > low`, and a non-whole number raises `randint needs integer bounds with high > low`.
- A call with only a shape table raises `randint: high is required`.
- `low` defaults to `0`, and the dtype defaults to `Int64`. Put options after the shape to change the dtype.

:::

### randperm(n, dtype?)

**Use case:** Get the numbers `1` through `n` in random order, for example to shuffle a list of indices.

`LewaTorch.random.randperm` builds the list `1..n` and shuffles it with `math.random`. The result is a 1-D tensor of length `n`, with dtype `Int64` by default.

```text
random.randperm(n: number, dtype?: DTypeSpec) -> Tensor
```

```lua
local order = LewaTorch.random.randperm(4)
print(table.concat(order.shape, " ")) -- 4
print(order.dtype) -- LewaTorch.DType.Int64
```

:::tip[Tip]

- Call `manual_seed` first when you need the same order on every run.

:::

:::warning[Gotcha]

- `n` must be a whole number that is not negative. Any other value raises `randperm: n must be a non-negative integer`.

:::

:::note[Notes]

- Every number from `1` to `n` appears exactly once.
- `n = 0` is allowed and gives an empty 1-D tensor.

:::

### rand_like(input, opts?)

**Use case:** Create a tensor of uniform random values in `[0, 1)` with the same shape as another tensor.

`LewaTorch.random.rand_like` copies the shape of `input`. It copies the dtype of `input` too, unless you pass a dtype in `opts`.

```text
random.rand_like(input: Tensor, opts?: TensorOptions | DTypeSpec) -> Tensor
```

```lua
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local r = LewaTorch.random.rand_like(x)
print(table.concat(r.shape, " ")) -- 2 2
print(r.dtype) -- LewaTorch.DType.Float32
```

:::tip[Tips]

- Pass `{ dtype = "float64" }` (or a dtype value) as `opts` to change the result dtype.
- Call `manual_seed` first when you need the same values on every run.

:::

:::warning[Gotcha]

- The values do not depend on the values in `input`. Only the shape and dtype are copied.

:::

### randn_like(input, opts?)

**Use case:** Create a tensor of normal random values with mean `0` and standard deviation `1`, with the same shape as another tensor.

`LewaTorch.random.randn_like` copies the shape and dtype of `input`. Pass `opts` to change the dtype.

```text
random.randn_like(input: Tensor, opts?: TensorOptions | DTypeSpec) -> Tensor
```

```lua
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local r = LewaTorch.random.randn_like(x)
print(table.concat(r.shape, " ")) -- 2 2
print(r.dtype) -- LewaTorch.DType.Float32
```

:::tip[Tip]

- Call `manual_seed` first when you need the same values on every run.

:::

:::warning[Gotcha]

- Values can be negative. The input values are not used.

:::

:::note[Note]

- The dtype copies `input` unless `opts` sets another dtype.

:::

### randint_like(input, low?, high?, opts?)

**Use case:** Create a tensor of whole random numbers with the same shape as another tensor.

`LewaTorch.random.randint_like` copies the shape of `input`. The dtype copies `input` too, unless `opts` sets another dtype. The forms are:

- `randint_like(input)` or `randint_like(input, opts)`: range `[0, 1)`, so every value is `0`.
- `randint_like(input, high)`: range `[0, high)`.
- `randint_like(input, low, high, opts)`: range `[low, high)`.

`high` is not included. Both bounds must be whole numbers with `high` greater than `low`.

```text
random.randint_like(input: Tensor, opts?: TensorOptions | DTypeSpec) -> Tensor
random.randint_like(input: Tensor, high: number) -> Tensor
random.randint_like(input: Tensor, low: number, high: number, opts?: TensorOptions | DTypeSpec) -> Tensor
```

```lua
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local r = LewaTorch.random.randint_like(x, 1, 5)
local values = r:to_table()
print(table.concat(r.shape, " ")) -- 2 2
print(r.dtype) -- LewaTorch.DType.Float32
print(values[1] >= 1 and values[1] < 5) -- true
```

:::warning[Gotchas]

- With no bounds, the range is `[0, 1)` and every value is `0`. Pass a high bound to get other values.
- When you pass a high bound and an options table together, fill all four slots: `randint_like(input, 0, 5, { dtype = "int64" })`. A call with `(input, high, opts)` puts the options table in the `high` slot and fails the bounds check.
- Bad bounds raise the same errors as `randint`: `randint needs numeric bounds with high > low` and `randint needs integer bounds with high > low`.

:::

:::note[Note]

- The default dtype copies the dtype of `input`. For example, a `Float32` input gives a `Float32` result whose values are whole numbers.

:::

## Random draws and fills

### bernoulli(inputOrP, pOrShape?, shapeArg?, dtypeArg?)

**Use case:** Flip a weighted coin for each position: the result is `1` with a given chance and `0` otherwise.

There are two useful forms:

- `random.bernoulli(input: Tensor, p?: number) -> Tensor`: returns a tensor with the shape and dtype of `input`. When `p` is a number, every position uses that chance. When `p` is omitted, each element of `input` is used as the chance for its own position.
- `random.bernoulli(p: number, shape: Shape, opts?) -> Tensor`: returns a tensor of shape `shape` filled with `0` and `1`, using chance `p` at each position. The default dtype is `Float32`; pass `opts` such as `{ dtype = "int64" }` to change it.

```text
random.bernoulli(input: Tensor, p?: number) -> Tensor
random.bernoulli(p: number, shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
```

```lua
local probs = LewaTorch.tensor({ 0.5, 0.5 })
local out = LewaTorch.random.bernoulli(probs)
local values = out:to_table()
print(table.concat(out.shape, " ")) -- 2
print(values[1] == 0 or values[1] == 1) -- true
```

:::tip[Tips]

- For the number form, pass a shape table as the second argument: `LewaTorch.random.bernoulli(0.5, { 4 })` makes four values.
- Call `manual_seed` first when you need the same values on every run.

:::

:::warning[Gotcha]

- The function does not check that the chance values are between `0` and `1`.

:::

:::note[Note]

- Every value is exactly `0` or `1`.

:::

### multinomial(input, num_samples, replacement?, generator?)

**Use case:** Pick categories at random, where each category has a weight given by a tensor.

`LewaTorch.random.multinomial` reads a 1-D or 2-D tensor of non-negative weights. A weight is relative: the weights do not need to sum to `1`. It draws `num_samples` categories. Negative weights are treated as `0`, and the total weight must be greater than `0`. With `replacement = false` (the default), a category is removed after it is picked, so it cannot be picked twice. With `replacement = true`, a category can be picked more than once. The result is an `Int64` tensor of category numbers counted from `0`. A 1-D input gives shape `{num_samples}`. A 2-D input gives shape `{rows, num_samples}`, with each row sampled on its own.

```text
random.multinomial(input: Tensor, num_samples: number, replacement?: boolean, generator?: (() -> number)) -> Tensor
```

```lua
local weights = LewaTorch.tensor({ 0, 1, 0 })
local choice = LewaTorch.random.multinomial(weights, 1)
print(table.concat(choice.shape, " ")) -- 1
print(choice.dtype) -- LewaTorch.DType.Int64
print(table.concat(choice:to_table(), " ")) -- 1
```

:::warning[Gotchas]

- Category numbers start at `0`, unlike tensor indices, which start at `1`. Add `1` before you use a category number as a tensor index.
- Without replacement, asking for more samples than categories raises `multinomial: cannot sample more than categories without replacement`.
- Weights with a total of zero or less raise `multinomial: weights must have a positive sum`.
- An input with more than two dimensions raises `multinomial: input must be 1-D or 2-D`.
- The `generator` argument is accepted but not used in this build. Draws use `math.random`, so seed with `manual_seed`.

:::

### normal(mean, std, shape?, opts?)

**Use case:** Create a tensor of normal (bell-curve) values with a center and a spread.

`LewaTorch.random.normal` has three useful forms:

- `random.normal(shape: Shape, opts?) -> Tensor`: mean `0`, std `1`.
- `random.normal(mean: number, std: number, shape: Shape, opts?) -> Tensor`: given center and spread.
- `random.normal(mean: Tensor, std?: Tensor) -> Tensor`: returns a tensor with the shape and dtype of `mean`. Each position uses the matching value of `mean`, and the matching value of `std` when `std` is a tensor.

The default dtype for the first two forms is `Float32`.

```text
random.normal(shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
random.normal(mean: number, std: number, shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
random.normal(mean: Tensor, std?: Tensor) -> Tensor
```

```lua
local x = LewaTorch.random.normal(0, 1, { 2, 2 })
print(table.concat(x.shape, " ")) -- 2 2
print(x.dtype) -- LewaTorch.DType.Float32
```

:::tip[Tip]

- Call `manual_seed` first when you need the same values on every run.

:::

:::warning[Gotcha]

- In the tensor-`mean` form, only a tensor `std` sets the spread. A plain number in the `std` slot is ignored and the spread stays `1`.

:::

:::note[Note]

- The shape form takes an options table as its second argument: `LewaTorch.random.normal({ 2, 2 }, { dtype = "float64" })`.

:::

### uniform(low?, high?, shape?)

**Use case:** Create a tensor of uniform random values in `[low, high)`.

`LewaTorch.random.uniform` has three useful forms:

- `random.uniform(shape: Shape, opts?) -> Tensor`: values in `[0, 1)`.
- `random.uniform(low: number, high: number, shape: Shape, opts?) -> Tensor`: values in `[low, high)`.
- `random.uniform(input: Tensor, low?: number, high?: number) -> Tensor`: returns a new tensor with the shape and dtype of `input`; `low` defaults to `0` and `high` defaults to `1`.

Each value is `low + (high - low) * u`, where `u` is a `math.random()` value in `[0, 1)`.

```text
random.uniform(shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
random.uniform(low: number, high: number, shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
random.uniform(input: Tensor, low?: number, high?: number) -> Tensor
```

```lua
local x = LewaTorch.random.uniform(2, 5, { 3 })
local values = x:to_table()
print(table.concat(x.shape, " ")) -- 3
print(values[1] >= 2 and values[1] < 5) -- true
```

:::tip[Tip]

- Call `manual_seed` first when you need the same values on every run.

:::

:::warning[Gotchas]

- `high` is not included. `low` may be negative.
- Give both bounds together. To get `[0, 1)`, pass only a shape table.

:::

:::note[Note]

- The shape and number forms default to `Float32`. The tensor form returns a new tensor with the shape and dtype of `input` and does not change `input`.

:::

### exponential(rate, shape?, opts?)

**Use case:** Create non-negative values with an exponential distribution, often used for waiting times.

`LewaTorch.random.exponential` has three useful forms:

- `random.exponential(shape: Shape, opts?) -> Tensor`: rate `1`.
- `random.exponential(rate: number, shape: Shape, opts?) -> Tensor`: given rate.
- `random.exponential(input: Tensor, rate?: number) -> Tensor`: returns a new tensor with the shape and dtype of `input`; rate defaults to `1`.

Each value is `-log(max(1 - u, 1e-12)) / rate` for a `math.random()` value `u`. Values are at least `0`. A larger rate gives smaller values.

```text
random.exponential(shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
random.exponential(rate: number, shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
random.exponential(input: Tensor, rate?: number) -> Tensor
```

```lua
local x = LewaTorch.random.exponential(2, { 2, 2 })
print(table.concat(x.shape, " ")) -- 2 2
print(x.dtype) -- LewaTorch.DType.Float32
```

:::tip[Tip]

- Call `manual_seed` first when you need the same values on every run.

:::

:::warning[Gotcha]

- Use a positive rate. The function does not check the rate value.

:::

:::note[Notes]

- The default rate is `1`, and the default dtype for the shape and number forms is `Float32`.
- The tensor form returns a new tensor with the same shape and dtype as `input`.

:::

### cauchy(median, scale, shape?)

**Use case:** Create values from a heavy-tailed distribution centered on a median.

`LewaTorch.random.cauchy` has two forms:

- `random.cauchy(shape: Shape, opts?) -> Tensor`: median `0`, scale `1`.
- `random.cauchy(median: number, scale: number, shape: Shape, opts?) -> Tensor`: given median and scale.

Each value is `median + scale * tan(pi * (u - 0.5))` for a `math.random()` value `u`. The default dtype is `Float32`.

```text
random.cauchy(shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
random.cauchy(median: number, scale: number, shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
```

```lua
local x = LewaTorch.random.cauchy(0, 1, { 2, 2 })
print(table.concat(x.shape, " ")) -- 2 2
print(x.dtype) -- LewaTorch.DType.Float32
```

:::tip[Tip]

- Call `manual_seed` first when you need the same values on every run.

:::

:::warning[Gotchas]

- Pass `median` and `scale` together, or pass only a shape table. A single number before the shape is read as a shape dimension, not as a median.
- Values far from the median appear more often than with a normal distribution. Very large values are possible.

:::

### geometric(p, shape?)

**Use case:** Count the number of failures before the first success when each trial succeeds with chance `p`.

`LewaTorch.random.geometric` has two forms:

- `random.geometric(shape: Shape, opts?) -> Tensor`: `p = 0.5`.
- `random.geometric(p: number, shape: Shape, opts?) -> Tensor`: given success chance `p`.

Each value is `floor(log(max(1 - u, 1e-12)) / log(1 - p))` for a `math.random()` value `u`. The values are whole numbers at least `0`, stored in a floating dtype (`Float32` by default).

```text
random.geometric(shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
random.geometric(p: number, shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
```

```lua
local x = LewaTorch.random.geometric(0.5, { 3 })
local values = x:to_table()
print(table.concat(x.shape, " ")) -- 3
print(values[1] >= 0 and values[1] == math.floor(values[1])) -- true
```

:::tip[Tip]

- Call `manual_seed` first when you need the same values on every run.

:::

:::warning[Gotchas]

- Use `p` between `0` and `1`. The function does not check `p`.
- The values are whole numbers, but the tensor dtype is floating (`Float32` by default).

:::

### log_normal(mean, std, shape?)

**Use case:** Create positive values whose logarithm is normally distributed.

`LewaTorch.random.log_normal` has two forms:

- `random.log_normal(shape: Shape, opts?) -> Tensor`: mean `0`, std `1`.
- `random.log_normal(mean: number, std: number, shape: Shape, opts?) -> Tensor`: given mean and std.

Each value is `exp(mean + std * z)`, where `z` is a normal value. Every value is greater than `0`. The default dtype is `Float32`.

```text
random.log_normal(shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
random.log_normal(mean: number, std: number, shape: Shape, opts?: TensorOptions | DTypeSpec) -> Tensor
```

```lua
local x = LewaTorch.random.log_normal(0, 1, { 2, 2 })
local values = x:to_table()
print(table.concat(x.shape, " ")) -- 2 2
print(values[1] > 0) -- true
```

:::tip[Tip]

- Call `manual_seed` first when you need the same values on every run.

:::

:::warning[Gotchas]

- Pass `mean` and `std` together, or pass only a shape table. A single number before the shape is read as a shape dimension, not as a mean.
- Values are always positive. Large values are possible, so the distribution has a long right tail.

:::

### random_(input, from?, to?)

**Use case:** Make a new tensor with the same shape and dtype as `input`, filled with random numbers in a range.

`LewaTorch.random.random_` builds a new tensor. `from` defaults to `0` and `to` defaults to `100`. For floating dtypes, each value is `from + (to - from) * u` with `u` from `math.random()`, so the range is `[from, to)`. For integer dtypes, each value is a whole number from `from` to `to - 1`. The function returns the new tensor and leaves `input` unchanged.

```text
random.random_(input: Tensor, from?: number, to?: number) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
local out = LewaTorch.random.random_(x, 0, 10)
print(table.concat(out.shape, " ")) -- 3
print(out.dtype) -- LewaTorch.DType.Float32
print(x:to_table()[1] == 1) -- true
```

:::tip[Tip]

- Call `manual_seed` first when you need the same values on every run.

:::

:::warning[Gotchas]

- The name ends with an underscore, but this root function returns a new tensor and does not change `input` in this build. The Tensor method `tensor:random_()` is different: it changes the tensor in place, and with one number `m` it picks whole numbers from `0` to `m` inclusive.
- For an integer dtype, use whole-number bounds with `to` greater than `from`.

:::

:::note[Notes]

- The default range is `[0, 100)`.
- The root alias `LewaTorch.random_` is the same function.

:::

### LewaTorch.poisson(input, generator?)

**Use case:** Draw whole-number counts from a Poisson distribution, where each element of `input` gives the average number of events.

A Poisson distribution describes counts of events in a fixed interval. For example, it can model how many customers arrive in an hour when the average is `2`. Each number in `input` is a rate (the average count) and must be `0` or more. The result has the same shape as `input`, and each element is a whole number drawn around its rate. A rate of `0` always gives `0`.

```text
LewaTorch.poisson(input: Tensor, generator?: () -> number) -> Tensor
```

```lua
local rates = LewaTorch.tensor({ 0, 2 })
local counts = LewaTorch.poisson(rates)
print(table.concat(counts.shape, " ")) -- 2
print(counts.dtype) -- LewaTorch.DType.Float32
print(counts:to_table()[1]) -- 0
```

:::warning[Gotchas]

- A negative rate or a NaN rate raises `poisson: rate must be non-negative`.
- The result stores whole numbers, but its dtype is floating. A floating-point input keeps its dtype. An integer or other non-floating input gives a `Float32` tensor.
- The `generator` argument is accepted but ignored in this build. The draws use `math.random`, so call `LewaTorch.setSeed` or `LewaTorch.random.manual_seed` first when you need repeatable output.
- This helper is at the root only: `LewaTorch.poisson`. It is not in `LewaTorch.random`.

:::

:::note[Note]

- Rates of `30` or more use a normal approximation in this build.

:::

## Combine the methods

The examples in this section mix functions from this namespace. Mixing is not allowed in the individual sections above.

### Repeat a run with a saved seed

```lua
local random = LewaTorch.random
random.manual_seed(42)
local a = random.rand({ 3 })
random.manual_seed(42)
local b = random.rand({ 3 })
print(a:allclose(b, 0, 0)) -- true
```

### Create normal weights with a chosen dtype

```lua
local random = LewaTorch.random
random.manual_seed(7)
local weights = random.randn({ 2, 2 }, { dtype = "float64" })
print(table.concat(weights.shape, " ")) -- 2 2
print(weights.dtype) -- LewaTorch.DType.Float64
```

### Draw a category and whole-number ids

```lua
local random = LewaTorch.random
random.manual_seed(7)
local probs = LewaTorch.tensor({ 0, 1, 0 })
local choice = random.multinomial(probs, 1)
local ids = random.randint(1, 4, { 3 })
print(table.concat(choice:to_table(), " ")) -- 1
print(table.concat(ids.shape, " ")) -- 3
print(ids.dtype) -- LewaTorch.DType.Int64
```

### Save a state and repeat the next draws

```lua
local random = LewaTorch.random
random.manual_seed(123)
local state = random.get_rng_state()
local first = random.rand({ 2 })
random.set_rng_state(state)
local second = random.rand({ 2 })
print(first:allclose(second, 0, 0)) -- true
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| Random values change between runs | No seed was set. | Call `LewaTorch.random.manual_seed(seed)` (or `LewaTorch.seed(seed)`) once before you draw values. |
| `manual_seed: expected an integer in 0..2147483647` | The seed is negative, too large, fractional, or not a number. | Pass a whole number from `0` to `2147483647`. |
| `randint needs numeric bounds with high > low` | A bound is missing or not a number, or `low` is not less than `high`. | Pass whole numbers with `high` greater than `low`. |
| `randint needs integer bounds with high > low` | A bound is a fraction. | Pass whole-number bounds. |
| `randint: high is required` | The call passed only a shape table as the first argument. | Pass `high` first, or pass `low, high` before the shape. |
| `multinomial: cannot sample more than categories without replacement` | `num_samples` is larger than the number of categories and `replacement` is `false`. | Pass `replacement = true`, or lower `num_samples`. |
| `multinomial: weights must have a positive sum` | All weights are zero or negative. | Give at least one positive weight. |
| `multinomial: input must be 1-D or 2-D` | The weight tensor has three or more dimensions. | Pass a 1-D or 2-D tensor. |
| `randperm: n must be a non-negative integer` | `n` is negative or a fraction. | Pass a whole number at least `0`. |
| `randint_like` fails with options and a high bound | Options landed in the `high` slot. | Pass all four slots: `randint_like(input, 0, high, opts)`. |
| `random_` seems to do nothing | You expected the in-place Tensor method. | `LewaTorch.random.random_` returns a new tensor. Use the returned value, or call the Tensor method `tensor:random_()`. |
| `set_rng_state` does not change anything | The value is not a number. | Pass a number, or use `manual_seed` to reseed both generators. |
| `LewaTorch.getSeed()` returns `nil` | No `LewaTorch.setSeed` or `LewaTorch.seed` call has run, or you seeded with `LewaTorch.random.manual_seed` instead. | Call `LewaTorch.setSeed(n)` first, or read `LewaTorch.random.initial_seed()`. |
| `poisson: rate must be non-negative` | `input` has a negative or NaN rate. | Pass only rates that are `0` or more. |
| `random.initial_seed()` does not equal the value passed to `LewaTorch.seed(n)` | `LewaTorch.seed(n)` keeps its own seed value. | Use `random.manual_seed(n)` when you want `initial_seed()` and `get_rng_state()` to return `n`. |

## Next steps

- [Namespaces hub](./namespaces.md): conventions shared by all namespaces.
- [FFT and signal](./namespaces-fft-signal.md): transforms, windows, and STFT helpers.
- [Distributions](./namespaces-distributions.md): distribution objects, constraints, and transforms.
- [Tensors](./tensors.md): tensor creation, shapes, and the Tensor method `random_`.
- [Reference](./reference.md): the full signature index.
