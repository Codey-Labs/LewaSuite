---
description: "Use LewaTorch diagnostics and extension tools: test assertions, benchmarks, dtype and size helpers, timing comparisons, watching values, debug memory tools, custom kernels, compiled graphs, and the verification suite."
---

# Diagnostics and Extending

This page covers the tools that help you test, measure, inspect, and extend LewaTorch. It explains test assertions, benchmarks, dtype and size helpers, timing comparisons, watching values during training, debug memory tools, custom number-level kernels, compiled graphs, and the built-in verification suite.

You do not need machine-learning knowledge to read this page. It explains each term in plain words. See [Tensors](./tensors.md) if you are new to tensors.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

The verification examples also require one extra module path, shown in their own snippets.

## What is on this page

| Task | Where it lives | Section |
| --- | --- | --- |
| Check that two results are close or exact | `LewaTorch.testing` | [Test assertions](#test-assertions) |
| Time a function or compare two functions | `LewaTorch.Utils.Debug.Benchmark` | [Benchmarks](#benchmarks) |
| Ask about dtype ranges | `LewaTorch.Utils.Memory.BitRange` | [Dtype range helpers](#dtype-range-helpers) |
| Format byte sizes | `LewaTorch.Utils.Memory.SizeString` | [Size strings](#size-strings) |
| Suggest a worker count | `LewaTorch.Utils.Parallel.SuggestWorkers` | [Parallel worker suggestion](#parallel-worker-suggestion) |
| Compare timings with a verdict | `LewaTorch.Diagnostics.Timing` | [Diagnostics](#diagnostics) |
| Monitor tensor values during training | `LewaTorch.Diagnostics.Watch` | [Diagnostics](#diagnostics) |
| Clear caches and read memory counters | `LewaTorch.debug` | [Debug memory tools](#debug-memory-tools) |
| Add your own number-level operation | `LewaTorch.RegisterKernel` | [Custom kernels](#custom-kernels) |
| Cache a function of tensors | `LewaTorch.Graph` | [Compiled graphs](#compiled-graphs) |
| Run the library self-check suite | `require(workspace.LewaTorch.Verification)` | [Verification suite](#verification-suite) |

`LewaTorch.Diagnostics.Metrics` is the same table as `LewaTorch.NN.Metrics`. It is a shortcut for code that imports one diagnostics namespace. The metric functions are documented in [Metrics and initializers](./nn-metrics-init.md).

## Test assertions

A test is code that checks your code. An assertion is a cheap check that raises an error when the result is wrong. `LewaTorch.testing` gives you two assertions. Use them in your own test scripts or before a long training run to confirm that a helper still works.

### assert_close

**Use case:** Confirm that two tensors or two numbers hold nearly the same values, allowing for small rounding differences.

`assert_close` compares two values and returns `true` when they are close. It raises an error when they are not close. Both values must be two `Tensor` objects or two plain numbers. You cannot mix a tensor and a number.

For each element, the check is:

```text
abs(actual - expected) <= atol + rtol * abs(expected)
```

The `atol` is an absolute tolerance: the allowed difference on any value. The `rtol` is a relative tolerance: the allowed difference scaled by the size of the expected value. You can also pass `msg`, a short label that is added to the start of every failure message.

```text
LewaTorch.testing.assert_close(actual, expected, opts?) -> boolean
```

Options for `opts`:

| Option | Type | Default | Effect |
| --- | --- | --- | --- |
| `rtol` | number | `1.3e-6` | Relative tolerance. Must be `>= 0`. |
| `atol` | number | `1e-5` | Absolute tolerance. Must be `>= 0`. |
| `equal_nan` | boolean | `false` | Treat `NaN` and `NaN` at the same position as equal. |
| `check_dtype` | boolean | `true` | Require both tensors to have the same dtype. |
| `msg` | string | `nil` | Prefix for failure messages. A message is shown as `msg: ...`. |

For tensors, `assert_close` also checks the dtype (unless you pass `check_dtype = false`), the number of dimensions, and every dimension size. A failed value check reports how many elements differ, the first bad flat index, both values, and the maximum difference.

```lua
local testing = LewaTorch.testing
local a = LewaTorch.tensor({ 1, 2 })
print(testing.assert_close(a, LewaTorch.tensor({ 1, 2 }))) -- true
print(testing.assert_close(1.000001, 1, { rtol = 1e-5 })) -- true

local ok, message = pcall(testing.assert_close, a, LewaTorch.tensor({ 1, 5 }))
print(ok, type(message)) -- false string
```

:::tip[Tips]

- Use `assert_close` for floating-point maths, where the same operation can produce tiny rounding differences.
- Use `msg` in large test files so a failure names the check.
- For exact checks, or for values such as strings and booleans, use `assert_equal`.

:::

:::warning[Gotchas]

- Both inputs must be two tensors or two numbers. A tensor paired with a number raises `assert_close: expected two Tensors (or two numbers), got ...`.
- A dtype mismatch raises even when every value is close. Pass `{ check_dtype = false }` only when the difference is deliberate.
- `opts` must be a table. A negative or non-number `rtol` or `atol` raises an error.
- `equal_nan` is off by default. Two `NaN` values count as different unless you pass `{ equal_nan = true }`.

:::

### assert_equal

**Use case:** Confirm that two values are exactly equal, with no tolerance.

`assert_equal` checks exact equality and returns `true`. It raises an error on the first difference. For tensors, it checks the dtype, the shape, and every value. Both tensors must have the same dtype. For two numbers, `NaN` counts as equal to `NaN`. For all other values (booleans, strings, tables), it uses plain Lua equality `==`.

```text
LewaTorch.testing.assert_equal(actual, expected, opts?) -> boolean
```

`opts` takes one optional field: `msg`, a string prefix for error messages.

```lua
local testing = LewaTorch.testing
print(testing.assert_equal(LewaTorch.tensor({ 3, 4 }), LewaTorch.tensor({ 3, 4 }))) -- true
print(testing.assert_equal("cat", "cat", { msg = "word check" })) -- true

local ok = pcall(testing.assert_equal, LewaTorch.tensor({ 1 }), 1)
print(ok) -- false
```

:::warning[Gotchas]

- If either value is a tensor, both must be tensors. A tensor paired with a number raises an error.
- Tensors must have the same dtype. An `Int64` tensor and a `Float32` tensor fail even when their numbers match.
- Do not use `assert_equal` for floating-point results that may differ by rounding. Use `assert_close`.
- Non-tensor values are compared with `==`. Two separate tables with the same entries are not equal, because each table is a different object.

:::

:::note[Note]

- `NaN` equals `NaN` here, in both numbers and tensors.

:::

## Benchmarks

A benchmark times code. `LewaTorch.Utils.Debug.Benchmark` gives you two helpers. `TimeIt` times one function. `Compare` times two functions and prints a summary line.

A warmup run is an untimed call before the timed calls. It lets one-time setup and caches finish before you measure. This library keeps the warmup small.

### Benchmark.TimeIt(iters, fn, warmup?)

**Use case:** Measure how long one function takes over several runs.

`TimeIt` calls `fn` a number of warmup times, then calls `fn` exactly `iters` times and records each duration. It returns a table of statistics in seconds. The timing uses `os.clock()`. Extra calls to `fn` should not change your data, so keep `fn` focused on the operation you want to measure.

```text
LewaTorch.Utils.Debug.Benchmark.TimeIt(iters, fn, warmup?) -> BenchmarkStats
```

`warmup` defaults to `math.min(iters, 3)`. `iters` must be at least `1`. The returned table has these fields:

| Field | Meaning |
| --- | --- |
| `iters` | Number of timed calls. |
| `warmup` | Number of untimed warmup calls. |
| `total` | Total time of the timed calls, in seconds. |
| `mean` | Average time per timed call, in seconds. |
| `min` | Fastest timed call, in seconds. |
| `max` | Slowest timed call, in seconds. |

```lua
local Benchmark = LewaTorch.Utils.Debug.Benchmark
local stats = Benchmark.TimeIt(5, function()
    local sum = 0
    for i = 1, 100 do
        sum = sum + i
    end
end)

print(stats.iters, stats.warmup) -- 5 3
print(type(stats.mean), type(stats.min), type(stats.max)) -- number number number
```

:::tip[Tip]

- For a verdict between two functions, use `Benchmark.Compare` or `Diagnostics.Timing.compare`.

:::

:::warning[Gotchas]

- `iters = 0` raises `Benchmark.TimeIt needs iters >= 1`.
- A single slow run raises `mean` and `max`. Read `min` too when you want the fastest observed time.
- Keep the measured closure small. Do not include setup work that you do not want to time.

:::

:::note[Note]

- The warmup count is `math.min(iters, 3)` when you omit the third argument. For `iters = 1`, the warmup count is `1`.

:::

### Benchmark.Compare(aName, fnA, bName, fnB, iters?)

**Use case:** Time two functions and get the speed ratio and the faster name.

`Compare` runs `Benchmark.TimeIt` on `fnA` and then on `fnB`, using the same `iters` count. `iters` defaults to `10`. Each `TimeIt` call uses its own default warmup. `Compare` prints one line that starts with `[Benchmark]` and contains the mean and minimum time of each side and the speedup. It returns a table.

```text
LewaTorch.Utils.Debug.Benchmark.Compare(aName, fnA, bName, fnB, iters?) -> BenchmarkComparison
```

The returned table has these fields:

| Field | Meaning |
| --- | --- |
| `a` | The `BenchmarkStats` table for `fnA`. |
| `b` | The `BenchmarkStats` table for `fnB`. |
| `speedup` | `a.mean / b.mean` when both means are greater than zero. |
| `faster` | `bName` when `speedup >= 1`, otherwise `aName`. |

```lua
local Benchmark = LewaTorch.Utils.Debug.Benchmark
local result = Benchmark.Compare(
    "add", function() local x = 1 + 1 end,
    "loop", function()
        local sum = 0
        for i = 1, 100 do
            sum = sum + i
        end
    end,
    5
)

print(result.a.iters, result.b.iters) -- 5 5
print(type(result.speedup), type(result.faster)) -- number string
```

:::warning[Gotchas]

- `Compare` times `fnA` fully before `fnB`, so machine drift can affect one side. Use `Diagnostics.Timing.compare` when you need a safer verdict.
- Small differences are noise. Use enough iterations and enough work per call.
- The `faster` field always names one of the two sides. When the result is close, treat the winner as noise.
- `Compare` prints its own summary line. Do not print the returned table directly.

:::

## Dtype range helpers

A dtype is the type of each number in a tensor, such as `Float32` or `Int8`. Each dtype has a smallest and largest value it can hold, plus a bit width. `LewaTorch.Utils.Memory.BitRange` answers questions about these limits.

`BitRange.Get` returns a table with these fields:

| Field | Meaning |
| --- | --- |
| `min`, `max` | Smallest and largest value the dtype can hold. |
| `bits` | Number of bits per element. |
| `signed` | True when the dtype can hold negative values. |
| `isFloat` | True for a floating-point dtype. |
| `isInteger` | True for a whole-number dtype. |
| `isBoolean` | True for the boolean dtype. |
| `label` | The dtype name, such as `"Float32"`. |
| `smallestPositive`, `epsilon` | Present for floating-point dtypes only. |

Results are cached. The `Int128` and `UInt128` limits are approximate, and the large 64-bit limits do not fit exactly in a Lua number.

### BitRange.Get(dtype)

**Use case:** Read every stored fact about one dtype.

`Get` returns the cached info table for a dtype value from `LewaTorch.Enums.DType`. An unknown value raises `BitRange: Unknown dtype: ...`.

```text
LewaTorch.Utils.Memory.BitRange.Get(dtype) -> BitRangeResult
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType
local info = BitRange.Get(DType.Int8)

print(info.label, info.min, info.max, info.bits) -- Int8 -128 127 8
print(info.signed, info.isInteger, info.isFloat) -- true true false
```

:::warning[Gotchas]

- Pass a `DType` value such as `LewaTorch.Enums.DType.Float32`, not a string name.
- The returned table is cached and shared. Treat it as read-only.
- The `Int64` and `UInt64` limits are too large for exact Lua numbers. Do not rely on their last digits.

:::

:::note[Note]

- The 128-bit limits are approximate by design.

:::

### BitRange.ListAll()

**Use case:** Get the info table for every dtype at once.

`ListAll` returns a map from each `DType` value to its info table. It fills the cache for all 15 dtypes before it returns.

```text
LewaTorch.Utils.Memory.BitRange.ListAll() -> {[DType]: BitRangeResult}
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType
local all = BitRange.ListAll()

local count = 0
for _ in pairs(all) do
    count = count + 1
end
print(count) -- 15
print(all[DType.UInt8].max) -- 255
```

:::warning[Gotcha]

- The map is keyed by dtype values, not by label strings.

:::

:::note[Note]

- `ListAll` also updates the internal cache used by the other functions.

:::

### BitRange.ListAllSorted()

**Use case:** Get every dtype as an ordered list for display or loops.

`ListAllSorted` returns an array. Each entry has `dtype`, `label`, `min`, `max`, `bits`, `signed`, `isFloat`, `isInteger`, and `isBoolean`. Entries are sorted by `bits` from smallest to largest, and by `label` alphabetically when bit widths match.

```text
LewaTorch.Utils.Memory.BitRange.ListAllSorted() -> { {dtype, label, min, max, bits, signed, isFloat, isInteger, isBoolean} }
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local list = BitRange.ListAllSorted()

print(#list) -- 15
print(list[1].label, list[1].bits) -- Bool 1
print(list[2].label, list[2].bits) -- Int8 8
```

:::note[Notes]

- The sort key is bit width first, then the label text. `Bool` is first because it uses one bit.
- Each entry is a new table with copies of the scalar fields. Changing a field in the list does not change the cache.

:::

### BitRange.Min(dtype)

**Use case:** Read the smallest value a dtype can hold.

`Min` returns the `min` field of `BitRange.Get(dtype)`. The result is a number.

```text
LewaTorch.Utils.Memory.BitRange.Min(dtype) -> number
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType

print(BitRange.Min(DType.Float16)) -- -65504
print(BitRange.Min(DType.UInt8)) -- 0
```

:::warning[Gotcha]

- Unknown dtype values raise the same error as `BitRange.Get`.

:::

:::note[Note]

- For unsigned dtypes the minimum is `0`.

:::

### BitRange.Max(dtype)

**Use case:** Read the largest value a dtype can hold.

`Max` returns the `max` field of `BitRange.Get(dtype)`. The result is a number.

```text
LewaTorch.Utils.Memory.BitRange.Max(dtype) -> number
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType

print(BitRange.Max(DType.Int8)) -- 127
print(BitRange.Max(DType.UInt16)) -- 65535
```

:::tip[Tip]

- Use `Clamp` or `CanRepresent` before a cast to avoid an out-of-range value.

:::

:::warning[Gotcha]

- The limits for `Int128`, `UInt128`, `Int64`, and `UInt64` are approximate or not exact in Lua numbers.

:::

### BitRange.Bits(dtype)

**Use case:** Read the bit width of a dtype.

`Bits` returns how many bits one element of the dtype uses. This is not always a multiple of eight: `Bool` reports `1`.

```text
LewaTorch.Utils.Memory.BitRange.Bits(dtype) -> number
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType

print(BitRange.Bits(DType.Float32)) -- 32
print(BitRange.Bits(DType.Bool)) -- 1
```

:::warning[Gotcha]

- `Bits` gives bits, not bytes. To get the byte size of a tensor, use `tensor:nbytes()`.

:::

### BitRange.IsSigned(dtype)

**Use case:** Check whether a dtype can hold negative values.

`IsSigned` returns `true` for signed integer and floating-point dtypes, and `false` for unsigned integer and boolean dtypes.

```text
LewaTorch.Utils.Memory.BitRange.IsSigned(dtype) -> boolean
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType

print(BitRange.IsSigned(DType.Int8)) -- true
print(BitRange.IsSigned(DType.UInt8)) -- false
```

:::note[Notes]

- Floating-point dtypes are signed, so `IsSigned` returns `true` for `Float32`.
- `Bool` is not signed.

:::

### BitRange.IsFloat(dtype)

**Use case:** Check whether a dtype holds floating-point numbers.

`IsFloat` returns `true` for `Float16`, `Float32`, `Float64`, and `BFloat16`. It returns `false` for integer and boolean dtypes.

```text
LewaTorch.Utils.Memory.BitRange.IsFloat(dtype) -> boolean
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType

print(BitRange.IsFloat(DType.Float32)) -- true
print(BitRange.IsFloat(DType.Int32)) -- false
```

:::tip[Tip]

- Use this check before you enable gradients or call functions that need floating-point values.

:::

:::warning[Gotcha]

- `IsFloat` is not the same as `IsSigned`: a signed integer dtype is not a float dtype.

:::

### BitRange.IsInteger(dtype)

**Use case:** Check whether a dtype holds whole numbers.

`IsInteger` returns `true` for every signed and unsigned integer dtype. It returns `false` for floating-point and boolean dtypes.

```text
LewaTorch.Utils.Memory.BitRange.IsInteger(dtype) -> boolean
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType

print(BitRange.IsInteger(DType.Int64)) -- true
print(BitRange.IsInteger(DType.Float32)) -- false
```

:::tip[Tip]

- Use integer dtypes for index tensors, class IDs, and token IDs.

:::

:::note[Note]

- `Bool` is neither an integer nor a float dtype.

:::

### BitRange.IsBoolean(dtype)

**Use case:** Check whether a dtype stores only true and false values.

`IsBoolean` returns `true` only for `LewaTorch.Enums.DType.Bool`.

```text
LewaTorch.Utils.Memory.BitRange.IsBoolean(dtype) -> boolean
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType

print(BitRange.IsBoolean(DType.Bool)) -- true
print(BitRange.IsBoolean(DType.Int8)) -- false
```

:::note[Note]

- Comparison methods such as `eq` return tensors with the `Bool` dtype.

:::

### BitRange.Clamp(value, dtype)

**Use case:** Limit a number to the range that a dtype can store.

`Clamp` returns `value` when it is inside the dtype range. It returns the dtype minimum when `value` is too small, and the dtype maximum when `value` is too large. The value comes first and the dtype comes second.

```text
LewaTorch.Utils.Memory.BitRange.Clamp(value, dtype) -> number
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType

print(BitRange.Clamp(300, DType.Int8)) -- 127
print(BitRange.Clamp(-300, DType.Int8)) -- -128
print(BitRange.Clamp(42, DType.Int8)) -- 42
```

:::tip[Tip]

- Use `CanRepresent` when you want to test a value without changing it.

:::

:::warning[Gotchas]

- The argument order is `(value, dtype)`. Putting the dtype first raises an error.
- `Clamp` saturates the value. It does not wrap around and it does not round to a whole number.

:::

### BitRange.CanRepresent(value, dtype)

**Use case:** Check whether a value is inside the numeric range of a dtype.

`CanRepresent` returns `true` when `value >= min` and `value <= max` for the dtype. It returns `false` otherwise.

```text
LewaTorch.Utils.Memory.BitRange.CanRepresent(value, dtype) -> boolean
```

```lua
local BitRange = LewaTorch.Utils.Memory.BitRange
local DType = LewaTorch.Enums.DType

print(BitRange.CanRepresent(127, DType.Int8)) -- true
print(BitRange.CanRepresent(300, DType.Int8)) -- false
```

:::tip[Tip]

- To store an out-of-range value on purpose, use `Clamp` first.

:::

:::warning[Gotcha]

- `CanRepresent` checks only the range. `CanRepresent(1.5, DType.Int8)` returns `true` because 1.5 is between -128 and 127. It does not check that the value is a whole number or exactly representable by the dtype.

:::

:::note[Note]

- The argument order is `(value, dtype)`.

:::

## Size strings

`LewaTorch.Utils.Memory.SizeString` turns byte counts into short text such as `4.00KB`. Units are `B`, `KB`, `MB`, `GB`, `TB`, `PB`, `EB`, `ZB`, and `YB`, with steps of 1024. A value below 1024 bytes is shown in bytes with no decimal part. Larger values show the requested number of decimals, default `2`.

### SizeString.Format(bytes, decimals?)

**Use case:** Show a byte count as readable text.

`Format` converts a number of bytes to a string. Negative values keep a minus sign. `decimals` defaults to `2`. `decimals` controls the number of digits after the decimal point for units above bytes.

```text
LewaTorch.Utils.Memory.SizeString.Format(bytes, decimals?) -> string
```

```lua
local SizeString = LewaTorch.Utils.Memory.SizeString

print(SizeString.Format(512)) -- 512B
print(SizeString.Format(1024)) -- 1.00KB
print(SizeString.Format(1536, 1)) -- 1.5KB
print(SizeString.Format(-1024)) -- -1.00KB
```

:::warning[Gotchas]

- Bytes below 1024 always print as whole bytes, such as `512B`. The `decimals` value does not apply there.
- The step is 1024, not 1000. `Format(1000)` returns `1000B`.

:::

:::note[Note]

- `Format(0)` returns `0B`.

:::

### SizeString.Tensor(tensor, decimals?)

**Use case:** Show the memory size of one tensor.

`Tensor` reads the tensor byte size with `tensor:nbytes()` and formats it with `Format`. The result is a string such as `4.00KB`.

```text
LewaTorch.Utils.Memory.SizeString.Tensor(tensor, decimals?) -> string
```

```lua
local SizeString = LewaTorch.Utils.Memory.SizeString
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })

print(SizeString.Tensor(t)) -- 16B
print(SizeString.Tensor(LewaTorch.tensor({ 1, 2, 3, 4, 5 }))) -- 20B
```

:::warning[Gotcha]

- Pass a tensor whose storage is still alive. A destroyed tensor cannot report its size.

:::

:::note[Note]

- The size depends on dtype. A `Float32` tensor with 1024 elements takes 4096 bytes; a `Float64` tensor with the same shape takes 8192 bytes.

:::

### SizeString.ShapeAndSize(tensor, decimals?)

**Use case:** Show the shape and memory size of a tensor in one string.

`ShapeAndSize` joins the shape sizes with the multiplication sign `×`, then adds the formatted size in parentheses.

```text
LewaTorch.Utils.Memory.SizeString.ShapeAndSize(tensor, decimals?) -> string
```

```lua
local SizeString = LewaTorch.Utils.Memory.SizeString
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })

print(SizeString.ShapeAndSize(t)) -- 2×3 (24B)
print(SizeString.ShapeAndSize(LewaTorch.tensor({ 1, 2, 3, 4 }))) -- 4 (16B)
```

:::warning[Gotcha]

- A scalar tensor has an empty shape, so the shape part is an empty string. Read `tensor.shape` yourself when you need exact text.

:::

:::note[Note]

- The size part uses the same rules as `Format` and `Tensor`.

:::

### SizeString.ByElements(numel, byteSize, decimals?)

**Use case:** Format a size before you have a tensor, such as when you plan an allocation.

`ByElements` multiplies `numel` by `byteSize` and formats the product with `Format`. `byteSize` is the number of bytes per element.

```text
LewaTorch.Utils.Memory.SizeString.ByElements(numel, byteSize, decimals?) -> string
```

```lua
local SizeString = LewaTorch.Utils.Memory.SizeString

print(SizeString.ByElements(1024, 4)) -- 4.00KB
print(SizeString.ByElements(1024, 8)) -- 8.00KB
```

:::warning[Gotchas]

- `byteSize` is bytes per element, not bits. For `Float32`, pass `4`. For `Float64`, pass `8`.
- `numel` and `byteSize` must be numbers. The helper does not check that they are whole numbers or positive.

:::

## Parallel worker suggestion

`LewaTorch.Utils.Parallel.SuggestWorkers.Suggest` suggests how many workers to use for a given element count. A worker is a separate task that can process part of the data. This helper returns advice only. It does not start workers, and it does not change any tensor setting.

The defaults are `maxWorkers = 4` and `minElementsPerWorker = 4096`. Each worker should own at least `minElementsPerWorker` elements so that the overhead of starting it pays off.

### SuggestWorkers.Suggest(numel, opts?)

**Use case:** Pick a sensible worker count for a large tensor operation.

`Suggest` returns a whole number from `1` to `maxWorkers`. The rule is `math.min(maxWorkers, math.floor(numel / minElementsPerWorker))`, with a minimum of `1`. A result of `1` means "stay sequential".

```text
LewaTorch.Utils.Parallel.SuggestWorkers.Suggest(numel, opts?) -> number
```

`opts` takes these optional fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `maxWorkers` | `4` | Largest worker count to suggest. |
| `minElementsPerWorker` | `4096` | Smallest element count that justifies one worker. |

```lua
local SuggestWorkers = LewaTorch.Utils.Parallel.SuggestWorkers

print(SuggestWorkers.Suggest(1000000)) -- 4
print(SuggestWorkers.Suggest(1000)) -- 1
print(SuggestWorkers.Suggest(1000000, { maxWorkers = 8 })) -- 8
print(SuggestWorkers.Suggest(8192, { minElementsPerWorker = 4096 })) -- 2
```

:::warning[Gotchas]

- `numel` must be `>= 0`. `maxWorkers` and `minElementsPerWorker` must be `>= 1`. Bad values raise an error that names the field.
- Reading the result does not start any work. Pass it to the option that uses workers if you need parallelism.

:::

:::note[Notes]

- The helper never returns more than `maxWorkers`, even when `numel` is huge.
- It rounds down with `math.floor`, so a value below `minElementsPerWorker` returns `1`.

:::

## Diagnostics

`LewaTorch.Diagnostics` holds tools that observe your code while it runs. It has these members:

- `Metrics`: the same table as `LewaTorch.NN.Metrics`.
- `Timing`: compares two functions with alternating run order and returns a verdict.
- `Watch`: stores compact running statistics for named tensors.
- `watch`, `records`, `summary`, and `reset`: shortcuts to the same functions on `Diagnostics.Watch`.

Timing is easy to get wrong. A single timing of function A and a single timing of function B can swap places between runs because of machine load, caches, and order. `Timing.compare` handles that by running the functions in both orders and only reporting a ratio when both orders agree.

### Timing.compare(label, fnA, fnB, opts?)

**Use case:** Decide which of two functions is faster, with a safety margin for noise.

`compare` times `fnA` and `fnB` in alternating order. It first guards against very slow steps. Then it discards one warmup call per side. Then it runs `pairs` pairs of calls: on odd pairs it runs A and then B, and on even pairs it runs B and then A. It takes the median of each side, computes the ratio for each order, and gives a verdict.

```text
LewaTorch.Diagnostics.Timing.compare(label, fnA, fnB, opts?) -> TimingResult
```

`opts` fields:

| Field | Default | Effect |
| --- | --- | --- |
| `pairs` | `5` | Number of A/B pairs to run. |
| `tolerance` | `0.15` | How far a ratio must be from `1` before one side counts as faster. |
| `warmup` | `true` | Discard one warmup call per side before the timed pairs. Pass `false` to skip that. |
| `maxStepMs` | `150` | Budget in milliseconds for one call. A single call over this limit stops the measurement before the timed pairs. Pass `0` or a negative number to turn the guard off. |

The budget guard calls each side once before the timed pairs. If one call takes more than `maxStepMs` milliseconds, `compare` stops and returns a result with `verdict = "unmeasured"`, a `reason` string, `pairs = 0`, and empty `rawA` and `rawB`. It does not return a ratio from a cut-off measurement.

A normal result has these fields:

| Field | Meaning |
| --- | --- |
| `label` | The label you passed in. |
| `verdict` | `"B slower"`, `"B faster"`, `"within noise"`, or `"unmeasured"`. |
| `ratio` | `medianB / medianA` when the verdict is `"B faster"` or `"B slower"`. `nil` otherwise. |
| `medianA`, `medianB` | Median time for each side, in seconds. |
| `spreadA`, `spreadB` | Spread of each side relative to its median. |
| `ratioFirstOrder`, `ratioSecondOrder` | The ratio of medians for each ordering block. |
| `tolerance` | The tolerance used. |
| `pairs` | Number of pairs requested. |
| `warmup` | Whether warmup ran. |
| `maxStepMs` | The step budget used. |
| `rawA`, `rawB` | All raw samples for each side, in seconds. |

An unmeasured result also has `reason`, `probed`, and `refusedAfterFirst`.

```lua
local Timing = LewaTorch.Diagnostics.Timing
local result = Timing.compare(
    "add vs loop",
    function() local x = 1 + 1 end,
    function()
        local sum = 0
        for i = 1, 100 do
            sum = sum + i
        end
    end
)

print(result.pairs, result.warmup) -- 5 true
print(type(result.verdict), type(result.rawA), type(result.rawB)) -- string table table
```

:::tip[Tip]

- Use `Timing.format(result)` to turn a result into one readable line.

:::

:::warning[Gotchas]

- Small work often lands in `"within noise"`. That is a valid answer: the data does not prove a difference. Use larger work or more pairs.
- A single call over `maxStepMs` gives `"unmeasured"` quickly. Raise `maxStepMs`, make the work smaller, or pass `{ maxStepMs = 0 }` to turn the guard off.
- `ratio` is `nil` for `"within noise"` and `"unmeasured"`. Check `result.ratio ~= nil` before you use it.

:::

:::note[Notes]

- A ratio is reported only when both ordering blocks agree in direction and are close enough. The tolerance applies to the ratios, not to the raw seconds.
- The clock here is `os.clock()`. It measures work, not wall-clock waiting, so it is a fair comparison for CPU-bound code.

:::

### Timing.judge(aFirst, bFirst, aSecond, bSecond, tol?)

**Use case:** Apply the same timing verdict rules to your own samples without reading the clock.

`judge` is a pure function. It takes two sample arrays for the first ordering block (`aFirst`, `bFirst`) and two for the second ordering block (`aSecond`, `bSecond`). It combines both A arrays for `medianA` and both B arrays for `medianB`. It computes `ratioFirstOrder = median(bFirst) / median(aFirst)` and `ratioSecondOrder = median(bSecond) / median(aSecond)`. It then returns the verdict, ratio, medians, both order ratios, whether the blocks agree, and the tolerance. `tol` defaults to `0.15`.

```text
LewaTorch.Diagnostics.Timing.judge(aFirst, bFirst, aSecond, bSecond, tol?) -> TimingJudgement
```

```lua
local Timing = LewaTorch.Diagnostics.Timing
local judgement = Timing.judge(
    { 100, 100 }, { 200, 200 },
    { 100, 100 }, { 200, 200 }
)

print(judgement.verdict, judgement.ratio, judgement.agree) -- B slower 2 true
print(judgement.tolerance) -- 0.15
```

:::note[Notes]

- `aFirst` and `bFirst` are the samples from runs where A ran first. `aSecond` and `bSecond` are the samples from runs where B ran first.
- The verdict is `"B slower"` when both order ratios are above `1 + tol`, and `"B faster"` when both are below `1 - tol`. Both blocks must also agree closely enough. Otherwise the verdict is `"within noise"`.
- `ratio` is `medianB / medianA` when the verdict names a faster side. Otherwise it is `nil`.
- `judge` never reads the clock, so you can test it with fixed numbers.
- Empty sample arrays give zeros and a `"within noise"` verdict.

:::

### Timing.format(result)

**Use case:** Turn a timing result into one short report line.

`format` returns a string with the label, both medians in milliseconds, both spreads as percentages, both order ratios, the verdict, and the ratio when one exists.

```text
LewaTorch.Diagnostics.Timing.format(result) -> string
```

```lua
local Timing = LewaTorch.Diagnostics.Timing
local result = {
    label = "demo",
    verdict = "B faster",
    ratio = 0.5,
    medianA = 0.002,
    medianB = 0.001,
    spreadA = 0.05,
    spreadB = 0.04,
    ratioFirstOrder = 0.5,
    ratioSecondOrder = 0.5,
}

print(Timing.format(result))
-- demo: A=2.000ms B=1.000ms spread=5%/4% order=0.50/0.50 -> B faster ratio=0.50x
```

:::tip[Tip]

- `format` reads fields from the table it is given. Pass a `TimingResult` from `compare` to see the real numbers.

:::

:::note[Notes]

- `medianA` and `medianB` are converted from seconds to milliseconds in the output.
- Spreads are shown as whole percentages. Ratios use two decimals.
- When `ratio` is `nil`, the ` ratio=...x` part is omitted.

:::

### Diagnostics.watch(name, tensor, opts?)

**Use case:** Record compact statistics for a named tensor while training, without keeping a history of tensors.

`watch` folds one snapshot of `tensor` into the current open step for `name`. It keeps only running numbers: count, mean, minimum, maximum, sparsity, and a small histogram. It does not keep the tensor or its elements. Multiple calls with the same name in one step combine into one record after you call `Watch.step()`. Memory use stays small no matter how many steps you run.

`Diagnostics.Watch.watch` is the same function as `Diagnostics.watch`.

```text
LewaTorch.Diagnostics.watch(name, tensor, opts?) -> WatchRecord
```

`opts` field: `bins`, a positive whole number, default `8`. The snapshot has these fields:

| Field | Meaning |
| --- | --- |
| `name` | The name you passed. |
| `step` | Current step number. It starts at `1`. |
| `count` | Number of elements folded into this name in the current step. |
| `mean` | Mean of the folded elements. |
| `min`, `max` | Smallest and largest folded values. |
| `sparsity` | Fraction of folded values that equal zero. |
| `hist` | Array of bin counts with `bins` entries. |

```lua
local Diagnostics = LewaTorch.Diagnostics
local record = Diagnostics.watch("loss", LewaTorch.tensor({ 0.5, 1.5 }))

print(record.name, record.step) -- loss 1
print(record.count, record.mean) -- 2 1
print(#record.hist) -- 8
```

:::tip[Tip]

- Call `Watch.step()` at the end of each training step and `Diagnostics.summary()` at the end of an epoch.

:::

:::warning[Gotchas]

- `name` must be a non-empty string. A bad name raises `watch: name must be a non-empty string`.
- `tensor` must be a `Tensor`. A plain table raises `watch: tensor must be a Tensor`.
- `bins` must be a positive whole number. The error is `watch: bins must be a positive integer`.
- Keep the same `bins` value for a name until the step closes. Changing it within one step raises `watch: bins for '<name>' changed within one step (<old> -> <new>)`.
- All stats are module-level shared state. Call `Diagnostics.reset()` at the start of a new independent test or run so old data does not mix in.

:::

:::note[Note]

- `watch` returns a snapshot copy. Changing the returned table does not change the stored stats.

:::

### Diagnostics.records(name?)

**Use case:** Read a copy of what is currently open in the step.

`records` returns snapshots of the open step only. It does not return past steps. With `name`, it returns an array with one snapshot for that name, or an empty array when the name has no open data. Without `name`, it returns a map from each open name to an array with one snapshot. Each snapshot is a new copy.

```text
LewaTorch.Diagnostics.records(name?) -> {WatchRecord} | {[string]: {WatchRecord}}
```

```lua
local Diagnostics = LewaTorch.Diagnostics
Diagnostics.reset()
Diagnostics.watch("loss", LewaTorch.tensor({ 1, 2, 3 }))

local open = Diagnostics.records("loss")
print(#open, open[1].count) -- 1 3
```

:::note[Notes]

- A name that has no open step data returns an empty array `{}`. Calling `records` never creates state.
- `records` does not close the step. The same data stays open until `Watch.step()`, `Diagnostics.summary()`, or `Diagnostics.reset()`.
- After `Watch.step()`, the open-step data is empty. Use `Diagnostics.summary()` to get epoch totals.
- The returned snapshots are copies. Editing them does not change future records.

:::

### Diagnostics.summary(label?)

**Use case:** Finish an epoch, print one summary line per watched name, and start fresh.

`summary` first closes the open step by calling `Watch.step()`. It then builds one line for each name that has epoch records. Each line starts with `[watch <label>]` and shows `steps`, `n`, `mean`, `min`, `max`, `sparsity`, and `lastHist`. It prints the report through the current printer (the `print` function by default), then resets all watch state including the step counter. When there are no records, the report is `[watch <label>] no records`. It returns the report string. `label` defaults to `"epoch"`.

```text
LewaTorch.Diagnostics.summary(label?) -> string
```

```lua
local Diagnostics = LewaTorch.Diagnostics
Diagnostics.reset()
Diagnostics.watch("loss", LewaTorch.tensor({ 2 }))
local report = Diagnostics.summary("train") -- prints a [watch train] loss ... line
print(type(report)) -- string
```

:::tip[Tip]

- The report goes to the active printer. Use `Watch.setPrinter` to capture it instead of printing.

:::

:::warning[Gotchas]

- `summary` clears the epoch. Read `records` or `stats` before you call it if you need those values.
- `summary` counts as the step boundary. Do not call `Watch.step()` right before it unless you want an extra empty step.

:::

:::note[Note]

- The step counter resets to `1` after `summary`, because the internal state is reset.

:::

### Diagnostics.reset()

**Use case:** Throw away all watch state and start a new clean run.

`reset` clears the open-step accumulators, the epoch totals, the name order, and resets the step counter to `1`. It returns nothing. `Diagnostics.Watch.reset` is the same function.

```text
LewaTorch.Diagnostics.reset() -> ()
```

```lua
local Diagnostics = LewaTorch.Diagnostics
Diagnostics.watch("loss", LewaTorch.tensor({ 1 }))
Diagnostics.reset()

print(next(Diagnostics.records()) == nil) -- true
```

:::tip[Tip]

- Use `reset` between separate tests or before a new training run.

:::

:::note[Note]

- `reset` does not change the printer set by `setPrinter`.

:::

### Watch.step()

**Use case:** Mark the end of one training step so the next `watch` call starts a fresh record.

`step` closes the open accumulators for every name and folds each one into the epoch totals. It then advances the step number. A record keeps one entry per name: watching the same name several times inside one step adds to that entry. Watching a name after `step` creates a new open accumulator for the next step. It returns nothing.

```text
LewaTorch.Diagnostics.Watch.step() -> ()
```

```lua
local Diagnostics = LewaTorch.Diagnostics
local Watch = Diagnostics.Watch
Diagnostics.reset()
Diagnostics.watch("loss", LewaTorch.tensor({ 1 }))
Watch.step()

print(next(Diagnostics.records()) == nil) -- true
```

:::tip[Tip]

- Call `Watch.step` once at the end of each training loop iteration, after you watch the values from that iteration.

:::

:::warning[Gotcha]

- `Diagnostics.summary` calls `Watch.step` itself, so a manual call just before `summary` adds an extra step boundary.

:::

:::note[Note]

- This `step` is the boundary of a monitoring step, not the optimizer step. The optimizer has its own `step()`.

:::

### Watch.stats()

**Use case:** Check how much memory the watch state is using without reading tensors.

`stats` returns a table that describes the watch storage: `names` is the number of distinct names in the current epoch, `steps` is the number of closed steps since the last reset, `current` is the number of names with an open step accumulator, and `histCells` is the total number of histogram cells stored.

```text
LewaTorch.Diagnostics.Watch.stats() -> {names, steps, current, histCells}
```

```lua
local Diagnostics = LewaTorch.Diagnostics
local Watch = Diagnostics.Watch
Diagnostics.reset()
Diagnostics.watch("x", LewaTorch.tensor({ 1, 2 }))

local stats = Watch.stats()
print(stats.names, stats.steps, stats.current, stats.histCells) -- 1 0 1 8
```

:::note[Notes]

- The `steps` count goes up when `Watch.step()` runs and returns to zero after `summary` or `reset`.
- `current` counts only names that have an open step accumulator. It drops to zero after `Watch.step()`.
- `histCells` grows with names and with `bins`. It does not grow with the number of steps.
- `stats` returns a new table each call.

:::

### Watch.setPrinter(fn?)

**Use case:** Send the `summary` report to your own logger instead of the default print output.

`setPrinter` changes where `summary` writes its report. Pass a function that takes one string. Pass `nil` to restore the default `print` function. Any other value raises `watch: printer must be a function or nil`.

```text
LewaTorch.Diagnostics.Watch.setPrinter(fn?) -> ()
```

```lua
local Diagnostics = LewaTorch.Diagnostics
local Watch = Diagnostics.Watch
local lines = {}

Watch.setPrinter(function(line)
    table.insert(lines, line)
end)
Diagnostics.reset()
Diagnostics.watch("loss", LewaTorch.tensor({ 1 }))
Diagnostics.summary("demo")
Watch.setPrinter(nil)

print(#lines) -- 1
```

:::tip[Tip]

- Pass `nil` when you finish so later code prints normally again.

:::

:::warning[Gotcha]

- `setPrinter` does not clear watch state. Call `reset` yourself when you need a fresh start.

:::

:::note[Note]

- The printer only receives the full report string from `summary`. It is called once per `summary` call, even when the report has several lines.

:::

## Debug memory tools

`LewaTorch.debug` clears internal caches and reports memory counters. The caches hold dispatch tables, compiled plans, captured graph builders, worker pools, and other data that grows during heavy use. Trimming them can free memory between jobs and benchmark runs. Trimming never destroys a tensor you still hold.

### debug.trimMemory()

**Use case:** Clear internal caches after a big job or between benchmark groups.

`trimMemory` clears the internal caches listed below and reports how many entries were dropped.

```text
LewaTorch.debug.trimMemory() -> TrimReport
```

It returns a table with these fields:

| Field | Meaning |
| --- | --- |
| `beforeKB`, `afterKB` | Values of `gcinfo()` in kilobytes before and after the trim. |
| `droppedKernels` | Dispatch cache entries removed. |
| `droppedTensors` | Tensor identity entries removed. |
| `droppedPlans` | Cached autograd path plans removed. |
| `droppedCapture` | `1` when a capture builder was cleared, otherwise `0`. |
| `droppedProfiles` | Profiler state entries removed. |
| `droppedCompiled` | Compiled cache entries removed. |
| `droppedWorkers` | Worker pool and scheduler queue entries cleared. |
| `droppedChecks` | Verification failure accumulators cleared. |

```lua
local trimmed = LewaTorch.debug.trimMemory()
print(type(trimmed.droppedKernels), trimmed.afterKB >= 0) -- number true
```

:::tip[Tip]

- Run it between benchmark groups so caches from one group do not affect the next.

:::

:::warning[Gotcha]

- `trimMemory` does not destroy tensors you still hold, and it does not free storage those tensors use. Drop your own references first if you want memory back.

:::

:::note[Notes]

- `afterKB` is the `gcinfo()` value right after the trim. Garbage collection can lower it later.
- While `Verification.Run()` is active, verification failures are kept so a running suite does not lose a failed check. The count for that cache stays `0`.

:::

### debug.resetStats()

**Use case:** Clear the internal statistics counters before a new measurement session.

`resetStats` clears every global counter whose name is listed in `debug.STAT_KEYS`. It returns a map of the names that existed before the reset, each set to `true`. Names that did not exist are not in the map. Cleared counters are removed rather than set to zero; each place that uses one creates it again on next use.

```text
LewaTorch.debug.resetStats() -> {[string]: boolean}
```

```lua
local cleared = LewaTorch.debug.resetStats()
print(type(cleared)) -- table
print(LewaTorch.debug.STAT_KEYS[1]) -- __lewaTorchGemmCopies
```

:::tip[Tip]

- Call it before a benchmark or verification run so old counts do not mix into new results.

:::

:::note[Notes]

- The returned map tells you what was present and removed. It can be empty.
- `resetStats` does not clear watch state, verification failures, or tensor data.

:::

### debug.memoryReport()

**Use case:** Read a quick snapshot of memory and internal counters.

`memoryReport` returns a table with `gcinfoKB` (always a number, from `gcinfo()`), `gemmStats` (a table or `nil`), and `liveTensors` (a `{ count, bytes }` table or `nil`). `gemmStats` is the raw statistics table for matrix-multiply copies when it exists. `liveTensors` is summed from the live tensor tracking table when that table exists; otherwise it is `nil`.

```text
LewaTorch.debug.memoryReport() -> { gcinfoKB, gemmStats?, liveTensors? }
```

```lua
local report = LewaTorch.debug.memoryReport()
print(type(report.gcinfoKB)) -- number
print(report.liveTensors == nil or type(report.liveTensors) == "table") -- true
```

:::tip[Tip]

- Reading the report does not clear anything. Use `trimMemory` to clear caches and `resetStats` to clear counters.

:::

:::warning[Gotchas]

- `gemmStats` and `liveTensors` can be `nil`. Check them before you index them.
- The `gemmStats` table is not a copy of the data; do not change it.

:::

### debug.STAT_KEYS

**Use case:** See which global counters `resetStats` can clear.

`debug.STAT_KEYS` is an array of the counter and flag names that the library stores in `_G`. `resetStats` loops over this array. The list is:

```text
__lewaTorchGemmCopies
__lewaTorchGemmStats
__lewaTorchAccumStats
__lewaTorchBcastStats
__lewaTorchBcastDisable
__lewaTorchMaskedSelectFast
__lewaTorchCloneFastHits
__lewaTorchCEFlatReasons
__lewaTorchCEFlatLast
__lewaTorchCEFlatRead
```

```lua
local keys = LewaTorch.debug.STAT_KEYS
print(#keys) -- 10
print(keys[1]) -- __lewaTorchGemmCopies
```

:::warning[Gotchas]

- Read the list; do not edit it. `resetStats` depends on its contents.
- These are global counters shared across the whole place. Do not write to them from game code.

:::

## Custom kernels

A built-in operation is a function that works on tensors, such as `add` or `sum`. A custom kernel lets you add your own operation at the number level. Your kernel receives plain tables of numbers, loops over them in Lua, and writes the output numbers. You can also give a backward function so the operation takes part in gradients.

Use a custom kernel when you need a number rule that you cannot express with existing tensor methods, or when you want one tight loop over plain numbers. Use normal tensor methods for everything else.

Each registered kernel has a name that is global for the whole session. Pick a unique name, such as one with your project prefix, and register it once.

### RegisterKernel(spec)

**Use case:** Add a reusable number-level operation to LewaTorch.

`RegisterKernel` validates the spec, registers the operation, and returns a callable. The callable takes one tensor per declared input, plus an optional trailing params table, and returns one tensor per declared output.

```text
LewaTorch.RegisterKernel(spec: KernelSpec) -> KernelCallable
```

Fields of the `spec` table:

| Field | Type | Notes |
| --- | --- | --- |
| `name` | string | Required. Must be non-empty and must not match a built-in operation or another custom kernel. |
| `inputs` | number | Required. Positive whole number of input tensors. |
| `forward` | function | Required. Takes `ctx`, returns one number table per output. |
| `outputs` | number | Optional. Positive whole number of outputs. Default `1`. |
| `backward` | function | Optional. Takes `ctx`, returns one gradient number table per input. Without it, the operation has no gradient rule. |
| `dtype` | `DType` or string | Optional. Output dtype as a value or dtype name. Default is the dtype of input 1. |
| `shape` | shape rule | Optional. One shape, a list of one shape per output, or a function `(inputShapes) -> shape or shape list`. Default copies input 1's shape to every output. |
| `params` | table | Optional. Default parameters. Keys map to numbers, booleans, strings, or `{number}` arrays. |

`ctx` is the numeric context passed to `forward` and `backward`:

| Field or method | Meaning |
| --- | --- |
| `ctx.input(index)` | Reads input number `index` (1-based). Returns a number table with keys `0 .. numel - 1`. |
| `ctx.output(index)` | Returns the writable number table for output `index` in `forward`. In `backward`, it returns the writable gradient table for forward input `index`. Indexes are 1-based. |
| `ctx.start`, `ctx.finish` | The first index and the one-past-last index of the part to process. Loop `for i = ctx.start, ctx.finish - 1 do`. |
| `ctx.numel` | Number of elements in the first output in `forward`. In `backward`, the number of elements in the incoming gradient. |
| `ctx.shape` | Shape of the first output in `forward`, or of the incoming gradient in `backward`. |
| `ctx.outputShapes` | List of output shapes. In `backward`, the gradient output shape for each input. |
| `ctx.inputShapes` | List of input shapes. In `backward`, input shapes plus the incoming gradient shape at index `inputs + 1`. |
| `ctx.params` | The parameter table for this call: the trailing table when you pass one, otherwise the spec's default `params` table. |
| `ctx.outputIndex` | In `backward` only: which forward output is receiving the gradient (1-based). |
| `ctx.outputCount` | In `backward` only: number of forward outputs. |

```lua
local double = LewaTorch.RegisterKernel({
    name = "example_double",
    inputs = 1,
    forward = function(ctx)
        local x = ctx.input(1)
        local y = ctx.output(1)
        for i = ctx.start, ctx.finish - 1 do
            y[i] = x[i] * 2
        end
        return y
    end,
    backward = function(ctx)
        local incoming = ctx.input(2)
        local grad = ctx.output(1)
        for i = ctx.start, ctx.finish - 1 do
            grad[i] = incoming[i] * 2
        end
        return grad
    end,
})

local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, true)
local y = double(x):sum()
y:backward()
print(table.concat(x.grad:to_table(), " ")) -- 2 2 2
```

:::tip[Tip]

- Pass changing values through `params` instead of capturing changing globals in the closure.

:::

:::warning[Gotchas]

- Loop from `ctx.start` to `ctx.finish - 1`. The runtime can split work into chunks, and only that range is yours in a call.
- `ctx.input` and `ctx.output` take 1-based tensor numbers. The number tables they return use 0-based keys from `0` to `numel - 1`.
- `forward` must return exactly `outputs` number tables. With one output, return that output table. Missing an output value raises `did not write output index ...`.
- `backward` runs once for each forward output that receives a gradient. `ctx.input(inputs + 1)` is the incoming gradient. Return exactly one gradient table per forward input, in input order. The runtime ignores gradient entries for inputs that do not need gradients.
- Give `backward` when you want gradients through the kernel. Without it, the operation is not differentiable.
- The registered callable takes the input tensors first and an optional params table last. The params table replaces the spec default for that call; the two tables are not merged.
- Register once per session. The name is global, and a duplicate or built-in name raises an error. Use a unique prefix such as your project name.
- When one kernel has several outputs with different shapes, use `ctx.outputShapes` for their sizes. `ctx.shape` and `ctx.numel` describe output 1 only.

:::

:::note[Note]

- Autograd adds gradients from every output when a kernel has several outputs.

:::

## Compiled graphs

`LewaTorch.Graph(fn)` wraps a function of tensors into a compiled graph. The first call for a given input signature (the shape and dtype of every input) captures the function and compiles it. Later calls with the same signature replay the cached plan without compiling again. A new signature compiles and caches its own plan.

Use a compiled graph for a fixed tensor function that you call many times with the same shapes, such as a block inside a loop. The wrapped function is recorded as it runs, so keep it pure: use out-of-place operations. In-place operations raise during capture.

### LewaTorch.Graph(fn)

**Use case:** Prepare a function of tensors for cached replay.

`Graph` checks that `fn` is a function and returns a compiled graph object. It does not run `fn` yet. A non-function argument raises `LewaTorch.Graph: argument 1 must be a function, got <type>`.

```text
LewaTorch.Graph(fn) -> CompiledGraph
```

```lua
local g = LewaTorch.Graph(function(x)
    return x:add(1)
end)

print(type(g), type(g.execute)) -- table function
```

:::warning[Gotchas]

- `Graph` only wraps functions that take and return plain `Tensor` values. `FlowTensor` inputs are rejected at execute time.
- The wrapped function must use out-of-place operations only. In-place methods raise during capture.
- The wrapped function must take at least one `Tensor` and return one `Tensor`.

:::

:::note[Note]

- The function is captured (run) on the first `execute` or call for a new input signature, not inside `LewaTorch.Graph`.

:::

### graph:execute(...)

**Use case:** Run the compiled function on input tensors.

`execute` takes one or more `Tensor` arguments. The first time it sees a shape and dtype signature, it captures the wrapped function, compiles a kernel, stores it, and runs it. Later calls with the same signature run the stored kernel. It returns the result of the wrapped function. The method accepts no arguments as an error (`compiled graph needs input tensors`), a non-tensor argument as an error (`compiled graph execute needs Tensors (arg <n>)`), and a `FlowTensor` as `LewaTorch.Graph does not support FlowTensor inputs yet (use Tensor inputs)`.

```text
graph:execute(...Tensor) -> Tensor
```

```lua
local g = LewaTorch.Graph(function(x)
    return x:add(1)
end)

local x = LewaTorch.tensor({ 1, 2, 3 })
local y = g:execute(x)
print(table.concat(y:to_table(), " ")) -- 2 3 4
```

:::warning[Gotchas]

- The wrapped function is captured on the first call for a signature. Any side effect in the wrapped function runs during capture, so avoid side effects.
- `execute` requires at least one tensor argument.

:::

:::note[Note]

- The cache key is the shape and dtype of each input. A different shape or a different dtype creates a new plan.

:::

### graph(...)

**Use case:** Call the graph with the same syntax as a function.

A compiled graph is callable. `graph(x)` does the same work as `graph:execute(x)` through the `__call` metamethod.

```text
graph(...Tensor) -> Tensor
```

```lua
local g = LewaTorch.Graph(function(x)
    return x:add(1)
end)

local x = LewaTorch.tensor({ 1, 2, 3 })
local y = g(x)
print(table.concat(y:to_table(), " ")) -- 2 3 4
```

:::warning[Gotcha]

- The call form has the same argument rules as `execute`: one or more `Tensor` values, no `FlowTensor`.

:::

:::note[Note]

- The call form and `:execute(...)` share the same cache.

:::

### graph:cacheSize()

**Use case:** Check how many input signatures the graph has compiled.

`cacheSize` returns the number of cached plans. Each distinct input shape and dtype signature counts as one. It returns `0` before the first call.

```text
graph:cacheSize() -> number
```

```lua
local g = LewaTorch.Graph(function(x)
    return x:add(1)
end)
g(LewaTorch.tensor({ 1, 2, 3 }))
g(LewaTorch.tensor({ 4, 5, 6 }))

print(g:cacheSize()) -- 1
```

:::tip[Tip]

- A new shape or dtype adds a new entry. Use `graph:clear()` when shapes change often and the cache grows.

:::

:::note[Note]

- Two inputs with the same shape and dtype share one cache entry, even when their values differ.

:::

### graph:clear()

**Use case:** Drop all cached plans and free the memory they use.

`clear` removes every cached plan from this graph. It returns nothing. The next `execute` or call compiles again. The wrapped function itself stays.

```text
graph:clear() -> ()
```

```lua
local g = LewaTorch.Graph(function(x)
    return x:add(1)
end)
g(LewaTorch.tensor({ 1, 2, 3 }))
g:clear()

print(g:cacheSize()) -- 0
```

:::tip[Tip]

- After `clear`, the next call with the same input shapes compiles a new plan. Use it when input shapes vary a lot or between benchmark groups.

:::

:::note[Note]

- `clear` affects only this graph object.

:::

### compile()

**Use case:** Mark a tensor so operations that use it can reuse cached kernel dispatches.

`compile()` checks the tensor, marks it as compiled, and returns the same tensor. It does not change the values or the shape.

When every tensor input of an operation is marked compiled, the operation looks up its kernel in a shared dispatch cache. A later operation with the same operation name, dtype, and device reuses the stored kernel. The result is also marked compiled, so a chain of operations on compiled tensors keeps the mark. Operations with any unmarked input run the normal path. The kernels and results are the same either way, so compiled values match normal values.

```text
t:compile() -> Tensor
```

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local out = t:compile()
print(rawequal(out, t)) -- true
print(t:debug().compiled) -- true
```

:::tip[Tip]

- Use `t:debug().compiled` to read the flag. `debug` is documented in [Tensors](./tensors.md).

:::

:::warning[Gotchas]

- A destroyed tensor raises `compile on destroyed tensor`.
- An invalid tensor raises `compile: invalid tensor (<reason>)`.
- The mark spreads to results only when every tensor input has it. Use it for repeated work with the same shapes and dtypes.

:::

:::note[Notes]

- The method marks the tensor in place and returns the same tensor.
- A compiled tensor is still a normal `Tensor`. Creation, display, and field reads work the same way.

:::

## Verification suite

LewaTorch includes a large verification suite. It checks many behavior claims about the library against the live implementation. It is a self-check for the library itself, not a replacement for your own tests. Run it in a Roblox place after the module tree is installed. It is large, so run it during development or after engine changes, not inside a game loop or in a hot path.

The suite lives in the `Verification` and `VerificationAPI` modules. Require them by their module path. They are not fields on the root table.

### Verification.Run()

**Use case:** Run the complete library self-check suite and read the results table.

`Run()` resets the compiled router cache and a few counters at the start, runs every check group, prints a summary line, and prints one `FAIL ...` line for each failure.

```text
Verification.Run() -> VerificationResult
```

It returns a table with these fields:

| Field | Meaning |
| --- | --- |
| `passed`, `failed` | Counts of passed and failed checks. |
| `failures` | Array of failure messages. A check failure is recorded here; it does not stop the run. |
| `modules` | Map of per-module pass counts. |
| `claims`, `covered` | Counts from the registry sweep. |
| `uncovered`, `detached`, `backfail` | Arrays of claim labels from the registry sweep. |

Calling `Run()` while another run is active raises `Verification.Run is already active`.

```lua
local Verification = require(workspace.LewaTorch.Verification)
local result = Verification.Run() -- prints a [suite:run] summary line

print(result.passed >= 0, type(result.failures)) -- true table
print(result.failed == 0) -- true when every check passes
```

:::warning[Gotchas]

- The suite prints the summary line, then one `FAIL ...` line for each failure. A failed check is recorded, not raised, so read `result.failed` and `result.failures`.
- Do not call `Run()` while another `Run()` is active.
- The suite resets router and counter state at the start. Do not call it inside a benchmark or in the middle of a training loop.

:::

:::note[Notes]

- The module also exposes test-kit helpers (`Verification.mkIndex`, `Verification.mkDtype`, `Verification.checkKit`, `Verification.KILL_SWITCHES`) that its internal check groups use. Normal code does not need them.
- `trimMemory` keeps recorded failures while a run is active, so a trim cannot erase a failure from a running suite.

:::

### Verification.Bench()

**Use case:** Print a small set of fixed timing numbers for comparing machines or builds.

`Bench()` runs five fixed workloads without assertions and prints one `[bench] <label> best ... ms median ... ms` line for each.

```text
Verification.Bench() -> {[string]: number}
```

It returns a table that maps each workload name to its best time in milliseconds. The workload keys are `storeFlat`, `cross`, `cdist`, `pool2d`, and `kron`.

```lua
local Verification = require(workspace.LewaTorch.Verification)
local times = Verification.Bench() -- prints five [bench] lines

print(type(times.pool2d)) -- number
```

:::warning[Gotchas]

- These are timing numbers only. They do not check correctness.
- Times depend on the machine and its current load. Compare runs on the same machine in the same session.
- `Verification.Run()` does not call `Bench()` by default. Call `Bench()` directly when you need it.

:::

### Verification.ClearAccumulators()

**Use case:** Clear the recorded verification failure list between runs.

`ClearAccumulators` removes every recorded failure message and returns how many were removed. While `Verification.Run()` is active, it refuses to clear and returns `0` so a running suite does not lose a failure.

```text
Verification.ClearAccumulators() -> number
```

```lua
local Verification = require(workspace.LewaTorch.Verification)
local removed = Verification.ClearAccumulators()
print(type(removed)) -- number
```

:::tip[Tip]

- Call it outside a run, between test sessions.

:::

:::note[Notes]

- `debug.trimMemory` calls this function as part of its cleanup.
- It clears only the failure list. It does not reset watch state or statistics counters.

:::

### VerificationAPI.Run(kit)

**Use case:** Run the API compatibility pin group by itself.

`VerificationAPI.Run(kit)` is the dispatcher for the API pin checks. It seeds the library with `424242`, calls the three pin parts in order with the same context, and returns the total number of pins run. `kit` is the shared helper table that `Verification.Run()` passes to the pin modules. For everyday use, call `Verification.Run()`: it builds the kit and runs this dispatcher for you.

```text
VerificationAPI.Run(kit) -> number
```

```lua
local VerificationAPI = require(workspace.LewaTorch.VerificationAPI)
print(type(VerificationAPI.Run)) -- function
```

:::warning[Gotcha]

- Calling `Run(kit)` directly with an incomplete kit fails when a pin asks for a missing helper.

:::

:::note[Notes]

- `Verification.Run()` is the normal entry point. It builds the helper table and calls `VerificationAPI.Run` inside the full suite.
- The dispatcher seeds the random generator with `424242` before it runs the pins.

:::

## Combine the methods

The sections above show each tool on its own. These recipes mix them into small full examples. Every recipe assumes `local LewaTorch = require(workspace.LewaTorch)`.

### Check a computation in a test

Build a tensor with a literal table, compute a result with one method, and check it with `testing.assert_close`.

```lua
local testing = LewaTorch.testing
local x = LewaTorch.tensor({ 1, 2, 3 })
local got = x:add(10)

testing.assert_close(got, LewaTorch.tensor({ 11, 12, 13 }))
print("close check passed") -- close check passed
```

### Compare two ways to sum

Use `Benchmark.Compare` with two closures over the same tensor. The benchmark prints its own summary line.

```lua
local Benchmark = LewaTorch.Utils.Debug.Benchmark
local data = LewaTorch.tensor({ 1, 2, 3, 4 })

local result = Benchmark.Compare(
    "sum method", function()
        local _ = data:sum()
    end,
    "get loop", function()
        local total = 0
        for i = 1, data.numel do
            total = total + data:get({ i })
        end
        return total
    end,
    20
)

print(result.a.iters, result.b.iters) -- 20 20
print(type(result.speedup), type(result.faster)) -- number string
```

### Watch values through a few steps

Watch a value in each loop step, check the storage stats, then print the epoch report with `Diagnostics.summary`.

```lua
local Diagnostics = LewaTorch.Diagnostics
local Watch = Diagnostics.Watch

Diagnostics.reset()
for step = 1, 3 do
    Diagnostics.watch("loss", LewaTorch.tensor({ 3 - step }))
    Watch.step()
end

local stats = Watch.stats()
print(stats.names, stats.steps) -- 1 3

local report = Diagnostics.summary("demo") -- prints one [watch demo] loss line
print(type(report)) -- string
```

### Compile a small tensor function

Wrap two out-of-place operations in `LewaTorch.Graph`, run the function twice with the same shape, then clear the cache.

```lua
local g = LewaTorch.Graph(function(x)
    local doubled = x:mul(2)
    return doubled:add(1)
end)

local x = LewaTorch.tensor({ 1, 2, 3 })
local y = g:execute(x)
print(table.concat(y:to_table(), " ")) -- 3 5 7
print(g:cacheSize()) -- 1

local again = g(x)
print(g:cacheSize()) -- 1
g:clear()
print(g:cacheSize()) -- 0
```

### Trim caches and report memory

Clear caches after a job, clear the statistics counters, and read the memory report. Check optional fields before you use them.

```lua
local trimmed = LewaTorch.debug.trimMemory()
local cleared = LewaTorch.debug.resetStats()
local report = LewaTorch.debug.memoryReport()

print(type(trimmed.droppedKernels), type(cleared)) -- number table
print(type(report.gcinfoKB)) -- number
print(report.liveTensors == nil or type(report.liveTensors) == "table") -- true
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `assert_close: expected two Tensors (or two numbers)` | You passed a table, string, boolean, or a tensor paired with a number. | Pass two tensors or two numbers. Use `assert_equal` for other values. |
| `assert_close` fails on a dtype mismatch | The default `check_dtype = true` requires equal dtypes. | Cast one side or pass `{ check_dtype = false }` when the difference is intentional. |
| `assert_close` fails on two NaNs | `equal_nan` is `false` by default. | Pass `{ equal_nan = true }`. |
| `assert_equal` fails on floating-point values | Exact comparison does not allow rounding. | Use `assert_close` for floats. |
| `Benchmark.TimeIt needs iters >= 1` | `iters` was zero or negative. | Pass a whole number of at least `1`. |
| A timing result says `"within noise"` | The difference is too small or the samples vary too much. | Use more work per call or more pairs. |
| A timing result says `"unmeasured"` | One call took more than `maxStepMs` milliseconds. | Raise `maxStepMs`, make the work smaller, or pass `{ maxStepMs = 0 }` to turn off the guard. |
| `watch: bins for '<name>' changed within one step` | A name used two different `bins` values before the step closed. | Use one `bins` value per name until `Watch.step()`, `summary`, or `reset`. |
| Watch stats look old in a new test | Watch state is shared module state. | Call `Diagnostics.reset()` at the start of the test. |
| `Diagnostics.summary()` clears the data | `summary` resets the state after it builds the report. | Read `records` or `stats` before you call `summary`. |
| `watch: tensor must be a Tensor` | You passed a plain table or a number. | Wrap the data in `LewaTorch.tensor({...})` before you watch it. |
| `RegisterKernel: '<name>' is already a built-in operation` | The name matches a built-in operation. | Pick a unique name with your own prefix. |
| `...: did not write output index ...` in a kernel | The forward loop skipped a value or used the wrong range. | Loop from `ctx.start` to `ctx.finish - 1` and write every index in that range. |
| `...: backward must return ... gradient table(s)` | The backward function returned the wrong number of tables. | Return one gradient table per forward input, in input order. |
| `LewaTorch.Graph does not support FlowTensor inputs yet` | You passed a `FlowTensor` to a compiled graph. | Pass a plain `Tensor`; operate on `.tensor` outside the graph. |
| A method raises during graph capture | The wrapped function uses an in-place method. | Use out-of-place methods inside the graph function. |
| `BitRange.Clamp` returns a wrong value | You passed the dtype first. | Pass `(value, dtype)` in that order. |
| `CanRepresent(1.5, DType.Int8)` returns `true` | `CanRepresent` checks range only, not whole-number storage. | Check the whole-number rule yourself, or round the value before casting. |
| `SuggestWorkers` raises an error about `numel`, `maxWorkers`, or `minElementsPerWorker` | A value was negative or zero where a positive value is required. | Pass `numel >= 0`, `maxWorkers >= 1`, and `minElementsPerWorker >= 1`. |
| `debug.memoryReport()` fields are `nil` | `gemmStats` and `liveTensors` exist only when their data exists. | Check `~= nil` before you index them. |
| `trimMemory` leaves `afterKB` high | Live tensors still use the storage. | Drop your references first; trimming clears only caches. |
| `Verification.Run is already active` | Another `Run()` is still running. | Wait for the first run to finish. |
| `Verification.ClearAccumulators()` returns `0` during a run | Clearing is refused while `Verification.Run` is active. | Call it outside a run. |

## Next steps

- [Tensors](./tensors.md): create tensors and use their fields, indexing, and operators.
- [Autograd](./autograd.md): gradients, `backward`, graphs, AMP, and `func`.
- [Neural Network Functions](./nn.md): activations, normalization, losses, and functional operations.
- [Metrics and initializers](./nn-metrics-init.md): the metric functions and initializer functions behind `Diagnostics.Metrics`.
- [Reference](./reference.md): enums, shared types, and the complete function and method indexes.
