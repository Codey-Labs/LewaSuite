---
description: "Learn what a tensor is and how to create, convert, inspect, index, and compare tensors in LewaTorch, with one subsection per feature."
---

# Tensors

This page is the starting point for tensors in LewaTorch. It assumes you know basic Luau only. You do not need to know tensors, machine learning, PyTorch, or NumPy.

Each feature below has its own subsection: what it is for, how it works, an example that uses only that feature, and tips or gotchas when they matter. The last section, [Combine the methods](#combine-the-methods), shows how to mix features after you learn them one by one.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

In examples, `to_table()` and `item()` are used only to print results. They have their own subsections below. Global Lua helpers such as `print`, `table.concat`, `tostring`, and `type` are not part of the LewaTorch API.

## What is a tensor?

A tensor is a grid of numbers. It is a Lua table with extra rules and extra tools.

- A 0-D tensor holds one number and has shape `{}`.
- A 1-D tensor is a list of numbers. Example: `{ 1, 2, 3 }` has shape `{ 3 }`.
- A 2-D tensor is a grid with rows and columns. Example: `{ { 1, 2, 3 }, { 4, 5, 6 } }` has shape `{ 2, 3 }`: two rows, three columns each.
- A 3-D tensor is a stack of grids. Example: two grids of shape `{ 2, 3 }` make shape `{ 2, 2, 3 }`.
- A tensor can have any number of dimensions. Each dimension is also called an axis.

The **shape** is a table with one size for each dimension. The **number of dimensions** is also called the **rank**. A shape of `{ 2, 3 }` has rank `2`.

:::warning[Indexing starts at 1]

Row `1` is the first row. Column `2` is the second column. Index `0` is not valid. Many other languages start at 0, but Luau and LewaTorch start at 1.

:::

Numbers are stored in **row-major order**: the whole first row, then the whole second row, and so on. For shape `{ 2, 3 }`, logical flat positions `1 2 3 4 5 6` are the two rows `1 2 3` and `4 5 6`.

### Shape, strides, and offset in plain words

A tensor does not always own its numbers directly. It holds three directions plus a starting point:

- **shape**: how many elements lie along each dimension.
- **strides**: how many elements to skip to move one step along each dimension. For shape `{ 2, 3 }`, the strides are `{ 3, 1 }`. Moving down one row skips `3` positions. Moving right one column skips `1` position.
- **offset**: where the first element starts inside the shared buffer. In this implementation the `offset` field counts **bytes**, not elements. `elemOffset()` returns the same position in elements. For a new tensor, both are `0`.

Two tensors can look at the same buffer with different shape, strides, or offset. A tensor that looks at another tensor's buffer is called a **view**. A **copy** owns a new buffer.

### Dtype in plain words

Every element has the same **dtype** (data type), such as a number with 32 bits of precision (`Float32`) or a whole-number type (`Int64`). The default dtype is `Float32`.

The dtype is fixed for the whole tensor. Assigning a value that needs a different type does not change the dtype; you convert the tensor instead.

### Views and copies

A **view** shares its storage with another tensor. If you change the view, the base tensor changes too. A **copy** has its own storage, so changing the copy does not change the base.

A tensor is **contiguous** when its elements sit in the buffer in row-major order without gaps. New tensors are contiguous. Slices, transposes, and dimension reorders can make a non-contiguous view. `is_contiguous()` checks this, and `contiguous()` gives you a contiguous tensor.

### The trailing underscore rule

A method whose name ends with `_` changes the tensor in place and returns the same tensor. A method without the underscore returns a new tensor and leaves the source unchanged.

Here are two different methods with the same idea:

```text
t:copy_(source) -- changes t in place
t:to(dtype)     -- returns a new tensor; t does not change
```

### Broadcasting in plain words

**Broadcasting** repeats smaller tensors so an operation can combine them without copying data by hand. A number works with every element of a tensor. A tensor with shape `{ 3 }` works with a tensor of shape `{ 2, 3 }` because the row is applied to each of the two rows.

The rule is: line up the shapes from the right end. Each pair of sizes must be equal, or one of them must be `1`. A size `1` stretches to match the other size. Missing leading dimensions count as size `1`. A pair that fails this rule raises an error. The [Broadcasting rules](#broadcasting-rules) section shows the details.

### Which creation function should I use?

| You need | Use |
| --- | --- |
| A tensor from a Lua table or a single number | [`LewaTorch.tensor`](#lewatorchtensor-and-lewatorchnew) or [`LewaTorch(...)`](#lewatorchdata-shape-requires_grad-dtype) |
| A grid filled with zeros or ones | [`LewaTorch.zeros`](#lewatorchzerosshape-requires_grad-dtype) or [`LewaTorch.ones`](#lewatorchonesshape-requires_grad-dtype) |
| A grid filled with one repeated value | [`LewaTorch.full`](#lewatorchfullshape-value-requires_grad-dtype) |
| Random numbers | [`LewaTorch.rand`](#lewatorchrandshape-min-max-requires_grad-dtype), [`LewaTorch.randn`](#lewatorchrandnshape-mean-std-requires_grad-dtype), or [`LewaTorch.randint`](#lewatorchrandintlow-high-shape-requires_grad-dtype) |
| An evenly spaced number line | [`LewaTorch.arange`](#lewatorcharangestart-stop-step-requires_grad-dtype) or [`LewaTorch.linspace`](#lewatorchlinspacestart-stop-steps-requires_grad-dtype) |
| An identity matrix (ones on the main diagonal, zeros elsewhere) | [`LewaTorch.eye`](#lewatorcheyen-requires_grad-dtype) |
| A tensor from raw Float64 bytes | [`LewaTorch.from_buffer`](#lewatorchfrom_bufferbuf-shape-requires_grad-dtype) |

## Create a tensor

### LewaTorch.tensor and LewaTorch.new

**Use case:** Make a tensor from a Lua number or table. This is the most direct way to put known values into a tensor.

`LewaTorch.new` and `LewaTorch.tensor` are the same function. The `tensor` name is the one most code uses. You can also call the module table itself as [`LewaTorch(...)`](#lewatorchdata-shape-requires_grad-dtype).

```text
LewaTorch.tensor(data: number | {number} | {boolean}, shape?: {number}, requires_grad?: boolean, dtype?: DType | string) -> Tensor
LewaTorch.new(...) -> Tensor -- same function
```

What the input means:

- A number with no shape makes shape `{ 1 }`, filled with that number.
- A number with a shape makes that shape, filled with that number.
- A nested table with no shape takes its shape from the table. Every row must be the same length at every depth.
- A table with a shape is flattened in row-major order and poured into that shape. The shape is not inferred from the nesting in this case.

```lua
local D = LewaTorch.Enums.DType

local a = LewaTorch.tensor(5)
local b = LewaTorch.tensor(3, { 2, 2 })
local c = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local d = LewaTorch.tensor({ 1, 2, 3, 4 }, { 2, 2 })
local e = LewaTorch.tensor({ true, false, true }, nil, nil, D.Bool)

print(table.concat(a.shape, " "))                            -- 1
print(table.concat(b.shape, " "))                            -- 2 2
print(table.concat(b:to_table(), " "))                       -- 3 3 3 3
print(table.concat(c.shape, " "))                            -- 2 3
print(d:to_table()[3])                                      -- 3
print(e.dtype)                                              -- LewaTorch.DType.Bool
```

The argument order is `data, shape, requires_grad, dtype`. To give a dtype without `requires_grad`, pass `nil` for `requires_grad`: `LewaTorch.tensor(data, nil, nil, D.Float64)`. A dtype placed in the `requires_grad` slot raises an error.

:::tip[Tip]

- Set the seed before random work when you need repeatable results. See [Getting Started](./getting-started.md).

:::

:::warning[Gotchas]

- Ragged nested tables raise an error that names the row and its expected length.
- More values than the shape can hold raise an error such as `values do not fit shape [2x2] of 4`.
- Booleans need a `Bool` dtype. A boolean entry in a `Float32` tensor raises an error.
- Values with fractions in an integer dtype tensor are truncated toward zero when written.
- `LewaTorch.new` and `LewaTorch(...)` do not take another tensor as data. A Tensor in the `data` slot raises an error that tells you to use `tensor:clone()`. To copy a tensor, use [`clone()`](#clone) or call it as [`x()`](#call-a-tensor-x).

:::

:::note[Note]

- A table with fewer values than the shape can hold leaves the rest at the tensor's starting zeros.

:::

### LewaTorch(data, shape?, requires_grad?, dtype?)

**Use case:** Create a tensor with a short call, such as `LewaTorch({ 1, 2, 3 })`. This form calls the module table itself.

Calling `LewaTorch` does the same work as [`LewaTorch.new`](#lewatorchtensor-and-lewatorchnew) and `LewaTorch.tensor`. It takes the same arguments. The data is a number or a table. Booleans need a `Bool` dtype. To copy an existing tensor, call the tensor itself: [`x()`](#call-a-tensor-x).

```text
LewaTorch(data: number | {number} | {boolean}, shape?: {number}, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

```lua
local D = LewaTorch.Enums.DType

local a = LewaTorch(7)
local b = LewaTorch({ 1, 2, 3, 4 }, { 2, 2 }, true, D.Float64)

print(table.concat(a.shape, " "))      -- 1
print(a:get({ 1 }))                    -- 7
print(table.concat(b.shape, " "))      -- 2 2
print(b.requires_grad, b.dtype)        -- true LewaTorch.DType.Float64
print(table.concat(b:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tips]

- Use `LewaTorch(...)` when you want a short line, such as `local x = LewaTorch({ 1, 2, 3 })`.
- The argument order is `data, shape, requires_grad, dtype`, the same as `LewaTorch.new`.

:::

:::warning[Gotcha]

- `LewaTorch(tensor)` raises an error. The data must be a number or a table, not a Tensor. To copy a tensor, call it as `tensor()` or use `tensor:clone()`.

:::

:::note[Note]

- `LewaTorch.new`, `LewaTorch.tensor`, and `LewaTorch(...)` all make the same tensor.

:::

### LewaTorch.zeros(shape, requires_grad?, dtype?)

**Use case:** Make a tensor where every element starts as `0`.

```text
LewaTorch.zeros(shape: {number}, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

`shape` is a table of sizes. The default dtype is `Float32`. `requires_grad` is the second argument and `dtype` is the third.

```lua
local t = LewaTorch.zeros({ 2, 3 })
print(table.concat(t.shape, " ")) -- 2 3
print(table.concat(t:to_table(), " ")) -- 0 0 0 0 0 0
print(t.numel, t.dtype) -- 6 LewaTorch.DType.Float32
```

:::tip[Tips]

- `zeros` is the usual starting point for a buffer you will fill later.
- To use another dtype, pass `nil` for `requires_grad`: `LewaTorch.zeros({ 2, 2 }, nil, "float64")`.

:::

:::warning[Gotcha]

- A missing shape table raises an error. Pass `{ n }` for a 1-D tensor.

:::

### LewaTorch.ones(shape, requires_grad?, dtype?)

**Use case:** Make a tensor where every element starts as `1`.

```text
LewaTorch.ones(shape: {number}, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

This has the same argument order as `zeros`, but fills every element with `1`.

```lua
local t = LewaTorch.ones({ 2, 2 })
print(table.concat(t:to_table(), " ")) -- 1 1 1 1
print(t.dtype) -- LewaTorch.DType.Float32
```

:::tip[Tip]

- To get integer ones, pass an integer dtype as the third argument.

:::

:::warning[Gotcha]

- `ones` is useful for masks and starting values, but it is not an identity matrix. For that, use [`LewaTorch.eye`](#lewatorcheyen-requires_grad-dtype).

:::

### LewaTorch.full(shape, value, requires_grad?, dtype?)

**Use case:** Make a tensor filled with one value that is part of the problem, such as `-1` for a mask or `0.5` for a starting weight.

```text
LewaTorch.full(shape: {number}, value: number, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

`value` must be a number. It fills every element.

```lua
local t = LewaTorch.full({ 2, 3 }, 0.5)
print(table.concat(t:to_table(), " ")) -- 0.5 0.5 0.5 0.5 0.5 0.5
print(table.concat(t.shape, " ")) -- 2 3
```

:::warning[Gotchas]

- A non-number `value` raises an error that names the argument.
- `full` takes a number, not a tensor. Use `zeros` and then write values when each cell differs.

:::

### LewaTorch.rand(shape, min?, max?, requires_grad?, dtype?)

**Use case:** Make a tensor of random decimal numbers in a range. Random starting values are common in training.

```text
LewaTorch.rand(shape: {number}, min?: number, max?: number, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

Values are uniform in `[min, max)`: `min` is included, `max` is excluded. The defaults are `min = 0` and `max = 1`.

```lua
LewaTorch.seed(42)

local t = LewaTorch.rand({ 4 }, 0, 1)
print(t.numel, t.dtype) -- 4 LewaTorch.DType.Float32
print(t:to_table()[1] >= 0 and t:to_table()[1] < 1) -- true
```

:::tip[Tips]

- Call `LewaTorch.seed(n)` before this call when you need the same values on every run.
- To get a tensor with the same shape and dtype as another tensor, build it with `zeros(shape, false, other.dtype)`.

:::

:::warning[Gotcha]

- `min` and `max` must be finite numbers, and `max` must be greater than `min`.

:::

:::note[Note]

- The values change on every run unless you seed the generator.

:::

### LewaTorch.randn(shape, mean?, std?, requires_grad?, dtype?)

**Use case:** Make random numbers with a normal (bell-shaped) distribution. Use it for random starting weights and noise.

```text
LewaTorch.randn(shape: {number}, mean?: number, std?: number, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

`mean` is the center of the bell. `std` is the standard deviation: how wide the bell is. The defaults are `mean = 0` and `std = 1`.

```lua
LewaTorch.seed(7)

local t = LewaTorch.randn({ 2, 2 }, 5, 0.25)
print(table.concat(t.shape, " ")) -- 2 2
print(t.dtype) -- LewaTorch.DType.Float32
```

:::warning[Gotchas]

- `randn` needs a floating-point dtype. An integer dtype raises an error.
- `std` must be zero or greater. A negative `std` raises an error.
- The values are random, so do not print an exact number in a check unless you seeded the generator.

:::

### LewaTorch.randint(low, high, shape, requires_grad?, dtype?)

**Use case:** Make random whole numbers for labels, token IDs, or small test inputs.

```text
LewaTorch.randint(low: number, high: number, shape: {number}, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

Values are whole numbers from `low` (included) to `high - 1` (excluded). Both bounds must be finite, and `high` must be greater than `low`.

```lua
LewaTorch.seed(3)

local t = LewaTorch.randint(0, 5, { 4 }, nil, LewaTorch.Enums.DType.Int64)
print(t.dtype) -- LewaTorch.DType.Int64
print(t:to_table()[1] >= 0 and t:to_table()[1] < 5) -- true
```

:::tip[Tips]

- The default dtype is `Float32`, because that is the tensor default. Pass `Int64` when the numbers are labels or token IDs.
- Seed the generator first when you need repeatable random labels.

:::

:::warning[Gotcha]

- A bound that is not a finite number or `high <= low` raises an error.

:::

### LewaTorch.arange(start, stop, step?, requires_grad?, dtype?)

**Use case:** Make a 1-D tensor of evenly spaced numbers, like a ruler.

```text
LewaTorch.arange(start: number, stop: number, step?: number, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

`start` is included. `stop` is excluded. `step` defaults to `1`. A negative `step` counts down when `start > stop`.

```lua
local t = LewaTorch.arange(0, 5, 1, nil, LewaTorch.Enums.DType.Int64)
print(table.concat(t:to_table(), " ")) -- 0 1 2 3 4
print(table.concat(t.shape, " ")) -- 5
```

:::tip[Tip]

- Pass `Int64` when the result will be used as indices or IDs.

:::

:::warning[Gotchas]

- `stop` is never included. `arange(0, 5)` has five values, not six.
- `step = 0` raises an error.
- With fractional steps, the last value can depend on precision. Use `linspace` when you need an exact number of values.

:::

### LewaTorch.linspace(start, stop, steps, requires_grad?, dtype?)

**Use case:** Make exactly `steps` values spread evenly from `start` to `stop`. Use it for plots, schedules, and coordinate grids.

```text
LewaTorch.linspace(start: number, stop: number, steps: number, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

Both ends are included when `steps > 1`. The distance between values is `(stop - start) / (steps - 1)`.

```lua
local t = LewaTorch.linspace(0, 1, 5)
print(table.concat(t:to_table(), " ")) -- 0 0.25 0.5 0.75 1
print(table.concat(t.shape, " ")) -- 5
```

:::warning[Gotchas]

- `steps` must be a non-negative whole number. `steps = 0` gives an empty tensor with shape `{ 0 }`.
- `start` and `stop` must be finite numbers.

:::

:::note[Note]

- With `steps = 1`, the only value is `start`.

:::

### LewaTorch.eye(n, requires_grad?, dtype?)

**Use case:** Make an identity matrix: ones on the main diagonal and zeros everywhere else. It is the do-nothing matrix for multiplication.

```text
LewaTorch.eye(n: number, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

The result has shape `{ n, n }`.

```lua
local t = LewaTorch.eye(3)
print(table.concat(t.shape, " ")) -- 3 3
print(table.concat(t:to_table(), " ")) -- 1 0 0 0 1 0 0 0 1
```

:::tip[Tip]

- `eye` is always square. For a rectangular grid of ones, use [`LewaTorch.ones`](#lewatorchonesshape-requires_grad-dtype).

:::

:::note[Note]

- The diagonal is 1 on every row only when the row number equals the column number.

:::

### LewaTorch.from_buffer(buf, shape, requires_grad?, dtype?)

**Use case:** Turn raw Float64 bytes, such as bytes loaded from saved data, into a tensor.

```text
LewaTorch.from_buffer(buf: buffer, shape: {number}, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

The function reads one Float64 value (8 bytes) per element, in row-major order, from the start of the buffer. The buffer must have at least `numel * 8` bytes. The result dtype is `Float32` unless you pass a dtype.

```lua
local raw = buffer.create(16)
buffer.writef64(raw, 0, 1.5)
buffer.writef64(raw, 8, 2.5)

local t = LewaTorch.from_buffer(raw, { 2 })
print(table.concat(t:to_table(), " ")) -- 1.5 2.5
print(t.dtype) -- LewaTorch.DType.Float32
```

:::tip[Tip]

- To go the other way, use [`to_buffer()`](#to_buffer).

:::

:::warning[Gotchas]

- The input buffer is always read as Float64 values, even when the tensor dtype is different.
- A buffer that is too small raises `Buffer too small`.
- A non-buffer first argument raises an error.

:::

## Dtypes and devices

A **dtype** is the type of each element. All elements of one tensor share the same dtype. Choose a type for the values you store:

| Group | Dtype values |
| --- | --- |
| Decimal numbers | `Float16`, `Float32`, `Float64`, `BFloat16` |
| Signed whole numbers | `Int8`, `Int16`, `Int32`, `Int64`, `Int128` |
| Unsigned whole numbers | `UInt8`, `UInt16`, `UInt32`, `UInt64`, `UInt128` |
| True or false | `Bool` |

Dtype values live in `LewaTorch.Enums.DType`. Compare them with `==`, and print them for logs:

```lua
local D = LewaTorch.Enums.DType
local t = LewaTorch.tensor({ 1, 2, 3 })
print(t.dtype == D.Float32) -- true
print(t.dtype) -- LewaTorch.DType.Float32
```

### Dtype names and aliases

Functions that accept a dtype accept either an `Enums.DType` value or a name string. Names are not case sensitive.

| Dtype | Accepted names |
| --- | --- |
| Float16 | `float16`, `f16`, `half` |
| BFloat16 | `bfloat16`, `bf16` |
| Float32 | `float32`, `f32`, `float`, `single` |
| Float64 | `float64`, `f64`, `double` |
| Int8, Int16, Int32, Int64 | `int8` or `i8`, `int16` or `i16`, `int32` or `i32`, `int64` or `i64` |
| Int128 | `int128` |
| UInt8, UInt16, UInt32, UInt64 | `uint8` or `u8`, `uint16` or `u16`, `uint32` or `u32`, `uint64` or `u64` |
| UInt128 | `uint128` |
| Bool | `bool`, `boolean` |

An unknown name raises an error that lists the names that work.

### Wide integer values

`Int64`, `UInt64`, `Int128`, and `UInt128` values can be larger than a Lua number can hold exactly. Reads such as `get`, `item`, and `to_table` fold a wide value into a Lua number when the value is in the exact number range. A value outside that range raises an error instead of rounding.

Writes such as `set_`, `set_flat_`, and `fill_` accept a number, or a word table:

```text
UInt64Value = { lo: number, hi: number }
Int64Value = { lo: number, hi: number }
UInt128Value = { w0: number, w1: number, w2: number, w3: number }
Int128Value = { w0: number, w1: number, w2: number, w3: number }
```

For labels, token IDs, and class targets, use `Int64` with values in the ordinary whole-number range.

### Device values

`LewaTorch.Enums.Device` has `CPU`, `Auto`, `CUDA`, and `GPU`. In LewaTorch, tensor storage stays on CPU and runs in Luau. The device values belong to the configuration surface. They are not a way to run tensors on a real GPU.

### to(dtype)

**Use case:** Convert a tensor to another element type and get a new tensor with the converted values.

```text
t:to(dtype: DType | string) -> Tensor
```

The original tensor does not change. The result has its own storage. The argument can be a dtype value or a dtype name.

```lua
local t = LewaTorch.tensor({ 1.7, -2.3 })
local whole = t:to("int32")
print(whole.dtype) -- LewaTorch.DType.Int32
print(table.concat(whole:to_table(), " ")) -- 1 -2
print(table.concat(t:to_table(), " ")) -- 1.7 -2.3
```

Fractional values converted to an integer dtype are **truncated toward zero**: `1.7` becomes `1` and `-2.3` becomes `-2`. Values outside the target range are clamped to its limits. A NaN converted to an integer dtype becomes `0`. A Bool result converts zero to `0` (false) and any nonzero number to `1` (true).

A cast from a floating dtype to another floating dtype keeps the autograd connection when the source tensor requires grad. A cast to an integer or boolean dtype cannot require grad.

:::tip[Tip]

- Prefer `to` over changing config when you want to keep both tensors. `to` never changes the source.

:::

:::warning[Gotcha]

- Call `to` with a colon: `t:to("f64")`. Calling it with a dot raises an error that reminds you to use a colon.

:::

:::note[Note]

- Dtype names are not case sensitive. `"Float64"`, `"float64"`, `"f64"`, and `"double"` all work.

:::

### type_as(other)

**Use case:** Convert this tensor to the same dtype as another tensor. Useful in generic code where the dtype is not known ahead of time.

```text
t:type_as(other: Tensor) -> Tensor
```

This calls `to` with `other.dtype`.

```lua
local a = LewaTorch.tensor({ 1, 2, 3 })
local b = LewaTorch.tensor({ 1.5, 2.5, 3.5 }, { 3 }, nil, "float64")
local c = a:type_as(b)
print(c.dtype) -- LewaTorch.DType.Float64
print(table.concat(c:to_table(), " ")) -- 1 2 3
```

:::warning[Gotchas]

- `other` must be a tensor. Any other value raises `type_as: expected a Tensor`.
- `type_as` reads only the dtype. It does not copy `other`'s values.

:::

### float()

**Use case:** Convert a tensor to `Float32`, the default decimal dtype.

```text
t:float() -> Tensor
```

This is the same as `t:to("float32")`. It returns a new tensor.

```lua
local t = LewaTorch.tensor({ 1, 2 }, nil, nil, "float64")
local out = t:float()
print(out.dtype) -- LewaTorch.DType.Float32
```

:::note[Note]

- On a tensor that is already `Float32`, this still returns a new converted tensor.

:::

### double()

**Use case:** Convert a tensor to `Float64` when you need more decimal precision.

```text
t:double() -> Tensor
```

This is the same as `t:to("float64")`.

```lua
local t = LewaTorch.tensor({ 1.5, 2.5 })
local out = t:double()
print(out.dtype) -- LewaTorch.DType.Float64
```

:::note[Note]

- `Float64` uses twice as much memory per element as `Float32`.

:::

### half()

**Use case:** Convert a tensor to `Float16`, a smaller decimal type.

```text
t:half() -> Tensor
```

This is the same as `t:to("float16")`.

```lua
local t = LewaTorch.tensor({ 1.5, 2.5 })
print(t:half().dtype) -- LewaTorch.DType.Float16
```

:::warning[Gotcha]

- `Float16` holds fewer digits than `Float32`. Do not use it when exact decimal results matter.

:::

### bfloat16()

**Use case:** Convert a tensor to `BFloat16`, a decimal type with a wide range and fewer digits.

```text
t:bfloat16() -> Tensor
```

This is the same as `t:to("bfloat16")`.

```lua
local t = LewaTorch.tensor({ 1.5, 2.5 })
print(t:bfloat16().dtype) -- LewaTorch.DType.BFloat16
```

:::warning[Gotcha]

- `BFloat16` rounds values to fewer digits, so small changes can disappear.

:::

### long()

**Use case:** Convert a tensor to `Int64`. Use it for token IDs, class labels, and index tensors.

```text
t:long() -> Tensor
```

This is the same as `t:to("int64")`. Values are truncated toward zero.

```lua
local t = LewaTorch.tensor({ 1.9, -2.9 })
local ids = t:long()
print(ids.dtype) -- LewaTorch.DType.Int64
print(table.concat(ids:to_table(), " ")) -- 1 -2
```

:::warning[Gotcha]

- Many operations that take indices expect `Int64` tensors.

:::

:::note[Note]

- Whole numbers keep their exact value in `Int64` up to the exact Lua number range.

:::

### int()

**Use case:** Convert a tensor to `Int32`.

```text
t:int() -> Tensor
```

This is the same as `t:to("int32")`.

```lua
local t = LewaTorch.tensor({ 1.9, -2.9 })
print(t:int().dtype) -- LewaTorch.DType.Int32
```

:::tip[Tip]

- Use `long()` instead when the value must match an index tensor or token ID, which use `Int64`.

:::

### short()

**Use case:** Convert a tensor to `Int16`, a small signed whole-number type.

```text
t:short() -> Tensor
```

This is the same as `t:to("int16")`.

```lua
local t = LewaTorch.tensor({ 100, -100 })
print(t:short().dtype) -- LewaTorch.DType.Int16
```

:::warning[Gotcha]

- Values outside the `Int16` range are clamped to its limits.

:::

### byte()

**Use case:** Convert a tensor to `UInt8`, a small unsigned whole-number type.

```text
t:byte() -> Tensor
```

This is the same as `t:to("uint8")`.

```lua
local t = LewaTorch.tensor({ 0, 255 })
print(t:byte().dtype) -- LewaTorch.DType.UInt8
```

:::warning[Gotcha]

- `UInt8` holds `0` to `255`. Negative values clamp to `0`.

:::

### char()

**Use case:** Convert a tensor to `Int8`, a small signed whole-number type.

```text
t:char() -> Tensor
```

This is the same as `t:to("int8")`.

```lua
local t = LewaTorch.tensor({ 0, 127 })
print(t:char().dtype) -- LewaTorch.DType.Int8
```

:::warning[Gotcha]

- `Int8` holds `-128` to `127`. Values outside that range clamp to its limits.

:::

### bool()

**Use case:** Convert a tensor to `Bool`. Zero becomes false, and any nonzero value becomes true.

```text
t:bool() -> Tensor
```

This is the same as `t:to("bool")`.

```lua
local t = LewaTorch.tensor({ 0, 2, 5 })
print(t:bool().dtype) -- LewaTorch.DType.Bool
```

:::warning[Gotchas]

- A NaN value becomes `0` (false) when converted to `Bool`.
- A `Bool` tensor cannot require grad.

:::

## Inspect a tensor

A tensor reports its own **fields**. Fields are values you read with a dot, such as `t.shape`. Methods are functions you call with a colon, such as `t:size(1)`.

### Tensor fields

| Field | Type | Meaning |
| --- | --- | --- |
| `shape` | `{number}` | The size of each dimension. |
| `strides` | `{number}` | How many elements to skip for one step along each dimension. |
| `numel` | `number` | Total number of elements. |
| `ndim` | `number` | Number of dimensions. |
| `offset` | `number` | Start position inside the storage, in **bytes**. |
| `dtype` | `DType` | The element type. |
| `device` | `Device` | The device enum value. Storage runs on CPU. |
| `layout` | `Layout` | `Enums.Layout.Contiguous` or `Enums.Layout.Strided`. |
| `memoryFormat` | `MemoryFormat` | Memory format enum; fresh tensors report `Contiguous`. |
| `requires_grad` | `boolean` | True when operations on this tensor record a gradient graph. |
| `grad` | `Tensor?` | The gradient from the last backward pass, or `nil`. |

```lua
local t = LewaTorch.zeros({ 2, 3 })
print(table.concat(t.shape, " ")) -- 2 3
print(table.concat(t.strides, " ")) -- 3 1
print(t.numel, t.ndim, t.offset) -- 6 2 0
print(t.layout == LewaTorch.Enums.Layout.Contiguous) -- true
```

:::warning[Gotchas]

- `offset` counts bytes, not elements. Use [`elemOffset()`](#elemoffset) when you need an element position.
- Do not write to fields such as `requires_grad` or `grad` in normal code. Use the methods in [Autograd](./autograd.md).

:::

:::note[Note]

- `layout` reports `Contiguous` or `Strided` based on the strides. `memoryFormat` is a separate enum with `Contiguous`, `Strided`, and `Preserve` values.

:::

### Read-only signals

A tensor creates these signals when you first read them:

`OnGradReady`, `OnDataChange`, `OnShapeChange`, `OnDestroy`, `OnBackwardComplete`, `OnOpRecorded`, `OnAsyncComplete`.

Connect to a signal with `:Connect(fn)`. A signal passes the tensor or an activity record. These signals are for diagnostics and integration code. Do not use them to drive normal training logic, because the library does not promise a fixed number of signal calls per operation.

### Private fields

These fields are visible but private: `_storageHandle`, `_version`, `_destroyed`, `_retain_grad`, `_op`, `_children`. Do not depend on them in model code. Use public methods such as `nbytes()` and `is_contiguous()`.

### size(dim?)

**Use case:** Read one dimension size, or read the total number of elements.

```text
t:size(dim?: number) -> number
```

With a `dim`, return the size of that dimension. Dimensions are 1-based. With no argument, return `numel`, the total number of elements.

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
print(t:size(1), t:size(2)) -- 2 3
print(t:size()) -- 6
```

:::warning[Gotchas]

- `t:size()` with no argument returns the total number of elements, not the first dimension size. Use `t:size(1)` for the first dimension.
- `dim` must be an integer from `1` to `ndim`. An out-of-range value raises `size dim out of range`. Negative dimensions are not accepted by `size`.

:::

### stride(dim?)

**Use case:** Read the stride of one dimension, or the full stride list. Use it when you inspect how a view moves through memory.

```text
t:stride(dim?: number) -> number | {number}
```

With no argument, returns a copy of the stride list. With a `dim`, returns one stride number. Unlike `size`, a negative `dim` counts from the end.

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
print(table.concat(t:stride(), " ")) -- 3 1
print(t:stride(1), t:stride(2)) -- 3 1
print(t:stride(-1)) -- 1
```

:::warning[Gotcha]

- An out-of-range dimension raises an error that names the tensor rank.

:::

:::note[Notes]

- Strides are in elements, not bytes.
- A dimension whose stride is `0` would repeat the same element. Normal LewaTorch operations do not create stride `0` tensors, but `as_strided` can.

:::

### dim()

**Use case:** Read the number of dimensions (the rank).

```text
t:dim() -> number
```

This returns the same number as the `ndim` field.

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
print(t:dim(), t.ndim) -- 2 2
```

:::note[Note]

- A 1-D tensor has `dim() == 1`. A single number stored as shape `{ 1 }` is also 1-D. Only shape `{}` has `dim() == 0`.

:::

### is_same_shape(other)

**Use case:** Check whether two tensors have the same shape before you combine them.

```text
t:is_same_shape(other: Tensor) -> boolean
```

Returns `true` when both tensors have the same number of dimensions and the same size on every dimension.

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 5, 6 }, { 7, 8 } }, nil, nil, "float64")
local c = LewaTorch.tensor({ 1, 2, 3, 4 })
print(a:is_same_shape(b)) -- true
print(a:is_same_shape(c)) -- false
```

:::note[Notes]

- Values, dtype, device, and strides are not compared. Only the shape matters.
- The result is one boolean for the whole check. For elementwise comparison, see [Tensors: selection](./tensors-selection.md).

:::

### is_contiguous()

**Use case:** Check whether a tensor's elements follow each other in row-major order without gaps.

```text
t:is_contiguous() -> boolean
```

A new tensor is contiguous. A view made by `transpose`, `permute`, or many slices can be non-contiguous.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
print(t:is_contiguous()) -- true
```

:::warning[Gotcha]

- `is_contiguous()` looks at the strides only. It does not check the start `offset`.

:::

:::note[Note]

- A non-contiguous tensor still works with most methods. You only need to care when an operation asks for a contiguous layout.

:::

### contiguous()

**Use case:** Get a contiguous version of a tensor. Use it before an operation that needs elements in row-major order.

```text
t:contiguous() -> Tensor
```

If the tensor is already contiguous and starts at offset `0`, this returns the same tensor. Otherwise it returns a new contiguous copy with the same values. The autograd link is kept when the tensor requires grad.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local c = t:contiguous()
print(rawequal(c, t)) -- true
```

:::tip[Tip]

- `to_buffer()` already copies non-contiguous elements into order for you. You do not need to call `contiguous()` first for that.

:::

:::warning[Gotchas]

- On a contiguous tensor this does not copy, so changing the result also changes the source.
- On a non-contiguous view it copies, so the result is independent of the source.

:::

### is_leaf()

**Use case:** Check whether a tensor is a starting tensor in a gradient graph, rather than the result of an operation.

```text
t:is_leaf() -> boolean
```

A freshly created tensor is a leaf. A tensor produced by an operation that records gradients is not a leaf, because it has a parent in the graph.

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
print(t:is_leaf()) -- true
```

:::warning[Gotchas]

- By default, only leaf tensors keep `.grad` after `backward()`. For the full rules, see [Autograd](./autograd.md).
- Turning `requires_grad` off does not make a tensor a leaf.

:::

### clone()

**Use case:** Make an independent copy of a tensor with the same values, shape, and dtype. Use it when you need to keep the old values while you change a tensor.

```text
t:clone() -> Tensor
```

`clone` allocates new storage and copies the logical elements in row-major order. The result is contiguous. Changing the clone does not change the source, and changing the source does not change the clone.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local c = t:clone()
print(table.concat(c.shape, " "), c.dtype) -- 2 2 LewaTorch.DType.Float32
print(rawequal(c, t)) -- false
print(table.concat(c:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- You can also copy a tensor by calling it with no arguments: `local y = x()`. See [Call a tensor: x()](#call-a-tensor-x).

:::

:::warning[Gotchas]

- A clone is not a view. To share storage instead, use [`detach()`](#detach) or a slice.
- A clone of a tensor that requires grad stays connected to the graph, so gradients can still flow back to the source.

:::

:::note[Note]

- `clone` copies all elements, including a non-contiguous view. The result is contiguous.

:::

### Call a tensor: x()

**Use case:** Copy a tensor with a short call, such as `local y = x()`. Calling a tensor with no arguments makes an independent copy, the same as [`clone()`](#clone).

```text
x() -> Tensor -- same as x:clone(); takes no arguments
```

`x()` makes a new tensor with its own storage. It copies the values, shape, and dtype. The copy is contiguous. If the source requires grad, the copy stays connected to the graph. For the full copy rules, see [`clone()`](#clone).

```lua
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local y = x()

print(table.concat(y.shape, " "), y.dtype) -- 2 2 LewaTorch.DType.Float32
print(rawequal(y, x)) -- false
print(table.concat(y:to_table(), " ")) -- 1 2 3 4

y:set_({ 1, 1 }, 99)
print(x:get({ 1, 1 }), y:get({ 1, 1 })) -- 1 99
```

:::tip[Tips]

- Use `x()` when you want a quick copy. It does the same work as `x:clone()`.
- Call the tensor as `x()`. Do not pass arguments.

:::

:::warning[Gotchas]

- `x()` copies the tensor. To transpose a 2-D tensor, use the method form `x:t()`. A bare `x()` does not transpose.
- Calling a tensor with an argument raises `Tensor: calling a tensor makes a copy and takes no arguments`.
- Calling a destroyed tensor raises `Tensor: cannot copy a destroyed tensor`.

:::

:::note[Note]

- Only `Tensor` values have this call form. `FlowTensor` values are not callable.

:::

### detach()

**Use case:** Get a tensor that shares the same values but has no gradient history. Use it when you want to inspect or reuse numbers without affecting a training graph.

```text
t:detach() -> Tensor
```

The result shares storage with the source and has `requires_grad = false`. It is a new tensor object. A write through either tensor is visible in the other.

```lua
local t = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local d = t:detach()
print(d.requires_grad) -- false
print(rawequal(d, t)) -- false
print(table.concat(d:to_table(), " ")) -- 1 2
```

:::warning[Gotchas]

- `detach` shares storage. If you need safe values to edit, use [`clone()`](#clone) instead.
- Detaching drops the connection to the graph. Gradients do not flow through a detached tensor.

:::

### detach_()

**Use case:** Remove gradient tracking from this tensor in place. Use it on a tensor you will no longer train.

```text
t:detach_() -> Tensor
```

This changes the same tensor object: it sets `requires_grad = false` and clears recorded graph links. It returns the same tensor.

```lua
local t = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local same = t:detach_()
print(rawequal(same, t), t.requires_grad) -- true false
```

:::warning[Gotcha]

- Do not detach a tensor that another part of the graph still needs.

:::

:::note[Note]

- This is the in-place form of removing the gradient flag. The data is not copied.

:::

### destroy()

**Use case:** Release this tensor's hold on its storage when you are done with a large temporary tensor.

```text
t:destroy() -> ()
```

`destroy` marks the tensor as destroyed and releases its reference to shared storage. The storage is freed when no tensor uses it. Calling `destroy` again does nothing.

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
t:destroy()
print(t._destroyed) -- true
```

:::warning[Gotchas]

- After `destroy()`, do not read, write, index, or call methods on the tensor. Operations on a destroyed tensor raise errors.
- If you only want an independent copy, use [`clone()`](#clone); do not destroy the source.

:::

:::note[Note]

- Destroying a view does not destroy the base tensor. The base keeps its storage.

:::

### copy_(source)

**Use case:** Overwrite this tensor's values with values from another tensor without making a new tensor.

```text
t:copy_(source: Tensor) -> Tensor
```

`source` must have the same dtype and the same number of elements. The shapes can differ when the element counts match; values are copied in logical row-major order. Returns this tensor.

```lua
local t = LewaTorch.tensor({ 0, 0, 0, 0 })
t:copy_(LewaTorch.tensor({ 1, 2, 3, 4 }))
print(table.concat(t:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- Convert the source with `to` first when the dtypes differ.

:::

:::warning[Gotchas]

- A different element count raises `copy_ numel mismatch`. A different dtype raises `copy_ dtype mismatch`.
- Do not use `copy_` on a tensor that is part of a gradient graph. Use out-of-place operations there.

:::

### fill_(value)

**Use case:** Set every element of this tensor to one number without creating a new tensor.

```text
t:fill_(value: number) -> Tensor
```

Returns this tensor. If this tensor is a view, only the elements in the view are written.

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
t:fill_(2.5)
print(table.concat(t:to_table(), " ")) -- 2.5 2.5 2.5
```

:::tip[Tip]

- To make a filled tensor in one call, use [`LewaTorch.full`](#lewatorchfullshape-value-requires_grad-dtype) instead.

:::

:::warning[Gotcha]

- Do not fill a tensor that is part of a gradient graph.

:::

:::note[Note]

- `fill_` changes the tensor in place. The trailing underscore is the warning sign.

:::

### zero_()

**Use case:** Set every element to zero in place. Use it to clear a buffer or count.

```text
t:zero_() -> Tensor
```

This is the same as `fill_(0)` and returns this tensor.

```lua
local t = LewaTorch.tensor({ 4, 5, 6 })
t:zero_()
print(table.concat(t:to_table(), " ")) -- 0 0 0
```

:::warning[Gotcha]

- `zero_()` is not the same as clearing gradients. To clear gradients, use `zero_grad()` in [Autograd](./autograd.md).

:::

:::note[Note]

- It changes values in place and returns the same tensor.

:::

### set_config(config)

**Use case:** Set per-tensor options, such as a dtype change or an operation yield count.

```text
t:set_config(config: TensorConfig) -> Tensor
```

The accepted keys are `dtype`, `device`, `requires_grad`, `retain_grad`, `Parallel`, `ChunkSize`, `cast`, and `operationYieldCount`. Returns this tensor.

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local same = t:set_config({ operationYieldCount = 1000 })
print(rawequal(same, t)) -- true
```

:::warning[Gotchas]

- An unknown key raises an error that lists the known keys.
- Setting `dtype` casts the tensor in place and replaces its storage. Views and aliases made before the change keep the old storage. Prefer `to(dtype)` when you want a new tensor.
- Setting `device` to a different device raises an error. Storage stays on CPU.
- Setting `requires_grad = true` on a non-floating tensor raises an error. Casting a tensor that requires grad to a non-floating dtype with `set_config` also raises.

:::

### get_config()

**Use case:** Read the per-tensor options that were set on this tensor.

```text
t:get_config() -> TensorConfig
```

The result is a table. It is empty when no per-tensor options were set.

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local config = t:get_config()
print(type(config)) -- table
print(config.ChunkSize) -- nil
```

:::warning[Gotcha]

- Do not change fields of the returned table directly. Use `set_config` to make changes.

:::

:::note[Note]

- Global defaults are separate. Read them with `LewaTorch.GetConfig()` in [Getting Started](./getting-started.md).

:::

### debug()

**Use case:** Get a snapshot of a tensor's fields and storage for debugging in the console or in tests.

```text
t:debug() -> TensorDebugInfo
```

The snapshot includes `shape`, `strides`, `numel`, `ndim`, `offset`, `dtype`, `device`, `layout`, `memoryFormat`, `requires_grad`, `grad`, `version`, `destroyed`, `compiled`, `retain_grad`, `op`, `childrenCount`, `hasBackward`, `savedKeys`, `configOverride`, `storage`, `hooks`, `fields`, `keys`, `keyTypes`, `raw`, `methods`, `methodCount`, and `signals`.

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
local info = t:debug()
print(info.numel, info.ndim, info.destroyed) -- 3 1 false
```

:::warning[Gotcha]

- Do not depend on the snapshot layout in model code. Use public methods and fields instead.

:::

:::note[Note]

- Shape, stride, key, and config tables in the snapshot are copies. Tensors, buffers, storage, hooks, and signals are live references.

:::

### to_table()

**Use case:** Turn a tensor into a flat Lua array of numbers. Use it to print values or pass numbers to plain Luau code.

```text
t:to_table() -> {number}
```

The result is a flat array in row-major order. It has `numel` entries. Every tensor layout is read in logical order, so views give the same element order as a contiguous tensor with the same values.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
print(table.concat(t:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- To keep the shape, use [`to_nested_table()`](#to_nested_table) instead.

:::

:::warning[Gotcha]

- Wide integer values are folded into Lua numbers when they fit exactly. Values outside the exact range raise an error.

:::

:::note[Note]

- The result is a new Lua table. Changing it does not change the tensor.

:::

### to_nested_table()

**Use case:** Turn a tensor into nested Lua tables that match its shape. Use it when you need the row and column structure.

```text
t:to_nested_table() -> NestedTable | number
```

A 2-D tensor becomes a table of tables. A 1-D tensor becomes one array. A 0-D tensor returns a single number.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local nested = t:to_nested_table()
print(nested[2][1]) -- 3
print(nested[1][2]) -- 2
```

:::warning[Gotcha]

- A 0-D tensor returns a plain number, not a table. Check `t.ndim == 0` first when the shape can vary.

:::

:::note[Note]

- The nested tables are new. Changing them does not change the tensor.

:::

### tolist()

**Use case:** Another name for converting a tensor to nested Lua tables.

```text
t:tolist() -> NestedTable | number
```

This calls `to_nested_table`.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local list = t:tolist()
print(list[1][2]) -- 2
print(list[2][1]) -- 3
```

:::note[Note]

- The rules are the same as `to_nested_table`: 0-D returns a number, and changing the result does not change the tensor.

:::

### toString(precision?)

**Use case:** Get a short, readable summary of a tensor for logs and print statements.

```text
t:toString(precision?: number) -> string
```

The default precision is `4` decimal places. The text has the form `LewaTorch[shape]:dtype{values}`. When a tensor has 16 or fewer elements, every value is shown. Larger tensors show the first 4 values, `...`, and the last 4 values.

```lua
local t = LewaTorch.tensor({ 1.23456, 2.5 })
print(t:toString(2)) -- LewaTorch[2]:LewaTorch.DType.Float32{1.23, 2.50}
```

:::tip[Tip]

- A wide integer element shows as `{w}` in the summary. Use `to_table()` when you need the full value.

:::

:::warning[Gotcha]

- The summary is for people. Do not parse it in code.

:::

:::note[Note]

- `print(t)` uses `tostring` on the tensor, which calls `toString()` with the default precision.

:::

### to_buffer()

**Use case:** Copy a tensor's elements into a Luau buffer in the tensor's dtype. Use it to write bytes to a file, a `DataStore`, or a network message.

```text
t:to_buffer() -> buffer
```

The buffer contains `numel * elementSize()` bytes. Elements are written in logical row-major order. A non-contiguous tensor is copied into order first.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local raw = t:to_buffer()
print(buffer.len(raw)) -- 16
```

:::warning[Gotcha]

- To read it back, use [`LewaTorch.from_buffer`](#lewatorchfrom_bufferbuf-shape-requires_grad-dtype), which expects **Float64** values. A `to_buffer()` result from a `Float32` tensor must be cast to `Float64` first if it will be read by `from_buffer`.

:::

:::note[Notes]

- The buffer holds raw values in the tensor's dtype. `Float32` uses 4 bytes per element, so four elements need 16 bytes.
- The result is a new buffer. Changing the tensor later does not change the buffer.

:::

### nbytes()

**Use case:** Read the number of bytes in the storage that backs this tensor.

```text
t:nbytes() -> number
```

For a fresh tensor, this is its full allocated storage size. For a view, this is the size of the whole shared buffer, not just the elements the view can see.

```lua
local t = LewaTorch.zeros({ 3, 4 })
print(t:nbytes()) -- 48
```

:::warning[Gotcha]

- `nbytes()` counts allocated storage, including parts a view does not use. Use [`logical_bytes()`](#logical_bytes) for the bytes of the selected elements only.

:::

:::note[Note]

- `byteCount()`, `getByteCount()`, `byteSize()`, and `numBytes()` return the same value as `nbytes()`.

:::

### logical_bytes()

**Use case:** Read how many bytes this tensor's logical elements would fill.

```text
t:logical_bytes() -> number
```

This is `numel * elementSize()`. It does not include unused parts of shared storage.

```lua
local t = LewaTorch.zeros({ 3, 4 })
print(t.numel, t:logical_bytes()) -- 12 48
```

:::note[Notes]

- For a view, `logical_bytes()` can be much smaller than `nbytes()`.
- `logical_bytes()` uses the element count and dtype, not the current stride gaps.

:::

### elementSize()

**Use case:** Read how many bytes one element of this tensor uses.

```text
t:elementSize() -> number
```

The value depends on the dtype: `Float32` uses 4 bytes, `Float64` uses 8, `Bool` uses 1, and so on.

```lua
local t = LewaTorch.zeros({ 3, 4 })
print(t:elementSize()) -- 4
print(LewaTorch.zeros({ 3 }, nil, "float64"):elementSize()) -- 8
```

:::warning[Gotcha]

- This is the size of one element, not the whole tensor.

:::

:::note[Note]

- `getByteSize()` returns the same value as `elementSize()`.

:::

### elemOffset()

**Use case:** Read where the first logical element starts inside the shared storage, counted in elements.

```text
t:elemOffset() -> number
```

A new tensor starts at `0`. A slice that starts later in a shared buffer has a larger value. This is the element version of the `offset` field, which counts bytes.

```lua
local t = LewaTorch.tensor({ 1, 2, 3 })
print(t:elemOffset()) -- 0
```

:::tip[Tip]

- Use `elemOffset()` with `strides` in element units. Use `offset` only with low-level byte storage tools.

:::

:::warning[Gotcha]

- The method raises an error if the byte offset is not a multiple of the dtype size.

:::

## Indexing and slicing

**Indexing** reads or writes one element or a group of elements. Indices are 1-based. A coordinate is a table with one index per dimension, such as `{ row, col }`.

For a 2-D tensor, the first dimension is rows and the second dimension is columns. A **slice** takes a range of positions along a dimension. Both slice bounds are **included**.

### get(indices)

**Use case:** Read one element of a tensor as a number.

```text
t:get(indices: {number}) -> number
```

Pass one index per dimension. The result is the value at that coordinate. The index table must have exactly `ndim` entries, and each index must be a whole number from `1` to the size of its dimension.

```lua
local t = LewaTorch.tensor({ { 10, 20, 30 }, { 40, 50, 60 } })
print(t:get({ 1, 1 })) -- 10
print(t:get({ 1, 3 })) -- 30
print(t:get({ 2, 1 })) -- 40
```

:::tip[Tip]

- For a 0-D tensor, use `item()` instead.

:::

:::warning[Gotchas]

- `get` does not accept negative indices. Use `1`, not `-1`, and keep coordinates in range.
- A wrong number of indices raises `Indices dimensionality mismatch: expected 2 got 1`.
- A fractional index raises an error that names the dimension and the value.
- An out-of-range index raises `Index out of bounds dim <n>: <value> not in [1, <size>]`.

:::

### set_(indices, value)

**Use case:** Write one element by coordinate.

```text
t:set_(indices: {number}, value: number) -> ()
```

This writes `value` at the coordinate and returns nothing. The coordinate rules match `get`: one whole index per dimension, from `1` to the size.

```lua
local t = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } })
t:set_({ 1, 2 }, 7)
t:set_({ 2, 1 }, 9)
print(table.concat(t:to_table(), " ")) -- 0 7 0 9
```

:::warning[Gotchas]

- Indices are 1-based and must not be negative or zero.
- On a `Bool` tensor, the value can be `true` or `false`. On other dtypes it must be a number.
- To write with bracket syntax, use `t[i] = value` for a flat position or a slice key for a range. A table key with two numbers such as `t[{ 1, 2 }] = 5` is a slice of dimension 1, not a single element. See [Write a slice](#write-a-slice).

:::

:::note[Note]

- The trailing underscore means this changes the tensor in place.

:::

### set_flat_(index, value)

**Use case:** Write one element when you already have its flat position in row-major order, such as a loop counter.

```text
t:set_flat_(index: number, value: number) -> ()
```

Flat positions start at `1` and count across rows in row-major order. A negative index counts from the end of the tensor: `-1` is the last element.

```lua
local t = LewaTorch.tensor({ { 10, 20 }, { 30, 40 } })
t:set_flat_(3, 99)
print(table.concat(t:to_table(), " ")) -- 10 20 99 40
```

:::warning[Gotchas]

- `set_flat_` returns nothing and changes the tensor in place.
- Flat index `0` and fractional positions raise errors.
- `t[i] = value` calls this method. Bracket reads with a number, `t[i]`, do not use a flat position; they select row `i`. That difference is a common trap.

:::

### item()

**Use case:** Read the only value in a tensor that has exactly one element.

```text
t:item() -> number
```

The tensor can be 0-D with shape `{}`, or any shape with `numel == 1`, such as `{ 1 }`. The result is one number.

```lua
local scalar = LewaTorch.tensor({ 42 }, {})
local one = LewaTorch.tensor(7)
print(scalar:item()) -- 42
print(one:item()) -- 7
```

:::warning[Gotcha]

- If the tensor has more than one element, `item()` raises `item requires numel==1`.

:::

:::note[Note]

- `item()` reads the first logical element, so `get({ 1 })` and `item()` give the same value for a shape `{ 1 }` tensor.

:::

### Read a row with t[i]

**Use case:** Select one slice along dimension 1, such as one row of a 2-D tensor.

```text
t[i] -> Tensor
```

A number key selects index `i` on dimension 1 and returns a tensor view with that dimension removed. For a 2-D tensor, `t[i]` is row `i` with shape `{ columns }`. A negative index counts from the end: `t[-1]` is the last row.

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local row = t[2]
print(table.concat(row.shape, " ")) -- 3
print(table.concat(row:to_table(), " ")) -- 4 5 6

local last = t[-1]
print(table.concat(last:to_table(), " ")) -- 4 5 6
```

:::warning[Gotchas]

- The result is a view, not a copy. A write through the row changes the base tensor.
- Index `0` and fractional keys raise errors. Valid keys are `1 .. size` and `-size .. -1`.
- Do not confuse a read with `t[i]` and a flat write with `t[i] = value`. They count in different ways.

:::

:::note[Note]

- For a 1-D tensor, `t[1]` returns a 0-D view with shape `{}`. Use `:item()` on it to read the number.

:::

### Write a flat element with t[i]

**Use case:** Write one element by its flat row-major position using bracket syntax.

```text
t[i] = value
```

A number assignment calls `set_flat_` with the flat position. Positions start at `1`, and a negative position counts from the end. The value must be a number, or `true` or `false` on a `Bool` tensor.

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
t[4] = 40
print(table.concat(t:to_table(), " ")) -- 1 2 3 40 5 6

t[-1] = 60
print(table.concat(t:to_table(), " ")) -- 1 2 3 40 5 60
```

:::warning[Gotchas]

- Reading `t[i]` selects row `i` (dimension 1), but writing `t[i] = value` uses a flat position. This is a common trap. Use `set_({ row, col }, value)` when you want a row-and-column coordinate.
- Index `0` and fractional keys raise errors.

:::

:::note[Note]

- Flat positions cover the logical element order, even for a non-contiguous view.

:::

### Read a slice with a table key

**Use case:** Take a range of positions along dimension 1, such as every other element or the first four rows.

```text
t[{ start, stop, step }] -> Tensor
```

A table key with up to three entries is a slice of **dimension 1** only. `start` is where the slice starts, `stop` is where it ends, and `step` is the step between positions. Both ends are included. Defaults: `start` is the first position, `stop` is the last position, and `step` is `1`.

```lua
local t = LewaTorch.tensor({ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 })

local step = t[{ 2, 6, 2 }]
print(table.concat(step.shape, " ")) -- 3
print(table.concat(step:to_table(), " ")) -- 1 3 5

local first = t[{ 2, 4 }]
print(table.concat(first:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotchas]

- `stop` is included. `{ 2, 4 }` gives positions 2, 3, and 4, which is three values.
- A positive step returns a view that shares storage. A negative step returns a contiguous copy.
- Bounds outside the tensor are clamped to the valid range. A start after the stop gives an empty result.
- A slice step of `0` raises an error. A fractional step or bound also raises an error.
- A zero bound raises an error. For example, `t[{ 0, 3 }]` is not valid. Negative counts from the end, so use `-1` for the last position.
- Keys must be positive integers `1`, `2`, or `3`. A table with more than three entries raises an error.
- This flat form always slices dimension 1. To slice along another dimension, use a multi-dimension key with a table entry. See [Select across dimensions](#select-across-dimensions).

:::

:::note[Note]

- A negative bound counts from the end: on a length-10 tensor, `-1` is position 10.

:::

### Use All and nil bounds

**Use case:** Keep a default bound in a slice without writing a number for it.

```text
t[{ LewaTorch.All, stop, step }]
t[{ nil, stop }]
```

`LewaTorch.All` and `nil` both mean "use the default bound" for that position. In a flat dimension-1 slice they fill the `start` or `stop` slot. In a multi-dimension key they keep the whole dimension.

```lua
local t = LewaTorch.tensor({ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 })

print(table.concat(t[{ LewaTorch.All, 5, 2 }]:to_table(), " ")) -- 0 2 4
print(table.concat(t[{ nil, 4 }]:to_table(), " ")) -- 0 1 2 3
```

:::warning[Gotcha]

- A table key with no table entries is always a flat dimension-1 slice. `t[{ LewaTorch.All, 2 }]` on a 2-D tensor is a slice of rows 1 through 2, not column 2. See [Select across dimensions](#select-across-dimensions) for the correct way to pick a column.

:::

:::note[Notes]

- In a flat table key, `All` or `nil` in the first slot means the default start, and in the second slot means the default stop. The third slot uses the default step.
- `LewaTorch.All` is available at the root and as `LewaTorch.Types.All`.

:::

### Select across dimensions

**Use case:** Pick indexes or slices on more than one dimension at once, such as one column or every other column of every row.

```text
t[{ dim1Entry, dim2Entry, ... }]
```

When at least one entry of the key is a slice table, the key uses multi-dimension mode. Each position then describes one dimension:

- A number selects one index on that dimension and **removes** that dimension from the result.
- A slice table `{ start, stop, step }` slices that dimension and **keeps** it.
- `LewaTorch.All` or `nil` keeps the whole dimension.
- A missing entry at the end also keeps the whole dimension.

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })

local col = t[{ { 1, 2, 1 }, 2 }]
print(table.concat(col.shape, " ")) -- 2
print(table.concat(col:to_table(), " ")) -- 2 5

local everyOther = t[{ { 1, 2, 1 }, { 1, 3, 2 } }]
print(table.concat(everyOther.shape, " ")) -- 2 2
print(table.concat(everyOther:to_table(), " ")) -- 1 3 4 6
```

:::warning[Gotchas]

- A multi-dimension key must contain at least one slice table. Without one, the key is read as a flat dimension-1 slice.
- Every entry must be `All`, `nil`, a number, or a slice table. Other values raise an error.
- A key that names more dimensions than the tensor has raises an error.

:::

:::note[Note]

- A number entry removes its dimension. A slice table entry keeps its dimension, even when it selects one value.

:::

### Write a slice

**Use case:** Write a number or a tensor into a slice of positions in one assignment.

```text
t[{ sliceKey }] = number | Tensor
```

The key follows the same rules as slice reads. A number fills every selected position. A tensor writes its values into the selected positions in row-major order, with broadcasting.

```lua
local row = LewaTorch.tensor({ 1, 2, 3, 4 })
row[{ 2, 3 }] = 0
print(table.concat(row:to_table(), " ")) -- 1 0 0 4

local grid = LewaTorch.tensor({ { 0, 0, 0 }, { 0, 0, 0 } })
grid[{ { 1, 2, 1 }, 3 }] = LewaTorch.tensor({ 7, 8 })
print(table.concat(grid:to_table(), " ")) -- 0 0 7 0 0 8
```

:::warning[Gotchas]

- A value that cannot broadcast to the slice shape raises `Tensor: slice assignment cannot broadcast value shape ... to slice shape ...`.
- The value must be a number or a tensor. Other types raise an error.
- A slice key with two numbers, such as `t[{ 1, 2 }] = 5`, writes along dimension 1, not at coordinate `(1, 2)`. Use `set_({ 1, 2 }, 5)` for one coordinate.

:::

:::note[Notes]

- The left side keeps its existing shape. Slice assignment does not add or remove rows or columns.
- A negative step fills positions in reverse order.

:::

### Indexing errors

These are the common indexing errors and what they mean:

| Error or symptom | Cause | Fix |
| --- | --- | --- |
| `Indices dimensionality mismatch` | The coordinate has too few or too many numbers for the tensor. | Pass one index per dimension. |
| `Index out of bounds dim ...` | A `get` or `set_` index is `0`, negative, or too large. | Use `1 .. size`. Negative indexes work only for `t[i]` and slice bounds. |
| `Tensor: index 0 out of range` | A bracket key used `0` or a fraction. | Use a whole number from `1` to the size, or a negative number from `-size` to `-1`. |
| `item requires numel==1` | `item()` was called on a tensor with several elements. | Use `get(indices)` for one element, or reduce the tensor to one element first. |
| A slice fills more than one element | `t[{ a, b }] = value` is a slice along dimension 1, not a coordinate. | Use `t:set_({ a, b }, value)` for one element. |
| `Tensor: slice step ... cannot be 0` | A slice step was `0`. | Use a nonzero step, or the default `1`. |
| `invalid index of a 0-dim tensor; use :item()` | A bracket index or slice was used on shape `{}`. | Call `item()` instead. |

## Operators and broadcasting

Operators are short forms for the math methods. They return a new tensor unless the method name ends with `_`. Each operator below has its own subsection.

### Plus operator

**Use case:** Add two tensors, or add a number to every element.

```text
a + b
```

`+` adds element by element. Either side can be a tensor or a number. The result has the broadcast shape.

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ 10, 20 })
local out = a + b
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 11 22 13 24
```

:::note[Notes]

- `b` with shape `{ 2 }` is added to each row of `a` because of broadcasting.
- A number works on either side: `a + 1` and `1 + a` give the same result.
- `+` makes a new tensor. For the in-place form, see `add_` in [Tensors: math basics](./tensors-math-basic.md).

:::

### Minus operator

**Use case:** Subtract one tensor from another, or subtract a number from every element.

```text
a - b
```

`-` subtracts `b` from `a` element by element. A number works on either side. Order matters: `10 - a` is not the same as `a - 10`.

```lua
local a = LewaTorch.tensor({ 1, 2, 3 })
local out = a - 1
print(table.concat(out:to_table(), " ")) -- 0 1 2
```

:::note[Notes]

- For a binary minus, the left operand comes first.
- A unary minus has its own subsection below: it negates every element.

:::

### Multiply operator

**Use case:** Multiply two tensors element by element, or scale every element by a number.

```text
a * b
```

`*` multiplies matching elements. It does **not** do matrix multiplication. For a matrix product, use `matmul` in [Tensors: linear algebra](./tensors-linalg.md).

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = a * 2
print(table.concat(out:to_table(), " ")) -- 2 4 6 8
```

:::warning[Gotcha]

- For two matrices, `a * b` multiplies matching cells. Use `matmul` when you want rows times columns.

:::

:::note[Note]

- A number works on either side.

:::

### Divide operator

**Use case:** Divide every element by a number, or divide one tensor by another element by element.

```text
a / b
```

`/` divides `a` by `b` element by element. A number works on either side. Division by zero follows Luau number rules, so the result can be infinity or NaN.

```lua
local a = LewaTorch.tensor({ 1, 2, 3 })
local out = a / 2
print(table.concat(out:to_table(), " ")) -- 0.5 1 1.5
```

:::tip[Tip]

- Check for zeros before dividing when you need finite results.

:::

:::warning[Gotcha]

- The result dtype follows the usual dtype rules. Integer division can truncate or fail to hold fractions, so use a floating dtype for fractions.

:::

:::note[Note]

- A number on the left is supported: `1 / a` divides one by each element.

:::

### Power operator

**Use case:** Raise every element to a number power.

```text
t ^ exponent
```

`^` raises each element of the tensor on the left to the number on the right. The exponent must be a number, not a tensor.

```lua
local a = LewaTorch.tensor({ 1, 2, 3, 4 })
local out = a ^ 2
print(table.concat(out:to_table(), " ")) -- 1 4 9 16
```

:::tip[Tip]

- For elementwise powers with a tensor exponent, use the `pow` method in [Tensors: math basics](./tensors-math-basic.md).

:::

:::warning[Gotcha]

- The tensor must be on the left: `a ^ 2` works, and the exponent must be a number. A tensor exponent raises `Tensor exponent must be a number`.

:::

### Negate operator

**Use case:** Change the sign of every element.

```text
-t
```

A unary minus multiplies every element by `-1` and returns a new tensor.

```lua
local t = LewaTorch.tensor({ -2, 0, 3 })
local out = -t
print(table.concat(out:to_table(), " ")) -- 2 0 -3
```

:::warning[Gotcha]

- Do not confuse unary `-t` with binary `a - b`. Unary minus has no left operand.

:::

:::note[Note]

- Negative zero can appear when negating zero. It compares equal to zero.

:::

### Equality operator

**Use case:** Check whether two tensors hold the same shape and the same values.

```text
a == b -> boolean
```

The result is one boolean for the whole tensor. It is `true` when both tensors have the same shape and identical element bytes. It does not compare shapes or values element by element.

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
print(a == LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })) -- true
print(a == LewaTorch.tensor({ { 1, 2 }, { 3, 5 } })) -- false
print(a == LewaTorch.tensor({ 1, 2, 3, 4 })) -- false
```

:::warning[Gotchas]

- `==` compares the shape and the raw element bytes. A tensor and a tensor with the same values but a different shape are not equal.
- For elementwise comparison, use `eq`, `lt`, `gt`, and their siblings in [Tensors: selection](./tensors-selection.md). They return a `Bool` tensor, not one boolean.
- Beware of comparing tensors with different dtypes. `==` compares bytes, so a value match can still fail.

:::

### Length operator

**Use case:** Read the total number of elements quickly.

```text
#t -> number
```

The length operator returns `numel`. It does not return the first dimension size.

```lua
local t = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
print(#t) -- 6
print(t.numel) -- 6
```

:::warning[Gotcha]

- `#t` is not the row count. For the first dimension, use `t:size(1)`.

:::

:::note[Note]

- For a 1-D tensor, `#t` equals its length, which matches what you may expect from Luau arrays.

:::

### tostring(t)

**Use case:** Print or log a readable summary of a tensor.

```text
tostring(t) -> string
```

`tostring` calls the tensor's `toString()` method with the default precision of 4 decimal places.

```lua
local t = LewaTorch.tensor({ 1, 2 })
print(tostring(t)) -- LewaTorch[2]:LewaTorch.DType.Float32{1.0000, 2.0000}
```

:::tip[Tip]

- For custom precision, call `t:toString(6)` directly.

:::

:::warning[Gotcha]

- The summary is for reading. Do not parse it in code.

:::

:::note[Note]

- `print(t)` also calls `tostring(t)`.

:::

### Broadcasting rules

**Use case:** Know when tensors of different shapes can work together, and why a shape error happened.

Line the two shapes up from the right end. For each pair of sizes:

- The sizes are equal, or
- One of the sizes is `1`, which stretches to match the other size, or
- One tensor has no dimension there, which counts as size `1`.

The result takes the larger size in each position. If a pair is neither equal nor size `1`, the operation raises an error.

```text
match when a == b or a == 1 or b == 1
result size = max(a, b)
```

```lua
local a = LewaTorch.ones({ 2, 3 })
local b = LewaTorch.tensor({ 1, 2, 3 })
local out = a + b
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 2 3 4 2 3 4
```

:::tip[Tip]

- To add a column vector to a row vector, make the middle dimension explicit: shape `{ 2, 1 }` with `{ 1, 3 }` gives `{ 2, 3 }`.

:::

:::warning[Gotchas]

- Align from the **right**, not the left. Shape `{ 2, 3 }` with `{ 3 }` works. Shape `{ 2, 3 }` with `{ 2 }` fails.
- An in-place operation must keep the destination shape. If the broadcast result is bigger than the destination, the in-place operation raises an error. Use the out-of-place form.

:::

:::note[Note]

- A number broadcasts to every element.

:::

## Combine the methods

This section mixes the methods you just learned. Each recipe is a small task.

### Recipe: inspect a small grid

```lua
local t = LewaTorch.tensor({ { 1.5, 2.5 }, { 3.5, 4.5 } })

print(table.concat(t.shape, " ")) -- 2 2
print(t.numel, t.ndim, t.dtype) -- 4 2 LewaTorch.DType.Float32
print(t:size(1), t:size(2)) -- 2 2
print(t:get({ 2, 1 })) -- 3.5
print(table.concat(t:to_table(), " ")) -- 1.5 2.5 3.5 4.5
print(t:to_nested_table()[1][2]) -- 2.5
```

### Recipe: make integer labels

```lua
local D = LewaTorch.Enums.DType

local labels = LewaTorch.tensor({ 0, 2, 1 }, nil, nil, D.Int64)
print(labels.dtype) -- LewaTorch.DType.Int64
print(table.concat(labels:to_table(), " ")) -- 0 2 1

local asFloat = labels:float()
print(asFloat.dtype) -- LewaTorch.DType.Float32
print(table.concat(asFloat:to_table(), " ")) -- 0 2 1
```

### Recipe: copy, share, and write

```lua
local base = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local copy = base:clone()
local shared = base:detach()

copy:set_({ 1, 1 }, 99)
shared:set_({ 1, 2 }, 0)

print(table.concat(base:to_table(), " ")) -- 1 0 3 4
print(table.concat(copy:to_table(), " ")) -- 99 2 3 4
print(table.concat(shared:to_table(), " ")) -- 1 0 3 4
```

### Recipe: write a whole column

```lua
local grid = LewaTorch.tensor({ { 0, 0, 0 }, { 0, 0, 0 } })
grid[{ { 1, 2, 1 }, 3 }] = LewaTorch.tensor({ 7, 8 })
grid[5] = 5
print(table.concat(grid:to_table(), " ")) -- 0 0 7 0 5 8
```

The slice key `{ { 1, 2, 1 }, 3 }` selects rows 1 through 2 of column 3. The flat write `grid[5] = 5` then sets the middle cell of row 2.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `size()` gives `6` when you expected the first dimension size | `size()` with no argument returns `numel`. | Pass the dimension: `t:size(1)`. |
| A coordinate write hits the wrong cells | `t[{ 1, 2 }] = v` is a slice of dimension 1, not one element. | Use `t:set_({ 1, 2 }, v)` for one element. |
| `Index out of bounds` from `get` | Coordinates start at 1 and do not accept negatives. | Use `1 .. size`, or use `t[i]`/slices for negative counting. |
| A read with `t[i]` and a write with `t[i] = v` use different positions | Reads select row `i`; writes use flat position `i`. | Use a slice for reads, or `set_` for writes, when the meaning is unclear. |
| An integer cast gives `1` from `1.7` | Casting to an integer truncates toward zero. | Round first with `round` in [Tensors: math more](./tensors-math-more.md) when you need rounding. |
| A boolean table fails to build | The default dtype is `Float32`, which cannot hold booleans. | Pass `LewaTorch.Enums.DType.Bool` as the dtype. |
| `copy_ numel mismatch` or `copy_ dtype mismatch` | Source and target do not match. | Match the element count and dtype, or cast with `to` first. |
| A field write such as `t.requires_grad = true` fails | Use methods for gradient control. | Use `requires_grad_(true)` in [Autograd](./autograd.md). |

## Next steps

- [Tensors: shapes](./tensors-shape.md): reshape, transpose, permute, slice, join, and stack tensors.
- [Tensors: math basics](./tensors-math-basic.md): add, subtract, multiply, and more with named methods.
- [Tensors: math more](./tensors-math-more.md): trigonometry, rounding, clamping, and special math.
- [Tensors: math misc](./tensors-math-misc.md): maps, complex accessors, activations, and random fills.
- [Tensors: linear algebra](./tensors-linalg.md): matrix products and related helpers.
- [Tensors: reductions](./tensors-reductions.md): sums, means, max, sorting, and statistics.
- [Tensors: selection](./tensors-selection.md): comparisons, masks, gather, and scatter.
- [Autograd](./autograd.md): control gradients and backpropagation.
- [Reference](./reference.md): full type signatures for every method.
