---
description: "Save and load LewaTorch values and tensors, convert tensors to tables and buffers, and export or import GGUF model files."
---

# I/O and Serialization

This guide explains how to keep data. You will learn how to turn tensors, tables, and model weights into a value you can store, and how to build them again later. It also covers raw buffers and the GGUF model file format.

You need only basic Lua/Luau for this page. Words such as tensor, shape, and dtype are explained in [Tensors](./tensors.md).

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Serialization in plain words

A **tensor** is a grid of numbers. A **model** is a set of named tensors (its weights) plus the code that uses them. You often need to keep those numbers after a script ends, or move them to another server.

**Serialization** means turning a live Lua value into bytes or text. **Deserialization** is the reverse: turning those bytes back into Lua values and tensors.

Roblox Luau has no file system that your script can write to. LewaTorch uses these tools instead:

- `LewaTorch.save` turns tables, numbers, strings, booleans, and tensors into a binary value called a **buffer**. A buffer is a block of raw bytes.
- `LewaTorch.load` turns that buffer (or a name in an in-memory table) back into Lua values.
- Tensor conversion methods (`to_table`, `to_nested_table`, `to_buffer`, `toString`) and `LewaTorch.from_buffer` expose tensor data as plain Lua tables or raw bytes.
- `LewaTorch.IO.GGUF` reads and writes **GGUF** files. GGUF is a binary format that other machine-learning tools use to store model weights.
- `LewaTorch.IO.ONNX` is a placeholder. Both functions raise an error today.

An **in-memory path** is a string name such as `"latest"`. `save(value, "latest")` keeps the buffer in a table inside the current Luau session under that name. It is not a file on disk. It disappears when the server stops.

### Supported values

`save` accepts a value of these types:

- a number,
- a boolean,
- a string,
- a `Tensor`,
- or a table whose keys and values are also supported values.

Any other type raises `save: unsupported value type <type>`. Functions, userdata, and Roblox instances cannot be saved. Store a name or a number instead, and map it to the real object in your code.

### Number edge cases

Special numbers survive a save and load round trip:

- `NaN` (a value that is not a valid number) loads as `NaN`.
- `math.huge` loads as positive infinity.
- `-math.huge` loads as negative infinity.
- Finite numbers are written with `%.17g` precision (17 significant digits).

Do not use `NaN` as a table key. A loaded table cannot find that key again.

### Tensor storage inside a value

Each `Tensor` inside a saved value stores its dtype, its shape, and its raw element bytes. When you load the value, LewaTorch builds a new tensor with the same shape, dtype, and values.

- The loaded tensor has fresh storage. It is not a view of the original tensor.
- A non-contiguous tensor (such as a transposed or sliced view) is copied into row-major order first. It loads as a regular contiguous tensor with the same logical shape and values.
- Two table fields that point to the same tensor are each written as a full copy. The loaded table has two separate tensors.

### In-memory paths

`save` has two modes:

- `LewaTorch.save(value)` returns a `buffer`. Store or send those bytes when you need them later.
- `LewaTorch.save(value, path)` stores the buffer in a table in the current Luau session under the string `path`, and returns `nil`.

`load` accepts either a buffer or a path string:

- `LewaTorch.load(buf)` decodes the buffer. The buffer can come from another session if you kept its bytes.
- `LewaTorch.load(path)` looks up the string in the session table and decodes a fresh copy. An unknown path raises `load: no saved data for path '<path>'`.

Do not pass a binary string from `buffer.tostring` to `load`. Any string argument is a path. Wrap binary data in a buffer first with `buffer.fromstring`.

### Choose a serialization tool

| Need | Use |
| --- | --- |
| Save a table of tensors and Lua values in one blob | [`LewaTorch.save`](#lewatorchsavevalue-path) and [`LewaTorch.load`](#lewatorchloadsource) |
| Save model weights | `model:state_dict()` plus [`LewaTorch.save`](#lewatorchsavevalue-path) |
| Keep a blob between sessions | Copy the buffer bytes with `buffer.tostring`, then store them in a `StringValue` or a `DataStore` |
| Copy tensor values into a Lua table | [`to_table()`](#to_table) or [`to_nested_table()`](#to_nested_table) |
| Store raw tensor bytes in the tensor's own dtype | [`to_buffer()`](#to_buffer) |
| Read Float64 bytes into a tensor | [`LewaTorch.from_buffer`](#lewatorchfrom_bufferbuf-shape-requires_grad-dtype) |
| Print a short tensor summary | [`toString()`](#tostringprecision) |
| Export or import model files for ggml tools | [`IO.GGUF.Export`](#ioggufexportentries-config) and [`IO.GGUF.Import`](#ioggufimportblob) |
| Export or import ONNX | Not available yet |

## Save and load values

### LewaTorch.save(value, path?)

**Use case:** Turn a Lua value or a table of tensors into a binary buffer so you can keep it or move it to another place.

```text
LewaTorch.save(value: SerializedValue, path?: string) -> buffer?
```

With no `path`, `save` returns a `buffer`. With a string `path`, it stores the buffer in the session table under that name and returns `nil`. The value is encoded at once. Later changes to the tensors in the original table do not change the returned buffer.

```lua
local state = {
    step = 12,
    name = "demo",
    weights = LewaTorch.tensor({ { 0.5, -0.25 }, { 0.1, 0.2 } }),
}

local blob = LewaTorch.save(state)
print(type(blob)) -- buffer
print(buffer.len(blob) > 0) -- true
```

:::warning[Gotchas]

- Use string keys in tables. Key order is not kept, and a table loaded back may list keys in a different order.
- The result is binary. It can contain null bytes. Do not print it as text.
- `save` accepts only numbers, booleans, strings, tensors, and tables. Any other type raises `save: unsupported value type <type>`.
- Saving a tensor with an unsupported dtype or bad data raises an error from the tensor serializer. A non-contiguous view is made contiguous first.
- With a `path`, check that the name is unique. Saving again to the same path replaces the old buffer.

:::

### LewaTorch.load(source)

**Use case:** Turn a buffer or an in-memory path back into the Lua values and tensors that were saved.

```text
LewaTorch.load(source: buffer | string) -> SerializedValue
```

A `buffer` argument is decoded directly. A string argument is treated as an in-memory path from `save(value, path)`. Each call returns new tables and new tensors.

```lua
local state = {
    step = 12,
    name = "demo",
    weights = LewaTorch.tensor({ { 0.5, -0.25 }, { 0.1, 0.2 } }),
}

local blob = LewaTorch.save(state)
local copy = LewaTorch.load(blob)

print(copy.step, copy.name) -- 12 demo
print(table.concat(copy.weights.shape, " ")) -- 2 2
print(copy.weights:allclose(state.weights)) -- true
```

:::tip[Tip]

- Wrap `load` in `pcall` when you accept saved data from outside your code.

:::

:::warning[Gotchas]

- A string always means an in-memory path, never binary data. To load bytes that you changed back into a buffer, use `LewaTorch.load(buffer.fromstring(bytes))`.
- A missing path raises `load: no saved data for path '<path>'`.
- A wrong header raises `load: bad magic`. Malformed content raises `load: corrupt data at position <n>`.
- A malformed tensor inside the value raises an error from the tensor loader, such as `Serializer: bad magic` or `Serializer: truncated data`.

:::

:::note[Note]

- The decoded tables and tensors are new. Changing them does not change the saved buffer. Loading the same path again returns another fresh copy.

:::

## Move buffers between sessions

### Copy the bytes to persistent storage

A buffer is not permanent storage. To keep it between sessions, copy its bytes into storage that Roblox saves, such as a `StringValue` or a `DataStore` value:

```lua
local blob = LewaTorch.save({ step = 12, name = "demo" })
local text = buffer.tostring(blob)

local restored = LewaTorch.load(buffer.fromstring(text))
print(restored.step, restored.name) -- 12 demo
```

:::warning[Gotchas]

- The string is binary. It can contain null bytes and any byte value. Do not print it or treat it as UTF-8 text.
- A `StringValue` has a length limit. For large models, split the blob or use another storage method that your place supports.

:::

:::note[Note]

- `buffer.tostring` and `buffer.fromstring` copy the bytes. This uses memory equal to the blob size.

:::

### Use an in-memory path for a short handoff

A path is useful when two parts of one script share a value by name:

```lua
LewaTorch.save({ step = 1 }, "latest")
local first = LewaTorch.load("latest")
print(first.step) -- 1

LewaTorch.save({ step = 2 }, "latest")
local second = LewaTorch.load("latest")
print(second.step) -- 2
```

:::warning[Gotchas]

- Paths are per server session. Another server cannot see them, and they are lost on restart.
- Saving to the same path replaces the old buffer.

:::

:::note[Note]

- The path is just a string key. It does not need to look like a file name.

:::

### Validate saved data before long work

If you load data that you did not create, check it before you build a model or restore weights:

```lua
local ok, valueOrError = pcall(LewaTorch.load, "missing")
if not ok then
    warn("Could not load state:", valueOrError)
else
    print(valueOrError.step)
end
```

:::tip[Tip]

- Check the fields you need after a successful load, before you pass them to `load_state_dict`.

:::

:::warning[Gotcha]

- The error text is for logs. Do not branch on exact message text in game logic.

:::

:::note[Note]

- `pcall` returns `false` and the error message. It does not stop your script.

:::

## Save and restore model weights

### Build a checkpoint with state_dict

A module's `state_dict()` returns a table of named tensors. It includes learnable parameters and saved buffers. See [Modules](./modules.md) for the full rules.

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local weights = model:state_dict()

print(type(weights.weight)) -- table
print(table.concat(weights.weight.shape, " ")) -- 1 2
```

:::tip[Tip]

- Names are strings such as `weight`, `bias`, or `layers.1.weight`. Keep the same architecture in the target model.

:::

:::warning[Gotchas]

- Save the table returned by `state_dict()`, not the module itself. Modules contain functions and cannot be saved.
- Weights alone do not record the constructor settings. Save the settings you used, such as input and output sizes, in the same checkpoint table.

:::

### Save and load a state dict

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local blob = LewaTorch.save(model:state_dict())

local fresh = LewaTorch.Modules.Linear.new(2, 1)
fresh:load_state_dict(LewaTorch.load(blob))
print(fresh:state_dict().weight:allclose(model:state_dict().weight)) -- true
```

:::tip[Tips]

- Build the target model first, then load the state dict into it.
- A single saved tensor loads as a tensor. Save the whole `state_dict()` table when you want named keys.

:::

:::warning[Gotcha]

- `load_state_dict` raises on unknown names and on shape or dtype mismatches. Pass `false` as its second argument only when you intentionally leave some parameters out; see [Modules](./modules.md) for the strict rules.

:::

### Save a training checkpoint

Put the model state, optimizer state, scheduler state, and counters in one table:

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local optimizer = LewaTorch.NN.Optimizers.Adam(model:parameters(), { lr = 1e-3 })
local scheduler = LewaTorch.NN.Optimizers.CosineAnnealingLR(optimizer, { T_max = 100 })

local checkpoint = {
    version = 1,
    step = 0,
    model = model:state_dict(),
    optimizer = optimizer:state_dict(),
    scheduler = scheduler:state_dict(),
}

local blob = LewaTorch.save(checkpoint)
```

:::tip[Tips]

- Save the step counter as a number so you can continue logs and schedules.
- Keep a `version` field so you can convert old checkpoints when the layout changes.

:::

:::warning[Gotcha]

- Some optimizers save only part of their options. Check [Optimizers](./optimizers.md) for what each optimizer and scheduler stores. Recreate options you did not save.

:::

## Convert a tensor to Lua tables

### to_table()

**Use case:** Turn a tensor into a flat Lua array of numbers. Use it when plain Luau code needs the values.

```text
t:to_table() -> {number}
```

The result has one entry per element, in row-major order (the last dimension changes fastest).

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
print(table.concat(t:to_table(), " ")) -- 1 2 3 4
```

:::note[Notes]

- This is a new Lua table. Changing it does not change the tensor. Use `table.concat` to print it; printing the table shows an address.
- Full details and wide-integer rules: [to_table()](./tensors.md#to_table).

:::

### to_nested_table()

**Use case:** Turn a tensor into nested Lua tables that keep its shape.

```text
t:to_nested_table() -> NestedTable | number
```

A 2-D tensor becomes a table of tables. A 0-D tensor returns a single number. `tolist()` is another name for this method.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local nested = t:to_nested_table()
print(nested[2][1]) -- 3
```

:::warning[Gotcha]

- Check `t.ndim == 0` before you index the result, because a 0-D tensor returns a number.

:::

:::note[Notes]

- The tables are new. Changing them does not change the tensor.
- Full details: [to_nested_table()](./tensors.md#to_nested_table).

:::

### toString(precision?)

**Use case:** Get a short readable summary of a tensor for logs and `print` statements.

```text
t:toString(precision?: number) -> string
```

The text has the form `LewaTorch[shape]:dtype{values}`. The default precision is `4` decimal places. Tensors with 16 or fewer elements show every value. Larger tensors show the first 4 values, `...`, and the last 4 values.

```lua
local t = LewaTorch.tensor({ 1.23456, 2.5 })
print(t:toString(2)) -- LewaTorch[2]:LewaTorch.DType.Float32{1.23, 2.50}
```

:::warning[Gotcha]

- The summary is for people. Do not parse it in code. Use `to_table()` when you need the values.

:::

:::note[Notes]

- `print(t)` uses `tostring`, which calls `toString()` with the default precision.
- Full details: [toString()](./tensors.md#tostringprecision).

:::

## Work with raw bytes

### to_buffer()

**Use case:** Copy the tensor's elements into a Luau `buffer` in the tensor's own dtype. Use it for raw byte storage or transport with code that knows the byte layout.

```text
t:to_buffer() -> buffer
```

The buffer contains `numel * elementSize()` bytes in logical row-major order. A non-contiguous tensor is copied into order first. The buffer holds values only, not the shape or dtype.

```lua
local t = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local raw = t:to_buffer()
print(buffer.len(raw)) -- 16
```

:::warning[Gotchas]

- The buffer does not store the shape or dtype. Save those next to the bytes if another reader must rebuild the tensor.
- Each dtype has its own byte layout. Do not read a `Float32` buffer as `Float64`.
- `to_buffer()` writes the tensor's dtype, but `LewaTorch.from_buffer` always reads 8-byte Float64 values. Convert to `Float64` first when you round-trip through `from_buffer`.

:::

:::note[Notes]

- `Float32` uses 4 bytes per element, so these four elements need 16 bytes. A `Float64` tensor uses 8 bytes per element.
- Full details: [to_buffer()](./tensors.md#to_buffer).

:::

### LewaTorch.from_buffer(buf, shape, requires_grad?, dtype?)

**Use case:** Build a tensor from raw Float64 bytes, such as bytes you kept from saved data.

```text
LewaTorch.from_buffer(buf: buffer, shape: {number}, requires_grad?: boolean, dtype?: DType | string) -> Tensor
```

The function reads one 8-byte Float64 value per element, in row-major order, from the start of the buffer. The buffer must have at least `numel * 8` bytes. The new tensor has the given shape and dtype. The default dtype is `Float32`, even though the bytes are read as Float64.

```lua
local raw = buffer.create(16)
buffer.writef64(raw, 0, 1.5)
buffer.writef64(raw, 8, 2.5)

local t = LewaTorch.from_buffer(raw, { 2 }, nil, LewaTorch.Enums.DType.Float64)
print(table.concat(t:to_table(), " ")) -- 1.5 2.5
```

:::warning[Gotchas]

- The input is always read as Float64, whatever dtype the new tensor has. Pass `dtype = Float64` when you need exact values.
- A buffer that is too small raises `Buffer too small`.
- A round trip from a `Float32` tensor needs an explicit cast: convert the tensor to `Float64` with `:double()`, call `:to_buffer()`, then pass that buffer and the shape to `from_buffer` with the `Float64` dtype.

:::

:::note[Note]

- Full details: [LewaTorch.from_buffer](./tensors.md#lewatorchfrom_bufferbuf-shape-requires_grad-dtype).

:::

## GGUF model files

GGUF is a binary format that ggml-style tools use to store model weights. `LewaTorch.IO.GGUF` supports version 3. A GGUF file holds:

- a magic header and version,
- typed metadata key-value pairs,
- a list of tensors with names, shapes, and dtypes,
- tensor data aligned to 32-byte boundaries.

Data is little-endian. Tensor dimensions are stored in reverse order on disk, as ggml expects. `Import` reverses them back to LewaTorch order, so a shape `{4, 2}` saves and loads as `{4, 2}`.

### Supported GGUF dtypes

| Direction | Dtype | Behavior |
| --- | --- | --- |
| Export | `Float32` | Stored as GGUF F32. |
| Export | `Float16` | Stored as GGUF F16. |
| Export | `BFloat16` | Raises unless `allowUpcast = true`; then stored as F32. |
| Export | Any other dtype | Raises `GGUF export: unsupported dtype (v1: Float32/Float16 only)`. |
| Import | F32, F16 | Loaded into a `Float32` or `Float16` tensor. |
| Import | Any other GGUF dtype id | Raises `GGUF import: unsupported tensor dtype id <id> for tensor '<name>'`. |

Integer, quantized, and boolean tensors have no mapping. Convert them to `Float32` or `Float16` first.

### IO.GGUF.Export(entries, config?)

**Use case:** Turn a list of named tensors into a GGUF binary string for ggml tools.

```text
IO.GGUF.Export(entries: {IOEntry}, config: GGUFExportConfig?) -> string
```

Each entry is a table with two fields: `name` (a non-empty string) and `tensor` (a `Tensor`). `Export` returns a binary `string`, not a `buffer`. The exporter aligns the header, metadata, and tensor data to 32-byte boundaries. A non-contiguous tensor is copied into contiguous order first.

```lua
local GGUF = LewaTorch.IO.GGUF
local blob = GGUF.Export(
    {
        { name = "layer.weight", tensor = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }) },
    },
    {
        metadata = {
            format = "demo",
            version = 1,
            quantized = false,
        },
    }
)
print(type(blob)) -- string
print(#blob > 0) -- true
```

The optional `config` table has these fields:

| Field | Type | Default | Effect |
| --- | --- | --- | --- |
| `version` | `number?` | `3` | File version. Only `3` is accepted. |
| `metadata` | `{[string]: string \| number \| boolean}?` | `{}` | Key-value metadata. Keys are written in sorted order. |
| `allowUpcast` | `boolean?` | `false` | Store `BFloat16` tensors as `Float32` instead of raising. |

:::warning[Gotchas]

- The result is a binary string. It can hold null bytes. Keep it as a string, or convert it with `buffer.fromstring` and `buffer.tostring`. Do not print it.
- Only `Float32` and `Float16` export directly. A `BFloat16` tensor raises `GGUF export: BFloat16 has no GGUF type (pass allowUpcast=true to store as F32)`.
- Passing `version = 2` raises `GGUF export: only version 3 is supported`.
- A metadata value of another type raises `GGUF export: metadata value for '<key>' must be string/boolean/number`. Nested metadata tables are not supported.
- Each entry needs a non-empty string `name` and a `Tensor` value in `tensor`. Bad entries raise `GGUF export: entry <i> must be a table with name and tensor, got <type>` or a related message that names the entry.
- Tensor names are not checked for duplicates. Keep them unique for other tools.

:::

:::note[Note]

- GGUF stores weights, not executable code, optimizer state, or training configuration.

:::

### IO.GGUF.Import(blob)

**Use case:** Read a GGUF version 3 string back into a list of named tensors and its metadata.

```text
IO.GGUF.Import(blob: string) -> IOImport
```

`Import` returns a table with two fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `entries` | `{IOEntry}` | Array of `{ name, tensor }` in file order. Each `tensor` is a new tensor with the stored shape, dtype, and values. |
| `metadata` | `{[string]: GGUFMetadataValue}` | Metadata key-value pairs. Values can be a string, number, boolean, or a flat array of those. |

```lua
local GGUF = LewaTorch.IO.GGUF
local blob = GGUF.Export(
    { { name = "layer.weight", tensor = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }) } },
    { metadata = { format = "demo", version = 1 } }
)

local back = GGUF.Import(blob)
print(back.entries[1].name) -- layer.weight
print(table.concat(back.entries[1].tensor.shape, " ")) -- 2 2
print(back.metadata.format, back.metadata.version) -- demo 1
```

:::tip[Tips]

- The imported tensors are new and contiguous. Check each name and shape before you copy it into a model state dict.
- Wrap calls on files from outside your code in `pcall`.

:::

:::warning[Gotchas]

- `Import` accepts a string only. Convert a `buffer` with `buffer.tostring` first.
- Only GGUF version 3 is accepted. Another version raises `GGUF import: unsupported version <n>`.
- A wrong header raises `GGUF import: bad magic`. Short or cut data raises messages that start with `GGUF import: truncated`.
- Only F32 and F16 tensors import. Other dtype ids raise `GGUF import: unsupported tensor dtype id <id> for tensor '<name>'`.
- Metadata can use sized scalar types and flat arrays. A nested array raises `GGUF import: nested arrays unsupported`. An unknown metadata type raises `GGUF import: unsupported metadata type <ty>`.

:::

## ONNX status

`LewaTorch.IO.ONNX` has the same function names as GGUF, but both functions are placeholders. Use GGUF for model interchange today.

### IO.ONNX.Export(entries, config?)

**Use case:** Export named tensors as ONNX. Not available yet; this call always raises.

```text
IO.ONNX.Export(entries: {IOEntry}, config: { opset: number? }?) -> string
```

The call surface is reserved for a future release. It raises `LewaTorch.IO.ONNX.Export is not implemented yet (config surface reserved: {opset})`.

```lua
local ok, err = pcall(LewaTorch.IO.ONNX.Export, {}, { opset = 17 })
print(ok) -- false
print(string.find(err, "not implemented yet", 1, true) ~= nil) -- true
```

:::warning[Gotchas]

- The arguments are not used. The function raises before it reads them.
- Do not build a workflow on ONNX until the implementation ships. Use [`IO.GGUF.Export`](#ioggufexportentries-config) instead.

:::

### IO.ONNX.Import(blob)

**Use case:** Import an ONNX model. Not available yet; this call always raises.

```text
IO.ONNX.Import(blob: string) -> IOImport
```

It raises `LewaTorch.IO.ONNX.Import is not implemented yet`.

```lua
local ok, err = pcall(LewaTorch.IO.ONNX.Import, "data")
print(ok) -- false
print(string.find(err, "not implemented yet", 1, true) ~= nil) -- true
```

:::tip[Tip]

- Use [`IO.GGUF.Import`](#ioggufimportblob) for model files that you own.

:::

:::note[Note]

- The `blob` argument is not used.

:::

## Combine the methods

These recipes mix several tools from this page. They are for real tasks, not for learning one call in isolation.

### Recipe: save a value to a path and keep a copy in a StringValue

```lua
local checkpoint = {
    version = 1,
    step = 42,
    weights = LewaTorch.tensor({ { 0.5, -0.25 }, { 0.1, 0.2 } }),
}

LewaTorch.save(checkpoint, "latest")

local blob = LewaTorch.save(checkpoint)
local text = buffer.tostring(blob)
local restored = LewaTorch.load(buffer.fromstring(text))
local fromPath = LewaTorch.load("latest")

print(restored.step, fromPath.step) -- 42 42
print(restored.weights:allclose(fromPath.weights)) -- true
```

The first save keeps a named copy for this session. The second save returns a buffer that you can turn into a string for a `StringValue` or a `DataStore`. Both loads rebuild fresh tensors.

### Recipe: save and restore a model with its settings

```lua
local function buildModel(inSize, outSize)
    return LewaTorch.Modules.Linear.new(inSize, outSize)
end

local model = buildModel(2, 1)
local checkpoint = {
    config = { inSize = 2, outSize = 1 },
    weights = model:state_dict(),
}

local blob = LewaTorch.save(checkpoint)
local loaded = LewaTorch.load(blob)

local restored = buildModel(loaded.config.inSize, loaded.config.outSize)
restored:load_state_dict(loaded.weights)
print(restored:state_dict().weight:allclose(model:state_dict().weight)) -- true
```

Save the constructor settings next to the weights. When you load, rebuild the model first, then copy the tensors in.

### Recipe: round-trip a tensor through a Float64 buffer

```lua
local original = LewaTorch.tensor({ 1.5, 2.5 })
local raw = original:double():to_buffer()
local restored = LewaTorch.from_buffer(
    raw,
    original.shape,
    nil,
    LewaTorch.Enums.DType.Float64
)

print(restored:allclose(original)) -- true
```

`to_buffer()` writes the tensor's dtype, and `from_buffer` reads Float64. The cast to Float64 makes both sides use the same 8-byte layout.

### Recipe: export and import a GGUF blob

```lua
local GGUF = LewaTorch.IO.GGUF
local weights = {
    { name = "layer.weight", tensor = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }) },
    { name = "layer.bias", tensor = LewaTorch.tensor({ 5, 6 }) },
}

local blob = GGUF.Export(weights, { metadata = { format = "demo", version = 1 } })
local back = GGUF.Import(blob)

print(#back.entries) -- 2
print(back.entries[1].name, back.entries[2].name) -- layer.weight layer.bias
print(table.concat(back.entries[2].tensor.shape, " ")) -- 2
print(back.entries[1].tensor:allclose(weights[1].tensor)) -- true
```

### Recipe: save a training checkpoint table

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local optimizer = LewaTorch.NN.Optimizers.SGD(model:parameters(), { lr = 0.05 })

local checkpoint = {
    version = 1,
    step = 7,
    model = model:state_dict(),
    optimizer = optimizer:state_dict(),
}

local blob = LewaTorch.save(checkpoint)
local loaded = LewaTorch.load(blob)

local freshModel = LewaTorch.Modules.Linear.new(2, 1)
local freshOptimizer = LewaTorch.NN.Optimizers.SGD(freshModel:parameters(), { lr = 0.05 })
freshModel:load_state_dict(loaded.model)
freshOptimizer:load_state_dict(loaded.optimizer)

print(loaded.step) -- 7
print(freshModel:state_dict().weight:allclose(model:state_dict().weight)) -- true
```

Build the model and optimizer first. Then load the model state and the optimizer state. Some optimizer options are not saved; check [Optimizers](./optimizers.md) and set them again if needed.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `save: unsupported value type function` | The value table contains a function, instance, or other live object. | Save only numbers, booleans, strings, tensors, and tables. Store a name for the live object instead. |
| `load: no saved data for path '...'` | The path was never saved in this session, or the server restarted. | Save the value first, or keep the buffer bytes and pass `buffer.fromstring(bytes)` to `load`. |
| `load: expected a buffer or a saved path` | The source is not a buffer and not a path string. | Pass the buffer returned by `save`, or a saved path string. |
| `load: bad magic` | The bytes are not a LewaTorch save blob, or the data was cut. | Use the buffer from `save` directly, or wrap kept bytes with `buffer.fromstring` without edits. |
| `load: corrupt data at position <n>` | The blob is truncated or damaged. | Save again and keep the whole buffer. Validate with `pcall`. |
| `GGUF export: unsupported dtype (v1: Float32/Float16 only)` | The tensor has an integer, boolean, or other dtype. | Convert the tensor to `Float32` or `Float16` before export. |
| `GGUF export: BFloat16 has no GGUF type ...` | A `BFloat16` tensor was exported without upcast. | Pass `{ allowUpcast = true }` or convert the tensor to `Float32`. |
| `GGUF import: unsupported version <n>` | The file is not GGUF version 3. | Convert the file with your source tool, or use version 3. |
| `GGUF import: truncated ...` | The file is shorter than its header says. | Use the complete file and check the bytes before import. |
| `IO.ONNX... is not implemented yet` | ONNX is a placeholder. | Use `IO.GGUF` instead. |
| Saved weights load into the wrong fields | A table was saved, not `model:state_dict()`. | Save `model:state_dict()` and call `load_state_dict` on a matching model. |
| `load_state_dict` raises `parameter not found` or a shape error | The checkpoint was made for a different architecture. | Rebuild the same model, then load. Check names and shapes first. |
| Values change after a load | The loaded table was edited. | Reload the buffer or path; each load gives a fresh copy. |

## Next steps

- [Tensors](./tensors.md): shapes, dtypes, conversion methods, and memory helpers.
- [Modules](./modules.md): state dicts, buffers, and loading rules.
- [Optimizers](./optimizers.md): optimizer and scheduler state.
- [Models](./models.md): models, weight packs, and reconstruction.
- [Reference](./reference.md): `IOEntry`, `IOImport`, and `GGUFExportConfig` fields.
