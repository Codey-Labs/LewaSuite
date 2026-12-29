---
description: "Use LewaTorch data utilities for beginners: datasets, subsets, splits, data loaders, samplers, collate helpers, and synthetic datasets."
---

# Data

`LewaTorch.Data` holds your training examples, groups them into batches, and feeds them to a training loop. It also has samplers that pick the row order, helpers that stack samples into batches, and small synthetic datasets for tests.

You only need basic Lua/Luau to read this page. You do not need to know machine learning. The primer below explains every data term in plain words.

:::info[Script setup]

Examples assume this line at the top of your script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

Each class and function has its own section below. Combined recipes are at the end in [Combine the methods](#combine-the-methods).

## The data model

### Dataset, row, and sample

A **dataset** is a numbered list of examples. Each example is a **row**. A row usually has two parts:

- **inputs**: the numbers you give to the model, such as the pixels of an image or the tokens of a sentence.
- **targets**: the correct answer you want the model to learn, such as a class number. Targets are optional.

Rows are numbered from `1` to `dataset:len()`. Row `1` is the first row. Zero is not a valid row number.

### Batch, epoch, and shuffle

A **batch** is a small group of rows that the model sees at the same time. Training on one row at a time is slow, and training on every row at once can use too much memory. A batch sits between those two choices.

An **epoch** is one full pass over the dataset. If a dataset has 10 rows and the batch size is 4, one epoch gives three batches: sizes `4`, `4`, and `2`.

To **shuffle** is to visit the rows in a random order. Shuffling each epoch stops the model from learning the row order by accident.

### DataBatch fields

Every dataset method that returns rows returns a **DataBatch**. It is a table with these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `inputs` | any | The model input for this batch. Usually a `Tensor`. |
| `targets` | any? | The correct answer for this batch. Optional. |

For the built-in tensor datasets, `inputs` and `targets` are tensors. A custom dataset can also return numbers, strings, or record tables. `default_collate` decides the type of each field.

A dataset is any table with two methods:

- `:len()` returns the row count.
- `:batchRows(pos)` returns the rows at the 1-based positions in the list `pos`.

### Sampler and collate function

A **sampler** decides which row numbers to visit and in what order. A sampler gives row numbers, not samples.

A **collate function** turns a list of separate samples into one batch. It stacks equal-shape tensors, turns numbers into a tensor, and combines named fields. The built-in function is `default_collate`.

### Targets and inputs rows

For `TensorDataset`, the first dimension is the row count. `inputs` and `targets` must have the same first dimension. `inputs` must have at least one dimension. `targets` can be omitted when the dataset has no labels.

## Which class should I use?

| Goal | Use |
| --- | --- |
| Store rows in two tensors | [TensorDataset.new](#tensordatasetnewinputs-targets) |
| Pick a fixed list of rows | [Subset.new](#subsetnewdataset-indices) |
| Split rows into train and test parts | [Subset.Split](#subsetsplitdataset-fracs-seed) or [random_split](#random_splitdataset-lengths-seed) |
| Join datasets end to end | [ConcatDataset.new](#concatdatasetnewdatasets) |
| Stream samples from a function | [IterableDataset.new](#iterabledatasetnewiterfn-length) |
| Build samples with your own Lua code | [Dataset.new](#datasetnew) |
| Iterate over batches | [DataLoader.new](#dataloadernewdataset-batch_size-opts) |
| Choose a row order | [SequentialSampler](#sequentialsamplernewdata_source), [RandomSampler](#randomsamplernewdata_source-replacement-num_samples-seed), [SubsetRandomSampler](#subsetrandomsamplernewindices-opts), [WeightedRandomSampler](#weightedrandomsamplernewweights-num_samples-replacement-seed) |
| Group row numbers into batches | [BatchSampler.new](#batchsamplernewsampler-batch_size-drop_last) |
| Turn samples into a batch | [default_collate](#default_collatebatch) |
| Make small test data | [Synthetic.Blobs](#syntheticblobsn-dim-classes-std-seed), [Synthetic.NextToken](#syntheticnexttokenn-vocab-seqlen-seed), [Synthetic.QuadImages](#syntheticquadimagesn-imgsize-seed) |

## Datasets

### TensorDataset.new(inputs, targets?)

**Use case:** Turn two tensors into a dataset where each row of the first dimension is one example.

Each row of `inputs` is one sample. If you pass `targets`, each row of `targets` is the matching answer. `inputs` must have at least one dimension. When you pass `targets`, their first dimension must equal `inputs.shape[1]`.

```text
TensorDataset.new(inputs: Tensor, targets: Tensor?) -> TensorDataset
```

```lua
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 } })
local targets = LewaTorch.tensor({ 10, 20, 30 })
local dataset = LewaTorch.Data.TensorDataset.new(inputs, targets)

print(dataset:len()) -- 3
```

:::warning[Gotchas]

- The dataset keeps references to the input tensors. It does not copy them. Changes to `inputs` or `targets` show up in later batches.
- A missing first dimension raises `TensorDataset needs inputs with ndim >= 1`.
- A target row count that differs from the input row count raises `TensorDataset targets must match inputs rows`.

:::

:::note[Notes]

- Without `targets`, each batch has `batch.targets == nil`.
- The first dimension is rows for every dtype, including `Int64`.

:::

### TensorDataset:len()

**Use case:** Read how many rows the dataset has.

`len` returns the size of the first dimension of `inputs`.

```text
TensorDataset:len() -> number
```

```lua
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 } })
local dataset = LewaTorch.Data.TensorDataset.new(inputs)

print(dataset:len()) -- 3
```

### TensorDataset:batchRows(pos)

**Use case:** Take the rows at the given row numbers and return a batch.

`pos` is a non-empty list of 1-based row numbers. The result has one output row per number in `pos`, in the same order. The rest of each row shape stays the same: rows of shape `{3, 32, 32}` become a batch of shape `{#pos, 3, 32, 32}`. Row numbers can repeat.

```text
TensorDataset:batchRows(pos: {number}) -> DataBatch
```

```lua
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 } })
local targets = LewaTorch.tensor({ 10, 20, 30 })
local dataset = LewaTorch.Data.TensorDataset.new(inputs, targets)
local batch = dataset:batchRows({ 3, 1 })

print(table.concat(batch.inputs.shape, " "))      -- 2 2
print(table.concat(batch.inputs:to_table(), " ")) -- 5 6 1 2
print(table.concat(batch.targets:to_table(), " ")) -- 30 10
```

:::warning[Gotchas]

- A row number below `1` or above `len()` raises `TensorDataset row out of range`.
- An empty `pos` raises `TensorDataset:batchRows needs at least one row`.

:::

:::note[Notes]

- The method reads rows with `index_select`, so it never converts tensor values into Lua numbers. Integer dtypes stay integer dtypes.
- Repeated rows such as `{ 2, 2, 2 }` copy row `2` three times into the batch.

:::

### Subset.new(dataset, indices)

**Use case:** Make a dataset that sees only chosen rows of another dataset, in a chosen order.

`indices` lists the row numbers of `dataset` that the subset exposes. The list is copied when you create the subset. Reordering `indices` reorders the subset. Subset row `1` maps to `indices[1]`, and so on.

```text
Subset.new(dataset: Dataset, indices: {number}) -> Subset
```

```lua
local full = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ 10, 20, 30 }))
local subset = LewaTorch.Data.Subset.new(full, { 3, 1 })

print(subset:len()) -- 2
```

:::warning[Gotchas]

- The wrapped dataset must have `len` and `batchRows`. Missing methods raise `Subset needs a dataset with len` or `Subset needs a dataset with batchRows`.
- Every index must be from `1` to `dataset:len()`. A bad index raises `Subset index out of range`.
- The subset shares the source tensors. A change to the source dataset shows up in subset batches.

:::

:::note[Note]

- Changing the original `indices` table later has no effect, because the subset keeps its own copy.

:::

### Subset:len()

**Use case:** Count the rows in the subset.

`len` returns the number of entries in `indices`.

```text
Subset:len() -> number
```

```lua
local full = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ 10, 20, 30 }))
local subset = LewaTorch.Data.Subset.new(full, { 2, 3 })

print(subset:len()) -- 2
```

### Subset:batchRows(pos)

**Use case:** Fetch rows from the subset by subset row number.

`pos` contains 1-based subset row numbers. The method maps each one to a row of the wrapped dataset, then asks the wrapped dataset for those rows.

```text
Subset:batchRows(pos: {number}) -> DataBatch
```

```lua
local full = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ 10, 20, 30 }))
local subset = LewaTorch.Data.Subset.new(full, { 3, 1 })
local batch = subset:batchRows({ 2 })

print(table.concat(batch.inputs.shape, " ")) -- 1
print(batch.inputs:item())                   -- 10
```

:::warning[Gotchas]

- Subset positions run from `1` to `subset:len()`, not to the source dataset length. A bad position raises `Subset row out of range`.
- An empty `pos` raises `Subset:batchRows needs at least one row`.

:::

:::note[Note]

- Repeated positions give repeated rows.

:::

### Subset.Split(dataset, fracs, seed?)

**Use case:** Split one dataset into random train, validation, and test parts by fraction.

`fracs` is a non-empty list of positive fractions. The fractions do not need to sum to `1`, because each count uses `floor(fraction / total * n)`. The last part gets every row the earlier parts did not take. The rows are shuffled with a local random generator seeded by `seed` (default `0`). Every row goes into exactly one part.

```text
Subset.Split(dataset: Dataset, fracs: {number}, seed: number?) -> {Subset}
```

```lua
local full = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ 10, 20, 30, 40, 50 }))
local train, test = table.unpack(LewaTorch.Data.Subset.Split(full, { 0.8, 0.2 }, 123))

print(train:len(), test:len()) -- 4 1
```

:::tip[Tip]

- Use [random_split](#random_splitdataset-lengths-seed) when you want to pass count numbers such as `{ 4, 1 }` instead of fractions.

:::

:::warning[Gotchas]

- The dataset needs at least one row per part. Too few rows raise `Subset.Split needs at least one row per split`.
- A part that receives zero rows raises `Subset.Split fraction too small for dataset`.
- The same dataset and `seed` give the same row assignment. Omit `seed` to use `0`, not a new random value on each call.

:::

:::note[Note]

- Every returned part is a `Subset` that shares the source dataset.

:::

### ConcatDataset.new(datasets)

**Use case:** Join two or more datasets into one longer dataset.

Rows are numbered across the joined datasets. If dataset A has 2 rows and dataset B has 1 row, rows `1` and `2` come from A and row `3` comes from B. Each entry must have `len` and `batchRows`. The lengths are read once at construction.

```text
ConcatDataset.new(datasets: {Dataset}) -> ConcatDataset
```

```lua
local first = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }))
local second = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ { 5, 6 } }))
local both = LewaTorch.Data.ConcatDataset.new({ first, second })

print(both:len()) -- 3
```

:::warning[Gotchas]

- An empty list raises `ConcatDataset needs at least one dataset`.
- A missing method on an entry raises `ConcatDataset entries need len and batchRows`.
- Do not change a wrapped dataset's length after you create the `ConcatDataset`. Create a new concatenated dataset instead.

:::

### ConcatDataset:len()

**Use case:** Count all rows in the joined datasets.

`len` returns the sum of the wrapped dataset lengths.

```text
ConcatDataset:len() -> number
```

```lua
local first = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }))
local second = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ { 5, 6 } }))
local both = LewaTorch.Data.ConcatDataset.new({ first, second })

print(both:len()) -- 3
```

### ConcatDataset:batchRows(pos)

**Use case:** Fetch rows across the joined datasets.

Row numbers above the first dataset length move on to the next dataset. Each part uses the same row number minus the rows before it. The method first collects rows for each source dataset, then joins the tensors along dimension `1`.

```text
ConcatDataset:batchRows(pos: {number}) -> DataBatch
```

```lua
local first = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }))
local second = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ { 5, 6 } }))
local both = LewaTorch.Data.ConcatDataset.new({ first, second })
local batch = both:batchRows({ 2, 3 })

print(table.concat(batch.inputs.shape, " "))      -- 2 2
print(table.concat(batch.inputs:to_table(), " ")) -- 3 4 5 6
```

:::warning[Gotchas]

- A row number outside `1..both:len()` raises `ConcatDataset row out of range`.
- An empty `pos` raises `ConcatDataset:batchRows needs at least one row`.
- Rows in a batch are grouped by source dataset, not kept in the exact order of `pos`. If you ask for `{ 1, 5, 2, 6 }`, all rows from the first dataset come first, then all rows from the second.
- The first dataset in the batch decides whether the batch has targets. If it has targets and a later dataset in the same batch has none, the call raises `ConcatDataset: mixed batches with and without targets`. If the first has no targets, later targets are dropped and `batch.targets` is `nil`.
- All joined inputs must fit together along dimension `1`. Feature widths and target shapes must match.

:::

### IterableDataset.new(iterFn, length?)

**Use case:** Wrap a function that produces samples one at a time, such as a stream of generated examples.

`iterFn` is a factory. Each call to `iterFn()` must return a new iterator function. The iterator returns one sample per call and then `nil`. `length` is optional. When you pass it, it must be a number `>= 0`. `length` can be `0`.

```text
IterableDataset.new(iterFn: () -> (() -> any?), length: number?) -> IterableDataset
```

```lua
local stream = LewaTorch.Data.IterableDataset.new(function()
    local i = 0
    return function()
        i += 1
        if i <= 3 then
            return i * 10
        end
        return nil
    end
end, 3)

print(stream:len()) -- 3
```

:::warning[Gotchas]

- `iterFn` must be a function. Another type raises `IterableDataset.new expects an iterator factory function`.
- A negative or non-number length raises `IterableDataset length must be >= 0`.
- `IterableDataset` has no `batchRows`. `DataLoader` does not accept it directly. Iterate with `:iter()` or collect rows with `:rows()`.

:::

### IterableDataset:iter()

**Use case:** Start a new walk through the stream.

`iter` calls the factory once and returns the iterator function. Each call starts a fresh walk. The iterator returns `nil` when the stream ends.

```text
IterableDataset:iter() -> () -> any?
```

```lua
local stream = LewaTorch.Data.IterableDataset.new(function()
    local i = 0
    return function()
        i += 1
        if i <= 3 then
            return i
        end
        return nil
    end
end, 3)

local total = 0
for value in stream:iter() do
    total += value
end
print(total) -- 6
```

:::tip[Tip]

- Call `:iter()` again to restart the stream. Each call asks the factory for a new iterator.

:::

:::warning[Gotcha]

- Invalid yield order or values are your responsibility. The dataset does not check sample types.

:::

### IterableDataset:len()

**Use case:** Read the declared number of samples.

`len` returns the `length` value passed to `IterableDataset.new`.

```text
IterableDataset:len() -> number
```

```lua
local stream = LewaTorch.Data.IterableDataset.new(function()
    return function()
        return nil
    end
end, 4)

print(stream:len()) -- 4
```

:::warning[Gotchas]

- If you did not pass `length`, `len` raises `IterableDataset has no length; pass one to IterableDataset.new`.
- `len` returns the stored number only. It does not count the items that the iterator yields.

:::

### IterableDataset:rows()

**Use case:** Collect every sample from the stream into a Lua array.

`rows` walks `:iter()` once, appends each yielded sample to an array, and returns the array.

```text
IterableDataset:rows() -> {any}
```

```lua
local stream = LewaTorch.Data.IterableDataset.new(function()
    local i = 0
    return function()
        i += 1
        if i <= 3 then
            return i
        end
        return nil
    end
end)
local rows = stream:rows()

print(#rows) -- 3
```

:::warning[Gotchas]

- `rows()` uses memory for every sample. Use it for small streams and tests. For large streams, loop over `:iter()`.
- Calling `rows()` twice walks the stream twice, because each call creates a new iterator.

:::

### Dataset.new()

**Use case:** Base class for custom datasets where each sample comes from Lua code instead of a tensor row.

`Dataset.new()` returns an empty table that uses the base `Dataset` methods. The table itself is callable, so `Dataset()` also makes an instance. To make a real dataset, create a subclass with `setmetatable`, set `Subclass.__index = Subclass`, and implement `len` and `getitem`.

```text
Dataset.new() -> Dataset
Dataset() -> Dataset?
```

```lua
local Dataset = LewaTorch.Data.Dataset
local ds = Dataset.new()
print(type(ds)) -- table

local ds2 = Dataset()
print(type(ds2)) -- table
```

:::warning[Gotcha]

- Setting `Subclass.__index = Subclass` is required. Without it, instances do not find the base methods or your methods.

:::

:::note[Notes]

- A dataset needs only `len` and `batchRows` to work with `DataLoader`. `getitem` is optional and is used only by the base `batchRows`.
- You do not need inheritance. Any table with `len` and `batchRows` is a valid dataset for `DataLoader`, `Subset`, and `ConcatDataset`.

:::

### Dataset:len()

**Use case:** Tell callers how many samples a custom dataset has.

`len` is a method you override in a subclass. It must return a whole row count. The base method raises an error so that a forgotten override fails clearly.

```text
Dataset:len() -> number
```

```lua
local Dataset = LewaTorch.Data.Dataset
local Counted = setmetatable({}, { __index = Dataset })
Counted.__index = Counted

function Counted.new(n)
    return setmetatable({ n = n }, Counted)
end

function Counted:len()
    return self.n
end

local ds = Counted.new(3)
print(ds:len()) -- 3
```

:::warning[Gotchas]

- Calling the base method directly raises `Dataset:len must be implemented by a subclass`.
- Keep the count stable after creation. `DataLoader` and `Subset` read it when you create them or start an epoch.

:::

### Dataset:getitem(index)

**Use case:** Build one sample at a 1-based row number.

`getitem` is a method you override in a subclass. It receives one row number and returns the sample for that row. The sample can be a tensor, a number, a table, or a record table with `inputs` and `targets` fields.

```text
Dataset:getitem(index: number) -> any
```

```lua
local Dataset = LewaTorch.Data.Dataset
local Counted = setmetatable({}, { __index = Dataset })
Counted.__index = Counted

function Counted.new(n)
    return setmetatable({ n = n }, Counted)
end

function Counted:getitem(index)
    return index * 10
end

local ds = Counted.new(3)
print(ds:getitem(2)) -- 20
```

:::warning[Gotchas]

- Calling the base method directly raises `Dataset:getitem must be implemented by a subclass`.
- Return the same shape and type for each row. Mixed shapes and types make `default_collate` raise.
- Returning `nil` makes the base `batchRows` raise `Dataset:getitem returned nil`.

:::

### Dataset:batchRows(pos)

**Use case:** Use the base class to turn `getitem` samples into a `DataBatch` automatically.

`batchRows` calls `:getitem(row)` for every number in `pos`, then passes the samples to `default_collate`. When the first sample is a record table with an `inputs` field (or its short name `input`), the method also reads the matching `targets` field (or `target`) and returns both. Other samples are collated into `inputs` only, with `targets = nil`.

```text
Dataset:batchRows(pos: {number}) -> DataBatch
```

```lua
local Dataset = LewaTorch.Data.Dataset
local Doubles = setmetatable({}, { __index = Dataset })
Doubles.__index = Doubles

function Doubles.new(n)
    return setmetatable({ n = n }, Doubles)
end

function Doubles:getitem(index)
    return LewaTorch.tensor({ index * 2 })
end

local ds = Doubles.new(3)
local batch = ds:batchRows({ 1, 3 })
print(table.concat(batch.inputs.shape, " "))      -- 2 1
print(table.concat(batch.inputs:to_table(), " ")) -- 2 6
```

:::warning[Gotchas]

- An empty or non-table `pos` raises `Dataset:batchRows needs a non-empty table of indices`.
- Every sample must be a table if the first sample is a record table. Otherwise the method raises `Dataset:batchRows: sample types differ`.
- Each sample must have the first sample's `inputs` field. A missing field raises `Dataset:batchRows: sample has no 'inputs' field` (with the field name you used).
- The base `batchRows` does not check that `pos` is within `len()`. Do that in your own subclass if needed.

:::

:::note[Note]

- The `inputs`/`input` field makes a record sample. Without it, all samples are collated into `inputs`.

:::

### random_split(dataset, lengths, seed?)

**Use case:** Split one dataset into random parts using exact row counts or fractions.

`lengths` is a non-empty table of non-negative numbers. The function returns an array of `Subset` objects that share the source dataset.

The table uses one of two modes:

- **Count mode:** every value is a whole number, and the values do not look like fractions. Each count is used exactly. The counts must add up to `dataset:len()`.
- **Fraction mode:** any value is not a whole number, or the total is `0` or `1` while the dataset has more than one row and the total is not equal to the dataset length. The values must add up to `1` within `1e-6`. Every part except the last gets `floor(length * n + 0.5)` rows. The last part gets the rest.

```text
random_split(dataset: Dataset, lengths: {number}, seed: number?) -> {Subset}
```

```lua
local full = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ 10, 20, 30, 40, 50 }))

local train, val = table.unpack(LewaTorch.Data.random_split(full, { 4, 1 }, 123))
print(train:len(), val:len()) -- 4 1

local a, b = table.unpack(LewaTorch.Data.random_split(full, { 0.8, 0.2 }, 123))
print(a:len(), b:len()) -- 4 1
```

:::tip[Tips]

- When you omit `seed`, the split uses `math.random(0, 2147483647)`. It changes on every call and follows `LewaTorch.seed` / `math.randomseed`. Pass a seed for repeatable splits.
- For fraction-only splits that do not need to sum to `1`, use [Subset.Split](#subsetsplitdataset-fracs-seed).

:::

:::warning[Gotchas]

- In count mode, wrong totals raise `random_split lengths sum to <passed>, dataset has <n>`.
- In fraction mode, wrong totals raise `fractional random_split lengths must sum to 1`.
- A whole-number table like `{ 1 }` on a dataset with more than one row is treated as a fraction and gives all rows to the single part.

:::

:::note[Note]

- A fractional part that rounds to `0` rows is allowed. Its subset has `len() == 0`.

:::

### default_collate(batch)

**Use case:** Stack a list of separate samples into one batch.

`batch` must be a non-empty array of samples. The result type follows the type of the first sample:

| First sample | Result |
| --- | --- |
| `Tensor` | A new tensor with shape `{n, ...}` and the same dtype. |
| Number | A `Float32` tensor with shape `{n}`. |
| Boolean | A `Bool` tensor with shape `{n}`. |
| String | A copied Lua array of strings. |
| Array-like table | Each index becomes a column, collated the same way. |
| Record table | Each key becomes a field, collated the same way. |

```text
default_collate(batch: {any}) -> any
```

```lua
local Data = LewaTorch.Data
local stacked = Data.default_collate({
    LewaTorch.tensor({ 1, 2 }),
    LewaTorch.tensor({ 3, 4 }),
})
print(table.concat(stacked.shape, " "))      -- 2 2
print(table.concat(stacked:to_table(), " ")) -- 1 2 3 4

local numbers = Data.default_collate({ 1, 2, 3 })
print(numbers.dtype) -- LewaTorch.DType.Float32
```

:::warning[Gotchas]

- An empty table raises `default_collate needs a non-empty table of samples`.
- Tensors must share one dtype and the same number of elements. A dtype mix raises `default_collate: mixed dtypes <a> and <b>; cast inputs to one dtype first`. A size mix raises `default_collate: tensor sizes differ`.
- The size check uses element count, not shape. The result shape comes from the first sample. Two samples with the same element count but different shapes are joined under the first sample's shape.
- Numbers always become `Float32`, not `Int64`. Make an integer tensor yourself when a loss or embedding needs whole-number ids.
- Mixed sample types raise `default_collate: mixed sample types` when the first sample is a table.
- Every sample must have every key. Missing fields raise `default_collate: sample <i> is missing key '<key>' (ragged sample tables are not supported)`. Array-like tables use the message `default_collate: sample <i> is missing index/key <key> (ragged sample tables are not supported)`.

:::

## DataLoader

### DataLoader.new(dataset, batch_size?, opts?)

**Use case:** Walk a dataset in batches, one epoch at a time.

`dataset` must have `len` and `batchRows`. `batch_size` is the number of rows per batch and must be a positive whole number. You can omit `batch_size` when `opts.batch_sampler` is set, because the batch sampler decides the batch row lists.

`opts` takes these fields:

| Field | Type | Default | Effect |
| --- | --- | --- | --- |
| `shuffle` | `boolean?` | `true` | Shuffle row order on each epoch. |
| `drop_last` | `boolean?` | `false` | Drop the final partial batch. |
| `seed` | `number?` | `0` | Base seed. Epoch `e` uses `seed + e`. |
| `collate_fn` | `((DataBatch) -> DataBatch)?` | `nil` | Runs on each finished batch. It can cast inputs or add fields. |
| `batch_sampler` | `BatchSampler?` | `nil` | An object with `:iter()` that yields lists of row numbers. It replaces `batch_size`, `shuffle`, and `drop_last`. |
| `num_workers` | `number?` | `0` | Only `0` is allowed. Luau has no worker processes. |
| `pin_memory` | `boolean?` | `false` | Stored as a flag only. All tensors live in the same CPU memory. |

```text
DataLoader.new(dataset: Dataset, batch_size: number?, opts: DataLoaderOptions?) -> DataLoader
```

```lua
local Data = LewaTorch.Data
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } })
local dataset = Data.TensorDataset.new(inputs)
local loader = Data.DataLoader.new(dataset, 2, { shuffle = false })

print(loader:num_batches()) -- 3
```

:::tip[Tip]

- `shuffle` defaults to `true`. Pass `shuffle = false` when you want the natural row order.

:::

:::warning[Gotchas]

- A missing dataset method raises `DataLoader needs a dataset with len` or `DataLoader needs a dataset with batchRows`.
- A bad batch size raises `DataLoader batch_size must be a positive integer`.
- `num_workers` other than `0` raises `DataLoader num_workers > 0 is not supported in Luau; use 0`.
- A non-function `collate_fn` raises `DataLoader collate_fn must be a function, got <type>`. A non-boolean `pin_memory` raises `DataLoader pin_memory must be a boolean, got <type>`.
- A bad `batch_sampler` raises `DataLoader batch_sampler must be an object with iter() and len()`.
- `pin_memory` and `num_workers` exist so training code can share option tables with other libraries. They do not change memory or threading here.

:::

To post-process each batch, pass `collate_fn`. It receives the finished `DataBatch` from the dataset:

```lua
local Data = LewaTorch.Data
local dataset = Data.TensorDataset.new(LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }))
local loader = Data.DataLoader.new(dataset, 2, {
    shuffle = false,
    collate_fn = function(batch)
        batch.rowCount = batch.inputs.shape[1]
        return batch
    end,
})
local batch = loader:batches()()
print(batch.rowCount) -- 2
```

:::warning[Gotchas]

- `collate_fn` runs after `dataset:batchRows`. It works on the whole batch, not on one sample. Use a custom dataset with `default_collate` for per-sample work.
- `collate_fn` must return a batch table with an `inputs` field.

:::

### DataLoader:num_batches()

**Use case:** Learn how many batches one epoch will yield, without starting an epoch.

With a normal batch size, the count is `math.floor(n / batch_size)` plus one when `drop_last` is `false` and rows remain. An empty dataset gives `0`. With a `batch_sampler`, `num_batches` returns `batch_sampler:len()` when that method exists, or `-1` when the count is unknown.

```text
DataLoader:num_batches() -> number
```

```lua
local Data = LewaTorch.Data
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } })
local dataset = Data.TensorDataset.new(inputs)
local keep = Data.DataLoader.new(dataset, 2, { shuffle = false })
local drop = Data.DataLoader.new(dataset, 2, { shuffle = false, drop_last = true })

print(keep:num_batches(), drop:num_batches()) -- 3 2
```

:::note[Notes]

- With 5 rows and batch size `2`, `drop_last = false` gives batches of `2, 2, 1`, so the count is `3`.
- `num_batches` needs no epoch state. You can call it before the first `batches()` call.

:::

### DataLoader:batches()

**Use case:** Start a new epoch and get an iterator that yields one batch at a time.

Each call to `batches()` advances the loader's epoch counter and returns an iterator function. The iterator returns a `DataBatch` for each step and `nil` at the end. With `shuffle = true`, the loader makes a random row order from `seed + epoch`, so epochs differ but reruns repeat. With `shuffle = false` and a dataset of one row, the order stays `{ 1 }`.

```text
DataLoader:batches() -> () -> DataBatch?
```

```lua
local Data = LewaTorch.Data
local dataset = Data.TensorDataset.new(LewaTorch.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 } }))
local loader = Data.DataLoader.new(dataset, 2, { shuffle = false })
local batch = loader:batches()()

print(table.concat(batch.inputs.shape, " "))      -- 2 2
print(table.concat(batch.inputs:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tips]

- Reuse one loader for several epochs. Calling `batches()` again starts the next epoch with seed `seed + epoch`.
- The iterator is a function. Call `local batch = loader:batches()()` to take one batch, or use it in `for batch in loader:batches() do`.

:::

:::warning[Gotcha]

- With `batch_sampler`, the loader calls `batch_sampler:iter()` and does not add an epoch number. A yielded empty or non-table batch raises `DataLoader batch_sampler yielded an empty or non-table batch`.

:::

:::note[Notes]

- Creating a new loader resets the epoch counter to `0`.
- With `drop_last = true`, the final short batch is skipped.

:::

### DataLoader:collate(batch)

**Use case:** Apply the loader's `collate_fn` to a batch yourself.

`collate` returns `collate_fn(batch)` when the loader has one. Otherwise it returns the batch unchanged. The loader calls this method internally for each batch.

```text
DataLoader:collate(batch: DataBatch) -> DataBatch
```

```lua
local Data = LewaTorch.Data
local dataset = Data.TensorDataset.new(LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }))
local loader = Data.DataLoader.new(dataset, 2, {
    shuffle = false,
    collate_fn = function(batch)
        batch.rowCount = batch.inputs.shape[1]
        return batch
    end,
})
local out = loader:collate({ inputs = LewaTorch.tensor({ { 5, 6 } }) })

print(out.rowCount) -- 1
```

:::warning[Gotcha]

- Call `collate` only when you have a `DataBatch` table. Passing another type reaches your `collate_fn` unchanged.

:::

## Samplers

### Sampler.new(data_source)

**Use case:** Base class that stores where a sampler's row count comes from.

`data_source` is either a row count number or a dataset with `len`. The base `Sampler` only provides `len`. Subclasses implement `iter`. All built-in samplers return row numbers, not samples.

```text
Sampler.new(data_source: number | Dataset) -> Sampler
```

```lua
local sampler = LewaTorch.Data.Sampler.new(4)
print(sampler:len()) -- 4
```

:::warning[Gotcha]

- A source that is not a number and has no `len` method fails when you call `len` or construct a subclass that reads it.

:::

:::note[Note]

- Subclasses such as `SequentialSampler` and `RandomSampler` are callable through their own constructors.

:::

### Sampler:len()

**Use case:** Read how many row numbers a sampler will yield.

For a number source, `len` returns that number. For a dataset source, it returns `dataset:len()`.

```text
Sampler:len() -> number
```

```lua
local data = LewaTorch.Data.TensorDataset.new(LewaTorch.tensor({ 10, 20, 30 }))
local sampler = LewaTorch.Data.Sampler.new(data)

print(sampler:len()) -- 3
```

:::warning[Gotcha]

- A bad source raises `sampler needs a dataset with len or a number`.

:::

### Sampler:iter()

**Use case:** Understand the method that every sampler subclass must provide.

The base method raises an error. A subclass must return an iterator function that yields row numbers and then `nil`.

```text
Sampler:iter() -> () -> number?
```

```lua
local sampler = LewaTorch.Data.Sampler.new(4)
local ok, err = pcall(function()
    for _ in sampler:iter() do end
end)

print(ok) -- false
print(string.find(err, "Sampler:iter must be implemented by a subclass", 1, true) ~= nil) -- true
```

:::note[Note]

- The exact base message is `Sampler:iter must be implemented by a subclass`.

:::

### SequentialSampler.new(data_source)

**Use case:** Visit rows in their natural order, `1` to `n`.

This sampler yields `1, 2, ..., n`. Use it when you need a sampler object for `BatchSampler`. A `DataLoader` with `shuffle = false` already visits rows in order without a sampler.

```text
SequentialSampler.new(data_source: number | Dataset) -> SequentialSampler
```

```lua
local sampler = LewaTorch.Data.SequentialSampler.new(3)
print(sampler:len()) -- 3
```

### SequentialSampler:len()

**Use case:** Count how many row numbers this sampler yields.

`len` returns the source length.

```text
SequentialSampler:len() -> number
```

```lua
local sampler = LewaTorch.Data.SequentialSampler.new(3)
print(sampler:len()) -- 3
```

### SequentialSampler:iter()

**Use case:** Walk the row numbers in order.

`iter` returns a new iterator that yields `1`, `2`, and so on up to `len()`, then `nil`. Each call starts again at `1`.

```text
SequentialSampler:iter() -> () -> number?
```

```lua
local sampler = LewaTorch.Data.SequentialSampler.new(3)
local out = {}
for index in sampler:iter() do
    table.insert(out, index)
end

print(table.concat(out, " ")) -- 1 2 3
```

### SequentialSampler:indices()

**Use case:** Get the whole row order as a Lua array in one call.

`indices` builds and returns `{ 1, 2, ..., len() }`.

```text
SequentialSampler:indices() -> {number}
```

```lua
local sampler = LewaTorch.Data.SequentialSampler.new(3)
print(table.concat(sampler:indices(), " ")) -- 1 2 3
```

### RandomSampler.new(data_source, replacement?, num_samples?, seed?)

**Use case:** Visit rows in a random order, with or without repeats.

Without replacement, the sampler shuffles all `n` rows with a local random generator and takes the first `num_samples` numbers. `num_samples` defaults to the dataset length and cannot exceed it. With replacement, each draw picks a random row from `1` to `n`, so rows can repeat. `replacement` defaults to `false`. `seed` defaults to `0`.

```text
RandomSampler.new(data_source: number | Dataset, replacement: boolean?, num_samples: number?, seed: number?) -> RandomSampler
```

```lua
local sampler = LewaTorch.Data.RandomSampler.new(5, false, nil, 11)
print(sampler:len()) -- 5
```

:::warning[Gotchas]

- `replacement` must be a boolean when given. A wrong type raises `RandomSampler replacement must be a boolean, got <type>`.
- `seed` must be a finite number. A bad value raises `RandomSampler seed must be a finite number, got <value>`.
- `num_samples` must be a non-negative whole number. A bad value raises `RandomSampler num_samples must be a non-negative integer, got <value>`.
- Without replacement, too many samples raise `RandomSampler: num_samples cannot exceed dataset size without replacement`.
- Each `iter()` call starts from the same seed, so it repeats the same row order. Change the seed or make a new sampler for a new order.

:::

:::note[Note]

- `num_samples = 0` is allowed. The iterator then yields nothing.

:::

### RandomSampler:len()

**Use case:** Count how many row numbers one pass yields.

`len` returns `num_samples`, not the dataset length.

```text
RandomSampler:len() -> number
```

```lua
local sampler = LewaTorch.Data.RandomSampler.new(5, true, 8, 1)
print(sampler:len()) -- 8
```

### RandomSampler:iter()

**Use case:** Draw the row numbers for one pass.

`iter` creates a local random generator from `seed` and returns an iterator. Without replacement, the order is a shuffled prefix of the dataset rows. With replacement, rows may repeat and some rows may not appear.

```text
RandomSampler:iter() -> () -> number?
```

```lua
local sampler = LewaTorch.Data.RandomSampler.new(5, false, nil, 11)
local seen = 0
for _ in sampler:iter() do
    seen += 1
end

print(seen) -- 5
```

:::warning[Gotcha]

- The same sampler repeats its order on every `iter()` call because the seed is fixed.

:::

:::note[Notes]

- Without replacement, every drawn row is different and no row appears twice.
- With replacement, the same row can appear several times in one pass.

:::

### RandomSampler:indices()

**Use case:** Get one pass of random row numbers as a Lua array.

`indices` collects `:iter()` into an array and returns it.

```text
RandomSampler:indices() -> {number}
```

```lua
local sampler = LewaTorch.Data.RandomSampler.new(5, false, nil, 11)
local order = sampler:indices()

print(#order) -- 5
```

### SubsetRandomSampler.new(indices, opts?)

**Use case:** Shuffle a fixed list of row numbers while leaving the rest of the dataset alone.

`indices` must be a non-empty table of positive whole numbers. The sampler stores a copy of that list. `opts` is a seed number, or a table with a `seed` field. The default seed is `0`. The sampler is callable too, so `SubsetRandomSampler(indices, opts)` works. The sampler does not check the indices against a dataset length.

```text
SubsetRandomSampler.new(indices: {number}, opts: number | { seed: number? }?) -> SubsetRandomSampler
```

```lua
local sampler = LewaTorch.Data.SubsetRandomSampler.new({ 2, 5, 7 }, { seed = 4 })
print(sampler:len()) -- 3
```

:::warning[Gotchas]

- An empty list raises `SubsetRandomSampler needs a non-empty table of indices`.
- A zero, negative, or non-number index raises `SubsetRandomSampler indices must be positive whole numbers`.
- A bad `opts` type raises `SubsetRandomSampler opts must be a seed number or a table with .seed`.
- Each `iter()` call repeats the same order because the seed is fixed. Make a new sampler with a new seed for a new order.

:::

### SubsetRandomSampler:len()

**Use case:** Count how many indices the sampler yields.

`len` returns the number of entries in `indices`.

```text
SubsetRandomSampler:len() -> number
```

```lua
local sampler = LewaTorch.Data.SubsetRandomSampler.new({ 2, 5, 7 }, { seed = 4 })
print(sampler:len()) -- 3
```

### SubsetRandomSampler:iter()

**Use case:** Walk the stored indices in random order.

`iter` shuffles positions `1..#indices` with a local random generator from the seed, then returns the stored indices in that order.

```text
SubsetRandomSampler:iter() -> () -> number?
```

```lua
local sampler = LewaTorch.Data.SubsetRandomSampler.new({ 2, 5, 7 }, { seed = 4 })
local count = 0
for index in sampler:iter() do
    count += 1
end

print(count) -- 3
```

### SubsetRandomSampler:indices()

**Use case:** Get one shuffled pass of the stored indices as an array.

`indices` collects `:iter()` into an array.

```text
SubsetRandomSampler:indices() -> {number}
```

```lua
local sampler = LewaTorch.Data.SubsetRandomSampler.new({ 2, 5, 7 }, 4)
print(#sampler:indices()) -- 3
```

### WeightedRandomSampler.new(weights, num_samples, replacement?, seed?)

**Use case:** Pick row numbers with different probabilities, for example to show rare classes more often.

`weights` is a tensor or a table of numbers. Row `i` has weight `weights[i]`. A bigger weight makes that row more likely. Every weight must be finite and `>= 0`, and the total must be greater than `0`. A zero weight is never chosen. `num_samples` is the number of row numbers to draw and must be a positive whole number. `replacement` defaults to `false`. `seed` defaults to `0`.

Without replacement, the sampler removes a row from the pool after it is drawn. Then `num_samples` cannot exceed the number of positive weights. With replacement, a row can appear more than once.

```text
WeightedRandomSampler.new(weights: Tensor | {number}, num_samples: number, replacement: boolean?, seed: number?) -> WeightedRandomSampler
```

```lua
local sampler = LewaTorch.Data.WeightedRandomSampler.new({ 0.9, 0.1, 0 }, 6, true, 3)
print(sampler:len()) -- 6
```

:::warning[Gotchas]

- Wrong weights raise `WeightedRandomSampler weights must be a Tensor or a table of numbers`, `WeightedRandomSampler weights must be numbers`, `WeightedRandomSampler needs at least one weight`, `WeightedRandomSampler weights must be finite and >= 0`, or `WeightedRandomSampler weight sum must be > 0`.
- A bad `num_samples` raises `WeightedRandomSampler num_samples must be a positive integer`.
- Without replacement, too many samples raise `WeightedRandomSampler num_samples cannot exceed the number of positive weights without replacement`.
- Each `iter()` call repeats the same draws because the seed is fixed. Use a new seed for new draws.

:::

:::note[Note]

- The sampler is callable too: `WeightedRandomSampler(weights, num_samples, replacement, seed)`.

:::

### WeightedRandomSampler:len()

**Use case:** Count how many row numbers the sampler draws.

`len` returns `num_samples`.

```text
WeightedRandomSampler:len() -> number
```

```lua
local sampler = LewaTorch.Data.WeightedRandomSampler.new({ 0.9, 0.1, 0 }, 6, true, 3)
print(sampler:len()) -- 6
```

### WeightedRandomSampler:iter()

**Use case:** Draw the weighted row numbers for one pass.

`iter` creates a local random generator from the seed and returns an iterator. With replacement, each draw samples a row by weight from the full list. Without replacement, the chosen row's weight is set to `0` and removed from the total before the next draw.

```text
WeightedRandomSampler:iter() -> () -> number?
```

```lua
local sampler = LewaTorch.Data.WeightedRandomSampler.new({ 0.9, 0.1 }, 4, true, 3)
local count = 0
for _ in sampler:iter() do
    count += 1
end

print(count) -- 4
```

:::warning[Gotcha]

- The same sampler repeats the same draws on every `iter()` call.

:::

:::note[Notes]

- Without replacement, each positive-weight row appears at most once.
- A zero-weight row is never returned.

:::

### WeightedRandomSampler:indices()

**Use case:** Get one weighted draw as a Lua array.

`indices` collects `:iter()` into an array.

```text
WeightedRandomSampler:indices() -> {number}
```

```lua
local sampler = LewaTorch.Data.WeightedRandomSampler.new({ 0.9, 0.1 }, 4, true, 3)
print(#sampler:indices()) -- 4
```

### BatchSampler.new(sampler, batch_size, drop_last?)

**Use case:** Group a sampler's row numbers into lists that form batches.

`sampler` must have an `iter` method. `batch_size` must be a positive whole number. `drop_last` defaults to `false`. Each yielded list holds at most `batch_size` row numbers. With `drop_last = true`, the final short list is not yielded.

```text
BatchSampler.new(sampler: Sampler, batch_size: number, drop_last: boolean?) -> BatchSampler
```

```lua
local sampler = LewaTorch.Data.SequentialSampler.new(5)
local batcher = LewaTorch.Data.BatchSampler.new(sampler, 2, false)

print(batcher:len()) -- 3
```

:::warning[Gotchas]

- A sampler without `iter` raises `BatchSampler needs a sampler with iter`.
- A bad size raises `BatchSampler batch_size must be a positive integer, got <value>`.
- A non-boolean `drop_last` raises `BatchSampler drop_last must be a boolean, got <type>`.

:::

:::note[Note]

- `BatchSampler` does not call `sampler:len()` until you call its own `:len()`.

:::

### BatchSampler:len()

**Use case:** Count how many batch lists one pass yields.

Without `drop_last`, `len` is `(n + batch_size - 1) // batch_size`, where `n = sampler:len()`. With `drop_last`, it is `n // batch_size`.

```text
BatchSampler:len() -> number
```

```lua
local sampler = LewaTorch.Data.SequentialSampler.new(5)
local keep = LewaTorch.Data.BatchSampler.new(sampler, 2, false)
local drop = LewaTorch.Data.BatchSampler.new(sampler, 2, true)

print(keep:len(), drop:len()) -- 3 2
```

### BatchSampler:iter()

**Use case:** Walk batches as tables of row numbers.

`iter` calls `sampler:iter()` once and groups the row numbers into tables of size `batch_size`. It returns an iterator function. Each call to `:iter()` starts a fresh pass over the sampler.

```text
BatchSampler:iter() -> () -> {number}?
```

```lua
local sampler = LewaTorch.Data.SequentialSampler.new(5)
local batcher = LewaTorch.Data.BatchSampler.new(sampler, 2, false)
local out = {}
for batch in batcher:iter() do
    table.insert(out, table.concat(batch, " "))
end

print(table.concat(out, " | ")) -- 1 2 | 3 4 | 5
```

:::warning[Gotcha]

- With a `RandomSampler`, every `:iter()` call gives the same order unless you make a new sampler with a new seed.

:::

:::note[Note]

- With `drop_last = true`, a final short batch ends the iterator and is not returned.

:::

## Synthetic datasets

All three synthetic factories return a `TensorDataset`. They use a local random generator seeded by their `seed` argument (default `0`), so the global seed does not change their rows. The same seed and arguments give the same tensors. Large factories call `task.wait()` after every 65536 rows when they run on a yieldable thread.

### Synthetic.Blobs(n, dim?, classes?, std?, seed?)

**Use case:** Make a small classification dataset where each class sits around its own random center.

The function draws `classes` random centers. It then makes `n` points: each point gets a random class label and a position near that class center, with spread `std`. Labels are whole numbers from `1` to `classes`. `inputs` has shape `{n, dim}` and dtype `Float32`. `targets` has shape `{n}` and dtype `Int64`.

| Argument | Default | Rule |
| --- | --- | --- |
| `n` | required | Positive whole number of rows. |
| `dim` | `2` | Positive whole number of input features. |
| `classes` | `2` | Positive whole number of classes. |
| `std` | `0.5` | Positive number: spread around each center. |
| `seed` | `0` | Seed for the local random generator. |

```text
Synthetic.Blobs(n: number, dim: number?, classes: number?, std: number?, seed: number?) -> TensorDataset
```

```lua
local data = LewaTorch.Data.Synthetic.Blobs(12, 2, 2, 0.5, 7)
local batch = data:batchRows({ 1, 2 })

print(table.concat(batch.inputs.shape, " "))  -- 2 2
print(table.concat(batch.targets.shape, " ")) -- 2
print(batch.inputs.dtype, batch.targets.dtype) -- LewaTorch.DType.Float32 LewaTorch.DType.Int64
```

:::warning[Gotchas]

- A bad argument raises `Synthetic.Blobs n must be a positive integer`, `Synthetic.Blobs dim must be a positive integer`, `Synthetic.Blobs classes must be a positive integer`, or `Synthetic.Blobs std must be positive`.
- Class `1` is a valid target, not zero.

:::

:::note[Note]

- Centers are drawn with normal noise scaled by `3`. Values are not scaled to a fixed range.

:::

### Synthetic.NextToken(n, vocab, seqLen, seed?)

**Use case:** Make token sequences for next-token prediction (language modeling).

Each row is a random sequence of token ids from `1` to `vocab`, with length `seqLen`. The target at position `t` is the token at position `t + 1`. The last target is the first token of the row, so every position has a target. `inputs` has shape `{n, seqLen}` and dtype `Float32`. `targets` has shape `{n, seqLen}` and dtype `Int64`.

```text
Synthetic.NextToken(n: number, vocab: number, seqLen: number, seed: number?) -> TensorDataset
```

```lua
local data = LewaTorch.Data.Synthetic.NextToken(4, 16, 6, 1)
local batch = data:batchRows({ 1, 2 })

print(table.concat(batch.inputs.shape, " "))  -- 2 6
print(table.concat(batch.targets.shape, " ")) -- 2 6
print(batch.inputs.dtype, batch.targets.dtype) -- LewaTorch.DType.Float32 LewaTorch.DType.Int64
```

:::warning[Gotcha]

- A bad argument raises `Synthetic.NextToken n must be a positive integer`, `Synthetic.NextToken vocab must be a positive integer`, or `Synthetic.NextToken seqLen must be a positive integer`.

:::

:::note[Notes]

- Inputs are `Float32` on purpose, because `Embedding` reads token ids from float cells. Targets are `Int64` for `cross_entropy` and similar losses.
- There is no padding. Every position has a target.

:::

### Synthetic.QuadImages(n, imgSize?, seed?)

**Use case:** Make simple one-channel images with a bright block in one quadrant.

Each row is an image of shape `{1, imgSize, imgSize}` with values that include random noise in `[0, 0.4)`. A small block of size `max(1, imgSize // 4)` in one quadrant is made brighter by adding `1`. Labels `1` to `4` mark the quadrant: `1` is top-left, `2` is top-right, `3` is bottom-left, and `4` is bottom-right. `inputs` has shape `{n, 1, imgSize, imgSize}` and dtype `Float32`. `targets` has shape `{n}` and dtype `Int64`.

| Argument | Default | Rule |
| --- | --- | --- |
| `n` | required | Positive whole number of images. |
| `imgSize` | `8` | Whole number at least `4`. Height and width. |
| `seed` | `0` | Seed for the local random generator. |

```text
Synthetic.QuadImages(n: number, imgSize: number?, seed: number?) -> TensorDataset
```

```lua
local data = LewaTorch.Data.Synthetic.QuadImages(4, 8, 2)
local batch = data:batchRows({ 1 })

print(table.concat(batch.inputs.shape, " "))  -- 1 1 8 8
print(table.concat(batch.targets.shape, " ")) -- 1
print(batch.inputs.dtype, batch.targets.dtype) -- LewaTorch.DType.Float32 LewaTorch.DType.Int64
```

:::warning[Gotcha]

- A bad `n` raises `Synthetic.QuadImages n must be a positive integer`. A bad size raises `Synthetic.QuadImages imgSize must be an integer >= 4`.

:::

:::note[Notes]

- Background pixels are not zero. They are noise in `[0, 0.4)`. Bright pixels are in `[1, 1.4)`.
- The quadrant block starts at row `1` or at row `imgSize // 2 + 1`. The same rule applies to columns.

:::

## Combine the methods

These recipes mix several classes. Each one starts from the same `require` line as the rest of the page.

### Recipe: split a dataset and count batches

```lua
local Data = LewaTorch.Data
local full = Data.TensorDataset.new(
    LewaTorch.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } }),
    LewaTorch.tensor({ 1, 2, 1, 2, 1 })
)
local train, val = table.unpack(Data.random_split(full, { 4, 1 }, 42))
print(train:len(), val:len()) -- 4 1

local loader = Data.DataLoader.new(train, 2, { shuffle = false })
local seen = 0
for batch in loader:batches() do
    seen += 1
end
print(seen) -- 2
```

### Recipe: pad variable-length rows in a custom dataset

`default_collate` cannot stack tensors with different shapes. Put the padding in your own `batchRows`. `DataLoader` then sees equal-shape rows.

```lua
local Data = LewaTorch.Data
local SequenceDataset = setmetatable({}, { __index = Data.Dataset })
SequenceDataset.__index = SequenceDataset

function SequenceDataset.new(rows)
    return setmetatable({ rows = rows }, SequenceDataset)
end

function SequenceDataset:len()
    return #self.rows
end

function SequenceDataset:batchRows(pos)
    local maxLen = 0
    for _, p in ipairs(pos) do
        maxLen = math.max(maxLen, self.rows[p].shape[1])
    end
    local padded = {}
    for i, p in ipairs(pos) do
        local row = self.rows[p]
        local buf = LewaTorch.zeros({ maxLen }, false, row.dtype)
        buf:narrow(1, 1, row.shape[1]):copy_(row)
        padded[i] = buf
    end
    return { inputs = Data.default_collate(padded) }
end

local ds = SequenceDataset.new({
    LewaTorch.tensor({ 1, 2 }),
    LewaTorch.tensor({ 3 }),
})
local loader = Data.DataLoader.new(ds, 2, { shuffle = false })
local batch = loader:batches()()
print(table.concat(batch.inputs.shape, " ")) -- 2 2
```

### Recipe: weighted sampling with a batch sampler

```lua
local Data = LewaTorch.Data
local dataset = Data.TensorDataset.new(LewaTorch.tensor({ 10, 20, 30, 40 }))
local sampler = Data.WeightedRandomSampler.new({ 0.7, 0.1, 0.1, 0.1 }, 4, true, 3)
local batcher = Data.BatchSampler.new(sampler, 2, true)
local loader = Data.DataLoader.new(dataset, nil, { batch_sampler = batcher })

print(loader:num_batches()) -- 2
for batch in loader:batches() do
    print(table.concat(batch.inputs.shape, " ")) -- 2
end
```

### Recipe: train on synthetic blobs

```lua
local Data = LewaTorch.Data
LewaTorch.seed(42)

local dataset = Data.Synthetic.Blobs(16, 2, 2, 0.5, 1)
local loader = Data.DataLoader.new(dataset, 4, { shuffle = true, seed = 5 })
local model = LewaTorch.Modules.Linear.new(2, 2)
local optimizer = LewaTorch.NN.Optimizers.Adam(model:parameters(), { lr = 0.05 })

for epoch = 1, 2 do
    local total, count = 0, 0
    for batch in loader:batches() do
        optimizer:zero_grad()
        local loss = LewaTorch.NN.Losses.cross_entropy(model(batch.inputs), batch.targets)
        loss:backward()
        optimizer:step()
        total += loss:item()
        count += 1
    end
    print(string.format("epoch %d mean loss %.4f", epoch, total / count))
end
```

`Blobs` inputs have shape `{16, 2}` and targets have shape `{16}`. `Linear(2, 2)` makes logits of shape `{16, 2}`. `cross_entropy` matches that pair.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `DataLoader needs a dataset with len` or `DataLoader needs a dataset with batchRows` | The object is missing a dataset method. | Use `TensorDataset`, `Subset`, or add both methods to your class. |
| `TensorDataset row out of range` or `Subset index out of range` | A row number is `0` or too large. | Use row numbers from `1` to `len()`. |
| Batches come out in a different order than expected | `DataLoader` shuffles by default (`shuffle = true`). | Pass `shuffle = false`. |
| Every epoch uses the same order with a custom batch sampler | `RandomSampler`, `SubsetRandomSampler`, and `WeightedRandomSampler` repeat their seed on every `iter()` call. | Make a new sampler with a new seed per epoch, or let `DataLoader` shuffle without a custom sampler. |
| `random_split` gives a different split on each call | No `seed` was passed, so it draws from the global `math.random` stream. | Pass a seed, or set one with `LewaTorch.seed`. |
| `random_split lengths sum to ...` | Whole-number counts do not cover the dataset. | Make counts add up to `len()`, or pass fractions that add up to `1`. |
| `ConcatDataset` batch rows are not in the order you asked for | Rows are grouped by source dataset. | Reorder after batching, or use a custom dataset. |
| `ConcatDataset: mixed batches with and without targets` | The first dataset in the batch has targets and a later one does not. | Give every joined dataset targets, or give none of them targets. |
| `default_collate: mixed dtypes` or `default_collate: tensor sizes differ` | Samples do not share one dtype and one element count. | Cast and reshape samples to match in your dataset. |
| `targets` are `Float32` when a loss needs class ids | `default_collate` turns plain Lua numbers into `Float32`. | Return `LewaTorch.tensor({ id }, nil, nil, LewaTorch.Enums.DType.Int64)` samples instead. |
| `DataLoader` rejects an `IterableDataset` | `IterableDataset` has no `batchRows`. | Iterate it yourself, or wrap it in a custom `Dataset`. |
| `DataLoader num_workers > 0 is not supported` | Luau has no worker processes. | Use `num_workers = 0` or leave it out. |
| A dataset subclass method is missing | The subclass has no `__index` set to itself. | Add `Subclass.__index = Subclass`. |

## Next steps

- [Getting Started](./getting-started.md): install LewaTorch and run a first training step.
- [Models](./models.md): train a built-in model on these batches.
- [Optimizers and Schedulers](./optimizers.md): update parameters from each batch loss.
- [Neural Network Functions](./nn.md): use losses and metrics on batch outputs.
- [Reference](./reference.md): `DataLoaderOptions` and the full data API index.
