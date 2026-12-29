---
description: "Learn LewaTorch from zero: what tensors and machine-learning words mean, install the library, and run your first tensor, gradient, training loop, data loader, and save steps."
---

# Getting Started

LewaTorch is a library for Roblox Luau. It stores numbers in **tensors** and does math on them. It also builds and trains neural networks in Luau code.

You do not need to know tensors, machine learning, PyTorch, or NumPy to read this guide. Every new word is explained in plain words first.

This guide installs the library and walks through the first steps. Each section explains one idea and shows how to use it.

Version: `6.0.0` (`LewaTorch.Version`).

## New to tensors and machine learning?

### What is a tensor?

A **tensor** is a grid of numbers. It is like a spreadsheet.

- One number can be stored in a tensor. `LewaTorch.tensor(5)` has shape `{ 1 }`.
- A list of numbers is a tensor with one dimension. `LewaTorch.tensor({ 1, 2, 3 })` has shape `{ 3 }`.
- A table of rows is a tensor with two dimensions. `LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })` has shape `{ 2, 2 }`: two rows and two columns.

The **shape** is a list that says how many positions each dimension has. The number of dimensions is the **rank** (also called `ndim`). A tensor can have any rank.

Most tensor math works on every number in the grid at the same time. That is why a tensor is useful. Instead of a loop over many numbers, you write one call.

:::warning[Positions start at 1]

LewaTorch counts positions from `1`, not from `0`. The first row is row `1`. The first column is column `1`. Index `0` is not valid.

:::

### What is machine learning?

A **model** is a Lua function that turns an input (such as a row of numbers) into a **prediction** (such as a number or a class). The model has **parameters**: numbers inside it that change how it behaves. At the start, parameters are random, so predictions are wrong.

Training repeats these steps:

1. Give the model some inputs. It makes predictions.
2. Compare the predictions with the correct **targets** using a **loss**. The loss is one number: smaller means the predictions are closer to the targets.
3. Compute **gradients** with `backward()`. A gradient tells you how much the loss changes when a parameter moves a little, and in which direction.
4. Update the parameters a little with an **optimizer** to make the loss smaller.

After many rounds, the parameters give better predictions.

### The words you will see on every page

| Word | Plain meaning |
| --- | --- |
| Tensor | A grid of numbers with a shape. |
| Shape | How many positions each dimension has. Shape `{ 2, 3 }` is 2 rows with 3 columns each. |
| Dtype | The kind of number in each cell, such as `Float32` (decimal), `Int64` (whole number), or `Bool` (true or false). |
| Parameter | A number inside a model that training changes. |
| Layer or module | A reusable box of math with parameters. `Linear` is a box that multiplies inputs by weights. |
| Loss | One number that says how wrong the predictions are. Training tries to make it small. |
| Gradient | A number that says how much one parameter affects the loss. It points the way to move the parameter. |
| Optimizer | The object that moves parameters after a backward pass. Examples: `SGD`, `Adam`, `AdamW`. |
| Scheduler | An object that changes the optimizer's **learning rate** (its step size) during training. |
| Dataset | The full collection of examples and their correct answers. |
| Batch | A small group of examples that the model processes together. |
| Epoch | One complete pass over the dataset. |

## What each part of LewaTorch does

| Part | Use it for |
| --- | --- |
| Tensors | Store typed numbers and run math on them. |
| Autograd | Record operations and compute gradients for training. |
| `NN` | Activations, normalization, losses, functional operations, metrics, image resize, initializers, and checkpointing. |
| `Modules` | Stateful layers and model blocks with parameters, buffers, modes, and hooks. |
| `NN.Optimizers` | Update parameters from gradients and schedule learning rates. |
| `Data` | Address rows, build batches, shuffle data, and create toy datasets. |
| `Models` | Byte tokenizer, language models, vision models, size presets, and pretrained packs. |
| `IO` | Save and load values, build GGUF files, and convert tensors to and from buffers. |
| `Flow` | Build tensors whose elements are your own type, such as complex numbers or vectors. |
| `Utils`, `Diagnostics`, `debug` | Benchmark, test, watch training values, and manage caches. |
| `Graph`, `RegisterKernel` | Cache replayable graphs and add custom number-level kernels. |

## Requirements

- A Roblox place with Luau enabled. LewaTorch runs in Studio, in live servers, and in local Luau test harnesses that support Roblox instances.
- A `ModuleScript` tree that keeps the file layout described below. LewaTorch modules import their siblings with relative paths such as `script.Parent` and `script.init`.
- No third-party packages. The library uses its own tensor storage, kernels, RNG, `Flux.Promise`, and the Luau standard library.
- Tensors live on CPU. `Enums.Device` contains `CPU`, `Auto`, `CUDA`, and `GPU`, but tensor computation runs in Luau on CPU.

## Install in Roblox Studio

LewaTorch is a tree of `ModuleScript` instances. Build it under `Workspace.LewaTorch` and keep the same names and parent-child relations as the source files.

1. Create a `ModuleScript` called `LewaTorch` at `Workspace.LewaTorch`. Put the contents of `LewaTorch.luau` in its `Source`.
2. Add the root `init.luau` file as a child `ModuleScript` called `init` under `Workspace.LewaTorch`.
3. Add the rest of the source tree under the root. Follow the mapping rule below for every file and folder.
4. Require the root module with `require(workspace.LewaTorch)`.

The mapping rule has three parts:

- A file `Name.luau` becomes a `ModuleScript` called `Name`.
- A folder `Name` becomes a `Folder` called `Name`.
- When a file and a folder share a base name, such as `Flux.luau` with `Flux/` or `Utils.luau` with `Utils/`, the folder contents become children of the `ModuleScript`, not children of a separate `Folder`.

For example, the source file `Core/Tensor/Tensor.luau` becomes the `ModuleScript` at `Workspace.LewaTorch.Core.Tensor.Tensor`. The source file `Core/Tensor/init.luau` becomes the `ModuleScript` at `Workspace.LewaTorch.Core.Tensor.init`.

### Keep the root at Workspace.LewaTorch

:::warning[Keep the root path]

Keep the root at `Workspace.LewaTorch`. Some modules find each other through `script.Parent` and `script.init`. Some legacy modules also use the `Workspace.LewaTorch` path directly. Moving only the root to another service breaks those paths.

:::

If you keep the root at `Workspace.LewaTorch`, you can put it in a folder or a model as long as the full path from `Workspace` still matches and the direct `Workspace.LewaTorch` lookup succeeds. The safest setup is the exact path `Workspace.LewaTorch`.

### Check the tree after import

A partial tree shows up as a require error for a missing sibling. Check these paths first:

| Source file | Roblox path |
| --- | --- |
| `init.luau` at the root | `Workspace.LewaTorch.init` |
| `Types.luau` | `Workspace.LewaTorch.Types` |
| `Core/Tensor/Tensor.luau` | `Workspace.LewaTorch.Core.Tensor.Tensor` |
| `NN/init.luau` | `Workspace.LewaTorch.NN.init` |
| `Modules/init.luau` | `Workspace.LewaTorch.Modules.init` |
| `Flux/init.luau` and `Flux/Promise.luau` | `Workspace.LewaTorch.Flux.init` and `.Promise` |

## Install with Rojo

With Rojo, sync the `LewaTorch` source directory into `Workspace.LewaTorch` with the same mapping rule. Rojo maps a directory with an `init.luau` file to a `ModuleScript` and maps the other `.luau` files to child `ModuleScript`s.

A minimal `default.project.json` can look like this:

```json
{
  "name": "LewaDemo",
  "tree": {
    "$className": "DataModel",
    "Workspace": {
      "$className": "Workspace",
      "$path": "src/workspace"
    }
  }
}
```

Put the `LewaTorch` source folder at `src/workspace/LewaTorch`. Then `require(workspace.LewaTorch)` resolves to the root `init.luau` module. If your project uses a different layout, keep the same tree rules and check the resulting paths in Studio.

## Require the module

Require the root table once and pass it to the scripts that need it:

```lua
local LewaTorch = require(workspace.LewaTorch)
print(LewaTorch.Version) -- 6.0.0
```

:::info[Script setup]

Every example in this guide assumes this `require` line at the top of the script. `table.concat` joins a list of values into text with spaces between them, so the examples can print shapes and values.

:::

:::warning[Use the root table]

Do not require files below the root from game code unless you need a specific helper. The root table exposes the public groups described in [Module exports](#module-exports). For example, use `LewaTorch.tensor`, not `LewaTorch.Core.Tensor.Tensor.new`.

:::

## Your first tensor

### Create a tensor from a table

The function `LewaTorch.tensor` makes a tensor from a Lua number or table. When you give it a nested table, it reads the shape from the rows:

```lua
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })

print(table.concat(x.shape, " "))      -- 2 2
print(x.dtype)                         -- LewaTorch.DType.Float32
print(table.concat(x:to_table(), " ")) -- 1 2 3 4
```

The default dtype is `Float32`. `x.shape` is the shape field. `x:to_table()` returns the values as one flat Lua list in row-major order: the first row first (`1 2`), then the second row (`3 4`).

### Create a tensor by calling LewaTorch

You can call the `LewaTorch` table itself. `LewaTorch(...)` is a short form of `LewaTorch.tensor(...)`, and it takes the same arguments.

```lua
local x = LewaTorch({ 4, 5, 6 }, { 3 })
local y = LewaTorch({ 1, 2, 3 }, { 3 }, true)

print(table.concat(x:to_table(), " ")) -- 4 5 6
print(y.requires_grad)                 -- true
```

The data can be a number or a table. Booleans need a `Bool` dtype. To copy a tensor that already exists, call the tensor itself: `x()`.

### Create a tensor with a shape

The functions `zeros`, `randn`, and `arange` build tensors of a chosen shape. `zeros` fills every cell with `0`. `randn` fills cells with random numbers. `arange` makes a list of numbers from a start value up to, but not including, a stop value.

The argument order is shape first, then `requires_grad` (a true/false flag you will meet in the gradient section), then a dtype:

```lua
local D = LewaTorch.Enums.DType
local zeros = LewaTorch.zeros({ 2, 3 })
local weights = LewaTorch.randn({ 2, 3 }, 0, 1, true, D.Float64)
local labels = LewaTorch.arange(0, 4, 1, nil, D.Int64)

print(zeros.numel, weights.dtype, labels.dtype)
-- 6 LewaTorch.DType.Float64 LewaTorch.DType.Int64
```

`zeros.numel` is the total number of cells: `2 * 3 = 6`. `randn` gives random values, so its values differ on each run; the example prints its dtype instead.

:::tip[Pass a dtype]

Pass `nil` in the `requires_grad` slot when you want to reach the dtype slot. A dtype placed in the `requires_grad` slot raises an error.

:::

### Inspect tensor fields

A tensor reports its own shape, strides, size, dtype, and gradient flag:

```lua
local t = LewaTorch.zeros({ 2, 3 })

print(table.concat(t.shape, " "))   -- 2 3
print(table.concat(t.strides, " ")) -- 3 1
print(t.numel, t.ndim)              -- 6 2
print(t.requires_grad)              -- false
```

`strides` says how many cells to skip to move one step along each dimension. For shape `{ 2, 3 }`, moving down one row skips `3` cells and moving right one column skips `1` cell. `numel` is the total cell count and `ndim` is the number of dimensions.

Use `:size(dim)` to read one dimension. Dimensions are 1-based, so `:size(1)` is the first dimension.

:::warning[size() with no argument]

With no argument, `:size()` returns the total number of cells (`numel`), not the first dimension.

:::

```lua
local t = LewaTorch.zeros({ 2, 3 })
print(t:size(1), t:size(2)) -- 2 3
```

See [Tensors](./tensors.md) for the full field and method list and for more creation functions.

### Copy a tensor with x()

Call a tensor with no arguments to copy it. `x()` does the same work as `x:clone()`. The copy has its own storage, so changes to one tensor do not change the other.

```lua
local x = LewaTorch.tensor({ 1, 2, 3 })
local y = x()

y:set_({ 1 }, 99)
print(x:get({ 1 }), y:get({ 1 })) -- 1 99
```

`x()` takes no arguments. A call with an argument raises an error. If `x` requires grad, the copy stays connected to the graph. Do not confuse `x()` with `x:t()`, which transposes a 2-D tensor.

## Your first tensor math

### Use named methods and operators

Math operators (`+`, `-`, `*`, `/`) and named methods such as `:mul()` and `:add()` do math on each pair of cells. A number is applied to every cell. A smaller tensor can also be applied to a larger one when the shapes line up; this is called **broadcasting**. In the example, `b` has two values, so it applies to each row of `a`.

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ 10, 20 })

local sum = a + b
local scaled = sum * 0.5
local total = scaled:sum()

print(table.concat(sum.shape, " ")) -- 2 2
print(total:item())                 -- 35
```

`sum` is a new tensor: `b` is added to every row of `a`. `* 0.5` halves every cell. `:sum()` adds all cells into one tensor, and `:item()` reads that one number as a Lua number.

### Reshape a tensor

`reshape` makes a new view with a different shape but the same values in the same order:

```lua
local flat = LewaTorch.tensor({ 1, 2, 3, 4 })
local grid = flat:reshape({ 2, 2 })

print(table.concat(grid.shape, " "))      -- 2 2
print(table.concat(grid:to_table(), " ")) -- 1 2 3 4
```

`reshape` does not change the values. It only regroups them into rows and columns.

### Read values with indexing

`get` reads one number by row and column. A tensor also accepts a row index in square brackets, such as `grid[1]`, to give a view of one row:

```lua
local grid = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })

print(grid:get({ 2, 1 })) -- 3

local row = grid[1]
print(table.concat(row:to_table(), " ")) -- 1 2
```

`grid:get({ 2, 1 })` reads row `2`, column `1`. `grid[1]` is a view of row `1`; it shares memory with `grid`. Slices and writes are on the [Tensors](./tensors.md#indexing-and-slicing) page.

## Your first gradient

### Turn on gradient recording

A **gradient** is a number that says how much a result changes when an input changes a little. To compute gradients, LewaTorch must record the math you do. Set `requires_grad = true` at creation, or call `x:requires_grad_(true)` later.

In this example, `mul(2)` multiplies every cell by `2`, and `sum()` adds all cells:

```lua
local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, true)
local y = x:mul(2)
local loss = y:sum()
```

The flag `requires_grad = true` tells LewaTorch to record the steps. `x` is a **leaf** tensor: it is an input you want gradients for. Operations on `x` now form a graph. `y` depends on `x`, and `loss` is a one-number result.

### Run backward

Call `backward()` on the one-number result. It walks the recorded steps backward and fills `.grad` on the leaf tensor with the gradient of each cell:

```lua
local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, true)
local y = x:mul(2)
local loss = y:sum()

loss:backward()

print(loss:item())                         -- 12
print(table.concat(x.grad:to_table(), " ")) -- 2 2 2
```

The sum of `2 * x` rises by `2` when any cell of `x` rises by `1`. That is why every cell of `x.grad` is `2`.

:::warning[Gradients add up]

`backward()` adds to existing `.grad` values. Call `:zero_grad()` on a tensor (or `optimizer:zero_grad()`) before the next backward pass when you want fresh gradients.

:::

See [Autograd](./autograd.md) for options such as `retainGraph`, `createGraph`, and `cachePath`, for hooks, and for `LewaTorch.autograd.grad`.

## Your first module

### Create a layer and call it

A **module** (also called a layer) is a callable object that holds parameters and other modules. `Linear` is the basic module. It computes `input @ weight^T + bias`: it multiplies each input by a learned weight and adds a learned bias.

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local input = LewaTorch.ones({ 4, 2 })
local output = model(input)

print(table.concat(output.shape, " "))       -- 4 1
print(table.concat(model.weight.shape, " ")) -- 1 2
print(model:is_training())                   -- true
```

The first argument is the number of input features. The second argument is the number of output features. The layer builds `weight` with shape `{out_features, in_features}` and `bias` with shape `{out_features}`. Calling a module with an input runs its `forward` step. A new module starts in training mode, so `:is_training()` returns `true`.

### Inspect parameters

An **optimizer** needs the list of tensors it may update. `:parameters()` returns that list:

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local params = model:parameters()

print(#params)                              -- 2
print(table.concat(model:state_names(), " ")) -- bias weight
```

`parameters()` returns a flat array of tensors. `state_names()` returns the sorted names in the state dict. See [Modules](./modules.md) for buffers, child modules, hooks, and custom module classes.

## Your first training loop

### Prepare inputs and targets

A training step has five phases: clear gradients, compute predictions, compute loss, run backward, and update parameters.

```lua
local LewaTorch = require(workspace.LewaTorch)

LewaTorch.seed(42)

local model = LewaTorch.Modules.Linear.new(2, 1)
local optimizer = LewaTorch.NN.Optimizers.SGD(model:parameters(), { lr = 0.05 })
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local targets = LewaTorch.tensor({ { 1 }, { 2 } })

for step = 1, 20 do
    optimizer:zero_grad()
    local loss = LewaTorch.mse_loss(model(inputs), targets)
    loss:backward()
    optimizer:step()
    if step == 1 or step == 20 then
        print("step", step, "loss", loss:item())
    end
end
```

`LewaTorch.seed(42)` makes the random starting weight repeatable. `optimizer:zero_grad()` clears old gradients. `model(inputs)` makes predictions. `LewaTorch.mse_loss` measures the average squared difference between predictions and targets. `loss:backward()` fills `.grad` on the parameters. `optimizer:step()` moves the parameters a small step to lower the loss. The step size is the **learning rate** `lr`. A scheduler, when you use one, steps after `optimizer:step()`.

:::warning[The order matters]

If you skip `zero_grad()`, old gradients add to the new ones.

:::

### Choose an optimizer

`SGD` is simple and predictable. `Adam` and `AdamW` adapt the step size for each parameter. `AdamW` applies decoupled weight decay, which is common for transformer training. This snippet uses the `model` from the loop above:

```lua
local optimizer = LewaTorch.NN.Optimizers.AdamW(model:parameters(), {
    lr = 1e-3,
    weight_decay = 0.01,
})
```

The optimizer stores state such as momentum buffers. Save `optimizer:state_dict()` with the model state when you need to resume training exactly. See [Optimizers and Schedulers](./optimizers.md).

## Your first batch loader

A **dataset** holds examples. A **data loader** groups the examples into **batches** and visits every example once per **epoch**. `Data.Synthetic.Blobs` builds a small classification dataset. Its arguments are the number of examples, the number of input values, the number of classes, the spread of each class, and a seed.

```lua
local Data = LewaTorch.Data
local dataset = Data.Synthetic.Blobs(12, 2, 2, 0.5, 7)
local loader = Data.DataLoader.new(dataset, 4, { shuffle = true, seed = 42 })

print(dataset:len())        -- 12
print(loader:num_batches()) -- 3

for batch in loader:batches() do
    print(table.concat(batch.inputs.shape, " "), table.concat(batch.targets.shape, " "))
    -- 4 2 4 (printed once per batch)
end
```

`DataLoader.new(dataset, 4, ...)` puts `4` examples in each batch. Each `batch` has an `inputs` field with the examples and a `targets` field with their correct answers. With `shuffle = true`, each epoch visits the rows in a new order. The seed advances by epoch, so the order repeats from run to run. See [Data](./data.md) for samplers, collate functions, and custom datasets.

## Save and restore a model

### Save a state dict

`model:state_dict()` returns a table that maps each parameter name to its tensor. `LewaTorch.save` encodes that table into a buffer. A new model with the same shape can load the buffer back:

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local blob = LewaTorch.save(model:state_dict())

local fresh = LewaTorch.Modules.Linear.new(2, 1)
fresh:load_state_dict(LewaTorch.load(blob))
print(fresh:state_dict().weight:allclose(model:state_dict().weight)) -- true
```

`save` without a path returns a `buffer`. `load` turns that buffer back into a table. `load_state_dict` copies each saved tensor into the model with the same name. `allclose` returns `true` when every value matches within a small tolerance. To store a buffer outside the session, copy it into a `StringValue`, a `DataStore` value, or your own transport. `load` does not read the file system. See [I/O and Serialization](./io.md).

## Work with dtypes and configuration

### Pick a dtype

A **dtype** is the type of each number in a tensor. Every floating-point operation uses the tensor's dtype. Use `Float64` when you need more precision, or `Int64` for token IDs and class indices (whole numbers):

```lua
local D = LewaTorch.Enums.DType
local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, false, D.Float64)
local ids = LewaTorch.tensor({ 1, 3 }, { 2 }, false, D.Int64)

print(x.dtype)   -- LewaTorch.DType.Float64
print(ids.dtype) -- LewaTorch.DType.Int64
```

`CrossEntropyLoss`, `NLLLoss`, and metrics expect integer class or token IDs. Create target tensors with an integer dtype, and create index tensors with `Int64`. `Embedding` accepts any numeric tensor whose values are whole numbers in range and converts IDs to `Int64` internally; using an integer dtype is still the clearest choice.

### Set the global configuration

`LewaTorch.SetConfig` changes global defaults for tensors and operations created after the call. It affects all code in the same Luau VM, so save the old settings first and restore them when you are done. Read the current values with `LewaTorch.GetConfig()`:

```lua
local before = LewaTorch.GetConfig()

LewaTorch.SetConfig({ DefaultDType = LewaTorch.Enums.DType.Float64 })
local cfg = LewaTorch.GetConfig()
print(cfg.DefaultDType) -- LewaTorch.DType.Float64

LewaTorch.SetConfig(before)
print(LewaTorch.GetConfig().DefaultDType) -- LewaTorch.DType.Float32
```

`GetConfig` returns `DefaultDType`, `DefaultDevice`, `DefaultChunkSize`, `operationYieldCount`, and `Parallel`. The `anomaly` flag is accepted by `SetConfig`, but `GetConfig` does not return it. Use `LewaTorch.autograd.detect_anomaly` for gradient anomaly checks; see [Autograd](./autograd.md#anomaly-checks).

Per-tensor configuration lives in `TensorConfig`. Use `tensor:set_config` and `tensor:get_config` when a setting should apply to one tensor. See [Tensors](./tensors.md#set_configconfig) and [Reference](./reference.md).

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `unknown dtype` or a dtype argument error | A dtype value was passed in the `requires_grad` slot. | Pass `nil` or a boolean first: `zeros(shape, nil, D.Float64)`. |
| Index selects the wrong row | Dimensions and indices are 1-based. | Use `1` for the first row or column. |
| `t[{ LewaTorch.All, 2 }]` returns rows, not a column | A table key with no slice table slices dimension 1. | Use a slice table in the key: `t[{ { 1, 2, 1 }, 2 }]`. See [Tensors](./tensors.md#select-across-dimensions). |
| `size()` gives the total cell count when you expected the first dimension size | `size()` with no argument returns `numel`. | Pass the dimension: `t:size(1)`. |
| `backward` expects a scalar | The output has more than one element. | Reduce with `:sum()` or `:mean()`, or pass `{ grad = incomingGradient }`. |
| Gradient is `nil` on an intermediate tensor | Only leaf tensors keep gradients by default. | Call `tensor:retain_grad()` before backward, or use `LewaTorch.autograd.grad`. |
| Gradient is too large after two passes | `backward` adds to `.grad`. | Call `optimizer:zero_grad()` or `tensor:zero_grad()` before each pass. |
| In-place update raises during training | An in-place method changed a tensor in the autograd graph. | Use the out-of-place form, or wrap evaluation code in `with_no_grad`. |
| `LewaTorch(tensor)` raises a data error | `LewaTorch(...)` takes a number or a table, not a tensor. | Copy the tensor with `tensor()` or `tensor:clone()`. |
| Calling a tensor with an argument raises `takes no arguments` | `x()` makes a copy and takes no arguments. | Call `x()` with no arguments, or use `x:clone()`. |
| Random results change between runs | No seed was set. | Call `LewaTorch.seed(seed)` once at the start. |
| `require` fails for a sibling module | The ModuleScript tree does not match the source tree. | Check the file-and-folder mapping rule and keep the root at `Workspace.LewaTorch`. |

## Module exports

The root table exposes these groups:

| Field | Purpose |
| --- | --- |
| `LewaTorch.new`, `tensor`, or `LewaTorch(...)` | Create a tensor from a number or table. |
| `LewaTorch.zeros`, `ones`, `full`, `rand`, `randn`, `randint`, `arange`, `linspace`, `eye`, `from_buffer` | Create a filled tensor. |
| `LewaTorch.cat`, `stack`, `einsum`, `mse_loss`, `l1_loss`, `binary_cross_entropy` | Static helpers. |
| `LewaTorch.Types` | Type helpers, `Types.Symbol`, `Types.All`, `Types.Enums`. |
| `LewaTorch.Enums` | All enum groups, such as `DType` and `Device`. |
| `LewaTorch.All` | Slice sentinel for index keys. |
| `LewaTorch.NN` | `Functional`, `Activations`, `Norm`, `Losses`, `Metrics`, `Optimizers`, `init`, `Image`, `Checkpoint`, `Einsum`, `utils`, `swa_utils`. |
| `LewaTorch.Modules` | Layer and model block classes. |
| `LewaTorch.Module` | The base module class. Same table as `LewaTorch.Modules.Module`. |
| `LewaTorch.Models` | Language models, vision models, `ByteTokenizer`, `Zoo`, `Pretrained`. |
| `LewaTorch.Data` | Datasets, data loaders, samplers, synthetic data. |
| `LewaTorch.Flow` | Registry and constructors for custom-element tensors. |
| `LewaTorch.IO` | GGUF and ONNX interchange. |
| `LewaTorch.Utils` | `Debug.Benchmark`, `Memory.BitRange`, `Memory.SizeString`, `Parallel.SuggestWorkers`. |
| `LewaTorch.Diagnostics` | `Metrics`, `Timing`, `Watch`, `watch`, `records`, `summary`, `reset`. |
| `LewaTorch.debug` | `trimMemory`, `resetStats`, `memoryReport`, `STAT_KEYS`. |
| `LewaTorch.special`, `fft`, `signal`, `linalg`, `random`, `distributions`, `constraints`, `transforms` | Namespace tables. |
| `LewaTorch.autograd`, `amp`, `func`, `testing` | PyTorch-style helper namespaces. |
| Root functions | Creation, math, comparison, bitwise, indexing, serialization, and runtime helpers. |

`LewaTorch.Types.Enums` is the same table as `LewaTorch.Enums`.

## API conventions

- Dimensions, indices, token IDs, and class IDs are 1-based.
- Methods whose names end with `_` change the tensor in place.
- A `?` in a signature marks an optional argument or field.
- Options tables use named fields. Omitted fields take documented defaults.
- Most loss functions always return the mean. `cross_entropy` and `nll_loss` take a reduction option in an options table; `multi_margin_loss`, `soft_margin_loss`, `multi_label_margin_loss`, `triplet_margin_with_distance_loss`, and `ctc_loss` take a reduction argument. Other losses that accept a reduction use the module form. Check each loss in [Losses](./nn-losses.md) before you rely on the shape.
- Modules are callable as `module(input)`. The call forwards to `module:forward(input)`.
- The module table is callable as `LewaTorch(...)`. It is a short form of `LewaTorch.new(...)`.
- A `Tensor` is callable as `x()`. With no arguments, it returns the same copy as `x:clone()`. `FlowTensor` values are not callable.
- A dataset is any table with `:len()` and `:batchRows(pos)`.
- Custom kernels use unique names for the whole session.

## Key terms

| Term | Meaning |
| --- | --- |
| `Tensor` | A grid of numbers with a shape, a dtype, and math methods. It reports `shape`, `strides`, `numel`, `ndim`, and `requires_grad`. |
| DType | The element type. Examples are `Float32`, `Float64`, `Int64`, and `Bool`. Default is `Float32`. |
| Autograd | The system that records tensor operations and computes gradients when you call `backward()`. |
| `Module` | A layer or model block with parameters, buffers, and child modules. Call it as `module(input)`. |
| Optimizer | An object that updates module parameters from their gradients. Examples: `SGD`, `Adam`, `AdamW`. |
| Scheduler | An object that changes the learning rate during training. |
| Dataset and `DataLoader` | Objects that give batches of inputs and targets. |
| `CompiledGraph` | A cached, replayable function built by `LewaTorch.Graph(fn)`. |
| `FlowTensor<T>` | A tensor whose elements are your own type, such as complex numbers or vectors. |
| `KernelSpec` | A custom number-level operation registered with `LewaTorch.RegisterKernel`. |

## Guide map

| Guide | Covers |
| --- | --- |
| [Tensors](./tensors.md) | Tensor basics, creation, dtypes, casts, fields, indexing, slicing, operators, and broadcasting. |
| [Shape methods](./tensors-shape.md) | `reshape`, `view`, `transpose`, `permute`, `squeeze`, `chunk`, `split`, `cat`, `stack`, and more. |
| [Basic math methods](./tensors-math-basic.md) | `add`, `sub`, `mul`, `div`, `pow`, roots, `exp`, `log`, and their in-place forms. |
| [More math methods](./tensors-math-more.md) | Trigonometry, hyperbolic functions, rounding, `clamp`, `maximum`, `minimum`, and special arithmetic. |
| [Misc math methods](./tensors-math-misc.md) | `map`, tensor activations, complex accessors, and random fill methods. |
| [Linear algebra methods](./tensors-linalg.md) | `matmul`, `mm`, `bmm`, `dot`, `outer`, products, distances, and diagonals. |
| [Reductions and statistics](./tensors-reductions.md) | `sum`, `mean`, `max`, `var`, `topk`, `sort`, `unique`, and NaN-safe statistics. |
| [Comparison and selection](./tensors-selection.md) | Comparisons, masks, `where`, `gather`, `scatter`, and `index_*` helpers. |
| [Autograd](./autograd.md) | Gradients, `backward`, no-grad scopes, hooks, custom functions, AMP, and `func`. |
| [Neural Network Functions](./nn.md) | Overview of the `NN` tables and links to each part. |
| [Activations](./nn-activations.md) | Each activation function, with formulas and when to use it. |
| [Normalization](./nn-normalization.md) | `layer_norm`, `rms_norm`, `group_norm`, `batch_norm`, `instance_norm`, and more. |
| [Losses](./nn-losses.md) | Each loss function and matching loss module. |
| [Functional: convolution and pooling](./nn-functional-conv-pool.md) | `linear`, `conv*`, pooling, and padding functions. |
| [Functional: vision helpers](./nn-functional-vision.md) | `interpolate`, resize helpers, grid sampling, and pixel shuffles. |
| [Functional: other operations](./nn-functional-other.md) | Attention, dropout, matrix helpers, random draws, and sequence helpers. |
| [Metrics and initializers](./nn-metrics-init.md) | Accuracy, confusion matrix, initializers, and gain helpers. |
| [Checkpointing, einsum, pruning, and SWA](./nn-module-utils.md) | `checkpoint`, `einsum`, pruning, weight norm, and weight averaging. |
| [Optimizers and Schedulers](./optimizers.md) | Shared optimizer methods, each optimizer, each scheduler, clipping, and training recipes. |
| [Modules](./modules.md) | Base `Module` class, containers, hooks, state dicts, and custom modules. |
| [Core modules](./modules-layers.md) | `Linear`, `Embedding`, activation layers, dropout layers, and normalization layers. |
| [Convolution and sequence modules](./modules-conv-sequence.md) | Convolution, pooling, padding, recurrent, transformer, and lazy layers. |
| [Models](./models.md) | Byte tokenizer, language models, vision models, `Zoo`, and `Pretrained`. |
| [Data](./data.md) | Datasets, subsets, data loaders, samplers, collate helpers, and synthetic data. |
| [Flow Tensors](./flow.md) | Custom element types, registry, config, constructors, operations, and autograd rules. |
| [I/O and Serialization](./io.md) | `save`, `load`, tensor conversion, buffers, GGUF export and import, and ONNX status. |
| [Namespaces and Helpers](./namespaces.md) | `special`, `fft`, `signal`, `linalg`, `random`, `distributions`, `constraints`, `transforms`, and root helpers. |
| [Diagnostics and Extending](./tools.md) | Testing, benchmarks, memory helpers, timing, watch, debug, custom kernels, compiled graphs, and verification. |
| [Reference](./reference.md) | Enums, shared types, config tables, and complete function and method indexes. |

## Next steps

- [Tensors](./tensors.md): learn creation, dtypes, indexing, slicing, and broadcasting in depth.
- [Shape methods](./tensors-shape.md): change shapes and views one method at a time.
- [Autograd](./autograd.md): control gradient recording and build custom autograd functions.
- [Modules](./modules.md): build layers and models from reusable blocks.
- [Reference](./reference.md): look up enums, types, and every public name.
