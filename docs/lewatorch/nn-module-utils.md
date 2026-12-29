---
description: "Use LewaTorch checkpointing, einsum, pruning, parametrizations, weight and spectral normalization, module fusion checks, and SWA utilities one function at a time."
---

# Checkpointing, einsum, pruning, and SWA

This page covers four helper tables in `LewaTorch.NN`:

- `NN.Checkpoint` saves memory during training by recomputing a segment of the model.
- `NN.Einsum` writes sums and products over tensor dimensions with a short equation string.
- `NN.utils` edits weights inside a module: pruning, parametrizations, weight normalization, spectral normalization, and fusion helpers.
- `NN.swa_utils` averages model weights over the end of training.

You do not need to know machine learning to read this page. Every new word is explained in plain words the first time it appears. A tensor is a grid of numbers; see [Tensors](./tensors.md) if that word is new. A **module** is a layer or model that holds weights; see [Modules](./modules.md).

:::info[Script setup]

Every example assumes these lines at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
local NN = LewaTorch.NN
local Modules = LewaTorch.Modules
```

:::

The `to_table()` and `shape` reads in examples only show the result. They do not change any value.

## Save memory with gradient checkpointing

During training, each operation keeps its intermediate tensors so the backward pass can use them later. Those stored tensors can fill memory on a long model. **Gradient checkpointing** skips storing the intermediate tensors for one segment of the model. Instead, it runs the segment again during the backward pass to rebuild them. This trades one extra forward pass for less memory.

`NN.Checkpoint` has one function, `checkpoint`.

### checkpoint(module, ...inputs)

**Use case:** Save memory in a long model by recomputing one segment during the backward pass.

`module` is a function `(Tensor) -> Tensor`, or an object with a `forward` method, such as a module. Pass one or more tensors after it. If there is one argument and it is a plain table (not a tensor), the table is read as a list of input tensors. Every input must be a `Tensor`.

The function runs `module` forward with gradient recording turned off, so no intermediate tensors are kept. It returns a cloned output. If no input has `requires_grad = true`, the output is detached and no checkpoint node is added. If at least one input needs gradients, the output is marked with the checkpoint node. When backward reaches that node, it runs `module` again with gradients on, restores the random number state from the forward run, and passes the gradient back through the recomputed graph.

```text
NN.Checkpoint.checkpoint(module: ((...Tensor) -> Tensor) | { forward: (...) -> Tensor }, ...: Tensor) -> Tensor
```

```lua
local scale = function(v)
    return v * 2
end
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }, { 2, 2 }, true)
local y = NN.Checkpoint.checkpoint(scale, x)
print(table.concat(y.shape, " "), y.requires_grad) -- 2 2 true
```

:::tip[Tip]

- To get gradients through a checked segment, build a scalar result from the output and call backward on it, for example `y:sum():backward()`. Then read `x.grad`. See [Autograd](./autograd.md).

:::

:::warning[Gotchas]

- The segment must return one tensor. Any other result raises `checkpoint: module forward must return a Tensor, got <type>`.
- A missing input raises `checkpoint: expected at least one Tensor input`. A non-tensor input raises `checkpoint: input <i> is not a Tensor`.
- A bad `module` raises `checkpoint: expected a function or an object with forward`.
- Do not change module weights between the forward call and the backward call of a checkpointed segment.

:::

:::note[Notes]

- The random number state is saved before the forward call and restored before the recompute. A dropout layer inside the segment therefore uses the same mask in both passes.
- A segment with no input that needs gradients returns a plain detached output and does not recompute during backward.

:::

## Write sum formulas with einsum

`einsum` is short for Einstein summation. An **equation** is a short string that says how to match the dimensions of several tensors. Each letter names one dimension. For example, in `"ij,jk->ik"`, the first tensor has dimensions named `i` and `j`, the second has `j` and `k`, and the output has `i` and `k`. Letter `j` appears in both inputs, so the values along `j` are multiplied and added. A letter that is missing from the output side is summed.

`NN.Einsum` has one function, `einsum`. `LewaTorch.einsum` is the same function at the root table.

### einsum(equation, ...tensors)

**Use case:** Write a product, sum, or transpose of several dimensions with one short equation instead of many separate operations.

Rules for the equation:

- Labels are the letters `a` to `z` and `A` to `Z`.
- Input terms are separated by commas, such as `"ij,jk"`.
- Put the output labels after `->`, such as `"ij,jk->ik"`.
- A label that appears in an input but not in the output is summed.
- If you omit `->`, the output keeps the labels that appear once, sorted, with ellipsis labels first.
- A label repeated inside one term takes the diagonal of that tensor, such as `"ii->i"`.
- `...` matches any number of leading dimensions and broadcasts them, such as `"...ij,...jk->...ik"`.
- Add an optional trailing table `{ optimize = true }` to pick a greedy order for three or more operands. The default is `false`.

The function needs at least one operand. It rejects invalid labels, a repeated output label, an output label that is not in any input, mismatched sizes for the same label, and an empty output (a plain scalar result). The two-operand case can become a single matrix multiply when the pattern allows it. Gradients flow through the result because every step uses normal tensor operations.

```text
NN.Einsum.einsum(equation: string, ...: Tensor | { optimize: boolean? }) -> Tensor
LewaTorch.einsum(equation: string, ...: Tensor) -> Tensor  -- root alias with a narrower type
```

```lua
local a = LewaTorch.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
local b = LewaTorch.tensor({ { 1, 0 }, { 0, 1 }, { 1, 1 } })
local c = NN.Einsum.einsum("ij,jk->ik", a, b)
print(table.concat(c.shape, " ")) -- 2 2
print(table.concat(c:to_table(), " ")) -- 4 5 10 11
```

:::tip[Tip]

- Use `{ optimize = true }` when you contract three or more tensors and want the smallest intermediate tensors first. It has no effect with fewer than three operands.

:::

:::warning[Gotchas]

- `LewaTorch.einsum` is the same function, but its typed signature accepts tensors only. Use `NN.Einsum.einsum` when you pass the `{ optimize = true }` options table.
- The trailing options table is detected only when it is the last argument and has no `shape` field. An unknown option raises `einsum: unknown option '<key>'`. A non-boolean `optimize` raises `einsum: optimize must be a boolean`.
- A wrong number of inputs raises `einsum: <n> operand(s) but <m> term(s) in '<equation>'`.
- A plain scalar output is not supported. It raises `einsum: scalar output is not supported in '<equation>'`. Keep at least one output label.

:::

:::note[Notes]

- With two operands, a shared summed label lowers to one matrix multiply (or one batched multiply with batch labels). Other patterns use a broadcast form that expands tensors.
- See [Matrix multiply](./tensors-linalg.md#matmulother) for the matching tensor method and [Reductions](./tensors-reductions.md) for axis sums.

:::

## Prune weights with NN.utils.prune

**Pruning** forces some weights in a module to `0`. The module keeps its original shape and adds a **mask** buffer named `<name>_mask` with `1` where a weight stays and `0` where it is zeroed. A forward pre-hook reapplies the mask before every forward pass. The mask is also written into the weight at the moment you call the prune function.

The prune table lives at `LewaTorch.NN.utils.prune`. Call `local prune = NN.utils.prune`.

Each prune function takes `mod` (a module), `name` (a parameter name, such as `"weight"`), and `amount`. When `amount` is `0` or less than or equal to `1`, it is a fraction of the entries and rounds to the nearest whole count as `math.floor(amount * total + 0.5)`. So `amount = 1` removes **all** entries, not one entry. When `amount` is greater than `1`, it must be a whole count that is not larger than the total number of prunable entries. A negative amount raises an error.

| Function | Use it for |
| --- | --- |
| [`random_unstructured`](#random_unstructuredmod-name-amount-dim) | Zero random entries as a baseline. |
| [`l1_unstructured`](#l1_unstructuredmod-name-amount-dim) | Zero the entries with the smallest absolute value. |
| [`ln_structured`](#ln_structuredmod-name-amount-n-dim) | Zero whole slices with the smallest Lp norm. |
| [`custom_from_mask`](#custom_from_maskmod-name-mask) | Zero the entries that your own mask marks with `0`. |
| [`remove`](#removemod-name) | Remove the mask and hook, and keep the zeroed values. |
| [`is_pruned`](#is_prunedmod) | Check whether a module has any pruning mask. |

### random_unstructured(mod, name, amount, dim?)

**Use case:** Zero a random share of a parameter as a simple pruning baseline.

The function picks random numbers from `math.random`, marks the smallest ones as missing, and registers the mask. With `dim`, it picks whole coordinates along that dimension (1-based, and `0` is accepted as an alias for `1`) and zeros every entry on those coordinates. It returns the module.

```text
prune.random_unstructured(mod: Module, name: string, amount: number, dim: number?) -> Module
```

```lua
local prune = NN.utils.prune
local layer = Modules.Linear.new(4, 4)
prune.random_unstructured(layer, "weight", 0.25)
print(table.concat(layer.weight_mask.shape, " ")) -- 4 4
```

:::warning[Gotchas]

- Each call to `random_unstructured` draws from `math.random`, so the result is not controlled by tensor random functions.
- A bad parameter name raises `prune.random_unstructured: module has no parameter '<name>'`.

:::

:::note[Notes]

- With `dim = 1` and `amount = 0.5` on a 4-by-4 weight, it picks 2 of the 4 rows and zeros all entries in those rows.
- When you prune the same parameter again, the old mask and hook are removed first.

:::

### l1_unstructured(mod, name, amount, dim?)

**Use case:** Remove the weights that matter least by size, so small values become zero.

Without `dim`, the function ranks entries by `abs(value)` and zeros the smallest `amount`. Ties go to the entry with the smaller flat position. With `dim`, it adds the absolute values for each coordinate along that dimension, ranks the coordinates, and zeros every entry on the selected coordinates. It returns the module.

```text
prune.l1_unstructured(mod: Module, name: string, amount: number, dim: number?) -> Module
```

```lua
local prune = NN.utils.prune
local layer = Modules.Linear.new(4, 4)
prune.l1_unstructured(layer, "weight", 0.5)
local zeros = 0
for _, value in ipairs(layer.weight_mask:to_table()) do
    if value == 0 then
        zeros += 1
    end
end
print(zeros) -- 8
```

:::tip[Tip]

- `amount = 1` removes all entries. Pass `0.25` for a quarter, or a whole count like `2` for two entries.

:::

:::warning[Gotchas]

- `dim` accepts `0` as an alias for the first dimension. All other dimensions follow the library's 1-based rule.
- The mask only reapplies at the next forward pass if the weight changes after you call the prune function.

:::

:::note[Note]

- `amount = 0.5` on a 4-by-4 weight zeros 8 of the 16 entries.

:::

### ln_structured(mod, name, amount, n, dim)

**Use case:** Remove whole rows, columns, or other slices whose joint size is small.

For each coordinate along `dim`, the function computes the Lp norm of the slice with order `n`, where `n` is a positive number. Use `n = math.huge` for the maximum absolute value instead of a power-sum norm. It zeros the `amount` slices with the smallest norm and registers the mask. Only one dimension is supported: pass a number for `dim` or a table with one number. It returns the module.

```text
prune.ln_structured(mod: Module, name: string, amount: number, n: number, dim: number | {number}) -> Module
```

```lua
local prune = NN.utils.prune
local layer = Modules.Linear.new(4, 4)
prune.ln_structured(layer, "weight", 0.5, 2, 1)
local zeros = 0
for _, value in ipairs(layer.weight_mask:to_table()) do
    if value == 0 then
        zeros += 1
    end
end
print(zeros) -- 8
```

:::warning[Gotchas]

- `n` must be positive. `n <= 0` raises `prune.ln_structured: n must be a positive number`.
- `dim` is required. An empty dim table raises `prune.ln_structured: dim is required`, and more than one dimension raises `prune.ln_structured: exactly one dim is supported`.

:::

:::note[Note]

- With `amount = 0.5` and `dim = 1`, the 4-by-4 weight loses 2 of its 4 rows.

:::

### custom_from_mask(mod, name, mask)

**Use case:** Prune exactly the entries that you choose.

`mask` must be a tensor with the same shape as the parameter. Any non-zero or `true` entry keeps the weight. A `0` or `false` entry zeros it. The stored mask uses `Float32` values `1` and `0`. The shape must match, or the function raises `prune: mask shape [<shape>] does not match parameter '<name>' shape [<shape>]`. It returns the module.

```text
prune.custom_from_mask(mod: Module, name: string, mask: Tensor) -> Module
```

```lua
local prune = NN.utils.prune
local layer = Modules.Linear.new(2, 3)
local mask = LewaTorch.tensor({ { 1, 0 }, { 0, 1 }, { 1, 1 } })
prune.custom_from_mask(layer, "weight", mask)
print(table.concat(layer.weight_mask:to_table(), " ")) -- 1 0 0 1 1 1
```

:::warning[Gotcha]

- The weight shape is `{out_features, in_features}`, so `Linear.new(2, 3)` has weight shape `{3, 2}`. The mask must use that shape.

:::

:::note[Note]

- The mask is a separate buffer. It does not change the weight dtype.

:::

### remove(mod, name)

**Use case:** Stop masking a parameter at each forward pass, for example before you save a final small model.

The function removes the mask buffer `<name>_mask`, the prune hook, and the pruning record. The parameter keeps the values it had at that moment, including the zeros. It returns the module.

```text
prune.remove(mod: Module, name: string) -> Module
```

```lua
local prune = NN.utils.prune
local layer = Modules.Linear.new(2, 2)
prune.l1_unstructured(layer, "weight", 0.5)
prune.remove(layer, "weight")
print(layer.weight_mask == nil) -- true
```

:::warning[Gotchas]

- `remove` does not restore the zeroed weights. The zeros stay in the parameter.
- A missing parameter raises `prune.remove: module has no parameter '<name>'`.

:::

:::note[Notes]

- The setup line uses `l1_unstructured` only to create a pruned layer. That function has its own section above.
- The parameter shape stays the same. `remove` does not delete rows or columns.

:::

### is_pruned(mod)

**Use case:** Check whether a module currently has a pruning mask.

The function returns `true` when the module has any buffer whose name ends with `_mask`. It returns `false` for a module with no such buffer or for a value that is not a module table.

```text
prune.is_pruned(mod: Module) -> boolean
```

```lua
local prune = NN.utils.prune
local layer = Modules.Linear.new(2, 2)
local fresh = Modules.Linear.new(2, 2)
prune.custom_from_mask(layer, "weight", LewaTorch.tensor({ { 1, 1 }, { 0, 1 } }))
print(prune.is_pruned(layer)) -- true
print(prune.is_pruned(fresh)) -- false
```

:::warning[Gotcha]

- `is_pruned` checks the whole module, not one named parameter. It returns `true` if any parameter in the module has a `_mask` buffer.

:::

:::note[Note]

- After `prune.remove(layer, "weight")` on the only pruned parameter, `is_pruned(layer)` returns `false`.

:::

## Change weights with parametrizations

A **parametrization** is a rule that computes a parameter from another parameter every time the module is about to run. For example, a rule can scale the stored weight or force it to a limited range. The original trainable tensor is kept under `<tensorName>_original`. The working tensor under `<tensorName>` is rebuilt by a forward pre-hook. A parametrization can be a function `(Tensor) -> Tensor`, a table with a `forward` method, or a callable table with a `__call` metamethod. It must return a tensor.

The table is `LewaTorch.NN.utils.parametrize`. Call `local parametrize = NN.utils.parametrize`.

### register_parametrization(mod, tensorName, parametrization)

**Use case:** Derive a module weight from another stored tensor on every forward pass.

The function moves the current parameter `<tensorName>` to `<tensorName>_original`. It computes the first value once, stores it as `<tensorName>`, and adds a forward pre-hook that recomputes `<tensorName>` from the original before each forward pass. It returns the module.

```text
parametrize.register_parametrization(mod: Module, tensorName: string, parametrization: Function | {forward: Function} | {__call: Function}) -> Module
```

```lua
local parametrize = NN.utils.parametrize
local layer = Modules.Linear.new(2, 2)
local doubled = function(w)
    return w * 2
end
parametrize.register_parametrization(layer, "weight", doubled)
print(table.concat(layer.weight_original.shape, " ") .. " | " .. table.concat(layer.weight.shape, " ")) -- 2 2 | 2 2
```

:::tip[Tip]

- The hook computes a new tensor each forward. Read `layer.weight_original` for the stored source tensor.

:::

:::warning[Gotchas]

- A second registration on the same tensor raises `parametrize.register_parametrization: parameter 'weight' is already parametrized`.
- If a parameter named `weight_original` already exists, it raises `parametrize.register_parametrization: a parameter named 'weight_original' already exists`.
- A parametrization that does not return a tensor raises `parametrize.register_parametrization: parametrization must return a Tensor`.
- A wrong parametrization type raises `parametrize: parametrization must be a function, a table with forward, or a callable table`.

:::

### is_parametrized(mod, tensorName?)

**Use case:** Check whether a tensor, or any tensor in a module, has a parametrization attached.

With `tensorName`, the function returns `true` only when that named tensor is parametrized. Without a name, it returns `true` when at least one tensor in the module is parametrized.

```text
parametrize.is_parametrized(mod: Module, tensorName: string?) -> boolean
```

```lua
local parametrize = NN.utils.parametrize
local layer = Modules.Linear.new(2, 2)
local doubled = function(w)
    return w * 2
end
parametrize.register_parametrization(layer, "weight", doubled)
print(parametrize.is_parametrized(layer)) -- true
print(parametrize.is_parametrized(layer, "weight")) -- true
print(parametrize.is_parametrized(layer, "bias")) -- false
```

:::note[Notes]

- The setup call to `register_parametrization` only creates a layer to check. That function has its own section above.
- `is_parametrized` returns `false` for a value that is not a module table.

:::

### remove_parametrizations(mod, tensorName, leaveParametrized?)

**Use case:** Remove a parametrization before saving or exporting the plain parameter layout.

The function removes the hook and restores the original parameter under `<tensorName>`. By default, or when `leaveParametrized` is `true`, it first copies the current computed value into the original tensor. Pass `leaveParametrized = false` to keep the stored original values instead. It deletes `<tensorName>_original` and returns the module.

```text
parametrize.remove_parametrizations(mod: Module, tensorName: string, leaveParametrized: boolean?) -> Module
```

```lua
local parametrize = NN.utils.parametrize
local layer = Modules.Linear.new(2, 2)
local doubled = function(w)
    return w * 2
end
parametrize.register_parametrization(layer, "weight", doubled)
parametrize.remove_parametrizations(layer, "weight")
print(layer.weight_original == nil) -- true
```

:::tip[Tip]

- The default copy keeps the current computed weight. Use `false` when you want the original weight back unchanged.

:::

:::warning[Gotcha]

- A tensor without a parametrization raises `parametrize.remove_parametrizations: parameter '<name>' is not parametrized`.

:::

:::note[Note]

- The setup call to `register_parametrization` only creates a parametrized layer. That function has its own section above.

:::

## Rescale weights with weight_norm and spectral_norm

Both functions attach a forward pre-hook to a module and rebuild a parameter before every forward pass. They work only on a parameter with at least two dimensions, such as a layer weight matrix.

- **Weight normalization** splits a weight into a length value `g` and a direction tensor `v`. Before each forward pass it rebuilds the weight as `g * v / ||v||`, where `||v||` is the length of `v` along the selected dimension.
- **Spectral normalization** divides the weight by its largest stretch factor, called the largest singular value. It estimates that value with a small number of power iterations and keeps the two direction vectors in buffers.

Call `local utils = NN.utils` for the four functions below.

### weight_norm(mod, name?, dim?)

**Use case:** Keep the direction and length of a layer weight separate while training.

`name` defaults to `"weight"`. `dim` defaults to `1`; `0` is accepted as an alias for `1`. The function splits the parameter into `<name>_g` with shape `{shape[dim], 1, ...}` and `<name>_v` with the original weight shape. It adds `weight_g` and `weight_v` as parameters and adds a forward pre-hook that rebuilds `<name>` as `v / ||v|| * g` before each forward pass. The function returns the module.

```text
utils.weight_norm(mod: Module, name: string?, dim: number?) -> Module
```

```lua
local utils = NN.utils
local layer = Modules.Linear.new(4, 4)
utils.weight_norm(layer)
print(table.concat(layer.weight_g.shape, " ")) -- 4 1
print(table.concat(layer.weight_v.shape, " ")) -- 4 4
```

:::warning[Gotchas]

- A weight with fewer than two dimensions raises `weight_norm: expects weight tensor with ndim >= 2, got <n>`.
- Calling it twice on the same parameter raises `weight_norm: parameter 'weight' already has weight_norm applied`.
- If parameters named `<name>_g` or `<name>_v` already exist, it raises `weight_norm: parameters named weight_g/weight_v already exist`.

:::

:::note[Note]

- The rebuilt `<name>` value is also set on the module for reading. The stored pieces are `<name>_g` and `<name>_v`.

:::

### remove_weight_norm(mod, name?)

**Use case:** Turn a weight-normalized layer back into a normal layer with one weight tensor.

`name` defaults to `"weight"`. The function reads the current rebuilt weight, removes the forward pre-hook, removes `<name>_g` and `<name>_v`, and registers the rebuilt weight back as a single parameter `<name>`. It returns the module.

```text
utils.remove_weight_norm(mod: Module, name: string?) -> Module
```

```lua
local utils = NN.utils
local layer = Modules.Linear.new(4, 4)
utils.weight_norm(layer)
utils.remove_weight_norm(layer)
print(layer.weight_g == nil) -- true
print(layer.weight_v == nil) -- true
```

:::warning[Gotcha]

- A parameter without weight normalization raises `remove_weight_norm: parameter '<name>' does not have weight_norm applied`.

:::

:::note[Notes]

- The setup call to `weight_norm` only creates a normalized layer. That function has its own section above.
- The restored `<name>` keeps the values that the normalized forward would have used.

:::

### spectral_norm(mod, name?, n_power_iterations?, eps?, dim?)

**Use case:** Limit how much a layer can stretch its input, which can steady training in sensitive models.

`name` defaults to `"weight"`. `n_power_iterations` defaults to `1` and must be a non-negative whole number. `eps` defaults to `1e-12` and must be greater than `0`. `dim` defaults to `1`, and `0` is accepted as an alias for `1`. The function moves the original parameter to `<name>_orig` and registers buffers `<name>_u` and `<name>_v` for the two singular vectors. Before each forward pass it runs the power iterations, updates those buffers, and rebuilds `<name>` as the original weight divided by the estimated largest singular value. It returns the module.

```text
utils.spectral_norm(mod: Module, name: string?, n_power_iterations: number?, eps: number?, dim: number?) -> Module
```

```lua
local utils = NN.utils
local layer = Modules.Linear.new(4, 4)
utils.spectral_norm(layer)
print(table.concat(layer.weight_orig.shape, " ")) -- 4 4
print(table.concat(layer.weight_u.shape, " ")) -- 4
print(table.concat(layer.weight_v.shape, " ")) -- 4
```

:::warning[Gotchas]

- A weight with fewer than two dimensions raises `spectral_norm: expects weight tensor with ndim >= 2, got <n>`.
- A negative or fractional iteration count raises `spectral_norm: n_power_iterations must be a non-negative integer`. A non-positive `eps` raises `spectral_norm: eps must be > 0`.
- Calling it twice raises `spectral_norm: parameter 'weight' already has spectral_norm applied`.
- The starting vectors use `math.random`, so the first estimate depends on that random stream.

:::

:::note[Note]

- More power iterations give a closer estimate of the largest singular value and cost more work on every forward pass.

:::

### remove_spectral_norm(mod, name?)

**Use case:** Return a spectral-normalized layer to one plain parameter before saving or exporting.

`name` defaults to `"weight"`. The function removes the forward pre-hook and the `<name>_u` and `<name>_v` buffers, then restores `<name>_orig` as the parameter `<name>`. It returns the module.

```text
utils.remove_spectral_norm(mod: Module, name: string?) -> Module
```

```lua
local utils = NN.utils
local layer = Modules.Linear.new(4, 4)
utils.spectral_norm(layer)
utils.remove_spectral_norm(layer)
print(layer.weight_orig == nil) -- true
print(layer.weight_u == nil) -- true
```

:::warning[Gotchas]

- A parameter without spectral normalization raises `remove_spectral_norm: parameter '<name>' does not have spectral_norm applied`.
- The restored weight is the original tensor, not the divided tensor. No scaling is kept.

:::

:::note[Note]

- The setup call to `spectral_norm` only creates a normalized layer. That function has its own section above.

:::

## Fuse modules

Fusion helpers are meant to combine neighboring modules into one faster module. In this version of LewaTorch, **no fused kernels exist**. Both functions check their arguments and return the same module or convolution unchanged. They do not change weights, names, or outputs, and they do not make a model faster.

Call `local utils = NN.utils`.

### fuse_modules(mod, modules_to_fuse, inplace?, fuse_conv_bn?)

**Use case:** Validate a fusion plan today so the same call keeps working if fused kernels are added later.

`mod` must be a module with child modules. `modules_to_fuse` is a non-empty list of groups. Each group is a non-empty list of module paths, where a path names a child module or a dotted path such as `"block.conv"`. The function checks that every path exists and returns `mod` unchanged. The `inplace` and `fuse_conv_bn` arguments are accepted and ignored.

```text
utils.fuse_modules(mod: Module, modules_to_fuse: {{string}}, inplace: boolean?, fuse_conv_bn: boolean?) -> Module
```

```lua
local utils = NN.utils
local model = Modules.Sequential.new({
    Modules.Linear.new(2, 2),
    Modules.ReLU.new(),
})
utils.fuse_modules(model, { { "1", "2" } })
local out = model(LewaTorch.tensor({ { 1, 2 } }))
print(table.concat(out.shape, " ")) -- 1 2
```

:::warning[Gotchas]

- In `Sequential.new({ ... })`, children are registered under keys `"1"`, `"2"`, and so on. To fuse by name, pass those keys.
- A wrong `mod` raises `fuse_modules: expected a Module`. An empty list raises `fuse_modules: modules_to_fuse must be a non-empty list of module-name lists`.
- An empty group raises `fuse_modules: each entry of modules_to_fuse must be a non-empty table of module names`. A non-string path raises `fuse_modules: module names must be strings`.
- A missing path raises `fuse_modules: module '<path>' not found`.

:::

### fuse_conv_bn_eval(conv, bn)

**Use case:** Plan a convolution plus batch-normalization merge while keeping the call safe in this version.

`conv` must be a module with a `weight` parameter, such as `Conv2d`, and `bn` must be a module with a `weight` parameter, such as `BatchNorm2d` with affine weights. The function checks both modules and returns `conv` unchanged. It does not read or change training mode.

```text
utils.fuse_conv_bn_eval(conv: Module, bn: Module) -> Module
```

```lua
local utils = NN.utils
local conv = Modules.Conv2d.new(1, 1, 1)
local bn = Modules.BatchNorm2d.new(1)
utils.fuse_conv_bn_eval(conv, bn)
print(table.concat(conv.weight.shape, " ")) -- 1 1 1 1
```

:::warning[Gotchas]

- A convolution without a `weight` parameter raises `fuse_conv_bn_eval: expected a convolution module with a weight parameter`.
- A batch-norm module without a `weight` parameter raises `fuse_conv_bn_eval: expected a batch-norm module with a weight parameter`.

:::

:::note[Note]

- No merge happens. The batch-norm module stays separate and runs as before.

:::

## Average weights with stochastic weight averaging (SWA)

**Stochastic weight averaging (SWA)** saves copies of a model's weights several times near the end of training and keeps their running average. A model with averaged weights often gives steadier results than one checkpoint. `NN.swa_utils` has three helpers:

- `AveragedModel` keeps the running average and runs the wrapped model with those averaged weights.
- `SWALR` slowly moves the learning rate toward a chosen lower value during the averaging phase.
- `update_bn` recomputes batch-normalization running statistics after averaging.

`NN.Optimizers.swa_utils` points to the same table as `NN.swa_utils`.

### AveragedModel.new(model, opts?)

**Use case:** Create an object that stores the running average of a model's parameters.

`model` must be a module with a `named_parameters` method. `opts` can include:

- `avg_fn`: a function `(avg, param, n) -> Tensor` that returns the new average from the old average `avg`, the current parameter `param`, and the count `n`. The default is `avg + (param - avg) / n`.
- `use_buffers`: accepted for compatibility. In this version only parameters are averaged, so this option has no effect.

The returned object has fields `module`, `n_averaged`, and the method set below. It is callable: `averaged(input)` runs `averaged:forward(input)`.

```text
NN.swa_utils.AveragedModel.new(model: Module, opts: { avg_fn: ((Tensor, Tensor, number) -> Tensor)?, use_buffers: boolean? }?) -> AveragedModel
```

```lua
local model = Modules.Linear.new(2, 1)
local averaged = NN.swa_utils.AveragedModel.new(model)
print(averaged.module == model) -- true
print(averaged.n_averaged) -- 0
```

:::warning[Gotchas]

- A value without `named_parameters` raises `AveragedModel.new: expected a Module with named_parameters`.
- A non-function `avg_fn` raises `AveragedModel: avg_fn must be a function`.
- The object holds a reference to the same `model` table. It does not copy the model.

:::

:::note[Note]

- `n_averaged` starts at `0` and rises by one on each call to `update_parameters`.

:::

### AveragedModel:update_parameters(model)

**Use case:** Add the current model weights to the running average after an optimizer step.

The function increases `n_averaged` by one. For each named parameter, the first call stores a detached copy and sets its count to `1`. Later calls set the count to `n`, then either call `avg_fn(oldAverage, param, n)` or apply the default update. It stores the new average with `requires_grad = false` and returns the averaged object.

```text
averaged:update_parameters(model: Module) -> AveragedModel
```

```lua
local model = Modules.Linear.new(2, 1)
local averaged = NN.swa_utils.AveragedModel.new(model)
averaged:update_parameters(model)
print(averaged.n_averaged) -- 1
```

:::tip[Tip]

- Call it once after each optimizer step in the SWA phase. Do not call it during normal training from the start.

:::

:::warning[Gotchas]

- A wrong `model` argument raises `AveragedModel:update_parameters: expected a Module`.
- An `avg_fn` that does not return a tensor raises `AveragedModel: avg_fn must return a Tensor`.
- The count `n` passed to `avg_fn` is `1` on the first stored value only by copying. On the second call `avg_fn` receives `2`. The default formula `avg + (param - avg) / n` needs `n` to start at `2` on that call.

:::

### AveragedModel:forward(...)

**Use case:** Run the model with the averaged weights instead of the live weights.

The function copies each averaged tensor into the matching live parameter, calls `module:forward(...)` with your arguments, copies the saved live values back, and returns the module output. If the wrapped forward raises an error, the original values are still restored and the same error is raised again. Names in the average that do not exist in the model are skipped.

```text
averaged:forward(...) -> ...
averaged(...) -> ...  -- same call
```

```lua
local model = Modules.Linear.new(2, 1)
local averaged = NN.swa_utils.AveragedModel.new(model)
averaged:update_parameters(model)
local x = LewaTorch.tensor({ { 1, 2 } })
local out = averaged:forward(x)
print(table.concat(out.shape, " ")) -- 1 1
```

:::warning[Gotchas]

- The setup calls create the averaged values. Without any `update_parameters` call, `forward` runs the model with its current live weights.
- The swap changes the live parameter tensors briefly. Do not train the same model at the same moment.
- `forward` does not turn off gradient recording. Wrap the call in `LewaTorch.with_no_grad(function() ... end)` or `LewaTorch.no_grad()` for evaluation. See [Autograd](./autograd.md).

:::

:::note[Note]

- Call it as `averaged:forward(x)` or `averaged(x)`. Both run the same code.

:::

### AveragedModel:state_dict()

**Use case:** Save the averaged weights, or copy them into another session.

The function returns a plain table that maps each parameter name to a detached copy of its averaged tensor. It does not include the live weights, the counts, or `n_averaged`.

```text
averaged:state_dict() -> {[string]: Tensor}
```

```lua
local model = Modules.Linear.new(2, 1)
local averaged = NN.swa_utils.AveragedModel.new(model)
averaged:update_parameters(model)
local state = averaged:state_dict()
print(table.concat(state.weight.shape, " ")) -- 1 2
```

:::note[Notes]

- Before any `update_parameters` call, the returned table is empty.
- Each tensor is a new detached copy. Changing the returned table does not change the averaged tensors.

:::

### AveragedModel:load_state_dict(state)

**Use case:** Restore averaged weights from a saved state table.

The function clears the current averages and counts. It stores a detached copy of every tensor entry in `state` under the same name. Non-tensor entries are skipped. It sets `n_averaged = 0` and returns the averaged object.

```text
averaged:load_state_dict(state: {[string]: Tensor}) -> AveragedModel
```

```lua
local model = Modules.Linear.new(2, 1)
local averaged = NN.swa_utils.AveragedModel.new(model)
averaged:load_state_dict({
    weight = LewaTorch.tensor({ { 5, 6 } }),
    bias = LewaTorch.tensor({ 7 }),
})
local loaded = averaged:state_dict()
print(table.concat(loaded.weight:to_table(), " ")) -- 5 6
```

:::warning[Gotchas]

- A non-table argument raises `AveragedModel:load_state_dict needs a table`.
- The function does not check parameter names or shapes. A wrong shape fails later when `forward` copies the tensor into the model parameter.

:::

:::note[Notes]

- `n_averaged` resets to `0`. The per-name counts are cleared, so the next `update_parameters` call stores a fresh first copy.
- The call to `state_dict` here only shows the loaded values. That method has its own section above.

:::

### SWALR(optimizer, swa_lr, anneal_epochs?, anneal_strategy?, last_epoch?)

**Use case:** Move the learning rate from its current value down to a lower target over several steps, then hold it there.

`optimizer` must have `get_lr` and `set_lr` methods, like every optimizer in `NN.Optimizers`. `swa_lr` is the target learning rate and must be greater than `0`. You can pass options as a table in the second slot instead of separate arguments.

- `anneal_epochs` defaults to `10` and must be a whole number of at least `1`.
- `anneal_strategy` is `"cos"` (default) or `"linear"`.
- `last_epoch` defaults to `-1` and must be a whole number of at least `-1`.

The returned scheduler has fields `optimizer`, `swa_lr`, `anneal_epochs`, `anneal_strategy`, `base_lr`, and `last_epoch`, plus the methods below. With the default `last_epoch = -1`, it immediately sets the optimizer learning rate to the starting value at step `0`, which is the optimizer's current rate.

```text
NN.swa_utils.SWALR(optimizer, swa_lr, anneal_epochs?, anneal_strategy?, last_epoch?) -> Scheduler
NN.swa_utils.SWALR(optimizer, { swa_lr: number, anneal_epochs: number?, anneal_strategy: string?, last_epoch: number? }) -> Scheduler
```

```lua
local model = Modules.Linear.new(2, 1)
local optimizer = NN.Optimizers.SGD(model:parameters(), { lr = 0.1 })
local scheduler = NN.swa_utils.SWALR(optimizer, 0.01)
print(scheduler.swa_lr) -- 0.01
print(scheduler.anneal_epochs) -- 10
print(scheduler.anneal_strategy) -- cos
```

:::warning[Gotchas]

- A bad optimizer raises `SWALR: expected an optimizer with get_lr and set_lr`.
- A non-positive target raises `SWALR: swa_lr must be > 0, got <value>`.
- A bad count raises `SWALR: anneal_epochs must be an integer >= 1, got <value>`. A bad strategy raises `SWALR: anneal_strategy must be 'cos' or 'linear', got <value>`. A bad start raises `SWALR: last_epoch must be an integer >= -1`.
- This is a function, not a class with `new`. Call `NN.swa_utils.SWALR(optimizer, ...)` directly.

:::

:::note[Note]

- The starting rate `base_lr` is read from `optimizer:get_lr()` when you create the scheduler.

:::

### SWALR:step(metric?)

**Use case:** Advance the scheduler by one step and set the optimizer learning rate for that step.

The function adds `1` to `last_epoch`, computes the rate for the new value, writes it with `optimizer:set_lr`, and returns the new rate. Until `last_epoch` reaches `anneal_epochs`, the rate moves along a cosine or linear path from `base_lr` to `swa_lr`. At or after `anneal_epochs`, it returns `swa_lr`. The optional `metric` argument is accepted and ignored.

```text
scheduler:step(metric: number?) -> number
```

```lua
local model = Modules.Linear.new(2, 1)
local optimizer = NN.Optimizers.SGD(model:parameters(), { lr = 0.1 })
local scheduler = NN.swa_utils.SWALR(optimizer, {
    swa_lr = 0.01,
    anneal_epochs = 2,
    anneal_strategy = "linear",
})
print(string.format("%.4f", scheduler:step())) -- 0.1000
print(string.format("%.4f", scheduler:step())) -- 0.0550
print(string.format("%.4f", scheduler:step())) -- 0.0100
```

:::warning[Gotchas]

- With `last_epoch = -1`, the first `step` moves to step `0`, which returns `base_lr` again. The cosine or linear movement starts at step `1`.
- The scheduler writes the rate with `optimizer:set_lr`. It does not run `optimizer:step()`.
- It returns a number, not `self`, so you cannot chain calls.

:::

### SWALR:get_lr()

**Use case:** Read the learning rate that the optimizer has right now.

The function returns `optimizer:get_lr()`.

```text
scheduler:get_lr() -> number
```

```lua
local model = Modules.Linear.new(2, 1)
local optimizer = NN.Optimizers.SGD(model:parameters(), { lr = 0.1 })
local scheduler = NN.swa_utils.SWALR(optimizer, 0.01)
print(string.format("%.4f", scheduler:get_lr())) -- 0.1000
```

:::tip[Tip]

- To compute and apply the next rate, call `scheduler:step()`.

:::

:::note[Note]

- This reads the optimizer rate directly. It does not compute a new rate from `last_epoch`.

:::

### SWALR:get_last_lr()

**Use case:** Read the last learning rate as a one-element list, in the same shape other schedulers return.

The function returns `{ optimizer:get_lr() }`.

```text
scheduler:get_last_lr() -> {number}
```

```lua
local model = Modules.Linear.new(2, 1)
local optimizer = NN.Optimizers.SGD(model:parameters(), { lr = 0.1 })
local scheduler = NN.swa_utils.SWALR(optimizer, 0.01)
local rates = scheduler:get_last_lr()
print(#rates) -- 1
print(string.format("%.4f", rates[1])) -- 0.1000
```

:::note[Notes]

- The list always has one entry because an optimizer here has one learning rate.
- The setup uses `SWALR` to build a scheduler. That function has its own section above.

:::

### SWALR:state_dict()

**Use case:** Save the scheduler progress with a training checkpoint.

The function returns a table with keys `last`, `base_lr`, `swa_lr`, `anneal_epochs`, `anneal_strategy`, `lr`, and `format = 1`. `lr` is the optimizer's current rate.

```text
scheduler:state_dict() -> SchedulerState
```

```lua
local model = Modules.Linear.new(2, 1)
local optimizer = NN.Optimizers.SGD(model:parameters(), { lr = 0.1 })
local scheduler = NN.swa_utils.SWALR(optimizer, 0.01)
local state = scheduler:state_dict()
print(state.format) -- 1
print(string.format("%.4f", state.swa_lr)) -- 0.0100
```

:::tip[Tip]

- Save the state with `LewaTorch.save(state)` and load it with `LewaTorch.load(blob)`. See [I/O and Serialization](./io.md).

:::

:::note[Note]

- `state.format` is `1` for this state layout.

:::

### SWALR:load_state_dict(incoming)

**Use case:** Resume a scheduler from a saved state table.

The function checks that `incoming` is a table. If it has a `format` field, the value must be `1`. It reads `last`, `base_lr`, `swa_lr`, and `lr`, updates the scheduler fields, sets the optimizer rate from `incoming.lr` when that field is present, and returns the scheduler.

```text
scheduler:load_state_dict(incoming: SchedulerState) -> Scheduler
```

```lua
local model = Modules.Linear.new(2, 1)
local optimizer = NN.Optimizers.SGD(model:parameters(), { lr = 0.1 })
local scheduler = NN.swa_utils.SWALR(optimizer, 0.05)
scheduler:load_state_dict({
    last = 2,
    base_lr = 0.1,
    swa_lr = 0.02,
    anneal_epochs = 4,
    anneal_strategy = "linear",
    lr = 0.02,
    format = 1,
})
print(scheduler.last_epoch) -- 2
print(string.format("%.4f", scheduler:get_lr())) -- 0.0200
```

:::warning[Gotchas]

- A non-table argument raises `SWALR load_state_dict needs a table`. A format other than `1` raises `SWALR unsupported scheduler state format`.
- A `last` value below `-1` raises `SWALR state .last must be >= -1`.
- This loader does not restore `anneal_epochs` or `anneal_strategy`. It keeps the values from the scheduler that receives the state.

:::

### update_bn(loader, model, device?, foreach?)

**Use case:** Recompute batch-normalization running statistics over a data set after SWA updates finish.

`loader` is a function that returns an iterator function, or a data loader table with a `batches()` method. The iterator returns batches until it returns `nil`. A batch is a table with an `inputs` field. The function runs `model:forward(batch.inputs)` once per batch, ignores targets, and runs without gradient recording. Batch-normalization layers in training mode update their running mean and variance from the inputs.

The function keeps the model's earlier training mode, sets training mode `true` for the pass, and restores the earlier mode at the end. The `device` and `foreach` arguments are accepted and ignored. It returns `model`.

```text
NN.swa_utils.update_bn(loader: (() -> iterator) | DataLoader, model: Module, device: Device?, foreach: boolean?) -> Module
```

```lua
local model = Modules.Linear.new(2, 1)
local batches = {
    { inputs = LewaTorch.tensor({ { 1, 2 } }) },
    { inputs = LewaTorch.tensor({ { 3, 4 } }) },
}
local function loader()
    local index = 0
    return function()
        index += 1
        return batches[index]
    end
end
local returned = NN.swa_utils.update_bn(loader, model)
print(returned == model) -- true
```

:::tip[Tip]

- Run it after the last `AveragedModel:update_parameters` call, and pass the model or averaged wrapper that you want to evaluate.

:::

:::warning[Gotchas]

- A model without `forward` or `train` raises `update_bn: expected a Module`. A loader that is neither a function nor a table with `batches` raises `update_bn: loader must be a function or a DataLoader with batches()`.
- The pass is random-safe and uses no gradients, but dropout layers inside the model are in training mode during the pass because the model runs in training mode. Use a loader of representative data.

:::

:::note[Note]

- A batch with no `inputs` field is skipped. A batch with an `inputs` field runs the model.

:::

## Combine the methods

These examples mix the helpers on this page, now that you know each one separately.

### Checkpointed layer stack

```lua
local model = Modules.Sequential.new({
    Modules.Linear.new(2, 2),
    Modules.ReLU.new(),
})
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }, { 2, 2 }, true)
local y = NN.Checkpoint.checkpoint(model, x)
y:sum():backward()
print(y.shape[1]) -- 2
print(x.grad ~= nil) -- true
```

### Matrix product with the root alias

```lua
local a = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local b = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local product = LewaTorch.einsum("ij,jk->ik", a, b)
print(table.concat(product:to_table(), " ")) -- 1 2 3 4
```

### Prune, run, then remove the mask

```lua
local prune = NN.utils.prune
local model = Modules.Linear.new(3, 1)
prune.l1_unstructured(model, "weight", 0.5)
print(prune.is_pruned(model)) -- true
local out = model(LewaTorch.tensor({ { 1, 2, 3 } }))
print(table.concat(out.shape, " ")) -- 1 1
prune.remove(model, "weight")
print(prune.is_pruned(model)) -- false
```

### Parametrize, run, then remove

```lua
local parametrize = NN.utils.parametrize
local model = Modules.Linear.new(2, 1)
local half = function(w)
    return w * 0.5
end
parametrize.register_parametrization(model, "weight", half)
local out = model(LewaTorch.tensor({ { 2, 4 } }))
print(table.concat(out.shape, " ")) -- 1 1
parametrize.remove_parametrizations(model, "weight")
print(parametrize.is_parametrized(model, "weight")) -- false
```

### Average two snapshots

```lua
local model = Modules.Linear.new(2, 1)
local averaged = NN.swa_utils.AveragedModel.new(model)
averaged:update_parameters(model)
averaged:update_parameters(model)
local state = averaged:state_dict()
print(table.concat(state.weight.shape, " ")) -- 1 2
print(averaged.n_averaged) -- 2
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `checkpoint: input 1 is not a Tensor` | A number, table, or `nil` was passed in a position that must hold a tensor. | Pass tensors only. Put other values inside the function or module. |
| A checkpointed segment fails with a type error during backward | The segment returned something other than one tensor. | Return one tensor from the segment. |
| Pruning removed every weight | `amount = 1` means a fraction of `1.0`, which is all entries. | Use `0.5` for half, or a whole count such as `2`. |
| `weight_norm: expects weight tensor with ndim >= 2` | The parameter is a one-dimensional bias. | Apply weight normalization only to a weight with at least two dimensions. |
| `parametrize.register_parametrization: parameter 'weight' is already parametrized` | Two parametrizations were registered on the same tensor. | Remove the first one first, or register only once. |
| `fuse_modules` or `fuse_conv_bn_eval` gives no speedup | This version has no fused kernels; both functions validate and return the input unchanged. | Keep the modules separate. Use fusion calls only as a plan for a future version. |
| `update_bn: loader must be a function or a DataLoader with batches()` | The loader argument is not a function or a loader table. | Pass a function that returns a batch iterator, or a `DataLoader`. |
| `SWALR: swa_lr must be > 0` | The target rate is zero or negative. | Pass a positive target such as `0.01`. |
| `AveragedModel:load_state_dict needs a table` | The saved state is not a table. | Pass the table from `AveragedModel:state_dict()`. |
| `SWALR state .last must be >= -1` | The saved `last` value is invalid. | Pass a saved state from `SWALR:state_dict()`. |

## Next steps

- [Neural Network Functions](./nn.md): the full tour of `LewaTorch.NN`.
- [Modules](./modules.md): create layers, register parameters and buffers, and register hooks.
- [Autograd](./autograd.md): gradients, `backward`, and no-grad scopes.
- [Optimizers and Schedulers](./optimizers.md): create the optimizer that `SWALR` controls.
- [I/O and Serialization](./io.md): save and load state tables.
- [Reference](./reference.md): the full function index.
