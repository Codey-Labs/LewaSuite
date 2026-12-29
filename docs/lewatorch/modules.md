---
description: "Use the base Module class: register parameters, buffers, and children, walk modules, set training mode and dtypes, save state, attach hooks, and group layers in containers."
---

# Modules

A module is a reusable box that transforms an input tensor. A module can hold numbers the model learns (parameters), saved values that are not learned (buffers), and child modules. You call a module like a function: `module(input)`.

This page covers the base `Module` class, the containers that group modules, and how to write your own module. Ready-made layers such as `Linear`, `ReLU`, and `Dropout` are covered in [Modules: layers](./modules-layers.md) and [Convolution and sequence layers](./modules-conv-sequence.md).

`LewaTorch.Module` is the same table as `LewaTorch.Modules.Module`.

:::info[Script setup]

Every example on this page assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

Here is a short preview. It uses the `Linear` layer, which the layer pages cover in detail:

```lua
local Modules = LewaTorch.Modules
local layer = Modules.Linear.new(2, 1)
local y = layer(LewaTorch.tensor({ { 1, 2 } }))
print(table.concat(y.shape, " ")) -- 1 1
```

## What a module holds

Plain words for the five fields that every module has:

| Field | Plain meaning | Type |
| --- | --- | --- |
| `_name` | The name of the module, used in error messages. Default `"Module"`. | `string` |
| `_parameters` | Values the model learns. An optimizer updates these. | `{[string]: Tensor}` |
| `_buffers` | Values the module keeps and saves, but the optimizer does not update. Examples: running averages and masks. | `{[string]: Tensor}` |
| `_modules` | Child modules that belong to this module. | `{[string]: Module}` |
| `_training` | The mode flag. `true` means training mode, `false` means evaluation mode. | `boolean` |

A module has three big ideas in plain words:

- **Parameters** are the learned numbers. A `Linear` layer has a `weight` parameter and a `bias` parameter. The optimizer changes them during training.
- **Buffers** are extra tensors that belong to the layer but are not learned. A batch-normalization layer stores running averages in buffers so it can use them later in evaluation mode. Buffers are saved in checkpoints.
- **Children** are other modules inside this module. A model made of three layers has three child modules. Walking the parent walks the children too.

A **state dict** is a table of names to tensors that holds every parameter and buffer of a module and its children. You save it and load it to keep the learned values.

**Training mode** and **evaluation mode** switch behavior for layers that act differently while learning. For example, dropout removes values only in training mode. The same model can switch between the two modes.

A **hook** is a function you attach to a module. The module calls your function at a known point, such as before `forward`. You use hooks to inspect or replace values without editing the module code.

A **container** is a module whose children are a list or a named group. Containers group layers so one call runs them all.

## Create a module

### Module.new(name?)

**Use case:** Make an empty base module. This is the starting point for a custom module or a quick test.

`Module.new` builds a module with empty parameter, buffer, and child tables. Training mode starts as `true`.

```text
Module.new(name: string?) -> Module
```

```lua
local m = LewaTorch.Module.new("Box")
print(m._name, m._training) -- Box true
```

:::warning[Gotcha]

- The base module has no `forward` method of its own. Calling it raises an error. Subclass it with `Module.Extend` or use a ready-made layer.

:::

:::note[Note]

- `name` is optional. The default is `"Module"`.

:::

### Module.Extend(base?)

**Use case:** Make your own module class that inherits every base `Module` method.

`Module.Extend` returns a new class table. The class inherits the base methods, gets a default `new(name?)` constructor, and calling an instance runs the base module call logic.

```text
Module.Extend(base: Module?) -> ModuleClass
```

```lua
local Module = LewaTorch.Module
local Scale = Module.Extend()

function Scale.new(factor)
    local self = setmetatable({
        _name = "Scale",
        _parameters = {},
        _buffers = {},
        _modules = {},
        _training = true,
    }, Scale)
    self.factor = factor or 1
    return self
end

function Scale:forward(input)
    return input:mul(self.factor)
end

local scale = Scale.new(2)
print(table.concat(scale(LewaTorch.tensor({ 1, 2 })).to_table(), " ")) -- 2 4
```

:::warning[Gotcha]

- `Extend` does not call an `init` function for you. Your own `new` must set the field table and the metatable as shown. The five fields in the example are required.

:::

:::note[Notes]

- You can pass a class to `base` so the new class looks up methods on that class. The provided `new` still creates the five base fields only.
- Every base method still works on the new class, including `parameters()`, `state_dict()`, and `train()`.

:::

### Module.BeginSkipInit()

**Use case:** Turn off random weight filling while a loader constructs a model whose weights it will overwrite at once.

Some constructors, such as `Linear`, `Conv2d`, and `Embedding`, fill new weights with random values. A loader that replaces every weight does not need that work. Wrap the construction in `BeginSkipInit` and `EndSkipInit`.

```text
Module.BeginSkipInit() -> boolean
```

```lua
local previous = LewaTorch.Module.BeginSkipInit()
print(previous, LewaTorch.Module._skipInit) -- false true
LewaTorch.Module.EndSkipInit(previous)
```

:::tip[Tips]

- Save the returned value and pass it to `Module.EndSkipInit` to restore the old state. The flag lives on the base `Module` table and is shared by all modules.
- Always pair the two calls, even when construction raises. This is an advanced helper; most scripts never need it.

:::

### Module.EndSkipInit(prev)

**Use case:** Restore the random-init switch to the value that `Module.BeginSkipInit` returned.

```text
Module.EndSkipInit(prev: boolean) -> ()
```

```lua
LewaTorch.Module._skipInit = true
LewaTorch.Module.EndSkipInit(false)
print(LewaTorch.Module._skipInit) -- false
```

:::warning[Gotcha]

- `prev` is the saved boolean, not `true` and `false` in a fixed order. Restoring a nested pair keeps the outer state correct.

:::

:::note[Note]

- The call sets the shared flag and returns nothing.

:::

### Module.ValidateRng(rng, name)

**Use case:** Check an optional random-number function passed to a constructor.

Constructors accept an optional `rng` function that returns a number in `[0, 1)`. They call this helper to check the value before using it.

```text
Module.ValidateRng(rng: (() -> number)?, name: string) -> ((() -> number)?)
```

```lua
local none = LewaTorch.Module.ValidateRng(nil, "Linear")
print(none == nil) -- true

local rng = function() return 0.5 end
print(LewaTorch.Module.ValidateRng(rng, "Linear") == rng) -- true
```

:::warning[Gotcha]

- A function returns unchanged. Any other value raises `<name> rng must be a function returning a number in [0,1), got <type>`.

:::

:::note[Note]

- `nil` means "use the shared `math.random` stream", so the helper returns `nil`.

:::

## Register state

### register_parameter(name, tensor)

**Use case:** Store a learned tensor on a module so optimizers and checkpoints find it.

```text
Module:register_parameter(name: string, tensor: Tensor) -> ()
```

```lua
local box = LewaTorch.Module.new("Box")
local w = LewaTorch.tensor({ 1, 2 })
box:register_parameter("weight", w)
print(box.weight == w) -- true
```

:::warning[Gotchas]

- `name` must be a non-empty string and `tensor` must be a `Tensor`. Other values raise an error that names the argument.
- Registration does not turn on gradient recording. Set `tensor.requires_grad = true` when the tensor should learn, as the `Linear` layer does.
- Size, buffer, and count methods walk registered entries only. A tensor stored in a plain field is invisible to them.

:::

:::note[Notes]

- Registering the same name again replaces the old entry. The tensor also becomes a field on the module, so `self.weight` works inside `forward`.
- Parameters are marked so optimizers accept them and refuse buffers.

:::

### register_buffer(name, tensor)

**Use case:** Store a non-learned tensor that belongs to the layer and is saved in checkpoints.

```text
Module:register_buffer(name: string, tensor: Tensor) -> ()
```

```lua
local box = LewaTorch.Module.new("Box")
local steps = LewaTorch.tensor({ 0 })
box:register_buffer("steps", steps)
print(box.steps == steps) -- true
```

:::tip[Tip]

- Registration does not change `requires_grad`. Keep buffers without gradients unless a layer needs otherwise.

:::

:::warning[Gotcha]

- A buffer is marked so an optimizer raises an error if you pass it as a parameter.

:::

:::note[Notes]

- The same name and type rules apply as for `register_parameter`.
- Buffers appear in `buffers()`, `named_buffers()`, and `state_dict()`. A dtype cast changes them too.

:::

### register_module(name, module)

**Use case:** Make another module a child so walks, mode switches, casts, and checkpoints include it.

```text
Module:register_module(name: string, module: Module) -> ()
```

```lua
local parent = LewaTorch.Module.new("Parent")
local child = LewaTorch.Modules.Linear.new(2, 1)
parent:register_module("fc", child)
print(parent.fc == child) -- true
```

:::warning[Gotchas]

- `module` must be a module table with `_modules`. Other values raise `register_module('<name>'): expected a Module, got <type>`.
- The call walks the new child first. It raises `register_module('<name>'): cycle detected, cannot register a module that already contains this module` when the child already contains this module, directly or through other children.

:::

:::note[Note]

- Registering the same name again replaces the old child. The child also becomes a field: `parent.fc` in the example.

:::

## Walk a module

### parameters(recurse?)

**Use case:** Get the list of parameter tensors to pass to an optimizer or inspect.

```text
Module:parameters(recurse: boolean?) -> {Tensor}
```

```lua
local layer = LewaTorch.Modules.Linear.new(2, 1, false)
print(#layer:parameters()) -- 1
```

:::tip[Tip]

- Recursion is on by default. Pass `false` to get only the parameters registered directly on this module.

:::

:::warning[Gotcha]

- The order follows table iteration and is not guaranteed. Use `named_parameters` when names matter.

:::

:::note[Note]

- The result is a flat array with no duplicate tensors. A parameter tied to two places appears once.

:::

### named_parameters(prefix?)

**Use case:** Get parameters with their dotted names, so you can tell which layer owns each one.

```text
Module:named_parameters(prefix: string?) -> {[string]: Tensor}
```

```lua
local layer = LewaTorch.Modules.Linear.new(2, 1)
local named = layer:named_parameters()
print(named.weight ~= nil, named.bias ~= nil) -- true true
```

:::warning[Gotcha]

- The iteration order is not guaranteed.

:::

:::note[Notes]

- Keys use dots for nested modules, such as `"1.weight"` under a `Sequential` container.
- A `prefix` string is added in front with a dot: `named_parameters("enc")` gives `"enc.weight"`.
- A shared child is listed under every registration path, so the same tensor can appear under more than one name.

:::

### buffers(recurse?)

**Use case:** Get the buffer tensors of a module, for saving, checking, or logging.

```text
Module:buffers(recurse: boolean?) -> {Tensor}
```

```lua
local norm = LewaTorch.Modules.BatchNorm1d.new(2)
print(#norm:buffers()) -- 3
```

:::tip[Tips]

- Recursion is on by default. Pass `false` for direct buffers only.
- Buffers never include parameters. Use `parameters()` for learned tensors.

:::

:::warning[Gotcha]

- The order is not guaranteed.

:::

:::note[Note]

- Shared child modules are visited once, so a shared buffer is not duplicated.

:::

### named_buffers(prefix?)

**Use case:** Get buffers with dotted names so checkpoints and logs stay readable.

```text
Module:named_buffers(prefix: string?) -> {[string]: Tensor}
```

```lua
local norm = LewaTorch.Modules.BatchNorm1d.new(2)
local named = norm:named_buffers()
print(table.concat(named.running_mean.shape, " ")) -- 2
```

:::warning[Gotcha]

- Shared children are visited once. The order is not guaranteed.

:::

:::note[Notes]

- Keys are dotted for children, such as `"1.running_mean"`.
- A `prefix` string is added with a dot before every key.

:::

### children()

**Use case:** Get the direct child modules of this module.

```text
Module:children() -> {[string]: Module}
```

```lua
local model = LewaTorch.Modules.Sequential.new({
    LewaTorch.Modules.Linear.new(2, 1),
    LewaTorch.Modules.ReLU.new(),
})
local kids = model:children()
print(kids["1"] ~= nil, kids["2"] ~= nil) -- true true
```

:::warning[Gotcha]

- The result is the live child table, not a copy. Adding or removing an entry changes the module.

:::

:::note[Notes]

- Only direct children are returned, not grandchildren.
- Keys are the names used when the children were registered.

:::

### named_children()

**Use case:** Get a copy of the direct child map, safe to change while you loop over it.

```text
Module:named_children() -> {[string]: Module}
```

```lua
local model = LewaTorch.Modules.Sequential.new({
    LewaTorch.Modules.Linear.new(2, 1),
    LewaTorch.Modules.ReLU.new(),
})
local kids = model:named_children()
print(kids["1"] ~= nil, kids["2"] ~= nil) -- true true
```

:::warning[Gotcha]

- The order is not guaranteed.

:::

:::note[Note]

- This returns a new map with the same names as `children()`. Changes to the copy do not change the module.

:::

### modules()

**Use case:** Get this module and all its descendants once each, for example to count modules or run a setup step.

```text
Module:modules() -> {Module}
```

```lua
local model = LewaTorch.Modules.Sequential.new({
    LewaTorch.Modules.Linear.new(2, 1),
    LewaTorch.Modules.ReLU.new(),
})
print(#model:modules()) -- 3
```

:::tip[Tip]

- Use `apply` when you want to call a function on every module; it visits in the same order style.

:::

:::note[Note]

- The result starts with this module, then visits descendants. Each reachable module appears once.

:::

### named_modules(prefix?)

**Use case:** Get modules keyed by path, so a diagnostic can name the module it found.

```text
Module:named_modules(prefix: string?) -> {[string]: Module}
```

```lua
local model = LewaTorch.Modules.Sequential.new({
    LewaTorch.Modules.Linear.new(2, 1),
    LewaTorch.Modules.ReLU.new(),
})
local named = model:named_modules()
print(named[""] == model, named["1"] ~= nil) -- true true
```

:::warning[Gotcha]

- Shared modules appear once. The order is not guaranteed.

:::

:::note[Notes]

- The root module uses the key `prefix` when you pass one, or `""` when you do not.
- Child keys use dots, such as `"1.self_attn"`.

:::

### get_submodule(target)

**Use case:** Reach a nested module by its dotted path.

```text
Module:get_submodule(target: string) -> Module
```

```lua
local block = LewaTorch.Modules.Sequential.new({ LewaTorch.Modules.ReLU.new() })
local model = LewaTorch.Modules.Sequential.new({ block })
local found = model:get_submodule("1.1")
print(found._name) -- ReLU
```

:::warning[Gotchas]

- An empty target `""` returns the module itself. A non-string target raises `get_submodule: target must be a string`.
- A missing path raises `get_submodule: module not found: '<target>' (missing '<part>')`. The message names the first part that failed.

:::

### get_parameter(target)

**Use case:** Reach one parameter by dotted name.

```text
Module:get_parameter(target: string) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Linear.new(2, 1)
local w = layer:get_parameter("weight")
print(table.concat(w.shape, " ")) -- 1 2
```

:::warning[Gotchas]

- A missing name raises `get_parameter: parameter not found: '<target>'` or `get_parameter: module not found in '<target>'`.
- The returned tensor is the live parameter, not a copy.

:::

:::note[Note]

- A target with no dot looks up a parameter of this module. A dotted target walks child modules first, for example `"1.weight"`.

:::

### get_buffer(target)

**Use case:** Reach one buffer by dotted name.

```text
Module:get_buffer(target: string) -> Tensor
```

```lua
local norm = LewaTorch.Modules.BatchNorm1d.new(2)
local mean = norm:get_buffer("running_mean")
print(table.concat(mean.shape, " ")) -- 2
```

:::warning[Gotchas]

- A missing name raises `get_buffer: buffer not found: '<target>'` or `get_buffer: module not found in '<target>'`.
- The returned tensor is the live buffer.

:::

:::note[Note]

- Dotted targets walk child modules first.

:::

### apply(fn)

**Use case:** Run one function on every reachable module, such as counting modules or changing a shared flag.

```text
Module:apply(fn: (Module) -> ()) -> Module
```

```lua
local model = LewaTorch.Modules.Sequential.new({
    LewaTorch.Modules.Linear.new(2, 2),
    LewaTorch.Modules.ReLU.new(),
})
local count = 0
model:apply(function()
    count += 1
end)
print(count) -- 3
```

:::warning[Gotchas]

- The return value of `fn` is ignored.
- A non-function raises `Module:apply expects a function`. The call returns the module.

:::

:::note[Note]

- Children are visited before their parent. Each reachable module is visited once.

:::

## Call a module

### __call(...)

**Use case:** Run a module on input and let its hooks run too.

Writing `module(input)` calls the `__call` metamethod. It runs forward pre-hooks, calls `forward` with all the arguments, runs forward hooks, and returns the output.

```text
Module:__call(...) -> ...  -- same inputs and output as the module forward
```

```lua
local model = LewaTorch.Modules.Sequential.new({
    LewaTorch.Modules.Linear.new(2, 1),
})
local out = model(LewaTorch.tensor({ { 1, 2 }, { 3, 4 } }))
print(table.concat(out.shape, " ")) -- 2 1
```

:::tip[Tip]

- Prefer `module(input)` over `module:forward(input)`. Only `__call` runs hooks.

:::

:::warning[Gotcha]

- Containers such as `Sequential` call each child with `:forward`. Hooks on a child do not fire when its parent container runs it. Call the child itself to fire its hooks.

:::

:::note[Note]

- All arguments are passed to `forward`. Most modules take one tensor, but some, such as `Bilinear`, take two inputs.

:::

### forward(input)

**Use case:** The method that a layer subclass fills in to define what the module computes.

The base `forward` has no computation. It raises an error. A custom module overrides it with `function MyModule:forward(input) ... end`.

```text
Module:forward(input: Tensor) -> Tensor
```

```lua
local blank = LewaTorch.Module.new("Blank")
local ok, err = pcall(function()
    return blank:forward(LewaTorch.tensor({ 1 }))
end)
print(ok, err) -- false Module:forward not implemented for Blank
```

:::tip[Tip]

- Call a module through `module(input)` when hooks must run.

:::

:::warning[Gotcha]

- The error message is `Module:forward not implemented for <name>`.

:::

:::note[Note]

- A subclass may accept more arguments or return several values, but then its `forward` signature is its own.

:::

## Training mode

### train(mode?)

**Use case:** Switch the module and all its children into training mode or evaluation mode.

```text
Module:train(mode: boolean?) -> Module
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local same = model:train(false)
print(same == model, model._training) -- true false
```

:::warning[Gotchas]

- A non-boolean raises `Module:train: mode must be true or false, got <type>`.
- A module that contains itself on the current path raises `Module:train cycle detected: '<name>' contains itself`.

:::

:::note[Notes]

- The default for `mode` is `true`. `nil` also means training mode.
- The call recurses through child modules and sets the same flag on all of them. A shared child is visited once.
- The call returns the module, so you can chain it.

:::

### eval()

**Use case:** Switch the module and all its children into evaluation mode.

```text
Module:eval() -> Module
```

```lua
local model = LewaTorch.Modules.Dropout.new(0.5)
model:eval()
print(model._training) -- false
```

:::tip[Tip]

- Call `model:eval()` before validation or inference. Layers such as `Dropout` and `BatchNorm1d` read the flag.

:::

:::warning[Gotcha]

- It takes no arguments. Any argument raises `Module:eval takes no arguments`.

:::

:::note[Note]

- `eval()` is the same as `train(false)` and returns the module.

:::

### is_training()

**Use case:** Read the current mode of a module.

```text
Module:is_training() -> boolean
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
print(model:is_training()) -- true
```

:::warning[Gotcha]

- The call reads the `_training` flag. It does not walk child modules; children have their own flags set by `train`.

:::

:::note[Note]

- Mode-dependent layers call this method inside their computation.

:::

## Dtypes

### set_dtype(dtype)

**Use case:** Change the number type of every parameter, gradient, and buffer in a module and its children.

```text
Module:set_dtype(dtype: DType | string) -> Module
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model:set_dtype("float64")
print(model.weight.dtype == LewaTorch.Enums.DType.Float64) -- true
```

:::warning[Gotchas]

- An unknown name raises `set_dtype: unknown dtype '<name>'; known names are ...`. A value of the wrong type raises `set_dtype: expected a dtype enum value or dtype name, got <value> (<type>)`.
- Cast only modules with floating parameters if you plan to train them. Optimizers reject non-floating parameters.

:::

:::note[Notes]

- Accepts a dtype enum value or a dtype name such as `"float64"`.
- Existing `.grad` tensors are converted too, so a later backward pass writes into the new type.
- The call recurses into children and returns the module.

:::

### to(target)

**Use case:** Cast a module by dtype name or enum, or pass `"cpu"` from code written for other libraries.

```text
Module:to(target: DType | string) -> Module
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model:to("float64")
print(model.weight.dtype == LewaTorch.Enums.DType.Float64) -- true
```

:::warning[Gotchas]

- Any other string raises `Module:to: unsupported device '<target>' (LewaTorch tensors live on CPU only; pass a dtype to cast)`. This includes unknown dtype names.
- A value that is neither a string nor a valid dtype raises `Module:to: expected a dtype or dtype name, got <type>`.

:::

:::note[Notes]

- A dtype name or enum is handed to `set_dtype`.
- `"cpu"` in any letter case returns the module unchanged, because all tensors live on CPU.

:::

### float()

**Use case:** Set a module back to the default 32-bit floating type.

```text
Module:float() -> Module
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model:float()
print(model.weight.dtype == LewaTorch.Enums.DType.Float32) -- true
```

:::note[Note]

- Same as `model:set_dtype("float32")`. Returns the module.

:::

### double()

**Use case:** Use 64-bit floating numbers when you need more precision.

```text
Module:double() -> Module
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model:double()
print(model.weight.dtype == LewaTorch.Enums.DType.Float64) -- true
```

:::note[Note]

- Same as `model:set_dtype("float64")`. Returns the module.

:::

### half()

**Use case:** Cast a module to 16-bit floating numbers.

```text
Module:half() -> Module
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model:half()
print(model.weight.dtype == LewaTorch.Enums.DType.Float16) -- true
```

:::tip[Tip]

- Use a floating type that your operations support before you train with it.

:::

:::note[Note]

- Same as `model:set_dtype("float16")`. Returns the module.

:::

### bfloat16()

**Use case:** Cast a module to the brain floating-point type.

```text
Module:bfloat16() -> Module
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model:bfloat16()
print(model.weight.dtype == LewaTorch.Enums.DType.BFloat16) -- true
```

:::note[Note]

- Same as `model:set_dtype("bfloat16")`. Returns the module.

:::

### int()

**Use case:** Cast a module to 32-bit integers, for modules that hold integer data.

```text
Module:int() -> Module
```

```lua
local box = LewaTorch.Module.new("Box")
box:register_buffer("ids", LewaTorch.tensor({ 1, 2 }))
box:int()
print(box.ids.dtype == LewaTorch.Enums.DType.Int32) -- true
```

:::warning[Gotcha]

- Do not use integer modules for gradient training. Optimizers reject non-floating parameters.

:::

:::note[Note]

- Same as `model:set_dtype("int32")`. Returns the module.

:::

### long()

**Use case:** Cast a module to 64-bit integers, for token IDs and class indices.

```text
Module:long() -> Module
```

```lua
local box = LewaTorch.Module.new("Box")
box:register_buffer("ids", LewaTorch.tensor({ 1, 2 }))
box:long()
print(box.ids.dtype == LewaTorch.Enums.DType.Int64) -- true
```

:::tip[Tip]

- Keep trainable parameters in a floating type.

:::

:::note[Note]

- Same as `model:set_dtype("int64")`. Returns the module.

:::

### bool()

**Use case:** Cast a module to Boolean values, for modules that hold masks.

```text
Module:bool() -> Module
```

```lua
local box = LewaTorch.Module.new("Box")
box:register_buffer("mask", LewaTorch.tensor({ 1, 0 }))
box:bool()
print(box.mask.dtype == LewaTorch.Enums.DType.Bool) -- true
```

:::tip[Tip]

- Keep trainable parameters in a floating type.

:::

:::note[Note]

- Same as `model:set_dtype("bool")`. Returns the module.

:::

## Gradients and memory

### requires_grad_(flag?)

**Use case:** Freeze or unfreeze all floating parameters in a module and its children.

```text
Module:requires_grad_(flag: boolean?) -> Module
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model:requires_grad_(false)
print(model.weight.requires_grad, model.bias.requires_grad) -- false false
```

:::warning[Gotcha]

- The default for `flag` is `true`. A non-boolean raises `requires_grad_: flag must be true or false`.

:::

:::note[Notes]

- Only floating parameters are changed. Buffers keep their flags.
- The call returns the module. An optimizer skips parameters without gradients.

:::

### share_memory()

**Use case:** Satisfy code that expects this method. It changes nothing in LewaTorch.

```text
Module:share_memory() -> Module
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
print(model:share_memory() == model) -- true
```

:::note[Note]

- The call returns the same module and does not copy tensors. All LewaTorch tensors already live in local CPU memory.

:::

### zero_grad(recurse?, set_to_none?)

**Use case:** Clear the gradients of this module, a subtree, or every child.

```text
Module:zero_grad(recurse: boolean?, set_to_none: boolean?) -> ()
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model(LewaTorch.tensor({ { 1, 2 } })):sum():backward()
print(model.weight.grad ~= nil) -- true
model:zero_grad()
print(model.weight.grad == nil) -- true
```

:::tip[Tip]

- In a training loop, `optimizer:zero_grad()` is the usual choice. Use this method to clear only a subtree.

:::

:::note[Notes]

- Both options default to `true`. Recursion is on and gradients are dropped.
- `set_to_none = true` drops the gradient reference. `set_to_none = false` zeroes the existing gradient tensor in place and keeps its memory.
- `recurse = false` clears only parameters registered directly on this module.
- Shared modules are visited once. The call returns nothing.

:::

## Checkpoints

### state_dict()

**Use case:** Collect every parameter and buffer of a module and its children by name for saving.

```text
Module:state_dict() -> {[string]: Tensor}
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local state = model:state_dict()
print(table.concat(state.weight.shape, " "), state.bias ~= nil) -- 1 2 true
```

:::warning[Gotchas]

- The map holds the live tensors, not copies. Clone or serialize the state when you need a frozen snapshot.
- State dict hooks can add keys or change the table. Every key must be a string and every value must be a `Tensor`.
- `#state_dict()` is `0` because the result is a map, not an array. Use `state_names()` to loop in order.

:::

:::note[Note]

- Keys are dotted names for children, such as `"1.weight"`. Parameters win when a buffer has the same name.

:::

### state_names()

**Use case:** Get the state dict keys in sorted order so loops are repeatable.

```text
Module:state_names() -> {string}
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
print(table.concat(model:state_names(), " ")) -- bias weight
```

:::note[Notes]

- The list is built from `state_dict()` and sorted.
- The list changes if a layer has no bias or if state dict hooks add keys.

:::

### load_state_dict(state, strict?)

**Use case:** Copy saved values into a module with matching names, shapes, and dtypes.

```text
Module:load_state_dict(state: {[string]: Tensor}, strict: boolean?) -> ()
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local state = {
    weight = LewaTorch.tensor({ { 3, 4 } }),
    bias = LewaTorch.tensor({ 5 }),
}
model:load_state_dict(state)
print(table.concat(model.weight:to_table(), " "), table.concat(model.bias:to_table(), " ")) -- 3 4 5
```

:::warning[Gotchas]

- `state` must be a table. Every key must be a string and every value must be a `Tensor`.
- Every key must match a parameter or buffer of the module. An unknown key raises `parameter not found: <key>` or `module not found: <key>`, even with `strict = false`.
- Shape and dtype must match exactly. A wrong shape raises `load_state_dict shape mismatch for '<key>'`, and a wrong dtype raises `load_state_dict dtype mismatch for '<key>'`.
- Keys load one by one. If a later key fails, earlier keys are already copied.
- `strict` defaults to `true`. With strict on, missing parameters raise `load_state_dict is missing N parameter(s): ...`.
- Pass `strict = false` only for a deliberate partial load. Unknown keys and wrong shapes still raise.

:::

:::note[Note]

- Missing buffers are exempt from strict mode. The module warns with the buffer names and leaves those buffers unchanged. This lets an old checkpoint load after a layer gains a buffer.

:::

## Hooks

Each hook register method returns a **handle** with a `remove()` method. Call `handle:remove()` to detach the hook. Calling `remove` again is safe. Hooks run in registration order.

A **forward pre-hook** runs before `forward`. A **forward hook** runs after `forward`. A **full backward hook** watches the gradient of the module output. A **state dict hook** runs while `state_dict()` builds its table.

### register_forward_pre_hook(hook)

**Use case:** Inspect or replace the arguments of a module before `forward` runs.

```text
Module:register_forward_pre_hook(hook: (mod: Module, args: PackedArgs) -> PackedArgs?) -> HookHandle
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model:register_forward_pre_hook(function(mod, args)
    print("input shape", table.concat(args[1].shape, " ")) -- input shape 1 2
end)
model(LewaTorch.tensor({ { 1, 2 } }))
```

:::warning[Gotchas]

- Return `nil` to keep the arguments. Return a packed table or a plain array to replace them. Any other return raises `forward pre-hook must return nil or an argument table`.
- A non-function raises `register_forward_pre_hook: hook must be a function, got <type>`.
- Hooks on a child do not fire when a container such as `Sequential` calls the child with `:forward`.

:::

:::note[Note]

- `args` is a packed table: `args.n` is the argument count and `args[1]` is the first argument.

:::

### register_forward_hook(hook)

**Use case:** Inspect or replace the output of a module after `forward` runs.

```text
Module:register_forward_hook(hook: (mod: Module, args: PackedArgs, output: RuntimeValue) -> RuntimeValue?) -> HookHandle
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model:register_forward_hook(function(mod, args, output)
    print("output shape", table.concat(output.shape, " ")) -- output shape 1 1
end)
model(LewaTorch.tensor({ { 1, 2 } }))
```

:::warning[Gotcha]

- A non-function raises `register_forward_hook: hook must be a function, got <type>`.

:::

:::note[Notes]

- Return `nil` to keep the output. Return a value to replace it.
- `args` holds the packed arguments that reached `forward`.

:::

### register_full_backward_hook(hook)

**Use case:** Watch or replace the gradient that reaches a module output during `backward`.

```text
Module:register_full_backward_hook(hook: (mod: Module, gradInput: Tensor?, gradOutput: Tensor?) -> Tensor?) -> HookHandle
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
model:register_full_backward_hook(function(mod, gradInput, gradOutput)
    print(gradInput == nil, gradOutput ~= nil) -- true true
end)
local out = model(LewaTorch.tensor({ { 1, 2 } }))
out:sum():backward()
```

:::tip[Tip]

- The hook is attached through a forward hook. Remove the handle when debugging is done; hooks add work to each pass.

:::

:::warning[Gotchas]

- `gradInput` is always `nil`. `gradOutput` is the gradient of the module output.
- The hook attaches to the first output tensor. If the output is a table or array of tensors, only the first tensor is watched.
- A non-function raises `register_full_backward_hook: hook must be a function, got <type>`.

:::

:::note[Note]

- Return a tensor to replace `gradOutput`, or `nil` to keep it.

:::

### register_state_dict_hook(hook)

**Use case:** Add a key to a state dict or rename a key before saving.

```text
Module:register_state_dict_hook(hook: (mod: Module, state: {[string]: Tensor}, prefix: string, metadata: {[string]: Tensor}) -> {[string]: Tensor}?) -> HookHandle
```

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local handle = model:register_state_dict_hook(function(mod, state, prefix)
    if prefix == "" then
        state.step = LewaTorch.tensor({ 1 })
    end
    return state
end)
local state = model:state_dict()
print(state.step:get({ 1 })) -- 1
handle:remove()
local after = model:state_dict()
print(after.step == nil) -- true
```

:::tip[Tip]

- Keep scalar metadata outside the state dict; the state dict accepts tensors only.

:::

:::warning[Gotchas]

- Return `nil` to keep the table as it is, or return a table to replace it. A non-table return raises `Module:state_dict: hook must return a table or nil, got <type>`.
- Every key must be a string and every value must be a `Tensor`. A bad value raises `Module:state_dict: hook entry '<key>' must be a Tensor, got <type>`.

:::

:::note[Note]

- The hook runs for the root and every reachable child. `prefix` is the dotted path of that module; the root path is `""`. `metadata` is an empty table for the call.

:::

## Containers and helpers

### Sequential

**Use case:** Run a list of layers one after another in a fixed order.

```text
Sequential.new(modules: {Module}) -> Sequential
seq:add_module(name: string, module: Module) -> Sequential
```

```lua
local model = LewaTorch.Modules.Sequential.new({
    LewaTorch.Modules.Linear.new(2, 4),
    LewaTorch.Modules.ReLU.new(),
    LewaTorch.Modules.Linear.new(4, 1),
})
local out = model(LewaTorch.tensor({ { 1, 2 } }))
print(table.concat(out.shape, " ")) -- 1 1
```

:::warning[Gotchas]

- `new` needs a table of modules. A bad entry raises `Sequential modules[i] must be a Module, got <type>`.
- `forward` calls each child's `forward` in list order. Child hooks do not run.

:::

:::note[Notes]

- Children are registered under the string keys `"1"`, `"2"`, and so on. Parameters, buffers, and state dicts work through the base methods.
- `add_module(name, module)` registers a child under any name and adds it to the end of the run order. It returns the sequence. The run order is append order, not name order.

:::

### ModuleList

**Use case:** Hold a list of modules that you index by number and that also has a default forward pass.

```text
ModuleList.new(modules: {Module}?) -> ModuleList
list:append(module: Module) -> ModuleList
list:extend(modules: {Module}) -> ModuleList
list:get(index: number) -> Module?
list:forward(input: Tensor) -> Tensor
#list -> number
```

```lua
local blocks = LewaTorch.Modules.ModuleList.new({
    LewaTorch.Modules.Linear.new(2, 2),
    LewaTorch.Modules.ReLU.new(),
})
blocks:append(LewaTorch.Modules.Linear.new(2, 1))
print(#blocks, blocks:get(3) ~= nil) -- 3 true
```

:::warning[Gotchas]

- `append` and `extend` return the list. `append` raises `ModuleList:append expects a Module` for a bad entry.
- `forward` passes the input through every module in order using each module's `forward`. Child hooks do not run.

:::

:::note[Notes]

- Children are registered under `"1"`, `"2"`, and so on. `#list` returns the count.
- `get(index)` returns the module at that 1-based list position, or `nil` when the index is out of range.

:::

### ModuleDict

**Use case:** Hold modules under names and run them in the order you added them.

```text
ModuleDict.new(modules: {[string]: Module}?) -> ModuleDict
dict:set(key: string, module: Module) -> ModuleDict
dict:get(key: string) -> Module?
dict:keys() -> {string}
dict:items() -> {{string, Module}}
dict:forward(input: Tensor) -> Tensor
#dict -> number
```

```lua
local dict = LewaTorch.Modules.ModuleDict.new({
    scale = LewaTorch.Modules.Linear.new(2, 2),
})
dict:set("act", LewaTorch.Modules.ReLU.new())
local names = dict:keys()
print(#dict, names[1], names[2]) -- 2 scale act
```

:::warning[Gotchas]

- `set` registers the child and adds the key at the end on first use. Setting an existing key replaces its module and keeps the key position. A bad module raises `ModuleDict:set expects a Module`.
- `forward` chains all modules in key insertion order and returns the final output. Child hooks do not run.
- A table passed to `new` is read with table iteration, so its key order is not guaranteed. Use `set` after `new()` when order matters.

:::

:::note[Notes]

- `keys()` returns a copy of the key list in insertion order. `items()` returns an array of `{ key, module }` pairs in the same order.
- `get` returns `nil` for an unknown key.

:::

### ParameterList

**Use case:** Hold a numbered group of parameter tensors inside a module.

```text
ParameterList.new(params: {Tensor}?) -> ParameterList
list:append(param: Tensor) -> ParameterList
list:extend(params: {Tensor}) -> ParameterList
list:get(index: number) -> Tensor?
#list -> number
```

```lua
local params = LewaTorch.Modules.ParameterList.new({
    LewaTorch.tensor({ 1, 2 }),
})
params:append(LewaTorch.tensor({ 3 }))
print(#params, table.concat(params:get(2).shape, " ")) -- 2 1
```

:::warning[Gotchas]

- `append` raises `ParameterList:append expects a Tensor` for a bad value.
- A `ParameterList` has no `forward`. Calling it runs the base `forward`, which raises an error.

:::

:::note[Notes]

- Tensors are registered as parameters under `"1"`, `"2"`, and so on, so `parameters()` and `state_dict()` include them.
- `get(index)` returns the tensor at that 1-based position, or `nil` when the index is out of range.

:::

### ParameterDict

**Use case:** Hold a named group of parameter tensors inside a module.

```text
ParameterDict.new(params: {[string]: Tensor}?) -> ParameterDict
dict:set(key: string, param: Tensor) -> ParameterDict
dict:get(key: string) -> Tensor?
dict:keys() -> {string}
#dict -> number
```

```lua
local params = LewaTorch.Modules.ParameterDict.new()
params:set("bias", LewaTorch.tensor({ 1, 2 }))
print(params:get("bias") ~= nil, params:keys()[1]) -- true bias
```

:::warning[Gotchas]

- `set` adds a new key at the end. Replacing an existing key keeps the key position. A bad value raises `ParameterDict:set expects a Tensor`.
- A `ParameterDict` has no `forward`. Calling it raises the base error.

:::

:::note[Notes]

- Tensors are registered as parameters under the string key, so `parameters()` and `state_dict()` include them.
- `keys()` returns a copy of the key list in insertion order.

:::

### Parameter.new(data, requiresGrad?)

**Use case:** Make a standalone parameter tensor when you need one outside a module.

```text
Parameter.new(data: Tensor | number | table, requiresGrad: boolean?) -> Tensor
Parameter(data, requiresGrad?) -> Tensor   -- same function, callable form
```

```lua
local p = LewaTorch.Modules.Parameter({ 1, 2 })
print(table.concat(p.shape, " "), p.requires_grad) -- 2 true
```

:::tip[Tip]

- `requiresGrad` defaults to `true`. Pass `false` to keep gradients off.

:::

:::note[Notes]

- A `Tensor` input is cloned. A number becomes a 0-D tensor. A nested table becomes a new tensor with inferred shape.
- The result is a plain `Tensor`, not a module. You can store it in a `ParameterList`, register it on a module, or pass it to an optimizer in a list.

:::

### Identity

**Use case:** A layer with no effect that returns its input unchanged. Use it as a placeholder in a model slot.

```text
Identity.new() -> Identity
Identity:forward(input: Tensor) -> Tensor
```

```lua
local layer = LewaTorch.Modules.Identity.new()
local x = LewaTorch.tensor({ 1, 2 })
local y = layer(x)
print(y == x) -- true
```

:::warning[Gotchas]

- `forward` returns the same tensor object. It does not copy.
- A non-tensor input raises `Identity:forward: input must be a Tensor, got <type>`.

:::

:::note[Note]

- It has no parameters or buffers.

:::

### Flatten

**Use case:** Merge a range of dimensions into one dimension.

```text
Flatten.new(start_dim: number?, end_dim: number?) -> Flatten
Flatten:forward(input: Tensor) -> Tensor
```

```lua
local flatten = LewaTorch.Modules.Flatten.new(2)
local y = flatten(LewaTorch.tensor({ { { 1, 2 }, { 3, 4 } } }))
print(table.concat(y.shape, " ")) -- 1 4
```

:::warning[Gotchas]

- A dimension that is out of range raises `Flatten: start_dim=<s> and end_dim=<e> are out of range for input with ndim=<nd> (need 1 <= start_dim <= end_dim <= ndim)`.
- Non-integer constructor values raise `Flatten start_dim must be an integer, got <value>` (or `end_dim`).

:::

:::note[Notes]

- `start_dim` defaults to `1`. `end_dim` defaults to the last dimension of the input.
- Negative dimension numbers count from the end. `-1` means the last dimension.

:::

### Unflatten

**Use case:** Split one dimension into several dimensions.

```text
Unflatten.new(dim: number, unflattened_size: {number}) -> Unflatten
Unflatten:forward(input: Tensor) -> Tensor
```

```lua
local unflatten = LewaTorch.Modules.Unflatten.new(2, { 2, 2 })
local y = unflatten(LewaTorch.tensor({ { 1, 2, 3, 4 } }))
print(table.concat(y.shape, " ")) -- 1 2 2
```

:::warning[Gotchas]

- `unflattened_size` must be a non-empty table of integers. One entry may be `-1`; the module works out that size from the input.
- Other entries must be at least `1`. A second `-1` raises `Unflatten unflattened_size can contain at most one -1`.
- `dim` may be negative to count from the end. The size at `dim` must divide evenly by the product of the known entries.
- A bad input shape raises `Unflatten: input dimension <d> has size <size>, which cannot be unflattened to size [<sizes>]`.

:::

:::note[Note]

- The class has no parameters. Its forward uses reshape.

:::

## Put it together: build a custom module

This section combines the methods above. Each example is a complete script body.

### Custom module with a parameter and a buffer

```lua
local LewaTorch = require(workspace.LewaTorch)
local Module = LewaTorch.Module

local ScaledSum = Module.Extend()

function ScaledSum.new(size)
    local self = setmetatable({
        _name = "ScaledSum",
        _parameters = {},
        _buffers = {},
        _modules = {},
        _training = true,
    }, ScaledSum)
    local weight = LewaTorch.ones({ size })
    weight.requires_grad = true
    self:register_parameter("weight", weight)
    self:register_buffer("calls", LewaTorch.zeros({ 1 }))
    return self
end

function ScaledSum:forward(input)
    return input:mul(self.weight)
end

local layer = ScaledSum.new(2)
local out = layer(LewaTorch.tensor({ { 3, 4 } }))
print(table.concat(out:to_table(), " ")) -- 3 4
print(#layer:parameters(), #layer:buffers()) -- 1 1
print(layer:state_names()[1], layer:state_names()[2]) -- calls weight
```

### Freeze one child and check it

```lua
local LewaTorch = require(workspace.LewaTorch)
local Modules = LewaTorch.Modules

local model = Modules.Sequential.new({
    Modules.Linear.new(2, 4),
    Modules.ReLU.new(),
    Modules.Linear.new(4, 1),
})

local first = model:get_submodule("1")
first:requires_grad_(false)
print(first:parameters()[1].requires_grad) -- false
print(model:get_submodule("3"):parameters()[1].requires_grad) -- true
```

### Save and load a model state dict

```lua
local LewaTorch = require(workspace.LewaTorch)
local Modules = LewaTorch.Modules

local function buildModel()
    return Modules.Sequential.new({
        Modules.Linear.new(2, 4),
        Modules.ReLU.new(),
        Modules.Linear.new(4, 1),
    })
end

local model = buildModel()
local blob = LewaTorch.save(model:state_dict())

local copy = buildModel()
copy:load_state_dict(LewaTorch.load(blob))

print(copy:state_names()[1]) -- 1.bias
print(copy(LewaTorch.tensor({ { 1, 2 } })).ndim) -- 2
```

### Switch modes around validation

```lua
local LewaTorch = require(workspace.LewaTorch)
local Modules = LewaTorch.Modules

local model = Modules.Sequential.new({
    Modules.Linear.new(2, 4),
    Modules.Dropout.new(0.5),
    Modules.Linear.new(4, 1),
})

model:eval()
print(model:is_training()) -- false
local validation = model(LewaTorch.tensor({ { 1, 2 } }))
model:train()
print(model:is_training()) -- true
print(table.concat(validation.shape, " ")) -- 1 1
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Module:forward not implemented for Module` | A base module or a container without `forward` was called. | Extend the module and define `forward`, or use a layer class. |
| `parameter not found` when loading a state dict | The checkpoint has a key the model does not know, or the name changed. | Keep matching names. Inspect keys with `state_names()`. |
| `load_state_dict shape mismatch` | The checkpoint comes from a model with a different layer size. | Load into a model with the same shapes. |
| A weight is missing from `parameters()` | The tensor was stored in a plain field, not registered. | Call `register_parameter`. |
| A running statistic is not saved | The tensor was stored in a plain field, not registered. | Call `register_buffer`. |
| An optimizer raises an error about a buffer | A buffer was passed as a trainable parameter. | Pass `parameters()` or the module, never `buffers()`. |
| Dropout still drops values in validation | `model:eval()` was not called. | Set eval mode before validation and restore `train()` after. |
| Hooks on a child layer do not fire | A container calls the child with `:forward`. | Call the child directly, or attach the hook to the container. |
| `register_module cycle detected` | A module would contain itself through its children. | Break the cycle before registering. |
| Saved state changes after more training | `state_dict()` returns live tensors. | Clone or serialize the state when you need a snapshot. |

## Next steps

- [Modules: layers](./modules-layers.md): core layers, activation modules, dropout, and normalization modules.
- [Convolution and sequence layers](./modules-conv-sequence.md): convolutions, pooling, padding, recurrent layers, attention, transformer blocks, and lazy layers.
- [Autograd](./autograd.md): how parameters get gradients.
- [Optimizers and Schedulers](./optimizers.md): update parameters from gradients.
- [I/O and Serialization](./io.md): save and load values and state dicts.
- [Reference](./reference.md): the full class and method index.
