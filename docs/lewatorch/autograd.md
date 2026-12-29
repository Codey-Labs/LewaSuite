---
description: "Learn LewaTorch autograd from scratch: gradients, backward, no-grad scopes, hooks, custom Functions, autograd.grad, gradcheck, mixed precision, and functional transforms."
---

# Autograd

Autograd is the part of LewaTorch that computes gradients. A gradient tells you how much a result changes when one input changes a little. Training a model uses gradients to adjust its numbers so the result gets better.

This page starts from zero. It explains what a gradient is, then documents each method and function that controls gradients, one at a time. Each section ends with the related calls, and the final recipes combine them.

Before you read this page, read [Tensors](./tensors.md). You do not need to know machine learning or any other library.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Start here: gradients in plain words

### What is a gradient?

A tensor is a grid of numbers. See [Tensors](./tensors.md) for an introduction.

A gradient is a slope. Imagine a function `f(x) = x * x`. At `x = 3`, the result is `9`. If `x` moves by a tiny amount `e`, the result moves by about `6 * e`. So the gradient of `f` at `3` is `6`.

For a tensor with many elements, there is one gradient value per element. If the output is one number and the input is a tensor with shape `{3}`, the gradient has shape `{3}` too. Each gradient entry says how much the output changes when that input entry changes.

### How LewaTorch records a graph

When a tensor has `requires_grad = true`, each operation on it saves a note. The note says which tensors went in and how to compute the gradient for each input. The chain of notes is called the computation graph.

Calling `backward()` on a result walks this chain in reverse. It starts with a seed value for the result. It applies each saved gradient rule and adds the results into the `.grad` field of the leaf tensors.

### Leaf tensors and intermediate tensors

A leaf tensor is a tensor that has no recorded parents. You create leaf tensors with `LewaTorch.tensor({...}, shape, true)`. A tensor you get by an operation, such as `x:mul(2)`, is an intermediate tensor. It has a recorded parent.

By default, only leaf tensors keep `.grad`. Intermediate tensors can keep it when you call `retain_grad()` before backward.

### Why training needs gradients

A model has parameters, which are tensors with `requires_grad = true`. A loss function measures how wrong the model is. The gradient of the loss tells you how each parameter should move to lower the loss. An optimizer reads `.grad` and changes the parameter values. See [Optimizers and Schedulers](./optimizers.md).

### Key terms

| Term | Meaning |
| --- | --- |
| Gradient | How much a result changes when one input changes a little. |
| `requires_grad` | A flag on a tensor. When true, operations on the tensor record a graph. |
| Computation graph | The chain of saved operations that leads from inputs to a result. |
| Leaf tensor | A tensor with no recorded parents, such as one you create yourself. |
| Intermediate tensor | A tensor produced by an operation on a tensor that requires grad. |
| Seed | The starting gradient that `backward()` uses for a result. It is `1` for a one-element result. |
| Accumulation | Adding a new gradient to the `.grad` value that is already stored. |
| `detach` | Make a tensor that shares the same numbers but has no graph history. |
| No-grad mode | A state where operations do not record a graph. |

## Choose which tensors need gradients

### requires_grad_

**Use case:** Turn gradient recording on or off for one tensor after you create it.

Pass `true` in the `requires_grad` slot of a constructor to set the flag at creation. Call `requires_grad_(flag)` when you create the tensor first and decide later.

```text
tensor:requires_grad_(flag: boolean) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 })
print(x.requires_grad) -- false
x:requires_grad_(true)
print(x.requires_grad) -- true
```

:::warning[Gotchas]

- Only floating-point tensors can require grad. Calling `requires_grad_(true)` on an integer or boolean tensor raises an error. The default dtype, `Float32`, is floating point.
- `flag` must be a boolean. A number or string raises an error.

:::

:::note[Notes]

- The method returns the same tensor, so you can chain calls.
- Operations on a tensor with `requires_grad = false` do not record a graph, unless another input in the same operation requires grad.

:::

### is_leaf

**Use case:** Check whether a tensor is a leaf tensor before you read or change its gradient.

```text
tensor:is_leaf() -> boolean
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y = x:mul(2)
print(x:is_leaf(), y:is_leaf()) -- true false
```

:::note[Notes]

- `is_leaf()` returns true when the tensor has no recorded parents.
- A tensor made by an operation is also a leaf when the operation did not record a graph. For example, `y = x:mul(2)` is a leaf when `x.requires_grad` is `false`.
- Fresh tensors and detached tensors are leaves.

:::

## Compute gradients with backward

### backward

**Use case:** Run a backward pass from a result to fill `.grad` on the tensors that require grad.

For a result with one element, call `backward()` with no arguments. The seed is `1`. The pass adds the gradient to each leaf tensor's `.grad` field.

```text
tensor:backward(opts?: Tensor | BackwardOptions, legacyCachePath?: boolean) -> ()
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, true)
local loss = x:sum()
loss:backward()
print(loss:item()) -- 6
print(table.concat(x.grad:to_table(), " ")) -- 1 1 1
```

With `x = {1, 2, 3}`, the output `loss = x:sum()` has one element. The gradient of the sum with respect to each element is `1`.

For a result with more than one element, pass a seed with the same shape. Pass it as a tensor, or as a table with a `grad` field:

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y = x:mul(3)
y:backward({ grad = LewaTorch.tensor({ 2, 1 }) })
print(table.concat(x.grad:to_table(), " ")) -- 6 3
```

`BackwardOptions` has these fields:

| Field | Type | Effect |
| --- | --- | --- |
| `grad` | `Tensor?` | Seed gradient for the result. Required when the result has more than one element. |
| `cachePath` | `boolean?` | Reuse a cached traversal order for the graph. Default `false`. |
| `retainGraph`, `retain_graph` | `boolean?` | Keep the graph so you can run backward through it again. Default `false`. |
| `createGraph`, `create_graph` | `boolean?` | Record the backward pass itself, for higher-order gradients. Default `false`. |

`retainGraph`/`retain_graph` and `createGraph`/`create_graph` are true aliases: either name works. The second argument, `legacyCachePath`, is an older boolean form of `cachePath`. Prefer the table form.

:::warning[Gotchas]

- `backward()` adds to `.grad`. Call `zero_grad()` before the pass when you want a fresh gradient.
- Without a seed, a result with more than one element raises `backward: grad required for non-scalar tensor with shape {...}; call sum()/mean() first or pass { grad = ... }`.
- The seed must be a floating-point tensor. An integer seed raises an error. Cast it with `:float()` first.
- The seed shape must match the result shape. The library treats shape `{}` and `{1}` as the same shape for a one-element result. Any other shape raises `backward: grad shape mismatch of {...}, expected {...}`.
- An options key that is not in the table above raises `backward: unknown option '<key>'; expected grad, cachePath, retain_graph or create_graph`.
- After a pass without `retainGraph`, the graph is freed. A later pass through the same result raises `backward: graph has been freed; pass retain_graph=true to reuse a graph`, or an error that names the freed operation.
- `createGraph` needs grad mode to be enabled. Use it outside `with_no_grad` or `no_grad()`.
- `createGraph` works only for operations with recorded derivative rules. Supported operations include `add`, `sub`, `mul`, `div`, `neg`, `pow`, `matmul`, `dot`, `mv`, `outer`, `bmm`, `addmm`, `sum`, `mean`, `exp`, `log`, `sqrt`, `abs`, `square`, `clamp`, `sin`, `cos`, `transpose`, `permute`, `reshape`, `expand`, `map`, `map2`, and `repeat_tensor`. Other operations raise `<op> does not support create_graph yet`.
- Do not use in-place methods on tensors in a graph during forward. Use out-of-place methods or run evaluation code inside `with_no_grad`.

:::

### backward_async

**Use case:** Schedule a backward pass and wait for it without blocking the current call.

```text
tensor:backward_async(opts?: Tensor | BackwardOptions, legacyCachePath?: boolean) -> Promise
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local loss = x:sum()
local task = loss:backward_async()
task:await()
print(table.concat(x.grad:to_table(), " ")) -- 1 1
```

:::tip[Tip]

- It returns a `Promise`. Call `task:await()` before you read `.grad`, or connect a callback to the promise.

:::

:::warning[Gotcha]

- If the pass fails, the promise rejects with the same error that `backward` raises.

:::

:::note[Note]

- `backward_async` accepts the same options as `backward`.

:::

### zero_grad

**Use case:** Clear the stored gradient on a tensor so the next backward pass starts fresh.

```text
tensor:zero_grad() -> ()
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
x:sum():backward()
print(table.concat(x.grad:to_table(), " ")) -- 1 1
x:zero_grad()
print(x.grad) -- nil
```

:::tip[Tip]

- Call `zero_grad()` at the start of a training step, before forward and backward. Optimizers have a matching `zero_grad()` that clears every parameter they own.

:::

:::warning[Gotcha]

- It clears only the reference that this tensor holds. If other code holds the gradient tensor, that other reference still has the numbers. Use `release_grad()` when you want to drop the storage too.

:::

:::note[Note]

- `zero_grad()` sets this tensor's `.grad` field to `nil`. It does not change the tensor values or the graph.

:::

### release_grad

**Use case:** Drop the stored gradient and release its storage back to the memory pool.

```text
tensor:release_grad() -> boolean
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
x:sum():backward()
print(x:release_grad()) -- true
print(x.grad) -- nil
print(x:release_grad()) -- false
```

:::tip[Tip]

- Use `zero_grad()` for normal training loops. Use `release_grad()` when you want the gradient memory back right away.

:::

:::warning[Gotcha]

- If another live tensor shares the gradient storage, such as a view you kept, the call raises `release_grad: gradient is still referenced (...); drop views before releasing`. Drop the views first and try again.

:::

:::note[Note]

- It returns `true` when a gradient was released, and `false` when `.grad` was already `nil`.

:::

### retain_grad

**Use case:** Keep `.grad` on an intermediate tensor so you can read it after backward.

```text
tensor:retain_grad() -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local hidden = x:mul(3)
hidden:retain_grad()
hidden:sum():backward()
print(table.concat(hidden.grad:to_table(), " ")) -- 1 1
print(table.concat(x.grad:to_table(), " ")) -- 3 3
```

:::warning[Gotcha]

- Call `retain_grad()` before backward. Calling it after backward does not restore the lost gradient.

:::

:::note[Notes]

- The method returns the tensor, so you can chain calls.
- Intermediate gradients are useful for debugging and for reports that need to look inside a model. Most training code reads only leaf gradients.
- `retain_grad()` marks the tensor. It does not create a graph or change `requires_grad`.

:::

### register_hook

**Use case:** Watch or replace the gradient that reaches a tensor during backward.

```text
tensor:register_hook(hook: (grad: Tensor) -> Tensor?) -> { remove: () -> () }
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local handle = x:register_hook(function(grad)
    print(table.concat(grad:to_table(), " ")) -- 2 2
    return grad
end)
local loss = x:mul(2):sum()
loss:backward()
handle:remove()
```

The hook runs when the backward pass arrives at the tensor. It receives the incoming gradient. Return a tensor to replace that gradient, or return `nil` to keep it.

:::tip[Tip]

- `register_hook` returns a handle. Call `handle:remove()` when you no longer need the hook.

:::

:::warning[Gotchas]

- A replacement tensor must have the same shape as the original gradient. A wrong type or shape raises an error during backward.
- A hook that keeps a large tensor in a closure can hold memory after training. Remove hooks when you are done.
- A hook is for diagnostics or custom scaling. Do not use hooks to drive normal training logic.

:::

:::note[Note]

- Hooks run in the order you registered them. Each hook sees the gradient returned by the previous hook.

:::

## Remove tensors from the graph

### detach

**Use case:** Get a tensor with the same numbers and no graph history.

```text
tensor:detach() -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y = x:detach()
print(x.requires_grad, y.requires_grad) -- true false
```

:::tip[Tip]

- Call `clone()` instead when you need independent storage. See [Tensors](./tensors.md).

:::

:::warning[Gotcha]

- `detach()` shares storage with the source tensor. It does not copy the numbers. If you change the detached tensor in place, the source tensor changes too.

:::

:::note[Notes]

- The detached tensor is a leaf. Operations on it do not connect to the source tensor's graph.
- A common use is to prepare inputs for a second computation, or to store a copy of an intermediate value without keeping the graph alive.

:::

### detach_

**Use case:** Remove graph history from this tensor in place.

```text
tensor:detach_() -> Tensor
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local same = x:detach_()
print(same == x, x.requires_grad) -- true false
```

:::warning[Gotcha]

- Do not call `detach_()` on a tensor that other parts of the graph still need. Use `detach()` when you want a separate tensor without history.

:::

:::note[Notes]

- This method changes the tensor itself and returns the same tensor.
- It sets `requires_grad` to `false` and clears the recorded operation and parents.

:::

## Control grad recording

Normally, operations on tensors that require grad record a graph. You can turn recording off for evaluation or data preparation.

### no_grad

**Use case:** Turn off gradient recording for the rest of the script until you turn it back on.

```text
LewaTorch.no_grad() -> ()
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
LewaTorch.no_grad()
local y = x:mul(2)
print(y.requires_grad) -- false
LewaTorch.enable_grad()
```

:::tip[Tips]

- Call `enable_grad()` or `set_grad_enabled(true)` to turn recording back on.
- Prefer `with_no_grad(fn)` when the code can raise an error, because the scoped form always restores the old state.

:::

:::warning[Gotcha]

- `no_grad()` changes the global flag. It does not restore the old value later.

:::

:::note[Note]

- Tensor values are unchanged. Only the recording of new operations stops.

:::

### enable_grad

**Use case:** Turn gradient recording back on after you turned it off.

```text
LewaTorch.enable_grad() -> ()
```

```lua
LewaTorch.no_grad()
LewaTorch.enable_grad()
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y = x:mul(2)
print(y.requires_grad) -- true
```

:::tip[Tip]

- Prefer `with_grad(fn)` when you want recording on for one block only.

:::

:::warning[Gotcha]

- `enable_grad()` changes the global flag. It does not restore an earlier value.

:::

:::note[Note]

- Recording is on by default when you require LewaTorch.

:::

### set_grad_enabled

**Use case:** Set the global grad flag to a value you choose.

```text
LewaTorch.set_grad_enabled(flag: boolean) -> ()
```

```lua
LewaTorch.set_grad_enabled(false)
print(LewaTorch.is_grad_enabled()) -- false
LewaTorch.set_grad_enabled(true)
print(LewaTorch.is_grad_enabled()) -- true
```

:::warning[Gotchas]

- The change is global and immediate. Use the scoped forms to restore the old value automatically.
- A boolean is expected. Pass `true` or `false`.

:::

:::note[Note]

- `set_grad_enabled(false)` has the same effect as `no_grad()`. `set_grad_enabled(true)` has the same effect as `enable_grad()`.

:::

### is_grad_enabled

**Use case:** Read the current global grad flag.

```text
LewaTorch.is_grad_enabled() -> boolean
```

```lua
print(LewaTorch.is_grad_enabled()) -- true
```

:::note[Notes]

- The flag starts as `true` when the module loads.
- Inside `with_no_grad`, it returns `false`. Inside `with_grad`, it returns `true`.
- This reads the global state. A model in `eval()` mode does not change it. See [Modules](./modules.md) for `eval()`.

:::

### with_no_grad

**Use case:** Run a function with gradient recording off, then restore the old state.

```text
LewaTorch.with_no_grad(fn: () -> ...) -> ...
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y = LewaTorch.with_no_grad(function()
    return x:mul(2)
end)
print(y.requires_grad) -- false
print(LewaTorch.is_grad_enabled()) -- true
```

:::tip[Tip]

- Use it for evaluation, metric computation, data preparation, and weight copying.

:::

:::note[Notes]

- It returns every value that `fn` returns.
- It restores the previous flag when `fn` returns and also when `fn` raises an error.
- Scoped switches nest. An inner `with_grad` can turn recording on inside a `with_no_grad` block, and the outer state comes back afterward.

:::

### with_grad

**Use case:** Run a function with gradient recording on, then restore the old state.

```text
LewaTorch.with_grad(fn: () -> ...) -> ...
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y = LewaTorch.with_no_grad(function()
    return LewaTorch.with_grad(function()
        return x:mul(3)
    end)
end)
print(y.requires_grad) -- true
```

:::tip[Tip]

- Use it when you disabled grad around a large block and need one part to record a graph.

:::

:::warning[Gotcha]

- The same job can be done with `no_grad()` and `enable_grad()`, but those calls do not restore the old state on error.

:::

:::note[Note]

- It returns every value that `fn` returns and restores the previous flag, even when `fn` raises.

:::

## Anomaly checks

### LewaTorch.autograd.detect_anomaly(fn?)

**Use case:** Find gradients that contain `NaN` or infinity during backward.

```text
LewaTorch.autograd.detect_anomaly(fn?: () -> ...) -> ... | wrapper
```

```lua
local ok = pcall(function()
    LewaTorch.autograd.detect_anomaly(function()
        local x = LewaTorch.tensor({ 0, 2 }, { 2 }, true)
        local loss = x:sqrt():sum()
        loss:backward()
    end)
end)
print(ok) -- false
```

The square root of `0` is `0`. Its gradient is infinite at `0`. With anomaly checks on, backward raises an error such as `anomaly: non-finite gradient at bwd sqrt shape=[2]`.

Call it with no function to get a wrapper that you can reuse:

```lua
local checked = LewaTorch.autograd.detect_anomaly()
local y = checked(function()
    return LewaTorch.tensor({ 4 }):sqrt()
end)
print(y:item()) -- 2
```

:::tip[Tip]

- You can also set the global `anomaly` option in `LewaTorch.SetConfig`. The scoped form is safer because it restores the old state.

:::

:::warning[Gotcha]

- Anomaly checking costs extra work because it scans gradients. Turn it on around the suspect code only.

:::

:::note[Notes]

- The check looks at gradients during backward: the incoming gradient for an operation and the gradient stored on a leaf tensor. It does not scan forward values.
- The flag is restored when the function returns and also when it raises.
- `NaN` means "not a number". Infinity is a value larger than every finite number, such as `math.huge`.

:::

## Use the autograd namespace

`LewaTorch.autograd` is a table with these functions: `grad`, `backward`, `Function`, `gradcheck`, and `detect_anomaly`. It also holds `Function.new` and `Function.apply`.

`detect_anomaly` is in [Anomaly checks](#lewatorchautograddetect_anomalyfn) above.

### LewaTorch.autograd.grad(outputs, inputs, grad_outputs?, opts?)

**Use case:** Compute gradients and return them directly, without changing the stored `.grad` values.

```text
LewaTorch.autograd.grad(outputs: Tensor | {Tensor}, inputs: Tensor | {Tensor}, grad_outputs?: Tensor | {Tensor}, opts?: { allow_unused: boolean?, create_graph: boolean? }) -> Tensor? | {Tensor?}
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y = x:pow(2):sum()
local g = LewaTorch.autograd.grad(y, x)
print(table.concat(g:to_table(), " ")) -- 2 4
print(x.grad) -- nil
```

With `x = {1, 2}`, `y = 1^2 + 2^2 = 5`, and the gradient is `2 * x = {2, 4}`. The call restores the `.grad` fields it touched, so `x.grad` is still `nil`.

Pass a table of inputs to get a table of gradients back:

```lua
local a = LewaTorch.tensor({ 2, 3 }, { 2 }, true)
local b = LewaTorch.tensor({ 4, 5 }, { 2 }, true)
local loss = a:mul(b):sum()
local grads = LewaTorch.autograd.grad(loss, { a, b })
print(table.concat(grads[1]:to_table(), " ")) -- 4 5
print(table.concat(grads[2]:to_table(), " ")) -- 2 3
```

For a result with more than one element, pass a seed in `grad_outputs`. With several outputs, pass one seed per output in the same order:

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y = x:mul(3)
local g = LewaTorch.autograd.grad(y, x, LewaTorch.tensor({ 2, 1 }))
print(table.concat(g:to_table(), " ")) -- 6 3
```

:::warning[Gotchas]

- The options table accepts `allow_unused` and `create_graph`. Both must be boolean.
- An input that does not require grad raises `autograd.grad: input <i> does not require grad (set allow_unused=true to get nil)` unless you pass `allow_unused = true`, which gives `nil` for that input.
- An input that requires grad but is not used by any output raises `autograd.grad: input <i> was not used in the graph (set allow_unused=true to get nil)` unless `allow_unused = true`.
- A result with more than one element needs a seed. Without one, the call raises `autograd.grad: grad_outputs must be given for non-scalar output <i>`.
- The number of gradients in `grad_outputs` must match the number of outputs. A mismatch raises `autograd.grad: grad_outputs must match outputs length`.
- The returned gradients are detached unless you pass `create_graph = true`. With `create_graph = true`, grad mode must be enabled, and the returned gradients have their own graph so you can differentiate again.

:::

:::note[Notes]

- When `inputs` is one tensor, the result is one tensor (or `nil`). When `inputs` is a table, the result is a table with one entry per input.
- The call keeps the graph alive while it works and restores the `.grad` values on the graph when it finishes. You do not need `retain_graph` for this function.

:::

### LewaTorch.autograd.backward(tensors, grad_tensors?, opts?)

**Use case:** Run one backward pass over one output or over a list of outputs, filling `.grad` on leaves.

```text
LewaTorch.autograd.backward(tensors: Tensor | {Tensor}, grad_tensors?: Tensor | {Tensor}, opts?: { retain_graph: boolean?, create_graph: boolean? }) -> ()
```

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y1 = x:mul(2):sum()
local y2 = x:mul(5):sum()
LewaTorch.autograd.backward({ y1, y2 })
print(table.concat(x.grad:to_table(), " ")) -- 7 7
```

Each output adds its gradient to the shared leaves. Here each element gets `2 + 5 = 7`.

Pass `grad_tensors` when any output has more than one element:

```lua
local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local y = x:mul(3)
LewaTorch.autograd.backward(y, LewaTorch.tensor({ 2, 1 }))
print(table.concat(x.grad:to_table(), " ")) -- 6 3
```

:::tip[Tips]

- Use `autograd.backward` when you have several loss terms that do not fit into one summed tensor. Use `loss:backward()` for the usual single scalar loss.
- For a list of outputs, the call keeps the graph alive between outputs so later outputs can still reach shared operations. Pass `retain_graph = true` to keep the graph after the whole call. Pass `create_graph = true` to record the backward pass for higher-order gradients.

:::

:::warning[Gotchas]

- `grad_tensors` must be a tensor or a table of tensors in the same order as `tensors`. The counts must match, or the call raises `autograd.backward: grad_tensors must match tensors length`.
- A non-scalar output without a seed raises `autograd.backward: grad_tensors must be given for non-scalar output <i>`.
- `backward` adds to existing `.grad` values. Clear them before a new set of passes if you want fresh gradients.

:::

### LewaTorch.autograd.gradcheck(fn, inputs, eps?, atol?, rtol?)

**Use case:** Check that the gradients of a function or a custom Function are correct.

```text
LewaTorch.autograd.gradcheck(fn: (...Tensor) -> Tensor, inputs: Tensor | {Tensor}, eps?: number, atol?: number, rtol?: number) -> boolean
```

`gradcheck` compares the gradients from the graph with "finite differences". A finite difference moves one input element by a small amount `eps`, runs `fn` again, and divides the change in the result by the change in the input. When the two values match within tolerance, the gradient is likely correct.

```lua
local ok = LewaTorch.autograd.gradcheck(
    function(x)
        return x:pow(3):sum()
    end,
    { LewaTorch.tensor({ 2, -1 }, { 2 }, nil, LewaTorch.Enums.DType.Float64) }
)
print(ok) -- true
```

:::warning[Gotchas]

- `fn` must accept the checked inputs and return one `Tensor`. If the result has more than one element, `gradcheck` sums it before comparing.
- An `eps` that is too small for a `Float32` tensor picks up rounding noise. Use `Float64` inputs for the tightest defaults.

:::

:::note[Notes]

- `inputs` can be one tensor or a table. Each input is cloned and detached, so the call does not change your tensors.
- Default `eps`, `atol`, and `rtol`:

:::

| Input dtypes | Default `eps` | Default `atol` | Default `rtol` |
| --- | --- | --- | --- |
| All inputs `Float64` | `1e-6` | `1e-4` | `1e-3` |
| Any other dtype | `1e-3` | `1e-3` | `5e-3` |

- A mismatch raises an error such as `gradcheck failed at input 1 element 1: analytic=4 numeric=4.00001 (atol=0.0001 rtol=0.001)`.
- `eps` must be positive. An empty `inputs` list raises `gradcheck: inputs must not be empty`.
- On success, `gradcheck` returns `true`. It raises on failure instead of returning `false`.

## Write a custom autograd Function

Built-in operations cover most needs. If you want an operation with your own forward code and your own gradient rule, wrap it in an `autograd.Function`.

### LewaTorch.autograd.Function

**Use case:** Create a reusable operation with custom forward and backward rules.

```text
LewaTorch.autograd.Function(forward: (ctx, ...Tensor) -> Tensor, backward: (ctx, grad: Tensor) -> Tensor | {Tensor?}) -> FunctionObject
LewaTorch.autograd.Function.new(forward, backward) -> FunctionObject
```

`Function(forward, backward)` and `Function.new(forward, backward)` are the same constructor. The forward function receives a context table `ctx` and the inputs. It must return one `Tensor`. The backward function receives `ctx` and the incoming gradient. It returns one gradient per input (or a table of gradients).

```lua
local Square = LewaTorch.autograd.Function(
    function(ctx, x)
        ctx.save_for_backward(x)
        return x:mul(x)
    end,
    function(ctx, grad)
        return grad:mul(ctx.saved_tensors[1]):mul(2)
    end
)

local x = LewaTorch.tensor({ 2, 3 }, { 2 }, true)
local y = Square:apply(x)
y:sum():backward()
print(table.concat(x.grad:to_table(), " ")) -- 4 6
```

:::warning[Gotchas]

- Both arguments must be functions. Any other type raises `autograd.Function.new expects forward and backward functions`.
- The forward function must return a `Tensor`. Any other result raises `autograd.Function: forward must return a Tensor`.
- The backward function must return a tensor or a table of tensors. The number of gradients must be one per input, or one per input that requires grad. Any other count raises an `autograd.Function: backward returned ... gradient(s) ...` error.
- Each returned gradient must have the same shape as its input. A wrong shape raises `autograd.Function: backward gradient for input <i> has shape {...}, expected {...}`.
- Return `nil` for an input that needs no gradient. Returning a non-tensor gradient raises an error.

:::

:::note[Note]

- The Function records a graph only when at least one input requires grad and grad mode is enabled. Otherwise `apply` returns the forward result with no graph.

:::

### LewaTorch.autograd.Function.apply

**Use case:** Run a Function on inputs. You can call it on a Function object or pass the forward and backward functions directly.

```text
functionObject:apply(...inputs: Tensor) -> Tensor
LewaTorch.autograd.Function.apply(forward: function, backward: function, ...inputs: Tensor) -> Tensor
```

```lua
local x = LewaTorch.tensor({ 2 }, { 1 }, true)
local y = LewaTorch.autograd.Function.apply(
    function(ctx, v)
        ctx.save_for_backward(v)
        return v:mul(v)
    end,
    function(ctx, grad)
        return grad:mul(ctx.saved_tensors[1]):mul(2)
    end,
    x
)
y:sum():backward()
print(x.grad:item()) -- 4
```

:::tip[Tip]

- The object form `Square:apply(x)` suits a Function you use many times. The direct form `Function.apply(forward, backward, x)` suits a one-off operation.

:::

:::warning[Gotcha]

- `apply` expects at least one argument after the functions or object. A wrong call raises `autograd.Function.apply expects (forward, backward, ...) or (fnObject, ...)`.

:::

:::note[Notes]

- The output tensor records the custom backward rule. When no input requires grad, or when grad mode is off, the forward code still runs and returns its tensor, but no graph is attached.
- Non-tensor arguments are passed to forward. Their `needs_input_grad` entry is `false`.

:::

### ctx.save_for_backward

**Use case:** Store input tensors during forward so backward can read them.

```text
ctx:save_for_backward(...tensors: Tensor) -> TensorPack
```

```lua
local Scale = LewaTorch.autograd.Function(
    function(ctx, x, factor)
        ctx.save_for_backward(x, factor)
        return x:mul(factor)
    end,
    function(ctx, grad)
        local x = ctx.saved_tensors[1]
        local factor = ctx.saved_tensors[2]
        return { grad:mul(factor), grad:mul(x) }
    end
)

local x = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local factor = LewaTorch.tensor({ 3, 4 }, { 2 }, true)
local out = Scale:apply(x, factor)
out:sum():backward()
print(table.concat(x.grad:to_table(), " ")) -- 3 4
print(table.concat(factor.grad:to_table(), " ")) -- 1 2
```

:::warning[Gotchas]

- Save the tensors that your backward rule needs. Forward values that are not saved are gone by the time backward runs.
- Saving tensors keeps references to them. Do not save more than backward needs if memory matters.
- The backward function does not receive the original inputs. Read them from `ctx.saved_tensors`.

:::

:::note[Note]

- The pack is stored on `ctx.saved_tensors`. It is available only after you call `save_for_backward`.

:::

### ctx.saved_tensors

**Use case:** Read the tensors you saved in forward.

```text
ctx.saved_tensors: TensorPack?   -- { n: number, [number]: Tensor }
```

```lua
local Echo = LewaTorch.autograd.Function(
    function(ctx, x)
        ctx.save_for_backward(x)
        return x:mul(x)
    end,
    function(ctx, grad)
        local saved = ctx.saved_tensors
        print(saved.n) -- 1
        return grad:mul(saved[1]):mul(2)
    end
)

local x = LewaTorch.tensor({ 3 }, { 1 }, true)
local y = Echo:apply(x)
y:sum():backward()
print(x.grad:item()) -- 6
```

:::warning[Gotcha]

- `ctx.saved_tensors` is `nil` until you call `ctx.save_for_backward`.

:::

:::note[Notes]

- The pack has a field `n` with the number of saved tensors, and entries `1` to `n` in the order you saved them.
- Read entries by position in forward order: `saved[1]` is the first tensor you passed to `save_for_backward`.

:::

### ctx.needs_input_grad

**Use case:** Check which inputs require grad so backward can return the right gradients.

```text
ctx.needs_input_grad: {boolean}
```

```lua
local AddScaled = LewaTorch.autograd.Function(
    function(ctx, a, b, scale)
        return a:add(b:mul(scale))
    end,
    function(ctx, grad)
        print(ctx.needs_input_grad[1], ctx.needs_input_grad[2], ctx.needs_input_grad[3]) -- true true false
        local ga = if ctx.needs_input_grad[1] then grad else nil
        local gb = if ctx.needs_input_grad[2] then grad else nil
        return { ga, gb }
    end
)

local a = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local b = LewaTorch.tensor({ 3, 4 }, { 2 }, true)
local out = AddScaled:apply(a, b, 2)
out:sum():backward()
print(table.concat(a.grad:to_table(), " ")) -- 1 1
print(table.concat(b.grad:to_table(), " ")) -- 1 1
```

:::tip[Tip]

- Use the flags to skip work in backward for inputs that do not need a gradient.

:::

:::note[Notes]

- `ctx.needs_input_grad[i]` is `true` when input `i` is a tensor with `requires_grad = true`. A number, string, or tensor without grad gets `false`.
- The table has one entry per input, in call order.
- A backward function can return a table with one entry per input (with `nil` where no gradient is needed), or a table with one entry per input that requires grad. In the example above, three inputs are passed but only two need gradients, so a table of two gradients is accepted.

:::

## Mixed precision helpers

Mixed precision means using smaller number formats, such as `Float16` or `BFloat16`, for some values while keeping `Float32` for others. Smaller formats use less memory.

In LewaTorch, `autocast` tracks an autocast flag and a target dtype. It does not downcast kernels, because tensors run in their own dtype on CPU. Use it to test code paths that check autocast state.

`GradScaler` scales the loss up before backward, scales gradients down before the optimizer step, skips steps with non-finite gradients, and adjusts the scale over time.

### LewaTorch.amp.is_autocast_enabled()

**Use case:** Read whether autocast is currently on.

```text
LewaTorch.amp.is_autocast_enabled() -> boolean
```

```lua
print(LewaTorch.amp.is_autocast_enabled()) -- false
```

:::warning[Gotcha]

- `set_autocast_enabled(flag)` changes the global flag without restoring it.

:::

:::note[Notes]

- The flag starts as `false`.
- Inside `LewaTorch.amp.autocast(fn)`, it is `true` by default.

:::

### LewaTorch.amp.get_autocast_dtype()

**Use case:** Read the target dtype that autocast uses.

```text
LewaTorch.amp.get_autocast_dtype() -> DType
```

```lua
print(LewaTorch.amp.get_autocast_dtype() == LewaTorch.Enums.DType.Float16) -- true
```

:::tip[Tip]

- Compare the returned value with `LewaTorch.Enums.DType` values.

:::

:::warning[Gotcha]

- `autocast` does not change the dtype of tensors you make inside it. Create tensors with the dtype you want.

:::

:::note[Note]

- The default target dtype is `Float16`.

:::

### LewaTorch.amp.set_autocast_enabled(flag)

**Use case:** Turn the global autocast flag on or off.

```text
LewaTorch.amp.set_autocast_enabled(flag: boolean) -> ()
```

```lua
LewaTorch.amp.set_autocast_enabled(true)
print(LewaTorch.amp.is_autocast_enabled()) -- true
LewaTorch.amp.set_autocast_enabled(false)
```

:::warning[Gotcha]

- It returns nothing and does not restore the old value. Use `autocast(fn)` for a scoped change.

:::

:::note[Notes]

- The call sets the flag to `flag == true`.
- Only the flag changes. Kernels keep running in the dtype of each tensor.

:::

### LewaTorch.amp.set_autocast_dtype(dtype)

**Use case:** Choose the target dtype that autocast reports.

```text
LewaTorch.amp.set_autocast_dtype(dtype: DType | string) -> ()
```

```lua
LewaTorch.amp.set_autocast_dtype("bfloat16")
print(LewaTorch.amp.get_autocast_dtype() == LewaTorch.Enums.DType.BFloat16) -- true
LewaTorch.amp.set_autocast_dtype(LewaTorch.Enums.DType.Float16)
```

:::warning[Gotchas]

- A missing or unknown dtype raises an error.
- The change is global and persistent until you change it again.

:::

:::note[Note]

- The dtype can be an `Enums.DType` value or a dtype name such as `"float16"` or `"bfloat16"`. See [Tensors](./tensors.md) for the dtype names.

:::

### LewaTorch.amp.autocast(fn, opts?, dtype?)

**Use case:** Run a function with autocast turned on, then restore the previous state.

```text
LewaTorch.amp.autocast(fn: () -> ..., opts?: { enabled: boolean?, dtype: DType | string?, device_type: string? } | DType | string, dtype?: DType | string) -> ...
```

```lua
local amp = LewaTorch.amp
local isFloat16 = amp.autocast(function()
    print(amp.is_autocast_enabled()) -- true
    return amp.get_autocast_dtype() == LewaTorch.Enums.DType.Float16
end)
print(isFloat16) -- true
print(amp.is_autocast_enabled()) -- false
```

:::warning[Gotchas]

- The first argument must be a function. Any other value raises `autocast: first argument must be a function to run under autocast`.
- `device_type` must be a string. It is accepted for compatibility and does not change CPU execution.

:::

:::note[Notes]

- With no options, autocast is enabled and the target dtype is the current one (`Float16` at start).
- The options table has `enabled`, `dtype`, and `device_type`. You can also pass a dtype as the second argument or the third argument. The third argument overrides the dtype from the options table.
- The call returns every result of `fn`. It restores the previous flag and dtype when `fn` returns and also when `fn` raises.

:::

### LewaTorch.amp.GradScaler.new(opts?)

**Use case:** Create a GradScaler that keeps small gradients visible during low-precision training.

```text
LewaTorch.amp.GradScaler.new(opts?: GradScalerOptions) -> GradScaler
LewaTorch.amp.GradScaler(opts?: GradScalerOptions) -> GradScaler   -- same constructor
```

```lua
local scaler = LewaTorch.amp.GradScaler.new({ init_scale = 1024 })
print(scaler:get_scale()) -- 1024
```

`GradScalerOptions` has these fields:

| Field | Default | Rule |
| --- | --- | --- |
| `init_scale` | `65536` | Number greater than `0`. |
| `growth_factor` | `2` | Number greater than `1`. |
| `backoff_factor` | `0.5` | Number in `(0, 1)`. |
| `growth_interval` | `2000` | Positive integer. |
| `enabled` | `true` | Boolean. `false` turns scaling off. |

:::warning[Gotcha]

- A non-table `opts` raises `GradScaler: opts must be a table`. A bad value raises an error that names the field, such as `GradScaler: init_scale must be positive`.

:::

:::note[Notes]

- Calling `LewaTorch.amp.GradScaler(opts)` without `.new` creates the same object.
- Each scaler keeps its own scale, growth tracker, and found-infinity flag.

:::

### scaler:is_enabled()

**Use case:** Check whether this scaler scales values.

```text
scaler:is_enabled() -> boolean
```

```lua
local scaler = LewaTorch.amp.GradScaler({ enabled = false })
print(scaler:is_enabled()) -- false
```

:::note[Notes]

- A disabled scaler returns the loss unchanged from `scale`, skips `unscale_` and `update`, and calls `optimizer:step()` directly in `step`.
- `load_state_dict` can change the enabled flag if the state table has an `enabled` field.

:::

### scaler:get_scale()

**Use case:** Read the current scale value.

```text
scaler:get_scale() -> number
```

```lua
local scaler = LewaTorch.amp.GradScaler()
print(scaler:get_scale()) -- 65536
```

:::tip[Tip]

- After `update()`, the scale can grow or shrink. Read it again when you need the current value.

:::

:::note[Note]

- The scale starts at `init_scale`, which defaults to `65536`.

:::

### scaler:set_scale(value)

**Use case:** Set the scale to a number you choose.

```text
scaler:set_scale(value: number) -> ()
```

```lua
local scaler = LewaTorch.amp.GradScaler()
scaler:set_scale(128)
print(scaler:get_scale()) -- 128
```

:::warning[Gotcha]

- `value` must be a positive number. Any other value raises `GradScaler:set_scale expects a positive number`.

:::

:::note[Note]

- `set_scale` changes only the scale. It does not reset the growth tracker or the found-infinity flag.

:::

### scaler:scale(loss)

**Use case:** Multiply a loss by the scale before you call `backward()`.

```text
scaler:scale(loss: Tensor) -> Tensor
```

```lua
local scaler = LewaTorch.amp.GradScaler({ init_scale = 4 })
local loss = LewaTorch.tensor({ 2 }, { 1 })
local scaled = scaler:scale(loss)
print(scaled:item()) -- 8
```

:::warning[Gotcha]

- The argument must be a Tensor. Any other value raises `GradScaler:scale expects a Tensor loss`.

:::

:::note[Notes]

- A disabled scaler returns the same loss tensor without multiplying it.
- The result is a new tensor multiplied by the scale. When `loss` requires grad, backward through the result fills gradients that are larger by the same scale factor. `unscale_` or `step` divides them back.

:::

### scaler:unscale_(optimizer)

**Use case:** Divide gradients by the scale before clipping or checking them.

```text
scaler:unscale_(optimizer: Optimizer | {Tensor}) -> ()
```

```lua
local p = LewaTorch.tensor({ 2 }, { 1 }, true)
local optimizer = LewaTorch.NN.Optimizers.SGD({ p }, { lr = 0.1 })
p.grad = LewaTorch.tensor({ 4 }, { 1 })
local scaler = LewaTorch.amp.GradScaler({ init_scale = 2 })
scaler:unscale_(optimizer)
print(table.concat(p.grad:to_table(), " ")) -- 2
```

:::warning[Gotchas]

- The call reads the optimizer's parameters from `_params`, `params`, `_parameters`, or `parameters()`. It raises `GradScaler: optimizer does not expose its parameters ...` when it finds none.
- If any gradient has `NaN` or infinity, the call sets a found-infinity flag and leaves all gradients as they are. `step` then skips the optimizer update and `update` reduces the scale.

:::

:::note[Notes]

- Parameters with a `nil` gradient are skipped. A parameter with a gradient is divided by the scale.
- The call records that this optimizer was unscaled, so `step` does not divide the gradients a second time. `update` clears that record.
- A disabled scaler returns at once and changes nothing.

:::

### scaler:step(optimizer, closure?)

**Use case:** Unscale gradients if needed, skip non-finite steps, and call `optimizer:step()`.

```text
scaler:step(optimizer: Optimizer | {Tensor}, closure?: () -> ...) -> ...
```

```lua
local p = LewaTorch.tensor({ 2 }, { 1 }, true)
local optimizer = LewaTorch.NN.Optimizers.SGD({ p }, { lr = 0.1 })
p.grad = LewaTorch.tensor({ 4 }, { 1 })
local scaler = LewaTorch.amp.GradScaler({ init_scale = 2 })
scaler:step(optimizer)
print(string.format("%.2f", p:item())) -- 1.80
```

Here the gradient `4` is divided by the scale `2` to give `2`. SGD moves the parameter by `0.1 * 2`, from `2` to `1.8`.

:::tip[Tip]

- Call `update()` after `step` in every training step.

:::

:::warning[Gotchas]

- When a gradient is non-finite, `step` clears the unscaled record, returns `nil`, and does not call `optimizer:step()`. Call `update()` to reduce the scale for the next step.
- With scaling enabled and a `closure`, `closure()` runs before `optimizer:step()`. Its result is ignored, and `step` returns the result of `optimizer:step()`. A `closure` that raises clears the unscaled record and rethrows.

:::

:::note[Notes]

- If you did not call `unscale_` first, `step` calls it for you.
- With scaling disabled and a `closure`, `step` calls `closure()` and returns its result without calling `optimizer:step()`.

:::

### scaler:update()

**Use case:** Adjust the scale after a step based on whether gradients were finite.

```text
scaler:update() -> ()
```

```lua
local scaler = LewaTorch.amp.GradScaler({ init_scale = 1024, growth_interval = 2 })
scaler:update()
scaler:update()
print(scaler:get_scale()) -- 2048
```

:::note[Notes]

- After a finite step, the growth tracker goes up by `1`. When it reaches `growth_interval`, the scale is multiplied by `growth_factor` and the tracker resets to `0`.
- After a non-finite step, the scale is multiplied by `backoff_factor`, the tracker resets to `0`, and the found-infinity flag clears.
- `update` also clears the record of which optimizers were unscaled, so the next step can unscale them again.
- A disabled scaler returns at once and changes nothing.

:::

### scaler:state_dict()

**Use case:** Read the scaler settings and counters so you can save them.

```text
scaler:state_dict() -> GradScalerState
```

```lua
local scaler = LewaTorch.amp.GradScaler({ init_scale = 512 })
local state = scaler:state_dict()
print(state.scale) -- 512
```

The returned table has these fields: `scale`, `growth_factor`, `backoff_factor`, `growth_interval`, `_growth_tracker`, `_found_inf` (`1` or `0`), and `enabled`.

:::tip[Tip]

- Save the scaler state with the model and optimizer state when you save a training checkpoint. See [I/O and Serialization](./io.md).

:::

:::warning[Gotcha]

- `state_dict` does not include the list of unscaled optimizers. `load_state_dict` starts that list empty.

:::

:::note[Note]

- The table is a fresh copy of the values. Changing it does not change the scaler.

:::

### scaler:load_state_dict(state)

**Use case:** Restore scale settings and counters from a saved table.

```text
scaler:load_state_dict(state: GradScalerState) -> GradScaler
```

```lua
local scaler = LewaTorch.amp.GradScaler()
scaler:load_state_dict({ scale = 256 })
print(scaler:get_scale()) -- 256
```

:::warning[Gotchas]

- `state` must be a table with a positive numeric `scale` field. Any other input raises `GradScaler:load_state_dict needs a state table with a positive scale`.
- Optional fields are copied when present. A bad `growth_factor`, `backoff_factor`, or `growth_interval` raises an error such as `GradScaler: bad growth_factor`.

:::

:::note[Notes]

- `_found_inf` becomes true when its value is not `0`. `enabled` sets the enabled flag.
- The call resets the unscaled-optimizer record and returns the scaler.

:::

## Functional transforms

A functional transform takes a plain function and returns a new function. The new function wraps the original one. For example, `func.grad(f)` returns a function that gives the gradient of `f`.

All argument numbers (`argnums`) and batch dimensions are 1-based. When `argnums` is a number, the result is one value. When `argnums` is a table, the result is a table of values.

### LewaTorch.func.grad(fn, argnums?)

**Use case:** Get a function that returns the gradient of `fn` with respect to one or more arguments.

```text
LewaTorch.func.grad(fn: function, argnums?: number | {number}) -> (...args) -> Tensor? | {Tensor?}
```

```lua
local double = function(x)
    return x:mul(2):sum()
end

local df = LewaTorch.func.grad(double)
local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 })
print(table.concat(df(x):to_table(), " ")) -- 2 2 2
```

:::tip[Tip]

- Pass `argnums` as a table, for example `{ 1, 2 }`, to differentiate several arguments. The result is then a table of gradients.

:::

:::warning[Gotchas]

- The selected argument must be a Tensor. Another type raises `func: differentiated argument <n> must be a Tensor`.
- If `fn` returns a tensor with more than one element, the transform sums it first. Pass a scalar loss to `fn` when the reduction matters.
- If `fn` returns a non-tensor, the call raises `func.grad: function must return a Tensor`.

:::

:::note[Notes]

- The default `argnums` is `1`.
- The returned gradient is detached, so you can inspect it without a graph.

:::

### LewaTorch.func.value_and_grad(fn, argnums?)

**Use case:** Get a function that returns both the value of `fn` and its gradient.

```text
LewaTorch.func.value_and_grad(fn: function, argnums?: number | {number}) -> (...args) -> (Tensor, Tensor? | {Tensor?})
```

```lua
local squared = function(x)
    return x:mul(x):sum()
end

local value, gradient = LewaTorch.func.value_and_grad(squared)(LewaTorch.tensor({ 1, 2, 3 }))
print(value:item()) -- 14
print(table.concat(gradient:to_table(), " ")) -- 2 4 6
```

:::note[Notes]

- The first result is the function value. The second is the gradient.
- If `fn` returns a non-scalar tensor, the value is the original tensor. The gradient is taken of the sum of its elements.
- It accepts the same `argnums` forms as `func.grad`. A table of `argnums` gives a table of gradients.

:::

### LewaTorch.func.grad_and_value(fn, argnums?)

**Use case:** Like `value_and_grad`, but with the gradient first and the value second.

```text
LewaTorch.func.grad_and_value(fn: function, argnums?: number | {number}) -> (...args) -> (Tensor? | {Tensor?}, Tensor)
```

```lua
local squared = function(x)
    return x:mul(x):sum()
end

local gradient, value = LewaTorch.func.grad_and_value(squared)(LewaTorch.tensor({ 1, 2, 3 }))
print(gradient:get({ 1 })) -- 2
print(value:item()) -- 14
```

:::note[Notes]

- It is the same computation as `value_and_grad`, in the opposite order.
- Same rules as `value_and_grad`: default `argnums` is `1`, and a non-scalar result is summed for the gradient.

:::

### LewaTorch.func.jacrev(fn, argnums?)

**Use case:** Get a function that returns the Jacobian of `fn`.

A Jacobian is a table of all first derivatives. Each row belongs to one output element, and each column belongs to one input element. For a function from a tensor with `n` elements to a tensor with `m` elements, the Jacobian has `m` rows and `n` columns.

```text
LewaTorch.func.jacrev(fn: function, argnums?: number | {number}) -> (...args) -> Tensor
```

```lua
local squared = function(x)
    return x:mul(x)
end

local jac = LewaTorch.func.jacrev(squared)(LewaTorch.tensor({ 2, 3 }))
print(table.concat(jac.shape, " ")) -- 2 2
print(table.concat(jac:to_table(), " ")) -- 4 0 0 6
```

:::warning[Gotchas]

- Only one argument can be differentiated. A table with more than one entry raises `func.jacrev: only one argument can be differentiated at a time`.
- `fn` must return a Tensor. Any other result raises `func.jacrev: function must return a Tensor`.
- The cost grows with the number of output elements, because the call runs one backward pass per output element. Use it for small outputs and tests.

:::

:::note[Note]

- The output shape is the shape of the result followed by the shape of the input.

:::

### LewaTorch.func.hessian(fn, argnums?)

**Use case:** Get a function that returns the Hessian of a scalar function.

A Hessian is a table of second derivatives. For a function with `n` inputs, it has `n` rows and `n` columns.

```text
LewaTorch.func.hessian(fn: function, argnums?: number | {number}) -> (...args) -> Tensor
```

```lua
local squared = function(x)
    return x:mul(x):sum()
end

local hess = LewaTorch.func.hessian(squared)(LewaTorch.tensor({ 2, 3 }))
print(table.concat(hess.shape, " ")) -- 2 2
print(table.concat(hess:to_table(), " ")) -- 2 0 0 2
```

:::warning[Gotchas]

- Only one argument can be differentiated. More than one raises `func.hessian: only one argument can be differentiated at a time`.
- The transform uses `create_graph`. Operations with no higher-order rule raise `<op> does not support create_graph yet`. See [backward](#backward).

:::

:::note[Notes]

- If `fn` returns a non-scalar tensor, the transform sums it first.
- For `sum(x^2)`, the second derivative with respect to each element is `2`. The Hessian is a diagonal matrix with `2` on the diagonal and `0` elsewhere.

:::

### LewaTorch.func.vmap(fn, opts?)

**Use case:** Get a function that runs `fn` once for each slice along a batch dimension, then stacks the results.

```text
LewaTorch.func.vmap(fn: function, opts?: { in_dims?: number | boolean | {number | boolean}?, out_dims?: number? }) -> (...args) -> value
```

```lua
local doubleRows = LewaTorch.func.vmap(
    function(row)
        return row:mul(2)
    end,
    { in_dims = 1 }
)

local batch = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = doubleRows(batch)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 2 4 6 8
```

`in_dims` says which dimension is the batch dimension. A single number applies to every tensor argument. A table gives one entry per argument: a number batches that tensor along the dimension, and `false` or `nil` leaves the tensor unbatched.

```lua
local addWeight = LewaTorch.func.vmap(
    function(row, weight)
        return row:add(weight)
    end,
    { in_dims = { 1, false } }
)

local rows = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local weight = LewaTorch.tensor({ 10, 20 })
local out = addWeight(rows, weight)
print(table.concat(out:to_table(), " ")) -- 11 22 13 24
```

:::warning[Gotchas]

- `in_dims` must batch at least one tensor argument. If no argument is batched, the call raises `func.vmap: at least one argument must be batched`.
- All batched arguments must have the same batch size. A mismatch raises `func.vmap: all batched arguments must share the batch size`.
- `in_dims` entries must be numbers, `nil`, or `false`. Negative numbers count from the end.
- `fn` must return a Tensor or a table of Tensors. Every output tensor must have the same shape and dtype; a mismatch raises an error.

:::

:::note[Notes]

- `out_dims` says where the batch dimension goes in the output. It defaults to `1` and can be negative.
- Each slice removes the batch dimension before `fn` runs. For a `{2, 3}` input batched on dimension `1`, `fn` sees rows with shape `{3}`.
- `vmap` runs `fn` once per slice. It does not fuse the calls into one kernel.

:::

### LewaTorch.func.functional_call(module, params, ...)

**Use case:** Call a module with temporary parameter or buffer values, then put the old values back.

```text
LewaTorch.func.functional_call(module: Module | function, params: {[string]: Tensor}, ...args) -> ...
```

```lua
local layer = LewaTorch.Modules.Linear.new(2, 1)
local replacement = {
    weight = LewaTorch.ones({ 1, 2 }),
    bias = LewaTorch.zeros({ 1 }),
}
local input = LewaTorch.ones({ 1, 2 })

local out = LewaTorch.func.functional_call(layer, replacement, input)
print(out:item()) -- 2
```

For `Linear`, `input @ weight^T + bias` with all inputs `1`, all weights `1`, and a zero bias gives `1*1 + 1*1 = 2`.

:::tip[Tip]

- Take names from `module:state_dict()` or `module:named_parameters()` when you are not sure which names exist. See [Modules](./modules.md).

:::

:::warning[Gotchas]

- A name that is not a parameter or buffer raises `func.functional_call: '<name>' is not a parameter or buffer of the module`.
- `params` must be a table. `module` can be a module table or a plain function. For a plain function, the call runs the function with your arguments and does not swap parameters.

:::

:::note[Notes]

- `params` keys are parameter or buffer names. Nested names use dots, such as `block.weight`.
- Only the names you pass are replaced. The others keep their normal values.
- The old values are put back when the module returns and also when the call raises.

:::

## Combine the methods

The sections above explain each call one at a time. The recipes below combine them, like real training code does.

### Recipe: a full training step

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local optimizer = LewaTorch.NN.Optimizers.SGD(model:parameters(), { lr = 0.05 })
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local targets = LewaTorch.tensor({ { 1 }, { 2 } })

for step = 1, 5 do
    optimizer:zero_grad()
    local loss = LewaTorch.mse_loss(model(inputs), targets)
    loss:backward()
    optimizer:step()
end
print("trained") -- trained
```

`zero_grad` clears old gradients. `backward` fills `.grad` on the model parameters. `optimizer:step` updates the parameters. Repeat this order for each step.

### Recipe: accumulate gradients over two batches

```lua
local w = LewaTorch.tensor({ 2, 3 }, { 2 }, true)
w:zero_grad()
w:mul(2):sum():backward()
w:mul(4):sum():backward()
print(table.concat(w.grad:to_table(), " ")) -- 6 6
```

Each backward pass adds to `.grad`. The first pass adds `2` to each element, and the second adds `4`. The total is `6`.

### Recipe: a custom Function checked with gradcheck

```lua
local Cube = LewaTorch.autograd.Function(
    function(ctx, x)
        ctx.save_for_backward(x)
        return x:mul(x):mul(x)
    end,
    function(ctx, grad)
        local x = ctx.saved_tensors[1]
        return grad:mul(x):mul(x):mul(3)
    end
)

local ok = LewaTorch.autograd.gradcheck(
    function(v)
        return Cube:apply(v)
    end,
    { LewaTorch.tensor({ 2 }, { 1 }, nil, LewaTorch.Enums.DType.Float64) }
)
print(ok) -- true

local x = LewaTorch.tensor({ 2 }, { 1 }, true)
local y = Cube:apply(x)
y:sum():backward()
print(y:item()) -- 8
print(x.grad:item()) -- 12
```

`gradcheck` proves the backward rule matches numbers from tiny input moves. Then the same Function runs in a normal graph.

### Recipe: GradScaler in a training step

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local optimizer = LewaTorch.NN.Optimizers.SGD(model:parameters(), { lr = 0.05 })
local scaler = LewaTorch.amp.GradScaler()
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local targets = LewaTorch.tensor({ { 1 }, { 2 } })

optimizer:zero_grad()
local loss = LewaTorch.mse_loss(model(inputs), targets)
scaler:scale(loss):backward()
scaler:step(optimizer)
scaler:update()
print("step complete") -- step complete
```

The order is: scale the loss, run backward, call `scaler:step` (which unscales and steps), then call `scaler:update`.

### Recipe: vectorize rows with vmap

```lua
local scaleRows = LewaTorch.func.vmap(
    function(row, factor)
        return row:mul(factor)
    end,
    { in_dims = { 1, false } }
)

local rows = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local factor = LewaTorch.tensor({ 10 }, { 1 })
local out = scaleRows(rows, factor)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 10 20 30 40
```

`vmap` takes each row of shape `{2}`, multiplies it by the shared factor, and stacks the two results back into shape `{2, 2}`.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `backward: grad required for non-scalar tensor` | The output has more than one element. | Reduce with `sum()` or `mean()`, or pass `{ grad = seed }`. |
| `.grad` is `nil` after backward | The tensor is an intermediate, or it does not require grad. | Call `retain_grad()` on the tensor before backward, or set `requires_grad_(true)` on a leaf. |
| Gradients are too large after two passes | `backward()` adds to the old `.grad`. | Call `zero_grad()` before each pass. |
| `requires_grad_: only floating point tensors can require grad` | The tensor has an integer or boolean dtype. | Create the tensor with `Float32` or `Float64`. |
| In-place update raises during forward | An in-place method changed a tensor in a graph. | Use the out-of-place form, or run the code inside `with_no_grad`. |
| `backward: unknown option '...'` | The options table has a misspelled or unsupported key. | Use `grad`, `cachePath`, `retain_graph`/`retainGraph`, or `create_graph`/`createGraph`. |
| `backward: graph has been freed ...` | A second backward used a graph that was freed. | Pass `retainGraph = true` on the earlier pass. |
| `autograd.grad: input 2 was not used in the graph` | That input does not affect the output. | Pass `allow_unused = true` to get `nil` for it. |
| `autograd.grad: input 1 does not require grad` | The input was created with `requires_grad = false`. | Create it with `requires_grad = true`, or pass `allow_unused = true`. |
| Global grad mode stays off after a block | `no_grad()` does not restore state. | Use `with_no_grad(fn)`, or call `enable_grad()`. |
| `autocast` has no effect on tensor dtypes | Autocast tracks state and does not downcast kernels. | Create tensors with the dtype you want. |
| A `GradScaler` step changes nothing | A non-finite gradient made `step` skip the update. | Check inputs and loss values; the scaler backs off the scale for you. |
| `release_grad: gradient is still referenced` | A live view shares the gradient storage. | Drop the views, then call `release_grad()` again. |

## Next steps

- [Tensors](./tensors.md): creation, dtypes, and tensor methods used in forward code.
- [Modules](./modules.md): parameters, `zero_grad`, `eval`, and layers.
- [Optimizers and Schedulers](./optimizers.md): use gradients to update parameters and clip large gradients.
- [Neural Network Functions](./nn.md): activations, losses, and other operations that record gradients.
- [Diagnostics and Extending](./tools.md#compiled-graphs): compiled graphs, benchmarks, and testing helpers.
- [Reference](./reference.md): all autograd types, options, and Tensor methods.
