---
description: "Use LewaTorch optimizers, schedulers, learning-rate helpers, and gradient clipping: one plain-language section per callable, then training recipes."
---

# Optimizers and Schedulers

An optimizer takes the numbers that a model learns (its **parameters**) and moves them a small step in a good direction. A scheduler changes how big that step is (the **learning rate**) during training. This page explains each optimizer, each scheduler, each learning-rate helper, and gradient clipping, one at a time. It ends with complete training recipes that combine them.

All optimizers and schedulers live in `LewaTorch.NN.Optimizers`.

:::info[Script setup]

Every example assumes these two lines at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
local Optimizers = LewaTorch.NN.Optimizers
```

:::

Before you read this page, you need to know what a tensor is. See [Tensors](./tensors.md). You do not need any other machine-learning background: every term is explained here in plain words.

## The words you need first

| Word | Plain meaning |
| --- | --- |
| Parameter | A number inside a model that training changes. |
| Gradient | A number that says how the result changes when a parameter moves a little. It is stored in the tensor field `.grad`. |
| Learning rate (`lr`) | How far a parameter moves in one step. A small number, usually between `1e-4` and `1`. |
| Step | One update of all parameters by the optimizer. |
| Weight decay | A small pull that moves parameters toward zero, to stop them from becoming too large. |
| Momentum | A memory of past updates that keeps the parameter moving in a similar direction. |
| Epoch | One full pass over the training data. A schedule can count epochs or steps. |
| Scheduler | An object that changes the optimizer's learning rate over time. |
| Gradient clipping | A rule that makes very large gradients smaller before the step. |

## How examples set gradients

An optimizer reads `.grad` from every parameter. In real training, `loss:backward()` fills `.grad` for you (see [Autograd](./autograd.md)). To show one optimizer at a time, the examples here set `.grad` directly to a literal tensor and then call `step()`. In your own code, keep the usual order: clear gradients, compute the loss, call `backward()`, then call `step()`.

Each parameter must be a **floating-point** tensor (`Float32`, `Float64`, `Float16`, or `BFloat16`). Integer tensors are rejected with an error. A parameter without a gradient is skipped for that step.

You can pass parameters to any optimizer as a list of tensors (`{ weights, bias }`) or as a module (`model`), because a module has a `parameters()` method. When you pass a list, duplicate tensors are removed, so a shared weight is updated once. Buffers, such as running statistics, are not parameters; the optimizer raises an error if you pass one. A parameter whose `.grad` is `nil` is skipped in that step.

## Shared optimizer methods

Every optimizer in `Optimizers` has these six methods. The optimizer decides the update rule; these methods are the same for all of them.

### optimizer:step()

**Use case:** Apply one update to every parameter that has a gradient.

`step()` reads the current `.grad` of every parameter, computes the update for that optimizer type, and writes the new values into the parameter tensor. Parameters without a gradient are skipped. If no parameter has a gradient, the call does nothing. The update runs with gradient recording turned off, so the step does not add nodes to an autograd graph.

For `LBFGS`, `step` needs a closure function instead of no arguments. See [`LBFGS`](#lbfgsparams-opts).

```text
optimizer:step() -> ()
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 2, 4 }, { 2 })
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
optimizer:step()
print(string.format("%.4f %.4f", p:get({ 1 }), p:get({ 2 }))) -- 0.8000 1.6000
```

:::warning[Gotchas]

- Clear old gradients before the next backward pass. `backward()` adds to `.grad`; it does not replace it.
- A gradient with a wrong shape or a non-floating dtype raises an error that names the optimizer and the parameter index.

:::

:::note[Note]

- `step()` updates parameters in place. Views of a parameter see the new values.

:::

### optimizer:zero_grad(set_to_none?)

**Use case:** Clear the stored gradients before a new backward pass.

`zero_grad()` drops the gradient reference on every parameter by default (`set_to_none = true`). Passing `false` keeps the gradient tensor and fills it with zeros instead. Use the default when you do not hold other references to gradient tensors.

```text
optimizer:zero_grad(set_to_none?: boolean) -> ()
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })

p.grad = LewaTorch.tensor({ 2, 4 }, { 2 })
optimizer:zero_grad()
print(p.grad == nil) -- true

p.grad = LewaTorch.tensor({ 2, 4 }, { 2 })
optimizer:zero_grad(false)
print(p.grad:get({ 1 })) -- 0
```

:::tip[Tip]

- Call it once before each forward pass or at the start of each training step.

:::

:::warning[Gotcha]

- If you skip it, gradients from several steps add up and the parameter updates become larger and larger.

:::

### optimizer:get_lr()

**Use case:** Read the learning rate that the optimizer will use on the next step.

```text
optimizer:get_lr() -> number
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.05 })
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::note[Notes]

- A scheduler calls this method and `set_lr` for you. You can also read it yourself for logging.
- `get_lr` works the same for all optimizer types.

:::

### optimizer:set_lr(v)

**Use case:** Set a new learning rate directly, without a scheduler.

`v` must be a non-negative number. A negative value or a non-number raises an error.

```text
optimizer:set_lr(v: number) -> ()
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.01 })
optimizer:set_lr(0.05)
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::warning[Gotcha]

- When a scheduler is attached, let the scheduler set the rate. A manual `set_lr` is overwritten on the next scheduler step.

:::

:::note[Note]

- Optimizers allow `lr = 0`. A zero rate makes `step()` move nothing.

:::

### optimizer:state_dict()

**Use case:** Copy the optimizer's internal state so you can save it or inspect it.

The result is a table. It always contains `states` (per-parameter state, keyed by parameter position), `count` (how many parameters have state), `lr`, `kind` (the optimizer name), and for extra optimizers `format = 1`.

The fields differ by optimizer group:

- Core optimizers (`SGD`, `Adam`, `AdamW`) save their options too: `momentum`, `weight_decay`, and `nesterov` for `SGD`; `betas`, `eps`, `weight_decay`, `decoupled`, and `amsgrad` for `Adam` and `AdamW`.
- Extra optimizers save only `states`, `count`, `lr`, `kind`, and `format`. They do not save `momentum`, `weight_decay`, `betas`, or `eps`. On load, those options keep the values you passed to the constructor.
- `LBFGS` keeps no state between steps, so its `states` table is empty and `count` is `0`.

```text
optimizer:state_dict() -> OptimizerState
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 2, 4 }, { 2 })
local optimizer = Optimizers.SGD({ p }, { lr = 0.1, momentum = 0.9 })
optimizer:step()

local saved = optimizer:state_dict()
print(saved.kind .. " " .. tostring(saved.count)) -- SGD 1
```

:::tip[Tip]

- Save the model state and the optimizer state together. See [I/O and Serialization](./io.md).

:::

:::note[Notes]

- Tensors in `states` are copies. Changing them does not change the live optimizer.
- State exists only after the first `step()` for a parameter. Before that, `states` is empty for that parameter.

:::

### optimizer:load_state_dict(incoming)

**Use case:** Restore an optimizer from a saved `state_dict()` so training can continue.

The incoming table must have a `.states` table. If `incoming.kind` is present, it must match the optimizer type; for example, loading an `Adam` state into `SGD` raises `optimizer state belongs to Adam, but this optimizer is SGD`. With `incoming.strict = true`, the stored `count` must equal the number of parameters; without it, a shorter state table is accepted and the missing parameters start fresh.

Loading also restores `lr` when the state has an `lr` field. Core optimizers restore their options too. Extra optimizers keep their constructor options and restore only `lr` and the state tensors. The method returns the same optimizer object.

```text
optimizer:load_state_dict(incoming: OptimizerStateInput) -> Optimizer
```

```lua
local first = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
first.grad = LewaTorch.tensor({ 2, 4 }, { 2 })
local original = Optimizers.SGD({ first }, { lr = 0.1, momentum = 0.9 })
original:step()
local saved = original:state_dict()

local second = LewaTorch.tensor({ 5, 6 }, { 2 }, true)
local restored = Optimizers.SGD({ second }, { lr = 0.01 })
restored:load_state_dict(saved)
print(string.format("%.4f", restored:get_lr())) -- 0.1000
```

:::warning[Gotchas]

- Errors name the problem: a missing `.m` or `.v` field for `Adam`, a wrong state shape, a wrong dtype, or a state entry for a parameter index that does not exist.
- For core optimizers, `Adam` state needs `.max_v` when `amsgrad` is true, and rejects `.max_v` when `amsgrad` is false.
- `strict = true` is best for exact resumes. A shorter state table is useful for warm starts but can silently reset later parameters.

:::

## Optimizers

Pick an optimizer from this table, then read its section for the options, defaults, and gotchas.

| Optimizer | Pick it when |
| --- | --- |
| [SGD](#sgdparams-opts) | You want the simplest update or you tune momentum yourself. |
| [Adam](#adamparams-opts) | You want a strong general default. |
| [AdamW](#adamwparams-opts) | You want Adam with weight decay that is not mixed into the gradient. |
| [RMSprop](#rmspropparams-opts) | You want an adaptive method with a running average of squared gradients. |
| [Adagrad](#adagradparams-opts) | Your inputs are sparse and the step should shrink over time. |
| [Adadelta](#adadeltaparams-opts) | You want an adaptive method with little learning-rate tuning. |
| [Adamax](#adamaxparams-opts) | Adam updates spike and you want an infinity-norm variant. |
| [ASGD](#asgdparams-opts) | You want averaged parameter values after a start time. |
| [LBFGS](#lbfgsparams-opts) | You train on a small, full-batch problem and can give a closure. |
| [Rprop](#rpropparams-opts) | You want steps based only on the gradient sign. |
| [NAdam](#nadamparams-opts) | You want Adam with Nesterov momentum. |
| [RAdam](#radamparams-opts) | Adam is unstable in the first steps and you want no separate warmup. |
| [SparseAdam](#sparseadamparams-opts) | Most gradient elements are zero (for example embedding rows). |

### SGD(params, opts?)

**Use case:** Plain gradient descent, with optional momentum, weight decay, and Nesterov momentum. It is the easiest optimizer to reason about.

`SGD` subtracts `lr * gradient` from each parameter. With momentum, it keeps a velocity tensor per parameter and adds the gradient to that velocity before the update. With `nesterov = true`, the update looks ahead using the momentum velocity. `weight_decay` adds `weight_decay * parameter` to the gradient before the update; the velocity tensor is only created when `momentum > 0`.

```text
Optimizers.SGD(params: {Tensor} | Module, opts?: {
    lr?: number,
    momentum?: number,
    weight_decay?: number,
    nesterov?: boolean,
}) -> Optimizer
```

Defaults: `lr = 0.01`, `momentum = 0`, `weight_decay = 0`, `nesterov = false`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 2, 4 }, { 2 })
local optimizer = Optimizers.SGD({ p }, { lr = 0.1, momentum = 0.9 })
optimizer:step()
print(string.format("%.4f %.4f", p:get({ 1 }), p:get({ 2 }))) -- 0.8000 1.6000
```

:::warning[Gotchas]

- `lr` must be greater than `0` for `SGD`. A zero or negative value raises an error.
- `momentum` must be in `[0, 1)`.
- `nesterov = true` needs `momentum > 0`; otherwise the constructor raises `SGD nesterov needs momentum > 0`.
- `weight_decay` must be `>= 0`.
- The gradient must have the same shape as the parameter; a mismatch raises an error that names `SGD`.

:::

### Adam(params, opts?)

**Use case:** A strong general-purpose optimizer for noisy training or models whose parameters need different step sizes.

Adam keeps two moving averages per parameter: the first moment `m` (a smoothed gradient) and the second moment `v` (a smoothed squared gradient). It divides the step by the square root of `v`, so large-gradient directions move less than small-gradient directions. It also corrects both averages for their bias at early steps using a step counter `t`.

```text
Optimizers.Adam(params: {Tensor} | Module, opts?: {
    lr?: number,
    betas?: {number},
    eps?: number,
    weight_decay?: number,
    amsgrad?: boolean,
}) -> Optimizer
```

Defaults: `lr = 1e-3`, `betas = { 0.9, 0.999 }`, `eps = 1e-8`, `weight_decay = 0`, `amsgrad = false`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 2, 4 }, { 2 })
local optimizer = Optimizers.Adam({ p }, { lr = 1e-3 })
optimizer:step()
print(optimizer:state_dict().count) -- 1
```

:::tip[Tip]

- `weight_decay` is added to the gradient before the moment update (coupled decay). Use `AdamW` for decoupled decay.

:::

:::warning[Gotchas]

- `lr` must be greater than `0`; `eps` and `weight_decay` must be `>= 0`.
- `betas` must be a pair with both values in `[0, 1)`.

:::

:::note[Notes]

- `amsgrad = true` stores an extra tensor `max_v` per parameter and uses it in the denominator.
- Each state entry is `{ m, v, t }`, plus `max_v` when `amsgrad` is true.

:::

### AdamW(params, opts?)

**Use case:** Adam with decoupled weight decay, a common choice for transformer training.

`AdamW` uses the same options and update as Adam, except that the decay is applied to the parameter after the adaptive step: `p = p - update - lr * weight_decay * p`. The decay is not added to the gradient and does not enter the moment estimates.

```text
Optimizers.AdamW(params: {Tensor} | Module, opts?: {
    lr?: number,
    betas?: {number},
    eps?: number,
    weight_decay?: number,
    amsgrad?: boolean,
}) -> Optimizer
```

Defaults are the same as Adam: `lr = 1e-3`, `betas = { 0.9, 0.999 }`, `eps = 1e-8`, `weight_decay = 0`, `amsgrad = false`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 0, 0 }, { 2 })
local optimizer = Optimizers.AdamW({ p }, { lr = 0.1, weight_decay = 0.1 })
optimizer:step()
print(string.format("%.4f %.4f", p:get({ 1 }), p:get({ 2 }))) -- 0.9900 1.9800
```

:::warning[Gotchas]

- The state `kind` is `"AdamW"`. An `Adam` state cannot load into `AdamW`, and an `AdamW` state cannot load into `Adam`.
- With zero gradients, `AdamW` still shrinks the parameter because of the decoupled decay. `Adam` does not.

:::

:::note[Note]

- The same option limits apply as in `Adam`.

:::

### RMSprop(params, opts?)

**Use case:** An adaptive optimizer that divides each step by a running average of squared gradients. Useful for recurrent models and problems whose gradient scale changes over time.

RMSprop keeps `square_avg` per parameter. On each step it updates that average with `alpha`, then divides the gradient by its square root plus `eps`. With `momentum > 0`, it also keeps a `momentum_buffer`. With `centered = true`, it keeps `grad_avg` and subtracts the squared average gradient from the denominator.

```text
Optimizers.RMSprop(params: {Tensor} | Module, opts?: {
    lr?: number,
    alpha?: number,
    eps?: number,
    momentum?: number,
    weight_decay?: number,
    centered?: boolean,
}) -> Optimizer
```

Defaults: `lr = 1e-2`, `alpha = 0.99`, `eps = 1e-8`, `momentum = 0`, `weight_decay = 0`, `centered = false`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 1, 2 }, { 2 })
local optimizer = Optimizers.RMSprop({ p }, { lr = 1e-2 })
optimizer:step()
print(optimizer:state_dict().count) -- 1
```

:::warning[Gotchas]

- `alpha` must be in `[0, 1)`, `eps > 0`, and `momentum >= 0`.
- `lr` must be `>= 0`.
- Like all extra optimizers, `state_dict()` does not save the options. Save them yourself if you need an exact resume after changing them.

:::

:::note[Note]

- State keys are `square_avg`, `grad_avg` (only when `centered = true`), and `momentum_buffer` (only when `momentum > 0`).

:::

### Adagrad(params, opts?)

**Use case:** Training with sparse features, such as embeddings, where each step should shrink as the accumulated squared gradient grows.

Adagrad adds `grad * grad` to a running sum `sum` on every step, then divides the step by `sqrt(sum) + eps`. The learning rate also decays over time when `lr_decay > 0` through a per-parameter `stepCount`.

```text
Optimizers.Adagrad(params: {Tensor} | Module, opts?: {
    lr?: number,
    lr_decay?: number,
    initial_accumulator_value?: number,
    eps?: number,
    weight_decay?: number,
}) -> Optimizer
```

Defaults: `lr = 1e-2`, `lr_decay = 0`, `initial_accumulator_value = 0`, `eps = 1e-10`, `weight_decay = 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 2, 4 }, { 2 })
local optimizer = Optimizers.Adagrad({ p }, { lr = 0.1 })
optimizer:step()
print(string.format("%.4f %.4f", p:get({ 1 }), p:get({ 2 }))) -- 0.9000 1.9000
```

:::warning[Gotchas]

- `initial_accumulator_value` fills `sum` before the first step. It must be `>= 0`.
- `eps` must be `> 0`; `lr_decay` and `weight_decay` must be `>= 0`.
- The effective rate shrinks even when `lr_decay = 0`, because `sum` keeps growing.

:::

:::note[Note]

- State keys are `sum` and `stepCount`.

:::

### Adadelta(params, opts?)

**Use case:** An adaptive method with few tuning knobs. It uses a running average of squared gradients and a running average of squared updates.

Adadelta keeps `square_avg` and `acc_delta`. It computes an update scaled by the ratio of the root mean square of past updates to the root mean square of gradients, then updates both averages.

```text
Optimizers.Adadelta(params: {Tensor} | Module, opts?: {
    lr?: number,
    rho?: number,
    eps?: number,
    weight_decay?: number,
}) -> Optimizer
```

Defaults: `lr = 1`, `rho = 0.9`, `eps = 1e-6`, `weight_decay = 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 0.5, -0.5 }, { 2 })
local optimizer = Optimizers.Adadelta({ p }, { lr = 1.0 })
optimizer:step()
print(optimizer:state_dict().count) -- 1
```

:::warning[Gotchas]

- `rho` must be in `[0, 1)`, `eps > 0`, and `weight_decay >= 0`.
- The default `lr` is `1`, much larger than other optimizers. That is intended.

:::

:::note[Note]

- State keys are `square_avg` and `acc_delta`.

:::

### Adamax(params, opts?)

**Use case:** An Adam variant that replaces the second-moment average with an infinity norm (the largest absolute value seen so far, with decay). It can be steadier when updates are very large.

Adamax keeps `m`, `u`, and `t`. It updates `m` with `beta1` and `u = max(beta2 * u, |grad|)`.

```text
Optimizers.Adamax(params: {Tensor} | Module, opts?: {
    lr?: number,
    betas?: {number},
    eps?: number,
    weight_decay?: number,
}) -> Optimizer
```

Defaults: `lr = 2e-3`, `betas = { 0.9, 0.999 }`, `eps = 1e-8`, `weight_decay = 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 2, -4 }, { 2 })
local optimizer = Optimizers.Adamax({ p }, { lr = 2e-3 })
optimizer:step()
print(optimizer:state_dict().count) -- 1
```

:::warning[Gotchas]

- `betas` must be a pair with values in `[0, 1)`.
- `eps` must be `> 0`; `weight_decay` must be `>= 0`.

:::

:::note[Note]

- State keys are `m`, `u`, and `t`.

:::

### ASGD(params, opts?)

**Use case:** Averaged stochastic gradient descent. It keeps averaged parameter values after a start time, which smooths noisy updates.

ASGD keeps `mu`, `ax`, `ay`, `eta`, and `t`. Each step computes a candidate `ax`, then blends it into the averaged value `ay` with weight `mu`. The default `t0 = 1e6` pushes averaging far into the future; lower `t0` to average sooner.

```text
Optimizers.ASGD(params: {Tensor} | Module, opts?: {
    lr?: number,
    lambd?: number,
    alpha?: number,
    t0?: number,
    weight_decay?: number,
}) -> Optimizer
```

Defaults: `lr = 1e-2`, `lambd = 1e-4`, `alpha = 0.75`, `t0 = 1e6`, `weight_decay = 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 1, 1 }, { 2 })
local optimizer = Optimizers.ASGD({ p }, { lr = 1e-2 })
optimizer:step()
print(optimizer:state_dict().count) -- 1
```

:::warning[Gotchas]

- `lambd`, `alpha`, `t0`, and `weight_decay` must all be `>= 0`.
- With the default `t0`, short runs barely start averaging. Set `t0` on purpose.

:::

:::note[Note]

- State keys are `mu`, `ax`, `ay`, `eta`, and `t`.

:::

### LBFGS(params, opts?)

**Use case:** A quasi-Newton optimizer for small, full-batch problems where you can compute the loss and gradients again on request.

`LBFGS` does not implement a plain zero-argument `step()`. You pass a **closure**: a function that clears gradients, computes the loss, fills `.grad`, and returns the loss. The optimizer calls the closure several times during its line search and keeps a history of past steps and gradient changes.

```text
Optimizers.LBFGS(params: {Tensor} | Module, opts?: {
    lr?: number,
    max_iter?: number,
    max_eval?: number,
    tolerance_grad?: number,
    tolerance_change?: number,
    history_size?: number,
}) -> Optimizer
```

Defaults: `lr = 1`, `max_iter = 20`, `max_eval = 25`, `tolerance_grad = 1e-7`, `tolerance_change = 1e-9`, `history_size = 100`.

```lua
local w = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.LBFGS({ w }, { max_iter = 1, lr = 1 })

local function closure()
    optimizer:zero_grad()
    w.grad = w:mul(2)
    return w:mul(w):sum()
end

local loss = optimizer:step(closure)
print(loss.numel) -- 1
print(string.format("%.4f %.4f", w:get({ 1 }), w:get({ 2 }))) -- 0.0000 0.0000
```

:::tip[Tip]

- Use it on small deterministic problems, not on mini-batches.

:::

:::warning[Gotchas]

- Calling `step()` without a function raises `LBFGS step needs a closure that returns the loss`.
- The closure must return a loss tensor or a number. A `nil` return raises `LBFGS closure must return a loss`.
- `max_iter` and `max_eval` must be positive whole numbers; tolerances must be `>= 0`; `history_size` must be a positive whole number.
- `LBFGS` keeps no state between steps: `state_dict()` has empty `states`, `count = 0`, and `kind = "LBFGS"`. `load_state_dict` only restores `lr`.

:::

:::note[Note]

- `step(closure)` returns a scalar (0-D) tensor with the final loss value.

:::

### Rprop(params, opts?)

**Use case:** Updates that use only the sign of each gradient element, with a per-element step size that grows or shrinks.

`Rprop` keeps `stepSizes`, `prev`, and `prevStep`. If the gradient sign stays the same, the step size grows by `etas[2]`; if the sign flips, it shrinks by `etas[1]` and the gradient for that element is treated as zero for that step. Each step moves the element by `stepSize * sign(grad)`.

```text
Optimizers.Rprop(params: {Tensor} | Module, opts?: {
    lr?: number,
    etas?: {number},
    step_sizes?: {number},
}) -> Optimizer
```

Defaults: `lr = 1e-2`, `etas = { 0.5, 1.2 }`, `step_sizes = { 1e-6, 50 }`. The initial step size for every element is `1e-2`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 0.5, -0.5 }, { 2 })
local optimizer = Optimizers.Rprop({ p }, { lr = 1e-2 })
optimizer:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0100
```

:::warning[Gotchas]

- `lr` is stored and returned by `get_lr()`, but the `Rprop` update does not use it. Control the step with `step_sizes` and `etas`.
- `etas` must be a pair of positive numbers. `step_sizes` must be a pair of positive numbers with the first value less than or equal to the second.

:::

:::note[Note]

- State keys are `stepSizes`, `prev`, and `prevStep`.

:::

### NAdam(params, opts?)

**Use case:** Adam with Nesterov momentum, which looks slightly ahead along the momentum direction.

`NAdam` keeps `m`, `v`, and `t`. It builds a Nesterov-style first moment that combines the current bias-corrected moment with the current gradient, then divides by the bias-corrected root of the second moment plus `eps`.

```text
Optimizers.NAdam(params: {Tensor} | Module, opts?: {
    lr?: number,
    betas?: {number},
    eps?: number,
    weight_decay?: number,
    momentum_decay?: number,
}) -> Optimizer
```

Defaults: `lr = 2e-3`, `betas = { 0.9, 0.999 }`, `eps = 1e-8`, `weight_decay = 0`, `momentum_decay = 0.004`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 1, 1 }, { 2 })
local optimizer = Optimizers.NAdam({ p }, { lr = 2e-3 })
optimizer:step()
print(optimizer:state_dict().count) -- 1
```

:::warning[Gotchas]

- `betas` must be a pair with values in `[0, 1)`.
- `eps` must be `> 0`; `weight_decay` and `momentum_decay` must be `>= 0`.

:::

:::note[Note]

- State keys are `m`, `v`, and `t`.

:::

### RAdam(params, opts?)

**Use case:** Adam with a rectified update that is gentler in the first steps, so you may not need a separate warmup.

`RAdam` keeps `m`, `v`, and `t`. It computes a rectification term from `t` and `beta2`. While the term is not ready, it takes a plain momentum step; after that, it uses a corrected adaptive step.

```text
Optimizers.RAdam(params: {Tensor} | Module, opts?: {
    lr?: number,
    betas?: {number},
    eps?: number,
    weight_decay?: number,
}) -> Optimizer
```

Defaults: `lr = 1e-3`, `betas = { 0.9, 0.999 }`, `eps = 1e-8`, `weight_decay = 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 1, 1 }, { 2 })
local optimizer = Optimizers.RAdam({ p }, { lr = 1e-3 })
optimizer:step()
print(optimizer:state_dict().count) -- 1
```

:::warning[Gotcha]

- `betas` must be a pair with values in `[0, 1)`; `eps > 0`; `weight_decay >= 0`.

:::

:::note[Note]

- State keys are `m`, `v`, and `t`.

:::

### SparseAdam(params, opts?)

**Use case:** Adam for parameters whose gradients are mostly zero, such as embedding tables. It skips every element whose gradient is zero.

`SparseAdam` keeps dense `m` and `v` tensors. On each step it only updates the elements where the gradient is not zero; other elements keep their old parameter value and moment values.

```text
Optimizers.SparseAdam(params: {Tensor} | Module, opts?: {
    lr?: number,
    betas?: {number},
    eps?: number,
}) -> Optimizer
```

Defaults: `lr = 1e-3`, `betas = { 0.9, 0.999 }`, `eps = 1e-8`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
p.grad = LewaTorch.tensor({ 1, 0 }, { 2 })
local optimizer = Optimizers.SparseAdam({ p }, { lr = 1e-3 })
optimizer:step()
print(optimizer:state_dict().count) -- 1
```

:::warning[Gotchas]

- There is no `weight_decay` option for `SparseAdam`.
- Elements with a zero gradient are not updated on that step; the second parameter in the example stays `2` on its first step.
- It still keeps full-size dense moments, so it saves memory only when updates are sparse; it does not store sparse tensors.

:::

## Scheduler methods

A scheduler is built from an optimizer. It reads the optimizer's learning rate at construction as its base rate, and writes new rates into the optimizer through `set_lr`. Call `scheduler:step()` after `optimizer:step()` in each training step.

Core schedulers (`StepLR`, `ExponentialLR`, `CosineAnnealingLR`, `ReduceLROnPlateau`, `WarmupCosineLR`, `LinearWarmup`) and extra schedulers share four methods: `step`, `get_lr`, `state_dict`, and `load_state_dict`. Only `LRScheduler` and `PolynomialLR` also define `get_last_lr`.

### scheduler:step(metric?)

**Use case:** Advance the schedule by one step and write the new learning rate into the optimizer.

Most schedulers ignore the `metric` argument. Two use it: `ReduceLROnPlateau` needs a validation metric number, and `OneCycleLR` treats a number as an absolute step position. `ChainedScheduler` and `SequentialLR` pass the metric to their children.

```text
scheduler:step(metric?: number) -> ()
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.StepLR(optimizer, { step_size = 2, gamma = 0.5 })

scheduler:step()
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::warning[Gotchas]

- `ReduceLROnPlateau` raises `ReduceLROnPlateau.step needs a metric` when you call `step()` with no argument.
- Do not call scheduler `step` more than once per optimizer step, or the schedule advances faster than training.

:::

### scheduler:get_lr()

**Use case:** Read the learning rate that the scheduler has set on its optimizer.

```text
scheduler:get_lr() -> number
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.ExponentialLR(optimizer, { gamma = 0.5 })
scheduler:step()
print(string.format("%.4f", scheduler:get_lr())) -- 0.0500
```

:::note[Notes]

- Each scheduler's `get_lr` returns the optimizer's current learning rate (they all delegate to `optimizer:get_lr()`).
- `LRScheduler` and `PolynomialLR` also have `get_last_lr()`, which returns a one-element list `{ rate }`.

:::

### scheduler:state_dict()

**Use case:** Copy the scheduler's counters and settings for a checkpoint.

The saved fields depend on the scheduler. Common fields are `last` (the step counter), `base`, `lr`, and `format = 1`. For example, `StepLR` saves `last`, `step_size`, `gamma`, `lr`, and `format`; `ChainedScheduler` and `SequentialLR` also save a `child` list with each child's state.

```text
scheduler:state_dict() -> SchedulerState
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.StepLR(optimizer, { step_size = 2, gamma = 0.5 })
scheduler:step()

local saved = scheduler:state_dict()
print(tostring(saved.last) .. " " .. tostring(saved.format)) -- 1 1
```

:::warning[Gotcha]

- Extra schedulers do not save every option. For example, `OneCycleLR` saves `max_lr`, `total_steps`, `pct_start`, `div_factor`, and `final_div_factor`; `CosineAnnealingWarmRestarts` saves `T_0`, `T_mult`, and `T_i`.

:::

:::note[Note]

- `base` is the starting rate captured at construction. It is saved by schedulers that compute from it, such as `CosineAnnealingLR`.

:::

### scheduler:load_state_dict(incoming)

**Use case:** Restore a scheduler from a saved `state_dict()` so the schedule continues where it stopped.

`incoming` must be a table. When `format` is present it must be `1`. Counter fields such as `last` must be whole numbers; most schedulers require `last >= 0`, while `PolynomialLR` also accepts `last = -1`. The saved `lr`, when present, is applied to the optimizer.

For the six core schedulers, when `incoming.strict = true`, the optimizer's current learning rate must match the saved `lr`; otherwise the call raises and tells you to load the optimizer state before the scheduler state. Extra schedulers apply the saved learning rate without that check.

```text
scheduler:load_state_dict(incoming: SchedulerStateInput) -> Scheduler
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.StepLR(optimizer, { step_size = 2, gamma = 0.5 })
scheduler:step()
scheduler:step()
local saved = scheduler:state_dict()
scheduler:step() -- now 1 step past the saved point

scheduler:load_state_dict(saved)
print(string.format("%.4f", scheduler:get_lr())) -- 0.0500
```

:::tip[Tip]

- In a full checkpoint, load the optimizer state first and the scheduler state second. That order satisfies the strict learning-rate check.

:::

:::note[Notes]

- `load_state_dict` returns the scheduler object, so calls can be chained.
- Loading the scheduler sets the learning rate on the optimizer. A later manual `set_lr` changes what the next scheduler computation starts from.

:::

## Schedulers

| Scheduler | Pick it when |
| --- | --- |
| [StepLR](#steplropt-opts) | You want the rate to drop at fixed step intervals. |
| [ExponentialLR](#exponentiallropt-opts) | You want a smooth decay on every step. |
| [CosineAnnealingLR](#cosineannealinglropt-opts) | You want a cosine curve from the base rate to a minimum. |
| [ReduceLROnPlateau](#reducelronplateauopt-opts) | You want to lower the rate when a validation metric stops improving. |
| [WarmupCosineLR](#warmupcosinelropt-opts) | You want a short warmup followed by cosine decay. |
| [LinearWarmup](#linearwarmupopt-opts) | You want a warmup followed by a constant rate. |
| [MultiStepLR](#multisteplropt-opts) | You want drops at chosen, uneven step numbers. |
| [OneCycleLR](#onecyclelropt-opts) | You want one rise and fall over a fixed number of steps. |
| [CosineAnnealingWarmRestarts](#cosineannealingwarmrestartsopt-opts) | You want repeated cosine cycles. |
| [LambdaLR](#lambdalropt-lr_lambda) | Your rate is a custom formula times the base rate. |
| [MultiplicativeLR](#multiplicativelropt-lr_lambda) | Your rate is a custom factor times the current rate. |
| [ConstantLR](#constantlropt-opts) | You want a lower constant rate for a first phase. |
| [LinearLR](#linearlropt-opts) | You want a linear change between two rate factors. |
| [SequentialLR](#sequentiallropt-schedulers-milestones) | You want several schedulers in phases. |
| [ChainedScheduler](#chainedschedulerschedulers) | You want several schedulers to step together. |
| [CyclicLR](#cycliclropt-opts) | You want the rate to move up and down in cycles. |
| [LRScheduler](#lrscheduleropt-lastepoch) | You want the base scheduler object for custom code. |
| [PolynomialLR](#polynomiallropt-totaliters-power-lastepoch) | You want a polynomial decay to zero. |

### StepLR(opt, opts?)

**Use case:** Multiply the rate by `gamma` every `step_size` steps.

`StepLR` counts its `step()` calls in `last`. When `last` is a multiple of `step_size`, it multiplies the optimizer's current rate by `gamma`. Between drops, the rate stays the same.

```text
Optimizers.StepLR(opt: Optimizer, opts?: { step_size?: number, gamma?: number }) -> Scheduler
```

Defaults: `step_size = 30`, `gamma = 0.1`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.StepLR(optimizer, { step_size = 2, gamma = 0.5 })
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.1000
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::warning[Gotcha]

- `step_size` must be a whole number `>= 1`; `gamma` must be a finite number `> 0`.

:::

:::note[Notes]

- Its state saves `last`. Loading restores the counter, so a resumed run does not restart the count.
- Strict loading compares the optimizer's learning rate with the saved rate.

:::

### ExponentialLR(opt, opts?)

**Use case:** Multiply the rate by `gamma` on every step.

`ExponentialLR` has no counter. Every `step()` multiplies the current rate by `gamma`, so after `n` steps the rate is `base * gamma^n`.

```text
Optimizers.ExponentialLR(opt: Optimizer, opts?: { gamma?: number }) -> Scheduler
```

Default: `gamma = 0.9`, which must be a finite number `> 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.ExponentialLR(optimizer, { gamma = 0.5 })
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::warning[Gotcha]

- Loading requires an `lr` field and applies the strict check for core schedulers.

:::

:::note[Notes]

- Its state has no `last` counter: the saved rate itself carries the progress.
- With `gamma > 1`, the rate grows every step.

:::

### CosineAnnealingLR(opt, opts?)

**Use case:** Follow a cosine curve from the starting rate down to `eta_min` over `T_max` steps.

`CosineAnnealingLR` records the starting rate as `base`. On step `t` (counted from `1`, capped at `T_max`) it sets `lr = eta_min + (base - eta_min) * (1 + cos(pi * t / T_max)) / 2`. After `T_max` steps, the rate stays at `eta_min`.

```text
Optimizers.CosineAnnealingLR(opt: Optimizer, opts?: { T_max?: number, eta_min?: number }) -> Scheduler
```

Defaults: `T_max = 100`, `eta_min = 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.CosineAnnealingLR(optimizer, { T_max = 4, eta_min = 0 })
scheduler:step()
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::tip[Tip]

- Set `T_max` to the number of scheduler steps in the run, not the number of epochs.

:::

:::warning[Gotchas]

- `T_max` must be a whole number `>= 1`; `eta_min` must be `>= 0`.
- The first `step()` moves to the curve at `t = 1`; it does not keep the base rate.

:::

:::note[Note]

- Its state saves `last` and `base`. Loading restores `base` so a resumed run uses the original starting rate.

:::

### ReduceLROnPlateau(opt, opts?)

**Use case:** Lower the learning rate when a validation metric stops improving.

You call `scheduler:step(metric)` with a number, usually validation loss, after each check. The first metric becomes the best value. With `mode = "min"`, a new value is better when it is less than `best - min_delta`; with `"max"`, it is better when it is greater than `best + min_delta`. Each non-improving call adds `1` to `bad`. When `bad > patience`, the scheduler multiplies the rate by `factor`, clamps it to at least `min_lr`, and resets `bad` to `0`. An improving call resets `bad` to `0` too.

```text
Optimizers.ReduceLROnPlateau(opt: Optimizer, opts?: {
    factor?: number,
    patience?: number,
    min_lr?: number,
    mode?: string,
    min_delta?: number,
}) -> Scheduler
```

Defaults: `factor = 0.1`, `patience = 10`, `min_lr = 0`, `mode = "min"`, `min_delta = 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.ReduceLROnPlateau(optimizer, {
    mode = "min",
    factor = 0.5,
    patience = 1,
})

scheduler:step(1.0) -- first metric: new best
scheduler:step(1.0) -- not better: bad = 1
scheduler:step(1.0) -- bad = 2 > patience, so lr halves
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::warning[Gotchas]

- `factor` must satisfy `0 < factor < 1`; `patience` must be a whole number `>= 0`; `mode` must be `"min"` or `"max"`; `min_lr` and `min_delta` must be `>= 0`.
- Passing no metric raises `ReduceLROnPlateau.step needs a metric`. Passing a tensor raises `ReduceLROnPlateau.step needs a numeric metric, got table`.

:::

:::note[Notes]

- The reduction happens on the `patience + 1`-th non-improving call, because the check is `bad > patience`.
- Its state saves `best`, `bad`, `lr`, `patience`, and `factor`. Loading restores `bad` and `best`.
- Strict loading compares the optimizer's learning rate with the saved rate.

:::

### WarmupCosineLR(opt, opts?)

**Use case:** Ramp the rate up linearly from near zero, then decay it with a cosine curve.

`WarmupCosineLR` records the starting rate as `base`. During the first `warmup_steps` steps it follows `base * step / warmup_steps`. At the warmup step the rate is `base`. After that, it follows a cosine curve to `eta_min` over the remaining steps up to `total_steps`.

```text
Optimizers.WarmupCosineLR(opt: Optimizer, opts?: {
    warmup_steps?: number,
    total_steps?: number,
    eta_min?: number,
}) -> Scheduler
```

Defaults: `warmup_steps = 0`, `total_steps = 100`, `eta_min = 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.WarmupCosineLR(optimizer, {
    warmup_steps = 2,
    total_steps = 4,
    eta_min = 0,
})

scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.1000
```

:::warning[Gotchas]

- `warmup_steps` must be a finite number `>= 0`; `total_steps` must be `>= max(1, warmup_steps)`; `eta_min` must be `>= 0`.
- If `total_steps == warmup_steps`, the final rate is `eta_min`, not `base`.

:::

:::note[Notes]

- If `warmup_steps = 0`, the cosine decay starts on the first step.
- Its state saves `last`, `warmup_steps`, and `base`.

:::

### LinearWarmup(opt, opts?)

**Use case:** Ramp the rate up linearly to the starting rate, then hold it there.

`LinearWarmup` records `base` at construction. On step `n` it sets `lr = base * min(n, warmup_steps) / warmup_steps`. After the warmup ends, the rate stays at `base`.

```text
Optimizers.LinearWarmup(opt: Optimizer, opts?: { warmup_steps?: number }) -> Scheduler
```

Default: `warmup_steps = 10`, which must be a finite number `>= 1`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.LinearWarmup(optimizer, { warmup_steps = 4 })
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0250
```

:::tip[Tip]

- To decay after the warmup, put `LinearWarmup` (or `LinearLR`) and a decay scheduler inside `SequentialLR`.

:::

:::warning[Gotcha]

- `warmup_steps` must be at least `1`; `0` raises an error.

:::

:::note[Note]

- Its state saves `last`, `warmup_steps`, and `base`.

:::

### MultiStepLR(opt, opts?)

**Use case:** Multiply the rate by `gamma` at chosen step numbers.

On each `step()`, `MultiStepLR` adds `1` to `last`. When `last` equals a milestone, it multiplies the current rate by `gamma`. Steps between milestones keep the same rate.

```text
Optimizers.MultiStepLR(opt: Optimizer, opts?: { milestones?: {number}, gamma?: number }) -> Scheduler
```

Defaults: `milestones = { 30, 60, 90 }`, `gamma = 0.1`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.MultiStepLR(optimizer, {
    milestones = { 2, 4 },
    gamma = 0.5,
})
scheduler:step()
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::warning[Gotchas]

- `milestones` must be a non-empty table of positive whole numbers. `0` and negative numbers raise an error.
- `gamma` must be a finite number `> 0`.

:::

:::note[Note]

- Its state saves `last`, `base`, `milestones`, and `gamma`. Loading restores the saved rate without the strict core check.

:::

### OneCycleLR(opt, opts?)

**Use case:** One training cycle that starts below `max_lr`, rises to `max_lr` for the first part, and falls to a small final rate.

`OneCycleLR` computes the rate from the step number. It starts at `max_lr / div_factor`, rises linearly to `max_lr` over `pct_start * total_steps` steps, then falls to `max_lr / div_factor / final_div_factor` over the rest of the cycle. After `total_steps`, the rate stays at the final value. `anneal_strategy` selects a cosine (`"cos"`, the default) or a straight line (`"linear"`) for the falling part.

```text
Optimizers.OneCycleLR(opt: Optimizer, opts?: {
    max_lr?: number,
    total_steps?: number,
    pct_start?: number,
    div_factor?: number,
    final_div_factor?: number,
    anneal_strategy?: string,
}) -> Scheduler
```

Defaults: `max_lr = opt:get_lr()`, `total_steps = 100`, `pct_start = 0.3`, `div_factor = 25`, `final_div_factor = 1e4`, `anneal_strategy = "cos"`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.OneCycleLR(optimizer, {
    max_lr = 0.1,
    total_steps = 10,
    pct_start = 0.5,
})
for _ = 1, 10 do
    scheduler:step()
end
print(string.format("%.7f", optimizer:get_lr())) -- 0.0000004
```

:::warning[Gotchas]

- `max_lr` must be `> 0`; `total_steps` must be a whole number `>= 1`; `pct_start` must be in `[0, 1]`; `div_factor` and `final_div_factor` must be `> 0`.
- `anneal_strategy` must be `"cos"` or `"linear"`.
- If you pass a number to `step(metric)`, the scheduler uses that number as the absolute step position, not as a metric.

:::

:::note[Notes]

- The optimizer keeps its starting rate until the first scheduler step.
- Its state saves `last`, `base`, `max_lr`, `total_steps`, `pct_start`, `div_factor`, and `final_div_factor`.

:::

### CosineAnnealingWarmRestarts(opt, opts?)

**Use case:** Repeated cosine cycles. Each cycle starts again from `base` and ends at `eta_min`.

`CosineAnnealingWarmRestarts` keeps a cycle length `T_i`, which starts at `T_0`. On each step it adds `1` to `last` and computes the position inside the cycle as `last % T_i`. When that position is `0`, the rate reaches `base` again and the next cycle length is multiplied by `T_mult`.

```text
Optimizers.CosineAnnealingWarmRestarts(opt: Optimizer, opts?: {
    T_0?: number,
    T_mult?: number,
    eta_min?: number,
}) -> Scheduler
```

Defaults: `T_0 = 10`, `T_mult = 1`, `eta_min = 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.CosineAnnealingWarmRestarts(optimizer, {
    T_0 = 2,
    T_mult = 2,
    eta_min = 0,
})
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::warning[Gotcha]

- `T_0` and `T_mult` must be whole numbers `>= 1`; `eta_min` must be `>= 0`.

:::

:::note[Notes]

- With `T_mult = 1`, every cycle has the same length.
- Its state saves `last`, `base`, `T_0`, `T_mult`, `T_i`, and `eta_min`. Loading restores `T_i`.

:::

### LambdaLR(opt, lr_lambda)

**Use case:** Set the rate from your own formula: `base * f(step)`.

`lr_lambda` is a function that takes the step number (starting at `1`) and returns a multiplier. You can also pass a table of functions; only the function at index `1` is used, because LewaTorch optimizers have one parameter group. The scheduler calls the multiplier after adding `1` to its counter, then sets `lr = base * factor`.

```text
Optimizers.LambdaLR(opt: Optimizer, lr_lambda: ((step: number) -> number) | {[number]: (step: number) -> number}) -> Scheduler
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.LambdaLR(optimizer, function(step)
    return 1 / step
end)
scheduler:step()
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::warning[Gotchas]

- The first `step()` passes `1`, not `0`.
- `lr_lambda` must be a function or a table with a function at index `1`. Other entries must also be functions.
- The final rate goes through `optimizer:set_lr`, so a negative or non-number result raises an error there.

:::

:::note[Note]

- Its state saves `last`, `base`, and `lr`. It has no strict learning-rate check on load.

:::

### MultiplicativeLR(opt, lr_lambda)

**Use case:** Set the rate from a custom factor: `current_rate * f(step)`.

This works like `LambdaLR`, except that the factor multiplies the current rate, not the base rate. A constant factor such as `0.95` compounds on every step.

```text
Optimizers.MultiplicativeLR(opt: Optimizer, lr_lambda: ((step: number) -> number) | {[number]: (step: number) -> number}) -> Scheduler
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.MultiplicativeLR(optimizer, function(step)
    return 0.5
end)
scheduler:step()
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0250
```

:::note[Notes]

- The first `step()` passes `1` to the function.
- `lr_lambda` has the same function-or-table rule as `LambdaLR`.
- Its state saves `last`, `base` (the original rate), and `lr`. `base` is not used for the factor math.

:::

### ConstantLR(opt, opts?)

**Use case:** Hold the rate at `base * factor` for a first number of steps, then return to `base`.

For the first `total_iters` steps, `ConstantLR` sets `lr = base * factor`. On later steps it sets `lr = base`.

```text
Optimizers.ConstantLR(opt: Optimizer, opts?: { factor?: number, total_iters?: number }) -> Scheduler
```

Defaults: `factor = 1/3`, `total_iters = 5`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.ConstantLR(optimizer, { factor = 0.5, total_iters = 2 })
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
scheduler:step()
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.1000
```

:::warning[Gotcha]

- `factor` must be a finite number `>= 0`; `total_iters` must be a whole number `>= 1`.

:::

:::note[Note]

- Its state saves `last`, `base`, `factor`, and `total_iters`.

:::

### LinearLR(opt, opts?)

**Use case:** Move the rate linearly from `start_factor` to `end_factor` times the base rate over some steps, then hold `end_factor`.

On step `n` up to `total_iters`, `LinearLR` sets `lr = base * (start_factor + (end_factor - start_factor) * n / total_iters)`. After that it holds `lr = base * end_factor`.

```text
Optimizers.LinearLR(opt: Optimizer, opts?: {
    start_factor?: number,
    end_factor?: number,
    total_iters?: number,
}) -> Scheduler
```

Defaults: `start_factor = 1/3`, `end_factor = 1`, `total_iters = 5`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.LinearLR(optimizer, {
    start_factor = 0.5,
    end_factor = 1,
    total_iters = 2,
})
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0750
```

:::warning[Gotchas]

- `start_factor` and `end_factor` must be `>= 0`; `total_iters` must be a whole number `>= 1`.
- The first step is not exactly `start_factor * base`: it already includes `1 / total_iters` of the way to `end_factor`. In the example, step `1` blends halfway from `0.5` to `1`, giving `0.075`.

:::

:::note[Note]

- Its state saves `last`, `base`, `start_factor`, `end_factor`, and `total_iters`.

:::

### SequentialLR(opt, schedulers, milestones)

**Use case:** Run several schedulers one after another in phases, such as warmup then decay.

`SequentialLR` holds a list of schedulers and a list of step numbers where the next phase begins. The number of schedulers must be one more than the number of milestones. On each `step()`, it adds `1` to `last`, finds the active child from the milestones, and calls only that child's `step()`. The active child's schedule must make sense for the rate it starts from; each child captured the optimizer's rate when you built it.

```text
Optimizers.SequentialLR(opt: Optimizer, schedulers: {Scheduler}, milestones: {number}) -> Scheduler
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })

local first = Optimizers.LambdaLR(optimizer, function(step) return 1 end)
local second = Optimizers.LambdaLR(optimizer, function(step) return 0.5 end)
local scheduler = Optimizers.SequentialLR(optimizer, { first, second }, { 2 })

scheduler:step() -- step 1: first phase
scheduler:step() -- step 2: second phase starts
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::tip[Tip]

- Build the child schedulers before the parent, and keep their order aligned with the milestones.

:::

:::warning[Gotchas]

- `schedulers` and `milestones` must be tables, with `#schedulers == #milestones + 1`. A mismatch raises an error.
- Each milestone must be a positive whole number.

:::

:::note[Notes]

- The metric passed to `step(metric)` is forwarded to the active child.
- Its state saves `last`, `base`, `milestones`, and `child` (every child's state). Loading restores child states when `child` is present.

:::

### ChainedScheduler(schedulers)

**Use case:** Apply several schedulers on the same step, one after another.

`ChainedScheduler` takes no optimizer. On each `step()` it calls `step(metric)` on every child in order, so later children see rates set by earlier ones. Its `get_lr` returns the rate of the last child.

```text
Optimizers.ChainedScheduler(schedulers: {Scheduler}) -> Scheduler
```

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })

local first = Optimizers.LambdaLR(optimizer, function(step) return 1 end)
local second = Optimizers.LambdaLR(optimizer, function(step) return 0.5 end)
local scheduler = Optimizers.ChainedScheduler({ first, second })

scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0500
```

:::warning[Gotcha]

- `schedulers` must be a non-empty table; every child must be a scheduler table with `step`, `state_dict`, and `load_state_dict`.

:::

:::note[Notes]

- Unlike `SequentialLR`, it has no `optimizer` field and no milestone argument.
- Its state saves `last` and `child`; loading restores each child's state.

:::

### CyclicLR(opt, opts?)

**Use case:** Move the rate up and down between `base_lr` and `max_lr` in repeating cycles.

`CyclicLR` computes a position `pos = step % (step_size_up + step_size_down)`. It rises linearly during the first part of the cycle and falls during the second part. `mode` changes how the peak behaves: `"triangular"` repeats the same peak; `"triangular2"` halves the peak height each cycle; `"exp_range"` scales by `gamma^step`.

```text
Optimizers.CyclicLR(opt: Optimizer, opts?: {
    base_lr?: number,
    max_lr?: number,
    step_size_up?: number,
    step_size_down?: number,
    mode?: string,
    gamma?: number,
}) -> Scheduler
```

Defaults: `base_lr = opt:get_lr()`, `max_lr = base_lr * 10`, `step_size_up = 2000`, `step_size_down = step_size_up`, `mode = "triangular"`, `gamma = 1.0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.CyclicLR(optimizer, {
    base_lr = 0.1,
    max_lr = 0.2,
    step_size_up = 2,
    step_size_down = 2,
    mode = "triangular",
})
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.1500
```

:::warning[Gotchas]

- `base_lr` must be `>= 0`; `max_lr` must be `>= base_lr`.
- `step_size_up` and `step_size_down` must be whole numbers `>= 1`.
- `mode` must be `"triangular"`, `"triangular2"`, or `"exp_range"`; `gamma` must be `> 0`.

:::

:::note[Note]

- Its state saves `last`, `base_lr`, and `max_lr`.

:::

### LRScheduler(opt, lastEpoch?)

**Use case:** A base scheduler object with the standard fields and methods, useful when you write your own scheduler code.

`LRScheduler` records `optimizer`, `base_lrs = { opt:get_lr() }`, and `last_epoch`. Its default `step()` adds `1` to `last_epoch` and writes the current rate back (so the rate does not change). It has `get_lr`, `get_last_lr` (which returns a one-element list), `state_dict`, and `load_state_dict`.

```text
Optimizers.LRScheduler(opt: Optimizer, lastEpoch?: number) -> Scheduler
```

Default: `lastEpoch = 0`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.LRScheduler(optimizer)

scheduler:step()
print(scheduler.last_epoch) -- 1
print(string.format("%.4f", scheduler:get_last_lr()[1])) -- 0.1000
```

:::warning[Gotchas]

- `opt` must have `get_lr` and `set_lr`; the error message says `LRScheduler needs an optimizer with get_lr and set_lr`.
- `lastEpoch` must be a whole number `>= 0`.

:::

:::note[Note]

- Its state saves `last`, `base`, and `lr`. Loading restores `last_epoch` and `base_lrs`.

:::

### PolynomialLR(opt, totalIters, power?, lastEpoch?)

**Use case:** Decay the base rate along a polynomial curve down to zero.

You can pass `total_iters` as a number, or as a table with `total_iters`, `power?`, and `last_epoch?`. On step `n`, it sets `lr = base * (1 - clamp(n, 0, total_iters) / total_iters)^power`. The rate reaches `0` at `total_iters` and stays there. With the default `last_epoch = -1`, the constructor leaves the rate unchanged; the first `step()` sets the rate for epoch `0`, which is still `base`.

```text
Optimizers.PolynomialLR(
    opt: Optimizer,
    totalIters: number | { total_iters: number, power?: number, last_epoch?: number },
    power?: number,
    lastEpoch?: number,
) -> Scheduler
```

Defaults: `power = 1`, `lastEpoch = -1`.

```lua
local p = LewaTorch.tensor({ 1, 2 }, { 2 }, true)
local optimizer = Optimizers.SGD({ p }, { lr = 0.1 })
local scheduler = Optimizers.PolynomialLR(optimizer, {
    total_iters = 2,
    power = 2,
    last_epoch = -1,
})

scheduler:step()
scheduler:step()
print(string.format("%.4f", optimizer:get_lr())) -- 0.0250
```

:::warning[Gotcha]

- `total_iters` must be a whole number `>= 1`; `power` must be `>= 0`; `last_epoch` must be a whole number `>= -1`.

:::

:::note[Notes]

- If `last_epoch >= 0`, the constructor immediately sets the learning rate for that epoch.
- `PolynomialLR` has `get_last_lr()` in addition to `get_lr()`.
- Its state saves `last`, `base`, `total_iters`, and `power`. Loading accepts `last >= -1`, unlike most schedulers.

:::

## Pure learning-rate helpers

These two functions are not schedulers. They take a step number and return a rate. Use them with `optimizer:set_lr(rate)` when you do not want a scheduler object.

### warmupCosineLR(step, baseLR, warmup, total, minLR?)

**Use case:** Compute one rate on a linear warmup plus cosine decay curve from plain numbers.

For `step < warmup`, it returns `baseLR * step / warmup`. After that it returns `minLR + (baseLR - minLR) * (1 + cos(pi * t / span)) / 2`, where `span = total - warmup` and `t = min(step - warmup, span)`. If `span <= 0`, it returns `minLR`.

```text
Optimizers.warmupCosineLR(step: number, baseLR: number, warmup: number, total: number, minLR?: number) -> number
```

```lua
local rate = Optimizers.warmupCosineLR(1, 0.1, 2, 4, 0)
print(string.format("%.4f", rate)) -- 0.0500
```

:::warning[Gotcha]

- Requires `step >= 0`, `baseLR >= 0`, `warmup >= 0`, `total >= max(1, warmup)`, and `minLR >= 0`.

:::

:::note[Note]

- `minLR` defaults to `0`.

:::

### stepDecayLR(step, baseLR, stepSize, gamma, minLR?)

**Use case:** Compute one rate that drops by `gamma` every `stepSize` steps.

It returns `max(minLR, baseLR * gamma ^ floor(step / stepSize))`.

```text
Optimizers.stepDecayLR(step: number, baseLR: number, stepSize: number, gamma: number, minLR?: number) -> number
```

```lua
local rate = Optimizers.stepDecayLR(4, 0.1, 2, 0.5, 0)
print(string.format("%.4f", rate)) -- 0.0250
```

:::warning[Gotchas]

- Requires `step >= 0`, `baseLR >= 0`, `stepSize >= 1`, and `gamma > 0`.
- These helpers have no state. Save your step counter yourself.

:::

:::note[Note]

- `minLR` defaults to `0`; the result never goes below it.

:::

## Gradient clipping

Gradient clipping changes gradients before an optimizer step. Large gradients can make one update swing too far. Clipping limits their size while keeping their direction (norm clipping) or caps each element (value clipping). Call it after `backward()` and before `optimizer:step()`.

### clip_grad_norm_(params, maxNorm, normType?)

**Use case:** Scale all gradients together when their total length is larger than `maxNorm`.

It collects every parameter that has a gradient, computes the total norm of their gradients, and, if that norm is larger than `maxNorm`, multiplies every gradient by `maxNorm / totalNorm`. It returns the total norm before clipping. `normType` is the order of the norm and defaults to `2`. Pass `math.huge` to use the largest absolute gradient element instead.

```text
Optimizers.clip_grad_norm_(params: {Tensor} | Module, maxNorm: number, normType?: number) -> number
```

```lua
local p = LewaTorch.tensor({ 1 }, { 1 }, true)
p.grad = LewaTorch.tensor({ 3 }, { 1 })
local total = Optimizers.clip_grad_norm_({ p }, 1.0)
print(string.format("%.4f", total)) -- 3.0000
print(string.format("%.4f", p.grad:get({ 1 }))) -- 1.0000
```

:::warning[Gotchas]

- `maxNorm` must be a finite number `> 0`. `math.huge` is rejected here.
- `normType` must be a positive number or exactly `math.huge`.
- If no parameter has a gradient, it raises `clip_grad_norm_: no grads to clip`.
- With `normType = math.huge`, the return value is the largest absolute gradient value, not a Euclidean norm.

:::

:::note[Note]

- It scales the existing gradient tensors in place when possible, so any code holding a reference to `param.grad` sees the clipped values.

:::

### clip_grad_value_(params, clipValue)

**Use case:** Limit every gradient element to the range `[-clipValue, clipValue]`.

Each gradient element `g` becomes `clamp(g, -clipValue, clipValue)`. This function returns nothing. It changes each existing gradient tensor in place when possible.

```text
Optimizers.clip_grad_value_(params: {Tensor} | Module, clipValue: number) -> ()
```

```lua
local p = LewaTorch.tensor({ 1 }, { 1 }, true)
p.grad = LewaTorch.tensor({ 3 }, { 1 })
Optimizers.clip_grad_value_({ p }, 1.0)
print(string.format("%.4f", p.grad:get({ 1 }))) -- 1.0000
```

:::warning[Gotchas]

- `clipValue` must be `> 0`.
- If no parameter has a gradient, it raises `clip_grad_value_: no grads to clip`.
- Value clipping can change the direction of the gradient. Prefer `clip_grad_norm_` when direction matters.

:::

## The lr_scheduler table

`Optimizers.lr_scheduler` is a table of scheduler constructors. It is built once when `NN.Optimizers` loads. It contains every function in `NN.Optimizers` whose name contains `LR`, plus `ReduceLROnPlateau` and `ChainedScheduler`.

:::tip[Tip]

- Code is clearer when you call constructors directly on `NN.Optimizers`.

:::

:::warning[Gotchas]

- Because the table is built by name, it also includes the pure helpers `warmupCosineLR` and `stepDecayLR`, which are not schedulers.
- `LinearWarmup` does not contain `LR`, so it is not in `lr_scheduler`. Call `Optimizers.LinearWarmup` directly.
- `CosineAnnealingWarmRestarts` does not contain `LR`, so it is not in `lr_scheduler` either.

:::

## Combine the methods

These recipes mix optimizers, schedulers, models, losses, and autograd. They are the place to see the pieces work together.

### A basic training loop with a scheduler

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local optimizer = Optimizers.AdamW(model:parameters(), { lr = 1e-2, weight_decay = 0.01 })
local scheduler = Optimizers.CosineAnnealingLR(optimizer, { T_max = 100, eta_min = 1e-4 })
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local targets = LewaTorch.tensor({ { 1 }, { 2 } })

for step = 1, 100 do
    optimizer:zero_grad()
    local loss = LewaTorch.mse_loss(model(inputs), targets)
    loss:backward()
    optimizer:step()
    scheduler:step()
end
print(string.format("%.6f", optimizer:get_lr())) -- 0.000100
```

### Clip gradients in the step

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local optimizer = Optimizers.Adam(model:parameters(), { lr = 1e-2 })
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local targets = LewaTorch.tensor({ { 1 }, { 2 } })

optimizer:zero_grad()
local loss = LewaTorch.mse_loss(model(inputs), targets)
loss:backward()
local norm = Optimizers.clip_grad_norm_(model:parameters(), 1.0)
optimizer:step()
print(norm) -- total gradient norm before clipping
```

### Accumulate gradients over micro-batches

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local optimizer = Optimizers.Adam(model:parameters(), { lr = 1e-3 })
local accumulationSteps = 4
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 } })
local targets = LewaTorch.tensor({ { 1 }, { 2 }, { 3 }, { 4 } })

optimizer:zero_grad()
for microStep = 1, accumulationSteps do
    local batchInputs = inputs:narrow(1, microStep, 1)
    local batchTargets = targets:narrow(1, microStep, 1)
    local loss = LewaTorch.mse_loss(model(batchInputs), batchTargets):div(accumulationSteps)
    loss:backward()
end
Optimizers.clip_grad_norm_(model:parameters(), 1.0)
optimizer:step()
```

### Validation loop with ReduceLROnPlateau

```lua
local model = LewaTorch.Modules.Linear.new(2, 1)
local optimizer = Optimizers.Adam(model:parameters(), { lr = 1e-2 })
local scheduler = Optimizers.ReduceLROnPlateau(optimizer, {
    mode = "min",
    factor = 0.5,
    patience = 5,
})
local inputs = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local targets = LewaTorch.tensor({ { 1 }, { 2 } })

for epoch = 1, 20 do
    optimizer:zero_grad()
    local trainLoss = LewaTorch.mse_loss(model(inputs), targets)
    trainLoss:backward()
    optimizer:step()

    model:eval()
    local valLoss = LewaTorch.with_no_grad(function()
        return LewaTorch.mse_loss(model(inputs), targets):item()
    end)
    model:train()

    scheduler:step(valLoss)
end
```

### Save and restore training state

```lua
local checkpoint = {
    model = model:state_dict(),
    optimizer = optimizer:state_dict(),
    scheduler = scheduler:state_dict(),
    step = step,
}
local blob = LewaTorch.save(checkpoint)
```

Restore the optimizer first and the scheduler second:

```lua
local checkpoint = LewaTorch.load(blob)
model:load_state_dict(checkpoint.model)
optimizer:load_state_dict(checkpoint.optimizer)
scheduler:load_state_dict(checkpoint.scheduler)
local step = checkpoint.step
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| Gradients grow every step | `zero_grad` was not called. | Call `optimizer:zero_grad()` before each forward pass. |
| `optimizer received a buffer` | A buffer, such as a running statistic, was in the parameter list. | Pass `model:parameters()` or the model itself. |
| `optimizer parameter ... is not floating point` | An integer or boolean tensor was passed as a parameter. | Cast trainable tensors to a floating dtype. |
| `SGD nesterov needs momentum > 0` | `nesterov = true` with zero momentum. | Set `momentum` to a value in `(0, 1)`. |
| `LBFGS step needs a closure that returns the loss` | `LBFGS:step()` was called with no function. | Pass a closure that clears grads, fills them, and returns the loss. |
| A loaded extra optimizer has default options | Extra optimizer state does not save options such as `momentum` or `betas`. | Pass the same options to the constructor, or save them yourself. |
| `optimizer state belongs to Adam, but this optimizer is SGD` | State from another optimizer class. | Use the same optimizer class when restoring. |
| `optimizer state covers N of M parameters (strict)` | A short state table was loaded with `strict = true`. | Use `strict = true` only with a full checkpoint, or load without it for a warm start. |
| `scheduler load_state_dict: optimizer lr ... disagrees` | Scheduler state was loaded before optimizer state or with a different rate. | Load optimizer state first, then scheduler state. |
| `ReduceLROnPlateau.step needs a metric` | Called `step()` with no number. | Pass the validation metric as a number. |
| Rate does not change with Rprop | Rprop ignores `lr`. | Adjust `step_sizes` and `etas` instead. |
| `clip_grad_norm_: no grads to clip` | No parameter has a gradient. | Clip after `backward()` and before `zero_grad()`. |
| `OneCycleLR` rate resets when you pass the validation loss | A number passed to `OneCycleLR:step(metric)` is treated as a step position. | Call `OneCycleLR:step()` with no argument. |

## Next steps

- [Autograd](./autograd.md): gradients, `backward`, and `GradScaler` for mixed precision.
- [Modules](./modules.md): parameters, buffers, and child modules.
- [Losses](./nn-losses.md): losses whose gradients the optimizer consumes.
- [I/O and Serialization](./io.md): save and restore model, optimizer, and scheduler state.
- [Reference](./reference.md): `OptimizerState`, `SchedulerState`, and all optimizer signatures.
