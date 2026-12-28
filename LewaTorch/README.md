# LewaTorch

A deep-learning library for Roblox Luau with a PyTorch-shaped API. It provides tensors,
`requires_grad`, autograd, layers, losses, optimizers, data loaders, serialization,
pretrained model helpers, a custom-element Flow tensor type, and a built-in verification
suite.

- Version: `6.0.0` (`LewaTorch.Version`)
- Source language: Luau. Most modules start with `--!strict` and `--!optimize 2`; a few
  legacy shim modules do not.
- Public types: each exposed function, method, constructor, callback and exported type
  has a concrete Luau type. Public types do not use `any`, `unknown` or `*error-type*`;
  dynamic runtime state uses `Types.RuntimeValue`.

## Repository layout

`LewaTorch/` holds the module tree as it lives in a Roblox place. Paths under
`LewaTorch/` are paths under the root `LewaTorch` module:

| Path | Role |
|---|---|
| `LewaTorch.luau` | Source of the root `LewaTorch` ModuleScript. Builds the public table and re-exports `NN`, `Flow`, `Modules`, `Module`, `Enums`, `Types`, `Utils`, `IO`, `Diagnostics` and `debug`. |
| `init.luau` | Source of the child ModuleScript named `init` (the engine). Registers the ops and kernels and builds the root API. |
| `Core/`, `Kernels/`, `Ops/`, `Execution/`, `Autograd/` | Storage and dtypes, kernels, op wrappers, router and backward engine. |
| `NN/`, `Modules/` | Activations, normalization, losses, functional ops, optimizers, metrics; layers and model blocks. |
| `Models/`, `Data/`, `Serialization/`, `Checkpoint.luau`, `IO/` | Model definitions, datasets and loaders, save/load and checkpoints, GGUF and ONNX readers. |
| `Flow/` | Flow tensors, whose elements are user-defined types. |
| `Compiler/`, `Graph/`, `Parallel/` | Graph compilation, graph capture and worker pools. |
| `FFT.luau`, `Linalg.luau`, `Special.luau`, `Signal.luau`, `Distributions.luau`, `Random/` | FFT, linear algebra, special functions, signal processing, distributions, RNG. |
| `Utils/`, `Diagnostics/` | Debug, memory and parallel helpers; timing, metrics, watch and benchmark tools. |
| `Extra.luau`, `RootExtra.luau`, `Func.luau`, `Amp.luau`, `AutogradAPI.luau`, `Testing.luau` | PyTorch-compatibility surface, functional transforms, AMP, autograd helpers, `torch.testing` assertions. |
| `Graphs/`, `Kernel/` | Small legacy alias modules that forward to `Graph` and `Kernels`. |
| `Verification*.luau` | The test suite. |

Documentation:

- [docs/API_REFERENCE.md](docs/API_REFERENCE.md) - every root function, tensor method, module, optimizer and helper.
- [docs/FLOW_GUIDE.md](docs/FLOW_GUIDE.md) - complete guide to Flow tensors.

## Installation

LewaTorch is a tree of ModuleScripts. Build the same tree in Studio at `Workspace.LewaTorch`:

1. Create a ModuleScript named `LewaTorch` at `Workspace.LewaTorch` and put
   `LewaTorch.luau` in its `Source`.
2. Add `init.luau` under it as a child ModuleScript named `init`.
3. Add the rest of the tree under the root with this rule:
   - A file `Name.luau` becomes a ModuleScript named `Name`.
   - A folder becomes a Folder, unless a file with the same name sits beside it
     (`Flux.luau` with `Flux/`, `Utils.luau` with `Utils/`, and inside `Utils/`:
     `Debug.luau` with `Debug/`, `Memory.luau` with `Memory/`, `Parallel.luau` with
     `Parallel/`). In that case the folder's contents are children of that ModuleScript,
     not a separate Folder.

   For example, `Core/Tensor/Tensor.luau` is the ModuleScript
   `Workspace.LewaTorch.Core.Tensor.Tensor`, and `Flux/Promise.luau` is the child
   `Promise` of the `Flux` ModuleScript.
4. Require the root:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

Modules find each other with `script.Parent` and `script.init`, so keep the names and
nesting exact. Keep the tree at `Workspace.LewaTorch`: the examples assume that path, and
a few legacy modules (`Graphs/*`, `Kernel/*`, `Serialization/Version.luau`) require
`game.Workspace.LewaTorch` directly.

## Quick start

```lua
local LewaTorch = require(workspace.LewaTorch)

-- Seed first: model construction and random ops become reproducible.
LewaTorch.seed(42)

-- Tensor math and autograd.
local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, true) -- requires_grad = true
local y = x:mul(2):sum()
y:backward()
print(y:item()) -- 12

-- The module table is callable: LewaTorch(...) is an alias of LewaTorch.new(...).
local v = LewaTorch({ 4, 5, 6 }, { 3 })
local v_copy = v() -- calling a tensor with no arguments makes a copy, like v:clone()

-- A linear layer trained with SGD.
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

For non-Float32 tensors pass a dtype, for example
`LewaTorch.zeros({ 2, 2 }, false, LewaTorch.Enums.DType.Float64)`.

## Tests

The verification suite runs inside a Roblox place:

```lua
local Verification = require(workspace.LewaTorch.Verification)
local result = Verification.Run()
print(result.passed, "passed,", result.failed, "failed")
```

`result` also carries `failures`, `claims`, `covered`, `uncovered`, `detached` and
`backfail`. `Run()` resets the op dispatch cache at the start, so it gives the same result
after other code has run.

`LewaTorch.testing.assert_close` and `LewaTorch.testing.assert_equal` provide
`torch.testing`-style assertions for your own scripts.
