# LewaSuite

A collection of heavy-duty, fast Luau utility modules for Roblox.

| System | Purpose | Documentation |
| --- | --- | --- |
| LewaBox | Run untrusted Luau code in a sandbox with filters, restrictions, redirections, limits, and tracking. | [Getting Started](https://codey-labs.github.io/LewaSuite/docs/lewabox/getting-started/) · [API](https://codey-labs.github.io/LewaSuite/api/Sandbox/) |
| LewaParser | Parse, edit, lint, and analyze Luau code. Build multi-file project graphs and resolve `require` edges. | [Getting Started](https://codey-labs.github.io/LewaSuite/docs/lewaparser/getting-started/) · [API](https://codey-labs.github.io/LewaSuite/api/LewaParser/) |
| LewaTorch | Build and train neural networks with tensors, autograd, modules, optimizers, data loaders, models, Flow tensors, and PyTorch-style namespaces. | [Getting Started](https://codey-labs.github.io/LewaSuite/docs/lewatorch/getting-started/) · [Reference](https://codey-labs.github.io/LewaSuite/docs/lewatorch/reference/) |

## Installation

LewaSuite does not have a Wally package yet. Add the folders to your Roblox project directly:

1. Copy the `LewaBox` folder into `ReplicatedStorage`. Name it `LewaBox`.
2. Use the contents of `LewaParser/src` as one `ModuleScript` called `LewaParser` in `ReplicatedStorage`.
3. Copy the `LewaTorch` folder to `Workspace`. Build its module tree at `Workspace.LewaTorch`:
   - A file `Name.luau` becomes a `ModuleScript` called `Name`.
   - A folder becomes a `Folder`.
   - If a file and a folder have the same name (`Flux.luau` with `Flux/`, `Utils.luau` with `Utils/`), the folder contents are children of the `ModuleScript`.
   - Put `LewaTorch.luau` in the root `LewaTorch` `ModuleScript` and `init.luau` in a child `ModuleScript` called `init`.
4. Require the root from `workspace.LewaTorch`.

If you use Rojo, sync the same layout from your project file.

```lua
local ReplicatedStorage = game:GetService("ReplicatedStorage")

local LewaBox = require(ReplicatedStorage.LewaBox)
local LewaParser = require(ReplicatedStorage.LewaParser)
local LewaTorch = require(workspace.LewaTorch)
```

## Quick example

```lua
local Sandbox = LewaBox.New({ tag = "demo" })

Sandbox:SetGlobal("answer", 42)

local ok, value = Sandbox:PcallString("return answer * 2")
print(ok, value) -- true 84
```

```lua
LewaTorch.seed(42)

local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, true)
local y = x:mul(2):sum()
y:backward()
print(y:item(), x.grad:to_table()) -- 12 { 2, 2, 2 }
```

## Documentation

- [LewaBox Getting Started](https://codey-labs.github.io/LewaSuite/docs/lewabox/getting-started/)
- [LewaParser Getting Started](https://codey-labs.github.io/LewaSuite/docs/lewaparser/getting-started/)
- [LewaTorch Getting Started](https://codey-labs.github.io/LewaSuite/docs/lewatorch/getting-started/)
- [LewaTorch Reference](https://codey-labs.github.io/LewaSuite/docs/lewatorch/reference/)
- [API Reference](https://codey-labs.github.io/LewaSuite/api/)
