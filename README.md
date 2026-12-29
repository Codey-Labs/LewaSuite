# LewaSuite

A collection of heavy-duty, fast Luau utility modules for Roblox.

| System | Purpose | Documentation |
| --- | --- | --- |
| LewaBox | Run untrusted Luau code in a sandbox with filters, restrictions, redirections, limits, and tracking. | [Getting Started](https://codey-labs.github.io/LewaSuite/docs/lewabox/getting-started/) · [API](https://codey-labs.github.io/LewaSuite/api/Sandbox/) |
| LewaParser | Parse, edit, lint, and analyze Luau code. Build multi-file project graphs and resolve `require` edges. | [Getting Started](https://codey-labs.github.io/LewaSuite/docs/lewaparser/getting-started/) · [API](https://codey-labs.github.io/LewaSuite/api/LewaParser/) |
| LewaTorch | Build and train neural networks with tensors, autograd, modules, optimizers, data loaders, models, Flow tensors, and PyTorch-style namespaces. | [Getting Started](https://codey-labs.github.io/LewaSuite/docs/lewatorch/getting-started/) · [Reference](https://codey-labs.github.io/LewaSuite/docs/lewatorch/reference/) |

## Installation

Get LewaSuite from the [GitHub repository](https://github.com/Codey-Labs/LewaSuite). Open the [Releases page](https://github.com/Codey-Labs/LewaSuite/releases) and download the files you need.

| Module | Release file |
| --- | --- |
| LewaBox | `LewaBox.rbxm` |
| LewaParser | `LewaParser.rbxm` |
| LewaTorch | `LewaTorch.rbxm` |

The release also includes `Suite-1.zip`, which has all three modules.

Roblox Studio imports a `.rbxm` file with **Insert from File...**.

Then require the modules:

```lua
local LewaBox = require(path.to.LewaBox)
local LewaParser = require(path.to.LewaParser)
local LewaTorch = require(path.to.LewaTorch)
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
