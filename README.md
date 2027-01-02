# LewaSuite

A collection of heavy-duty, fast Luau utility modules for Roblox.

| System | Purpose | Documentation |
| --- | --- | --- |
| LewaBox | Run untrusted Luau code in a sandbox with filters, restrictions, redirections, limits, and tracking. | [Getting Started](https://nol-coder.github.io/LewaSuite/docs/lewabox/getting-started/) · [API](https://nol-coder.github.io/LewaSuite/api/Sandbox/) |
| LewaParser | Parse, edit, lint, and analyze Luau code. Build multi-file project graphs and resolve `require` edges. | [Getting Started](https://nol-coder.github.io/LewaSuite/docs/lewaparser/getting-started/) · [API](https://nol-coder.github.io/LewaSuite/api/LewaParser/) |
| LewaSchema | Validate data with chainable schemas, clear issue paths, symbol issue codes, and version upgrades. | [Getting Started](https://nol-coder.github.io/LewaSuite/docs/lewaschema/getting-started/) · [Release Notes](https://nol-coder.github.io/LewaSuite/docs/lewaschema/release-notes/) |
| LewaTorch | Build and train neural networks with tensors, autograd, modules, optimizers, data loaders, models, Flow tensors, and PyTorch-style namespaces. | [Getting Started](https://nol-coder.github.io/LewaSuite/docs/lewatorch/getting-started/) · [Reference](https://nol-coder.github.io/LewaSuite/docs/lewatorch/reference/) |

## Installation

Get LewaSuite from the [GitHub repository](https://github.com/NoL-Coder/LewaSuite). Open the [Releases page](https://github.com/NoL-Coder/LewaSuite/releases) and download the files you need.

| Module | File |
| --- | --- |
| LewaBox | `LewaBox.rbxm` (Releases) |
| LewaParser | `LewaParser.rbxm` (Releases) |
| LewaSchema | [`LewaSchema.rbxm`](https://github.com/NoL-Coder/LewaSuite/blob/main/LewaSchema/LewaSchema.rbxm) (repository) |
| LewaTorch | `LewaTorch.rbxm` (Releases) |

The release also includes `Suite-1.zip`, which has LewaBox, LewaParser, and LewaTorch. The finished LewaSchema model is in the [`LewaSchema`](https://github.com/NoL-Coder/LewaSuite/tree/main/LewaSchema) folder.

Roblox Studio imports a `.rbxm` file with **Insert from File...**.

Then require the modules:

```lua
local LewaBox = require(path.to.LewaBox)
local LewaParser = require(path.to.LewaParser)
local LewaSchema = require(path.to.LewaSchema)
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
local ShopItem = LewaSchema.Object({
	Id = LewaSchema.String():min(1),
	Price = LewaSchema.Integer():min(0),
}):strict()

local result = ShopItem:Validate({ Id = "iron_sword", Price = 25, Extra = true })
print(result.OK, result.Issues[1].Path) -- false Extra
print(result.Issues[1].Code == LewaSchema.Enums.Codes.UnknownKey) -- true
```

```lua
LewaTorch.seed(42)

local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, true)
local y = x:mul(2):sum()
y:backward()
print(y:item(), x.grad:to_table()) -- 12 { 2, 2, 2 }
```

## Documentation

- [LewaBox Getting Started](https://nol-coder.github.io/LewaSuite/docs/lewabox/getting-started/)
- [LewaParser Getting Started](https://nol-coder.github.io/LewaSuite/docs/lewaparser/getting-started/)
- [LewaSchema Getting Started](https://nol-coder.github.io/LewaSuite/docs/lewaschema/getting-started/)
- [LewaSchema Release Notes](https://nol-coder.github.io/LewaSuite/docs/lewaschema/release-notes/)
- [LewaTorch Getting Started](https://nol-coder.github.io/LewaSuite/docs/lewatorch/getting-started/)
- [LewaTorch Reference](https://nol-coder.github.io/LewaSuite/docs/lewatorch/reference/)
- [API Reference](https://nol-coder.github.io/LewaSuite/api/)
