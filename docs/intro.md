---
sidebar_position: 1
description: "Learn what LewaSuite contains and add LewaBox, LewaParser, LewaSchema, and LewaTorch to your Roblox project."
---

# Overview

LewaSuite is a collection of Luau utility modules for Roblox. It has four systems:

| System | Purpose |
| --- | --- |
| [LewaBox](./lewabox/getting-started.md) | Runs untrusted Luau code in a sandbox. |
| [LewaParser](./lewaparser/getting-started.md) | Parses, edits, lints and analyzes Luau code. It also builds multi-file project graphs. |
| [LewaSchema](./lewaschema/getting-started.md) | Validates objects, arrays, strings, numbers, Roblox values, and versioned data with chainable schemas. |
| [LewaTorch](./lewatorch/getting-started.md) | Builds and trains neural networks with tensors, autograd, modules, optimizers, data loaders, and ready-made models. |

## Installation

Get LewaSuite from the [GitHub repository](https://github.com/NoL-Coder/LewaSuite). Open the [Releases page](https://github.com/NoL-Coder/LewaSuite/releases) and download the files you need.

| Module | File |
| --- | --- |
| LewaBox | `LewaBox.rbxm` (Releases) |
| LewaParser | `LewaParser.rbxm` (Releases) |
| LewaSchema | [`LewaSchema.rbxm`](https://github.com/NoL-Coder/LewaSuite/blob/main/LewaSchema/LewaSchema.rbxm) (repository) |
| LewaTorch | `LewaTorch.rbxm` (Releases) |

The release also includes `Suite-1.zip`, which has LewaBox, LewaParser, and LewaTorch. The finished LewaSchema model is in the [`LewaSchema`](https://github.com/NoL-Coder/LewaSuite/tree/main/LewaSchema) folder.

Roblox Studio imports a `.rbxm` file with **Insert from File...**. See [LewaTorch Getting Started](./lewatorch/getting-started.md#install-in-roblox-studio).

Then require the modules:

```lua
local LewaBox = require(path.to.LewaBox)
local LewaParser = require(path.to.LewaParser)
local LewaSchema = require(path.to.LewaSchema)
local LewaTorch = require(path.to.LewaTorch)
```

## Quick example

This example runs a small script in a sandbox:

```lua
local Sandbox = LewaBox.New({ tag = "demo" })

Sandbox:SetGlobal("answer", 42)

local ok, value = Sandbox:PcallString("return answer * 2")
print(ok, value) -- true 84
```

This example validates a shop item with LewaSchema:

```lua
local ShopItem = LewaSchema.Object({
	Id = LewaSchema.String():min(1),
	Price = LewaSchema.Integer():min(0),
}):strict()

local result = ShopItem:Validate({ Id = "iron_sword", Price = 25, Extra = true })
print(result.OK, result.Issues[1].Path) -- false Extra
print(result.Issues[1].Code == LewaSchema.Enums.Codes.UnknownKey) -- true
```

This example computes a gradient with LewaTorch:

```lua
local x = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, true)
local y = x:mul(2):sum()
y:backward()
print(y:item(), x.grad:to_table()) -- 12 { 2, 2, 2 }
```

## Next steps

- Read the [LewaBox Getting Started](./lewabox/getting-started.md) guide.
- Read the [LewaParser Getting Started](./lewaparser/getting-started.md) guide.
- Read the [LewaSchema Getting Started](./lewaschema/getting-started.md) guide.
- Read the [LewaTorch Getting Started](./lewatorch/getting-started.md) guide.
- Open **API** in the top bar for the generated LewaBox and LewaParser API reference. The reference comes from the Moonwave comments in the source files.
- Use the [LewaTorch Reference](./lewatorch/reference.md) for enums, types, and all LewaTorch methods.
