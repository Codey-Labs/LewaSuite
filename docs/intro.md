---
sidebar_position: 1
description: "Learn what LewaSuite contains and add LewaBox, LewaParser, and LewaTorch to your Roblox project."
---

# Overview

LewaSuite is a collection of Luau utility modules for Roblox. It has three systems:

| System | Purpose |
| --- | --- |
| [LewaBox](./lewabox/getting-started.md) | Runs untrusted Luau code in a sandbox. |
| [LewaParser](./lewaparser/getting-started.md) | Parses, edits, lints and analyzes Luau code. It also builds multi-file project graphs. |
| [LewaTorch](./lewatorch/getting-started.md) | Builds and trains neural networks with tensors, autograd, modules, optimizers, data loaders, and ready-made models. |

## Installation

Get LewaSuite from the [GitHub repository](https://github.com/Codey-Labs/LewaSuite). Open the [Releases page](https://github.com/Codey-Labs/LewaSuite/releases) and download the files you need.

| Module | Release file | Roblox location |
| --- | --- | --- |
| LewaBox | `LewaBox.rbxm` | `ReplicatedStorage.LewaBox` |
| LewaParser | `LewaParser.rbxm` | `ReplicatedStorage.LewaParser` |
| LewaTorch | `LewaTorch.rbxm` | `Workspace.LewaTorch` |

The release also includes `Suite-1.zip`, which has all three modules.

In Roblox Studio, right-click the target service in the Explorer, click **Insert from File...**, and select the `.rbxm` file. Keep the installed names shown in the table. See [LewaTorch Getting Started](./lewatorch/getting-started.md#install-in-roblox-studio).

Then require the modules:

```lua
local ReplicatedStorage = game:GetService("ReplicatedStorage")

local LewaBox = require(ReplicatedStorage.LewaBox)
local LewaParser = require(ReplicatedStorage.LewaParser)
local LewaTorch = require(workspace.LewaTorch)
```

Keep the LewaTorch tree at `Workspace.LewaTorch`. Its modules find each other through `script.Parent`, and some older modules use that exact path.

## Quick example

This example runs a small script in a sandbox:

```lua
local Sandbox = LewaBox.New({ tag = "demo" })

Sandbox:SetGlobal("answer", 42)

local ok, value = Sandbox:PcallString("return answer * 2")
print(ok, value) -- true 84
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
- Read the [LewaTorch Getting Started](./lewatorch/getting-started.md) guide.
- Open **API** in the top bar for the generated LewaBox and LewaParser API reference. The reference comes from the Moonwave comments in the source files.
- Use the [LewaTorch Reference](./lewatorch/reference.md) for enums, types, and all LewaTorch methods.
