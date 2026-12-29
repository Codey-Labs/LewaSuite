---
description: "Create a sandbox, run your first script, and learn the LewaBox request lifecycle."
---

# Getting Started

LewaBox runs untrusted Luau code in a controlled environment. You can filter values, block or redirect access, set limits, and record what the code does.

The public API is the [Sandbox](/api/Sandbox) class. Create a sandbox with `LewaBox.New`. You can also rebuild one from saved settings with `LewaBox.Deserialize`.

## Installation

Get LewaBox from the [LewaSuite GitHub repository](https://github.com/Codey-Labs/LewaSuite). Open the [Releases page](https://github.com/Codey-Labs/LewaSuite/releases) and download `LewaBox.rbxm`.

In Roblox Studio, right-click `ReplicatedStorage`, click **Insert from File...**, and select `LewaBox.rbxm`. Keep its name as `LewaBox`.

Then require it from a script:

```lua
local ReplicatedStorage = game:GetService("ReplicatedStorage")
local LewaBox = require(ReplicatedStorage.LewaBox)
```

## Module exports

The root module exposes these values:

```lua
LewaBox.New(options?)       -- creates a Sandbox
LewaBox.Deserialize(state)  -- rebuilds a Sandbox from Serialize output
LewaBox.Enums               -- FilterMode, RequireMode, ReportFormat and more
LewaBox.Sandbox             -- the Sandbox module table
```

## First sandbox

This example creates a sandbox, adds one global, and runs a short script.

```lua
local Sandbox = LewaBox.New({
	tag = "example",
	timeoutSeconds = 1,
})

Sandbox:SetGlobal("name", "Roblox")

local ok, result = Sandbox:PcallString([[
	return "Hello, " .. name
]])

print(ok, result) -- true Hello, Roblox

Sandbox:Terminate("done")
```

`PcallString` returns `true` and the results when the code succeeds. It returns `false` and the error message when the code fails or a limit stops it.

Use `ExecuteString` when you want errors to raise:

```lua
local result = Sandbox:ExecuteString("return 2 + 2")
print(result) -- 4

local success, err = pcall(Sandbox.ExecuteString, Sandbox, "error('bad code')")
print(success, err) -- false ...bad code
```

## Request lifecycle

Every sandbox moves through these states:

1. **Create.** `LewaBox.New` sets up the environment, default restrictions, and default redirections.
2. **Configure.** Set globals, filters, limits, modules, and redirections.
3. **Run.** Call `ExecuteString`, `PcallString`, `ExecuteFunction`, or an async method.
4. **Terminate.** Call `Terminate`, hit a limit, or let the code finish. Call `Unterminate` to allow runs again.

Check the state with `Sandbox.IsTerminated` and `Sandbox.Terminated`. Connect to `Sandbox.OnTerminate` and `Sandbox.OnError` to watch runs.

## Sandbox options

Pass an options table to `LewaBox.New`. All fields are optional. See [SandboxOptions](./reference.md#sandboxoptions) for every field, its type, and its default.

:::tip
For code that you do not control, start with `timeoutSeconds` and `instructionLimit`.
:::

`LewaBox.Enums.ReportFormat`, `ExecutionStatus`, `PresetKind`, and type helper enums also exist on the root module. See [Reference](./reference.md#enums).

## Default behavior

When you do not pass `env`, the sandbox builds an allow-list environment. It contains common Luau libraries, task helpers, and Roblox data type constructors. It does not inherit the module environment.

When you do not pass `noRestrictionDefaults`, the sandbox applies these defaults:

- Access to the LewaBox module folder stops the sandbox.
- Access to the Sandbox object stops the sandbox.
- These global names are blocked in the default environment:
  `game`, `workspace`, `script`, `shared`, `_G`, `Instance`, `debug`, `getfenv`, `setfenv`, `loadstring`, `load`, `newproxy`, `collectgarbage`.

When you do not pass `noRedirectorDefaults`, the sandbox installs these defaults:

- `wait`, `delay`, and `coroutine.resume` are replaced with sandbox-bound versions. They stop when the sandbox is terminated.
- `pairs`, `ipairs`, `type`, and `typeof` are wrapped so they see sandbox values.
- `require` is routed through the selected require mode.
- If instance tracking is on, `Instance.new` and `Instance.fromExisting` are redirected to record created instances.

See [Environment](./environment.md), [Filtering](./filtering.md), and [Redirection](./redirection.md) for details.

## Common examples

### Run code with limits

```lua
local Sandbox = LewaBox.New({
	timeoutSeconds = 1,
	instructionLimit = 50000,
	memoryLimitBytes = 512 * 1024,
})

local ok, err = Sandbox:PcallString([[
	local total = 0
	for i = 1, 1000 do
		total += i
	end
	return total
]])

print(ok, err) -- true 500500
```

### Add a trusted helper

```lua
local Sandbox = LewaBox.New()

Sandbox:SetGlobal("double", function(value)
	return value * 2
end)

local ok, result = Sandbox:PcallString("return double(21)")
print(ok, result) -- true 42
```

### Block an instance tree

```lua
local Lighting = game:GetService("Lighting")
local Sandbox = LewaBox.New()

Sandbox:BlacklistTree(Lighting)

local ok, value = Sandbox:PcallString("return 1 + 1")
print(ok, value) -- true 2
```

## Next steps

| Guide | Covers |
| --- | --- |
| [Sandbox](./sandbox.md) | Sandbox properties, events, and the full method map. |
| [Execution](./execution.md) | Running strings and functions, async runs with Oath, custom executors. |
| [Environment](./environment.md) | Globals, custom environments, read-only mode. |
| [Filtering](./filtering.md) | Blacklist and whitelist filters, class filters, snapshots. |
| [Redirection](./redirection.md) | Restrictions, redirections, proxies, import and export. |
| [Modules](./modules.md) | Require modes, module lists, source pattern checks. |
| [Limits](./limits.md) | Timeouts, instruction limits, memory limits, termination. |
| [Tracking](./tracking.md) | Stats, activity reports, instance and connection tracking. |
| [Reference](./reference.md) | Enums, option fields, data shapes, full method index. |
| [Sandbox API](/api/Sandbox) | Generated API reference. |
