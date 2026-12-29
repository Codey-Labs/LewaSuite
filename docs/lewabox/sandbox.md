---
description: "Use the Sandbox class: properties, events, identity methods, and a full workflow example."
---

# Sandbox

A [Sandbox](/api/Sandbox) runs Luau code with a controlled environment. Each sandbox has its own environment, filters, restrictions, redirections, limits, and tracking state.

Create one with `LewaBox.New(options?)`. Read [Getting Started](./getting-started.md) for the full option list.

```lua
local ReplicatedStorage = game:GetService("ReplicatedStorage")
local LewaBox = require(ReplicatedStorage.LewaBox)

local Sandbox = LewaBox.New({
	tag = "my-sandbox",
	timeoutSeconds = 2,
})
```

## Properties

These properties belong to each Sandbox object. Do not assign them directly.

| Property | Type | Description |
| --- | --- | --- |
| `Terminated` | `boolean` or reason value | `false` when active. Otherwise the termination reason. Defaults to `true` when no reason is given. |
| `IsTerminated` | `boolean` | `true` when the sandbox is terminated. |
| `OnTerminate` | signal | Fires when the sandbox terminates. The listener gets the reason. |
| `OnUnterminate` | signal | Fires when the sandbox becomes active again. |
| `OnError` | signal | Fires when a pcall-style execution or async execution fails. The listener gets the error message. |
| `OnExecute` | signal | Fires when code or a function runs. The listener gets the code string, or `nil` for a function. |

Connect to a signal with `:Connect`:

```lua
local connection = Sandbox.OnTerminate:Connect(function(reason)
	print("sandbox stopped:", reason)
end)

Sandbox:Terminate("finished")
connection:Disconnect()
```

## Method groups

The Sandbox class has many methods. Each group has its own guide.

| Group | Methods | Guide |
| --- | --- | --- |
| Identity | `GetId`, `Tag`, `GetTag`, `SetVerbose` | This page. |
| Execution | `LoadString`, `LoadFunction`, `ExecuteString`, `ExecuteFunction`, pcall forms, async forms, executor methods | [Execution](./execution.md) |
| Environment | `SetGlobal`, `GetGlobal`, `RemoveGlobal`, `GetGlobals`, `MergeEnv`, `GetEnv`, `IsolateEnv`, `SetReadonlyGlobals`, `BlacklistGlobal`, `AllowGlobal`, `IsGlobalBlacklisted`, `SetScript` | [Environment](./environment.md) |
| Filters | `SetMode`, `GetMode`, `Blacklist*`, `Whitelist`, `Except*`, `Unblacklist*`, `SnapshotFilter`, `RestoreFilter`, `InBlacklist`, `FilterValue` | [Filtering](./filtering.md) |
| Restrictions and values | `Restrict*`, `Redirect*`, `Poison`, `Import`, `Export`, `GetRealOf` | [Redirection](./redirection.md) |
| Modules | `SetRequireMode`, `GetRequireMode`, `SetRequireHook`, `AddModule`, `RemoveModule`, `GetModule`, `ListModules`, `AllowAssetRequires`, `RestrictAssetRequires`, `AddRestrictMatch`, `RemoveRestrictMatch`, `ClearRestrictMatch` | [Modules](./modules.md) |
| Limits and lifecycle | `SetTimeout`, `ClearTimeout`, `SetInstructionLimit`, `SetMemoryLimit`, `Terminate`, `Unterminate`, `CheckTermination` | [Limits](./limits.md) |
| Tracking and copying | `EnableProfiling`, stats methods, activity methods, `TrackInstances`, `TrackConnections`, `GetTracked*`, `GetCreatedInstances`, `Cleanup*`, `HookMetamethod*`, `Clone`, `Fork`, `Serialize`, `Deserialize` | [Tracking](./tracking.md) |

## Identity methods

```lua
print(Sandbox:GetId()) -- LewaBox-<time>-<number>
Sandbox:Tag("new-name")
print(Sandbox:GetTag()) -- new-name
Sandbox:SetVerbose(true)
```

`GetId()` returns a unique string for the sandbox. `Tag(name)` changes the tag, and `GetTag()` returns it. The tag also appears in `GetStats().Tag` and in `Clone()` tags.

## Lifecycle example

```lua
local Sandbox = LewaBox.New({ timeoutSeconds = 1 })

Sandbox.OnTerminate:Connect(function(reason)
	print("stopped:", reason)
end)

local ok, err = Sandbox:PcallString("while true do end")
print(ok, err) -- false LewaBox: execution timed out after 1s
print(Sandbox.IsTerminated) -- true

Sandbox:Unterminate()
print(Sandbox.IsTerminated) -- false

local ok2, value = Sandbox:PcallString("return 7 * 6")
print(ok2, value) -- true 42
```

:::caution
A timeout terminates the sandbox. Unrelated code cannot run again until you call `Unterminate`, or until you create a new sandbox.
:::

## Full workflow example

```lua
local Sandbox = LewaBox.New({
	tag = "script-runner",
	globals = { score = 10 },
	timeoutSeconds = 2,
	instructionLimit = 100000,
})

Sandbox:BlacklistClassName("Part")
Sandbox:SetGlobal("bonus", 5)

Sandbox.OnError:Connect(function(message)
	warn("sandbox error:", message)
end)

local ok, result = Sandbox:PcallString([[
	return score + bonus
]])

print(ok, result) -- true 15

local state = Sandbox:Serialize()
local copy = LewaBox.Deserialize(state)
print(copy:GetTag()) -- script-runner

Sandbox:Terminate("done")
```

## Next steps

Read [Execution](./execution.md) to run code and handle results. Read [Reference](./reference.md) for all enums and data shapes, or open the [Sandbox API](/api/Sandbox) page for the generated method list.
