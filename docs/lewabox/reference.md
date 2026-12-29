---
description: "Reference for LewaBox enums, Sandbox options, data shapes, and the full method index."
---

# Reference

This page lists the public LewaBox enums, options, data shapes, and method index. The [Sandbox API](/api/Sandbox) page has the generated signatures.

## Module exports

```lua
local LewaBox = require(ReplicatedStorage.LewaBox)

LewaBox.New(options?)       -- returns a Sandbox
LewaBox.Deserialize(state)  -- returns a Sandbox
LewaBox.Enums               -- enum tables
LewaBox.Sandbox             -- Sandbox module table with New and Deserialize
```

## Enums

Enum values are symbols. Compare them with `==`. `tostring(value)` returns a readable label such as `LewaBox.Enums.FilterMode.Blacklist`.

### FilterMode

| Value | Description |
| --- | --- |
| `Blacklist` | Allow values unless a filter blocks them. Default. |
| `Whitelist` | Block values unless a filter allows them. |

### RequireMode

| Value | Description |
| --- | --- |
| `Disable` | Every `require` call raises an error. |
| `Vanilla` | `require` accepts strings only and cannot load files or instances. |
| `Roblox` | Call the host `require` function. Default. |
| `Custom` | Call the hook from `SetRequireHook`. |

### ReportFormat

| Value | Description |
| --- | --- |
| `Data` | Return the raw activity history array. |
| `H6x` | Return a text report. |
| `Lua` | Placeholder string. Not implemented yet. |

### ExecutionStatus

| Value | Description |
| --- | --- |
| `Success` | Successful run. |
| `Error` | Failed run. |
| `Terminated` | Run stopped by termination. |
| `Cancelled` | Run cancelled. |

### PresetKind

`Empty`, `Limited`, `Roblox`, `Vanilla`, `Strict`, `Plugin`.

These values exist in `LewaBox.Enums.PresetKind`. The current `LewaBox.New` does not apply presets.

### Helper enums

These enum tables also exist on `LewaBox.Enums`:

| Table | Values |
| --- | --- |
| `SecuritySeverity` | `Low`, `Medium`, `High`, `Critical` |
| `CodeSmellType` | `DeepNesting`, `UnusedVariable`, `DuplicateCode`, `LongFunction`, `ComplexCondition`, `GlobalAccess` |
| `SecurityRiskType` | `GlobalAccess`, `FunctionCall`, `PatternMatch`, `Require` |
| `TraceAction` | `Assign`, `Modify`, `Call`, `Return`, `Branch`, `Loop`, `Function`, `Global` |

## SandboxOptions

Pass this table to `LewaBox.New(options?)`. Every field is optional.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `env` | table? | allow-list default environment | Custom environment table. Replaces the default environment. |
| `globals` | table? | none | Initial globals. |
| `isolateEnv` | boolean? | `false` | Copy `env` before use. |
| `readonlyGlobals` | boolean? | `false` | Block global writes. |
| `filterMode` | FilterMode? | `Blacklist` | Initial filter mode. |
| `requireMode` | RequireMode? | `Roblox` | Initial require mode. |
| `modules` | table? | none | Initial module list. |
| `executor` | ExecutorFn? | `loadstring` | Custom code loader. |
| `allowAssetRequires` | boolean? | `false` | Allow number asset IDs in `Roblox` require mode. |
| `noRestrictionDefaults` | boolean? | `false` | Skip default restrictions. |
| `noRedirectorDefaults` | boolean? | `false` | Skip default redirections. |
| `timeoutSeconds` | number? | none | Run timeout in seconds. |
| `timeoutMessage` | string? | generated message | Timeout error message. |
| `instructionLimit` | number? | none | Limit ticks before termination. |
| `memoryLimitBytes` | number? | none | Allowed memory growth in bytes. |
| `restrictMatch` | array? | none | Source pattern entries `{ k = string, err = string }`. |
| `tag` | string? | none | Sandbox name. |
| `verbose` | boolean? | `false` | Stores the verbose flag. |
| `profilingEnabled` | boolean? | `false` | Collect profiling counts and timing. |
| `trackInstances` | boolean? | `false` | Record created and accessed instances. |
| `trackConnections` | boolean? | `false` | Record connections. |
| `metahooks` | array? | none | Metamethod hook records. |

The options type also declares `preset` and `scriptTerminationEnabled`. The current constructor does not apply them.

## Data shapes

### RedirectionEntry

```lua
{
	Value = any?,
	Callback = ((sandbox, value) -> any)?,
	SafeMode = boolean?,
}
```

### FilterSnapshot

```lua
{
	blacklist = { [any]: boolean | string },
	classBlacklist = { [string]: boolean | string },
	classTypeBlacklist = { [string]: boolean | string },
	rootBlacklist = { [Instance]: boolean | string },
	mode = FilterMode,
}
```

`RestoreFilter` copies these entries back into the sandbox.

### MetahookDefinition

```lua
{
	instance = Instance,
	metamethod = string,
	hook = (original, ...) -> ...,
}
```

### SandboxStats

See [Tracking](./tracking.md#profiling-and-stats) for field descriptions.

```lua
{
	Id = string,
	Tag = string?,
	IsTerminated = boolean,
	IsProfiling = boolean,
	CallCount = number,
	ExecutionTime = number,
	ExecutionCount = number,
	ErrorCount = number,
	MemoryUsed = number,
	ConnectionCount = number,
	ModuleCount = number,
	FilterMode = FilterMode,
	RequireMode = RequireMode,
	HasExecutor = boolean,
	UptimeSeconds = number,
}
```

### ActivityEntry

See [Tracking](./tracking.md#activity-tracking) for field descriptions.

```lua
{
	event = "call" | "get" | "set" | "getGlobal" | "setGlobal",
	timestamp = number,
	func = function?,
	funcName = string?,
	rawName = string?,
	object = any?,
	index = any?,
	value = any?,
	objectName = string?,
	indexName = string?,
	valueName = string?,
	argNames = { string }?,
	resultNames = { string }?,
}
```

### ExecutorFn

```lua
(code: string, env: table?) -> (...any) -> ...any
```

The executor returns a function, or `nil` and an error message.

## Method index

### Sandbox properties

`Terminated`, `IsTerminated`, `OnTerminate`, `OnUnterminate`, `OnError`, `OnExecute`.

### Execution

`LoadFunction`, `LoadString`, `LoadStringPcall`, `LoadFunctionPcall`, `ExecuteFunction`, `ExecuteString`, `PcallFunction`, `PcallString`, `ExecuteFunctionAsync`, `ExecuteStringAsync`, `PcallStringAsync`, `SetExecutor`, `ClearExecutor`, `GetExecutor`, `GetExecutorExtras`, `ClearExecutorExtras`.

### Environment

`SetGlobal`, `GetGlobal`, `RemoveGlobal`, `GetGlobals`, `MergeEnv`, `SetReadonlyGlobals`, `GetEnv`, `IsolateEnv`, `SetScript`, `BlacklistGlobal`, `AllowGlobal`, `IsGlobalBlacklisted`.

### Identity and config

`GetId`, `Tag`, `GetTag`, `SetVerbose`.

### Filters

`SetMode`, `GetMode`, `Blacklist`, `Whitelist`, `Unwhitelist`, `Except`, `Unblacklist`, `BlacklistType`, `BlacklistPrimitive`, `UnblacklistPrimitive`, `BlacklistClassName`, `BlacklistClass`, `BlacklistTree`, `ExceptClassName`, `ExceptClass`, `ExceptTree`, `UnblacklistClassName`, `UnblacklistClass`, `UnblacklistTree`, `SnapshotFilter`, `RestoreFilter`, `InBlacklist`, `FilterValue`.

### Restrictions and values

`Restrict`, `RestrictTree`, `RestrictReturn`, `RestrictPattern`, `RestrictionDefaults`, `Redirect`, `RedirectHandle`, `RemoveRedirect`, `GetRedirected`, `RedirectorDefaults`, `Poison`, `Import`, `Export`, `GetRealOf`.

### Modules

`SetRequireMode`, `GetRequireMode`, `SetRequireHook`, `AddModule`, `RemoveModule`, `GetModule`, `ListModules`, `AllowAssetRequires`, `RestrictAssetRequires`, `AddRestrictMatch`, `RemoveRestrictMatch`, `ClearRestrictMatch`.

### Limits and lifecycle

`SetTimeout`, `ClearTimeout`, `SetInstructionLimit`, `SetMemoryLimit`, `Terminate`, `Unterminate`, `CheckTermination`.

### Stats and activity

`EnableProfiling`, `DisableProfiling`, `GetStats`, `GetCallCount`, `GetExecutionTime`, `ResetStats`, `EnableActivityTracking`, `DisableActivityTracking`, `ActivityEvent`, `GenerateActivityReport`, `ResetActivity`, `GetActivityHistory`.

### Instance tracking

`TrackInstances`, `IsTrackingInstances`, `GetTrackedInstances`, `GetCreatedInstances`, `CleanupInstances`.

### Connection tracking

`TrackConnections`, `IsTrackingConnections`, `GetTrackedConnections`, `CleanupConnections`.

### Metamethod hooks

`HookMetamethod`, `UnhookMetamethod`, `GetMetamethodHooks`, `ClearMetamethodHooks`, `HookMetamethodDataType`, `GetMetamethodDataTypeHooks`, `UnhookMetamethodDataType`, `ClearMetamethodDataTypeHooks`.

### Copy and save

`Clone`, `Fork`, `Serialize`, `LewaBox.Deserialize`.

## Default global names

Default allowed globals are listed in [Environment](./environment.md#default-environment).

Default blocked globals:

`game`, `workspace`, `script`, `shared`, `_G`, `Instance`, `debug`, `getfenv`, `setfenv`, `loadstring`, `load`, `newproxy`, `collectgarbage`.

## See also

- [Getting Started](./getting-started.md): create a sandbox and run a first script.
- [Environment](./environment.md#default-environment): default allowed and blocked globals.
- [Tracking](./tracking.md#profiling-and-stats): `SandboxStats` fields and tracking guides.
- [Sandbox API](/api/Sandbox): generated signatures.
