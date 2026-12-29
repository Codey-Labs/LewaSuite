---
description: "Read Sandbox stats and activity, track instances and connections, and clone or save a sandbox."
---

# Tracking and Snapshots

LewaBox can record stats, activity history, created instances, and connections. It can also copy a sandbox, fork it with new settings, and save its serializable settings.

## Profiling and stats

| Method | Returns | Description |
| --- | --- | --- |
| `EnableProfiling()` | nothing | Turn profiling collection on. |
| `DisableProfiling()` | nothing | Turn profiling collection off. |
| `GetStats()` | table | Return a frozen table of counts, settings, and timing. |
| `GetCallCount()` | number | Return the recorded call count. |
| `GetExecutionTime()` | number | Return the recorded execution time. |
| `ResetStats()` | nothing | Reset call, execution, and error counts. |

Set `profilingEnabled = true` in the constructor to start with profiling on.

```lua
local Sandbox = LewaBox.New({
	tag = "profiled",
	profilingEnabled = true,
})

Sandbox:PcallString("return 1 + 1")
Sandbox:PcallString("error('bad')")

local stats = Sandbox:GetStats()
print(stats.Tag) -- profiled
print(stats.ExecutionCount >= 1) -- true
print(stats.ErrorCount) -- 1

print(Sandbox:GetExecutionTime() >= 0) -- true
print(Sandbox:GetCallCount() >= 0) -- true

Sandbox:ResetStats()
```

`GetStats()` returns these fields:

| Field | Type | Description |
| --- | --- | --- |
| `Id` | string | Unique sandbox id. |
| `Tag` | string? | Tag from the constructor or `Tag()`. |
| `IsTerminated` | boolean | Current termination state. |
| `IsProfiling` | boolean | Whether profiling is on. |
| `CallCount` | number | Recorded call count. |
| `ExecutionTime` | number | Recorded execution time. |
| `ExecutionCount` | number | Number of profiled runs. |
| `ErrorCount` | number | Number of caught errors. |
| `MemoryUsed` | number | Current value from `gcinfo()`. |
| `ConnectionCount` | number | Number of tracked connections. |
| `ModuleCount` | number | Number of modules in the module list. |
| `FilterMode` | symbol | Active filter mode. |
| `RequireMode` | symbol | Active require mode. |
| `HasExecutor` | boolean | Whether a custom executor is set. |
| `UptimeSeconds` | number | Seconds since the sandbox was created. |

## Activity tracking

Activity tracking records actions that happen through LewaBox checks. It is off by default.

| Method | Returns | Description |
| --- | --- | --- |
| `EnableActivityTracking()` | nothing | Start recording activity. |
| `DisableActivityTracking()` | nothing | Stop recording activity. |
| `ActivityEvent(eventType, ...)` | nothing | Record a manual event when tracking is on. |
| `GetActivityHistory()` | array | Return recorded activity entries. |
| `GenerateActivityReport(format)` | string or array | Return the history as data or text. |
| `ResetActivity()` | nothing | Clear the history. |

```lua
local Enums = LewaBox.Enums
local Sandbox = LewaBox.New()

Sandbox:EnableActivityTracking()
Sandbox:SetGlobal("answer", 42)
Sandbox:PcallString("return answer")

local history = Sandbox:GetActivityHistory()
for _, entry in ipairs(history) do
	print(entry.event, entry.indexName, entry.valueName)
end

local data = Sandbox:GenerateActivityReport(Enums.ReportFormat.Data)
print(#data == #history) -- true

local report = Sandbox:GenerateActivityReport(Enums.ReportFormat.H6x)
print(type(report)) -- string

Sandbox:ResetActivity()
Sandbox:DisableActivityTracking()
```

Each recorded entry has an `event` field. Its value is one of `"call"`, `"get"`, `"set"`, `"getGlobal"`, or `"setGlobal"`.

When you call `ActivityEvent` yourself, use the recorder name: `"Call"`, `"Get"`, `"Set"`, `"GetGlobal"`, or `"SetGlobal"`. The recorder name is case-sensitive.

Each activity entry has these fields:

| Field | Type | Description |
| --- | --- | --- |
| `event` | string | Event kind. |
| `timestamp` | number | Time from `os.clock()`. |
| `func` | function? | Function for a call event. |
| `funcName` | string? | Readable function name. |
| `rawName` | string? | Raw debug name. |
| `object` | any? | Object for a get or set event. |
| `index` | any? | Key or global name. |
| `value` | any? | Value or result. |
| `objectName` | string? | Readable object name. |
| `indexName` | string? | Readable key or global name. |
| `valueName` | string? | Readable value name. |
| `argNames` | array? | Readable call argument names. |
| `resultNames` | array? | Readable call result names. |

### Report formats

| Format | Result |
| --- | --- |
| `Enums.ReportFormat.Data` | The raw history array. |
| `Enums.ReportFormat.H6x` | A text report with one line per entry. |
| `Enums.ReportFormat.Lua` | A placeholder string. This format is not implemented yet. |

For example:

```lua
Sandbox:ActivityEvent("GetGlobal", "answer", 42)
```

This adds an entry with `event = "getGlobal"`, `index = "answer"`, and `value = 42`.

## Instance tracking

Instance tracking records instances that sandbox code creates or accesses. It is off by default.

| Method | Returns | Description |
| --- | --- | --- |
| `TrackInstances(enable)` | nothing | Turn instance tracking on or off. |
| `IsTrackingInstances()` | boolean | Check the current state. |
| `GetCreatedInstances()` | array | Instances that sandbox code created. |
| `GetTrackedInstances()` | array | Created instances first, then accessed instances. |
| `CleanupInstances()` | nothing | Destroy created instances and clear both lists. |

Set `trackInstances = true` in the constructor to start with tracking on.

```lua
local Sandbox = LewaBox.New({
	env = {
		Instance = Instance,
	},
	trackInstances = true,
})

local ok, err = Sandbox:PcallString([[
	local part = Instance.new("Part")
	part.Name = "SandboxPart"
]])

print(ok, err) -- true nil

local created = Sandbox:GetCreatedInstances()
print(#created) -- 1
print(created[1].Name) -- SandboxPart

print(#Sandbox:GetTrackedInstances())

Sandbox:CleanupInstances()
```

`GetCreatedInstances()` returns instances created with `Instance.new`, `Instance.fromExisting`, and `:Clone()` while tracking is on. `GetTrackedInstances()` also includes instances that sandbox code read. `CleanupInstances()` calls `Destroy()` on every created instance, then clears both lists.

## Connection tracking

Connection tracking records `RBXScriptConnection` values that sandbox code gets through proxies.

| Method | Returns | Description |
| --- | --- | --- |
| `TrackConnections(enable)` | nothing | Turn connection tracking on or off. |
| `IsTrackingConnections()` | boolean | Check the current state. |
| `GetTrackedConnections()` | array | Tracked connection objects. |
| `CleanupConnections()` | nothing | Disconnect all tracked connections and clear the list. |

```lua
local Sandbox = LewaBox.New({
	env = {
		workspace = workspace,
	},
	trackConnections = true,
})

Sandbox:PcallString([[
	local connection = workspace.ChildAdded:Connect(function() end)
]])

local connections = Sandbox:GetTrackedConnections()
print(#connections >= 1) -- true

Sandbox:CleanupConnections()
```

`Terminate()` also disconnects tracked connections.

## Metamethod hooks

Hook a metamethod to run your function before the original behavior. Hooks run only for values that pass through LewaBox proxies.

### Per-instance hooks

| Method | Returns | Description |
| --- | --- | --- |
| `HookMetamethod(instance, metamethod, hook)` | nothing | Install or replace one hook. |
| `UnhookMetamethod(instance, metamethod)` | nothing | Remove one hook. |
| `GetMetamethodHooks(instance)` | table or `nil` | Get the hooks for an instance. |
| `ClearMetamethodHooks(instance?)` | nothing | Clear hooks for one instance, or every instance when `nil`. |

The hook gets the original function first, then the access arguments. For `__index`, the arguments are `(object, key)`. For `__newindex`, they are `(object, key, value)`.

```lua
local part = Instance.new("Part")
part.Name = "RealName"

local Sandbox = LewaBox.New()
Sandbox:SetGlobal("part", part)

Sandbox:HookMetamethod(part, "__index", function(original, object, key)
	if key == "Name" then
		return "HiddenName"
	end
	return original(object, key)
end)

local ok, value = Sandbox:PcallString("return part.Name")
print(ok, value) -- true HiddenName

Sandbox:UnhookMetamethod(part, "__index")
print(Sandbox:GetMetamethodHooks(part)) -- nil
```

You can also pass initial hooks in the constructor:

```lua
local Sandbox = LewaBox.New({
	metahooks = {
		{
			instance = part,
			metamethod = "__index",
			hook = function(original, object, key)
				return original(object, key)
			end,
		},
	},
})
```

### Data type hooks

Data type hooks run for any instance that matches a class name with `IsA`.

| Method | Returns | Description |
| --- | --- | --- |
| `HookMetamethodDataType(className, metamethod, hook)` | nothing | Install or replace one hook for a class. |
| `GetMetamethodDataTypeHooks(className)` | table or `nil` | Get hooks for a class. |
| `UnhookMetamethodDataType(className, metamethod)` | nothing | Remove one hook. |
| `ClearMetamethodDataTypeHooks(className?)` | nothing | Clear hooks for one class, or all classes when `nil`. |

```lua
local Sandbox = LewaBox.New()

Sandbox:HookMetamethodDataType("BasePart", "__index", function(original, object, key)
	if key == "Name" then
		return "Protected"
	end
	return original(object, key)
end)

local ok, value = Sandbox:PcallString([[
	local part = Instance.new("Part")
	return part.Name
]], { Instance = Instance })
```

An instance hook takes priority over a data type hook for the same metamethod.

## Clone and fork

`Clone()` returns a new Sandbox with copied settings. The clone gets a tag ending in `_clone`. `Fork(overrides?)` clones the sandbox and applies new options.

```lua
local Sandbox = LewaBox.New({
	tag = "base",
	globals = { score = 1 },
	filterMode = LewaBox.Enums.FilterMode.Blacklist,
	timeoutSeconds = 2,
})

Sandbox:BlacklistClassName("Part")

local clone = Sandbox:Clone()
print(clone:GetTag()) -- base_clone

local fork = Sandbox:Fork({
	tag = "forked",
	globals = { bonus = 5 },
	timeoutSeconds = 1,
})
print(fork:GetTag()) -- forked
```

`Clone()` copies:

- Globals.
- Filter mode and all filter entries.
- Modules, require hook, and require mode.
- Redirections, restrictions, restricted patterns, and restricted returns.
- Metamethod hooks and data type hooks.
- Executor, source match rules, read-only setting, asset require setting, profiling setting, timeout, and tracking flags.

:::caution
`Clone()` does not copy the instruction limit or the memory limit. It does not copy activity history or stats. Default restrictions and redirections are installed again for the new sandbox.
:::

`Fork(overrides)` applies these override fields after the clone:

- `executor`
- `requireMode`
- `filterMode`
- `tag`
- `profilingEnabled`
- `globals` (merged into the clone)
- `restrictMatch` (appended to the clone)

Other fields in the override table are ignored.

## Serialize and deserialize

`Serialize()` returns a table of serializable settings, globals, and filters. `LewaBox.Deserialize(state)` builds a new Sandbox from that table.

```lua
local Sandbox = LewaBox.New({
	tag = "saved",
	timeoutSeconds = 1,
})

Sandbox:SetGlobal("score", 10)
Sandbox:SetGlobal("helper", function() end) -- functions are not saved
Sandbox:BlacklistClassName("Part")
Sandbox:BlacklistGlobal("os")
Sandbox:AddRestrictMatch({ k = "loadstring", err = "no loadstring" })

local state = Sandbox:Serialize()
local copy = LewaBox.Deserialize(state)

print(copy:GetTag()) -- saved
print(copy:GetGlobal("score")) -- 10
print(copy:GetGlobal("helper")) -- nil
```

`Serialize()` saves:

| Field | Contents |
| --- | --- |
| `version` | Format version number. Currently `1`. |
| `filterMode` | Mode name string. |
| `requireMode` | Mode name string. |
| `readonlyGlobals` | Boolean. |
| `assetRequires` | Boolean. |
| `tag` | Tag or `nil`. |
| `profilingEnabled` | Boolean. |
| `trackInstances` | Boolean. |
| `trackConnections` | Boolean. |
| `timeoutSeconds`, `timeoutMessage` | Timeout settings. |
| `instructionLimit`, `memoryLimitBytes` | Limit settings. |
| `globals` | String-keyed globals with plain serializable values. Functions, userdata, threads, and cycles are skipped. |
| `globalBlacklist` | Blocked global names. |
| `blacklist` | Value, type, and primitive filters. Exceptions use `"__exception__"`. |
| `classBlacklist` | Exact class filters. |
| `classTypeBlacklist` | Class hierarchy filters. |
| `restrictMatch` | Source pattern entries. |
| `restrictedPatterns` | Pattern strings and messages. |

:::warning
`Deserialize` does not restore modules, the executor, error-return restrictions, value restrictions, redirections, instance hooks, data type hooks, or activity history. The new sandbox uses the default restrictions and default redirections.
:::

`Deserialize` checks the version. A wrong version raises an error.

## Next steps

- [Reference](./reference.md): data shapes and enums.
- [Limits](./limits.md): timeouts and termination.
- [Sandbox API](/api/Sandbox): generated signatures.
