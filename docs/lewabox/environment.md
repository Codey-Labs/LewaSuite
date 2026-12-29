---
description: "Control Sandbox globals, use custom environments, and protect globals in read-only mode."
---

# Environment

Every Sandbox has an environment table. Luau code reads globals from this table and writes new globals to it. The environment also controls which values reach sandbox code.

## Default environment

If you do not pass `env`, the sandbox builds an allow-list environment. It does not copy the module environment. It does not include `game`, `workspace`, `script`, `shared`, `_G`, `Instance`, `debug`, or `loadstring`.

The default environment includes these groups:

| Group | Names |
| --- | --- |
| Base functions | `assert`, `error`, `getmetatable`, `setmetatable`, `ipairs`, `pairs`, `next`, `pcall`, `xpcall`, `print`, `warn`, `rawequal`, `rawget`, `rawlen`, `rawset`, `select`, `tonumber`, `tostring`, `type`, `typeof`, `unpack`, `_VERSION` |
| Libraries | `bit32`, `buffer`, `coroutine`, `math`, `os`, `string`, `table`, `utf8`, `vector` |
| Task and time | `task`, `wait`, `delay`, `tick`, `time`, `elapsedTime` |
| Roblox constructors | `Axes`, `BrickColor`, `CFrame`, `Color3`, `ColorSequence`, `ColorSequenceKeypoint`, `DateTime`, `Enum`, `Faces`, `FloatCurveKey`, `Font`, `NumberRange`, `NumberSequence`, `NumberSequenceKeypoint`, `OverlapParams`, `PathWaypoint`, `PhysicalProperties`, `Random`, `Ray`, `RaycastParams`, `RaycastResult`, `Rect`, `Region3`, `Region3int16`, `RotationCurveKey`, `TweenInfo`, `UDim`, `UDim2`, `Vector2`, `Vector2int16`, `Vector3`, `Vector3int16` |

Library tables are copied and frozen where possible.

With the default restrictions on, these global names are blocked in the default environment:

`game`, `workspace`, `script`, `shared`, `_G`, `Instance`, `debug`, `getfenv`, `setfenv`, `loadstring`, `load`, `newproxy`, `collectgarbage`.

Reading or writing a blocked global raises an error:

```text
LewaBox: access to blacklisted global "game" is blocked
```

## Read and write globals

| Method | Returns | Description |
| --- | --- | --- |
| `SetGlobal(name, value)` | nothing | Add or replace one global. |
| `GetGlobal(name)` | any | Read one global through the sandbox filter. |
| `RemoveGlobal(name)` | nothing | Remove one global. |
| `GetGlobals()` | table | Get a frozen copy of all globals. |
| `MergeEnv(tbl)` | nothing | Copy every entry of a table into the environment. |

```lua
local Sandbox = LewaBox.New()

Sandbox:SetGlobal("version", 2)
print(Sandbox:GetGlobal("version")) -- 2

Sandbox:MergeEnv({ a = 1, b = 2 })
local globals = Sandbox:GetGlobals()
print(globals.a, globals.b) -- 1 2

Sandbox:RemoveGlobal("version")
print(Sandbox:GetGlobal("version")) -- nil
```

You can also set initial globals with the `globals` option:

```lua
local Sandbox = LewaBox.New({
	globals = {
		answer = 42,
	},
})
```

## Custom environment

Pass `env` to `LewaBox.New` to replace the default environment. The sandbox does not merge the default allow-list into your table.

```lua
local values = {
	name = "Lewa",
	double = function(value)
		return value * 2
	end,
}

local Sandbox = LewaBox.New({
	env = values,
})

local ok, result = Sandbox:PcallString("return double(21) .. ' ' .. name")
print(ok, result) -- true 42 Lewa
```

Set `isolateEnv = true` to copy the table first:

```lua
local values = { count = 1 }
local Sandbox = LewaBox.New({
	env = values,
	isolateEnv = true,
})

values.count = 99
local ok, result = Sandbox:PcallString("return count")
print(ok, result) -- true 1
```

With `isolateEnv` off, the sandbox uses the same table. Changes made by the sandbox affect your table, and changes you make to the table affect the sandbox.

### Per-run environment

Execution methods accept an optional `env` argument. When you pass one, the code runs with that environment instead of the sandbox globals.

```lua
local ok, result = Sandbox:PcallString("return x + 1", { x = 41 })
print(ok, result) -- true 42
```

:::note
A per-run environment does not inherit the sandbox globals. Add every global that the code needs to that table.
:::

### Safe compile helpers in a custom environment

If your custom environment contains `getfenv`, `setfenv`, `loadstring`, or `load`, the sandbox replaces them with safe versions. These versions only work with sandbox functions and environments. `loadstring` and `load` compile through the sandbox, so its limits and checks apply.

## Read the environment

`GetEnv()` returns the environment table. Use `SetGlobal` and `MergeEnv` for normal changes.

```lua
local env = Sandbox:GetEnv()
print(type(env)) -- table
```

`IsolateEnv()` replaces the internal environment with a shallow copy. Later changes to the original table no longer affect the sandbox.

```lua
local source = { value = 1 }
local Sandbox = LewaBox.New({ env = source })

Sandbox:IsolateEnv()
source.value = 2

local ok, result = Sandbox:PcallString("return value")
print(ok, result) -- true 1
```

## Read-only globals

`SetReadonlyGlobals(state)` turns write protection on or off. You can also set `readonlyGlobals = true` in the constructor.

```lua
local Sandbox = LewaBox.New({ readonlyGlobals = true })

local ok, err = Sandbox:PcallString("answer = 42")
print(ok, err) -- false ...read-only environment
```

Read-only mode blocks every global write from sandbox code, both to new names and to existing names. To add or change globals from trusted host code, use `SetGlobal` or `MergeEnv`.

```lua
Sandbox:SetGlobal("allowed", true)
local ok = Sandbox:PcallString("return allowed")
print(ok) -- true
```

## Global name filter

Use `BlacklistGlobal(name)` and `AllowGlobal(name)` to block or allow one global name. `IsGlobalBlacklisted(name)` checks the current state.

```lua
local Sandbox = LewaBox.New()

Sandbox:BlacklistGlobal("os")
print(Sandbox:IsGlobalBlacklisted("os")) -- true

local ok, err = Sandbox:PcallString("return os.clock()")
print(ok, err) -- false ...blacklisted global "os" is blocked

Sandbox:AllowGlobal("os")
print(Sandbox:IsGlobalBlacklisted("os")) -- false
```

The global name filter is separate from the value blacklist. See [Filtering](./filtering.md).

## Script emulation

`SetScript(newScript?)` sets the script instance that the sandbox uses. For a `BaseScript`, LewaBox also watches the `Disabled` property. A disabled script terminates the sandbox. Enabling it again calls `Unterminate`.

```lua
local scriptObject = Instance.new("Script")
Sandbox:SetScript(scriptObject)

Sandbox:SetScript(nil) -- clear the script
```

## Identity settings

```lua
Sandbox:Tag("worker-1")
print(Sandbox:GetTag()) -- worker-1
print(Sandbox:GetId()) -- unique id string
Sandbox:SetVerbose(true)
```

`SetVerbose(state)` stores the verbose flag on the sandbox. No other Sandbox method reads this flag yet, and `GetStats()` does not include it.

## Next steps

- [Filtering](./filtering.md): block values, classes, types, and instance trees.
- [Redirection](./redirection.md): restrict, redirect, and proxy host values.
- [Reference](./reference.md): all environment-related methods and enums.
