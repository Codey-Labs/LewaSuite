---
description: "Block or allow values, types, classes, and instance trees with Sandbox filters."
---

# Filtering

Filters decide which values can pass between host code and sandbox code. They apply when code reads a global, reads or writes a proxy, calls a proxied function, or receives a value through `Import` and `Poison`.

## Filter modes

A sandbox has two filter modes:

| Mode | Behavior |
| --- | --- |
| `LewaBox.Enums.FilterMode.Blacklist` | Values are allowed unless a filter blocks them. This is the default. |
| `LewaBox.Enums.FilterMode.Whitelist` | Values are blocked unless a filter allows them. |

```lua
local Enums = LewaBox.Enums
local Sandbox = LewaBox.New()

print(Sandbox:GetMode() == Enums.FilterMode.Blacklist) -- true
Sandbox:SetMode(Enums.FilterMode.Whitelist)
print(Sandbox:GetMode() == Enums.FilterMode.Whitelist) -- true
```

In `Blacklist` mode, a blocked value becomes `nil` when sandbox code reads it, unless you call a check method with an error level. In `Whitelist` mode, unlisted values are blocked in the same way.

## Value filters

### Block one value

`Blacklist(value)` blocks one table, function, userdata, or Instance.

```lua
local secret = { key = "hidden" }
local Sandbox = LewaBox.New()

Sandbox:SetGlobal("public", { key = "ok" })
Sandbox:SetGlobal("secret", secret)
Sandbox:Blacklist(secret)

local ok, value = Sandbox:PcallString("return secret")
print(ok, value) -- true nil

local ok2, value2 = Sandbox:PcallString("return public.key")
print(ok2, value2) -- true ok
```

You cannot blacklist a primitive value directly. Use `BlacklistPrimitive` or `BlacklistType` for primitive types.

```lua
local ok = pcall(function()
	Sandbox:Blacklist("plain string")
end)
print(ok) -- false
```

### Allow or unblock one value

`Whitelist(value)` marks one value as allowed. `Unblacklist(value)` removes the entry for one value. `Unwhitelist` is an alias for `Unblacklist`.

```lua
local Sandbox = LewaBox.New()
local secret = { key = "hidden" }

Sandbox:Whitelist(secret)
Sandbox:Unblacklist(secret)
```

### Add an exception

`Except(value)` adds a value that a broad filter does not block. Use it with a class or type filter.

```lua
local part = Instance.new("Part")
local Sandbox = LewaBox.New({ env = { Part = part } })

Sandbox:BlacklistClass("BasePart")
Sandbox:Except(part)

local ok, result = Sandbox:PcallString("return Part.ClassName")
print(ok, result) -- true Part
```

## Type filters

| Method | Blocks | Example |
| --- | --- | --- |
| `BlacklistType(typeName)` | Values with this Luau `typeof` name. | `"Instance"`, `"Vector3"`, `"function"`, `"table"` |
| `BlacklistPrimitive(primitive)` | One primitive type. | `"string"`, `"boolean"`, `"number"`, `"nil"`, `"vector"` |
| `UnblacklistPrimitive(primitive)` | Removes a primitive block. | `"string"` |

```lua
local Sandbox = LewaBox.New()
Sandbox:BlacklistPrimitive("string")

Sandbox:SetGlobal("text", "hidden")
local ok, value = Sandbox:PcallString("return text")
print(ok, value) -- true nil

Sandbox:UnblacklistPrimitive("string")
local ok2, value2 = Sandbox:PcallString("return text")
print(ok2, value2) -- true hidden
```

`BlacklistPrimitive` accepts only these names: `string`, `boolean`, `number`, `nil`, and `vector`. Other names raise an error.

`BlacklistType("Instance")` blocks all instances. `BlacklistType("Vector3")` blocks all `Vector3` values. `BlacklistType("function")` blocks all functions.

## Class and tree filters

| Method | Scope |
| --- | --- |
| `BlacklistClassName(name)` | Instances with this exact `ClassName`. |
| `BlacklistClass(name)` | Instances that are this class or derive from it. |
| `BlacklistTree(root)` | One instance and all its descendants. |
| `ExceptClassName(name)` | Exception for an exact class name. |
| `ExceptClass(name)` | Exception for a class and its derived classes. |
| `ExceptTree(root)` | Exception for an instance and its descendants. |
| `UnblacklistClassName(name)` | Removes an exact class filter. |
| `UnblacklistClass(name)` | Removes a class hierarchy filter. |
| `UnblacklistTree(root)` | Removes a tree filter. |

### Exact class name

```lua
local Sandbox = LewaBox.New({ env = { Part = Instance.new("Part") } })
Sandbox:BlacklistClassName("Part")

local ok, value = Sandbox:PcallString("return Part")
print(ok, value) -- true nil
```

:::note
`BlacklistClassName("Part")` blocks exact class names only. It does not block a subclass such as `MeshPart`.
:::

### Class and derived classes

```lua
local Sandbox = LewaBox.New({ env = { Part = Instance.new("Part") } })
Sandbox:BlacklistClass("BasePart")

local ok, value = Sandbox:PcallString("return Part")
print(ok, value) -- true nil
```

`BlacklistClass("BasePart")` blocks `Part`, `MeshPart`, and every other class that derives from `BasePart`.

### Instance tree

```lua
local folder = Instance.new("Folder")
local child = Instance.new("Part")
child.Parent = folder

local Sandbox = LewaBox.New({ env = { Folder = folder } })
Sandbox:BlacklistTree(folder)

local ok, value = Sandbox:PcallString("return Folder")
print(ok, value) -- true nil
```

`BlacklistTree` blocks the root instance and every descendant. `ExceptTree(root)` lets one instance and its descendants pass.

## Whitelist mode example

In `Whitelist` mode, only values that you allow can pass. Primitive values are checked by type. Allow primitive type names with `Whitelist`:

```lua
local Enums = LewaBox.Enums
local safe = { answer = 42 }
local Sandbox = LewaBox.New({
	env = {},
	filterMode = Enums.FilterMode.Whitelist,
})

Sandbox:Whitelist("number")
Sandbox:Whitelist(safe)
Sandbox:SetGlobal("safe", safe)

local ok, result = Sandbox:PcallString("return safe.answer")
print(ok, result) -- true 42

Sandbox:SetGlobal("other", { answer = 1 })
local ok2, value2 = Sandbox:PcallString("return other")
print(ok2, value2) -- true nil
```

In whitelist mode, add class exceptions with `ExceptClass`, `ExceptClassName`, or `ExceptTree` when a broad class filter blocks something you need.

## Check values directly

| Method | Returns | Description |
| --- | --- | --- |
| `InBlacklist(value, errLevel?, restrictLevel?)` | boolean | `true` when the value is blocked by the current filter mode and filters. |
| `FilterValue(value, errLevel?, restrictLevel?)` | any | Returns the value, its redirection, or `nil` when blocked. |

Without error levels, `InBlacklist` returns a boolean and does not raise. With `errLevel` greater than `0`, it raises an error for a blocked value. `restrictLevel` is used to apply restricted values and can terminate the sandbox when the restriction says so.

```lua
local secret = { token = "abc" }
local Sandbox = LewaBox.New()

Sandbox:Blacklist(secret)
print(Sandbox:InBlacklist(secret)) -- true

local ok, err = pcall(function()
	return Sandbox:InBlacklist(secret, 2)
end)
print(ok, err) -- false ...blacklisted value

print(Sandbox:FilterValue(secret)) -- nil
```

## Save and restore filters

`SnapshotFilter()` returns a frozen copy of the filter settings. `RestoreFilter(snapshot)` replaces the current filters and mode with the snapshot.

```lua
local Sandbox = LewaBox.New()

local snapshot = Sandbox:SnapshotFilter()
Sandbox:BlacklistClassName("Part")
Sandbox:SetMode(LewaBox.Enums.FilterMode.Whitelist)

Sandbox:RestoreFilter(snapshot)
```

A snapshot contains:

| Field | Contents |
| --- | --- |
| `blacklist` | Value entries, type entries, and primitive entries. |
| `classBlacklist` | Exact class name entries. |
| `classTypeBlacklist` | Class hierarchy entries. |
| `rootBlacklist` | Instance tree entries. |
| `mode` | The active filter mode. |

The global name filter is not part of a filter snapshot. Use `BlacklistGlobal` and `AllowGlobal` to manage it.

## Next steps

- [Redirection](./redirection.md): block values with errors, replace values, and use proxies.
- [Environment](./environment.md): default globals and custom environments.
- [Sandbox API](/api/Sandbox): generated method list.
