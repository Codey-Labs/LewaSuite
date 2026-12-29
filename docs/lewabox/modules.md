---
description: "Configure require modes, module lists, and source pattern checks for Sandbox code."
---

# Modules and Require

Sandboxed code can call `require` when the sandbox uses a require mode that allows it. You can load Roblox modules, load modules from a list, or use your own require hook.

## Require modes

Set the mode with `SetRequireMode(mode)`. Read it with `GetRequireMode()`. You can also set `requireMode` in the constructor.

| Mode | Behavior |
| --- | --- |
| `LewaBox.Enums.RequireMode.Disable` | Every `require` call raises an error. |
| `LewaBox.Enums.RequireMode.Roblox` | Call the host `require` function. Asset IDs are blocked unless you call `AllowAssetRequires`. This is the default. |
| `LewaBox.Enums.RequireMode.Vanilla` | `require` accepts only string arguments. It does not load files or Roblox instances. Unknown strings raise a "module not found" error. |
| `LewaBox.Enums.RequireMode.Custom` | Call the hook from `SetRequireHook`. Without a hook, `require` returns `nil`. |

For every mode except `Disable`, the sandbox checks the module list first.

```lua
local Enums = LewaBox.Enums
local Sandbox = LewaBox.New()

print(Sandbox:GetRequireMode() == Enums.RequireMode.Roblox) -- true

Sandbox:SetRequireMode(Enums.RequireMode.Disable)
local ok, err = Sandbox:PcallString("return require('anything')")
print(ok, err) -- false ...require is disabled in this sandbox
```

### Disable require

```lua
Sandbox:SetRequireMode(LewaBox.Enums.RequireMode.Disable)
```

### Roblox require

In `Roblox` mode, the sandbox calls the host `require` function. It blocks number asset IDs by default.

```lua
local Sandbox = LewaBox.New({
	requireMode = LewaBox.Enums.RequireMode.Roblox,
})

-- Allow require(123456) calls:
Sandbox:AllowAssetRequires()

-- Block number asset IDs again:
Sandbox:RestrictAssetRequires()
```

Use `AllowAssetRequires()` and `RestrictAssetRequires()` to change this setting at runtime.

:::warning
`Roblox` mode calls the real `require` in your server or client environment. Only allow module targets that you trust.
:::

### Vanilla require

In `Vanilla` mode, `require` accepts string names only. It does not load files from disk. Add modules to the list first with `AddModule` if you want them to resolve.

```lua
Sandbox:SetRequireMode(LewaBox.Enums.RequireMode.Vanilla)

local ok, err = Sandbox:PcallString("return require('missing')")
print(ok, err) -- false ...module 'missing' not found...
```

## Module list

The sandbox has its own module list keyed by any value. The list is checked before the mode handler.

| Method | Returns | Description |
| --- | --- | --- |
| `AddModule(key, value)` | nothing | Import `value` and store it under `key`. |
| `RemoveModule(key)` | nothing | Remove one key. |
| `GetModule(key)` | any | Return the stored module, or `nil`. |
| `ListModules()` | array | Return all keys in the list. |

```lua
local Sandbox = LewaBox.New()

Sandbox:AddModule("config", {
	version = 2,
})

print(Sandbox:GetModule("config").version) -- 2
print(Sandbox:ListModules()[1]) -- config

local ok, result = Sandbox:PcallString([[
	local config = require("config")
	return config.version
]])

print(ok, result) -- true 2

Sandbox:RemoveModule("config")
```

You can also pass `modules` in the constructor:

```lua
local Sandbox = LewaBox.New({
	modules = {
		config = { version = 2 },
	},
})
```

## Custom require hook

`SetRequireHook(fn)` sets your own loader and switches the sandbox to `Custom` mode. The hook gets the target passed to `require`. Return the module value or raise an error.

```lua
local Sandbox = LewaBox.New()

Sandbox:SetRequireHook(function(target)
	if target == "mathx" then
		return {
			double = function(value)
				return value * 2
			end,
		}
	end
	error("module not found: " .. tostring(target))
end)

local ok, result = Sandbox:PcallString([[
	local mathx = require("mathx")
	return mathx.double(21)
]])

print(ok, result) -- true 42
```

Errors raised inside the hook become errors in the sandbox. `GetRequireMode()` returns `Custom` after you set a hook.

## Require access to the default environment

The default environment has `require` only when the default redirections are installed. If you pass `noRedirectorDefaults = true`, `require` is absent from the default environment. Add your own `require` function in a custom environment, or call `RedirectorDefaults()` later.

```lua
local Sandbox = LewaBox.New({
	noRedirectorDefaults = true,
	env = {
		require = function()
			return "from custom env"
		end,
	},
})

local ok, result = Sandbox:PcallString("return require('x')")
print(ok, result) -- true from custom env
```

## Source pattern checks

`AddRestrictMatch` adds a Lua pattern check that runs on the code source before compilation. See [Redirection](./redirection.md#source-pattern-checks).

```lua
Sandbox:AddRestrictMatch({
	k = "getfenv",
	err = "getfenv is not allowed",
})

local ok, err = Sandbox:PcallString("return getfenv()")
print(ok, err) -- false getfenv is not allowed

Sandbox:RemoveRestrictMatch("getfenv")
```

You can also set `restrictMatch` in the constructor:

```lua
local Sandbox = LewaBox.New({
	restrictMatch = {
		{ k = "getfenv", err = "getfenv is not allowed" },
	},
})
```

Use `ClearRestrictMatch()` to remove every entry.

## Next steps

- [Limits](./limits.md): stop heavy or long runs.
- [Reference](./reference.md): all require modes and option fields.
- [Sandbox API](/api/Sandbox): generated signatures.
