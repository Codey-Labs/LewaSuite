---
description: "Restrict values, redirect access, and pass host values across the sandbox boundary."
---

# Redirection and Values

Restrictions block a value and can stop the sandbox. Redirections replace a value with another value or with the result of a callback. Proxies wrap tables, userdata, and functions so each access passes through the sandbox checks again.

## Restrictions

| Method | Effect |
| --- | --- |
| `Restrict(value, errMsg?, terminate?)` | Block access to one value. |
| `RestrictTree(object, errMsg?, terminate?)` | Block one value and all values inside its tables. |
| `RestrictReturn(value)` | Remove one value from function return lists. |
| `RestrictPattern(pattern?, errMsg?)` | Block returned strings that match a Lua pattern. Pass `nil` to clear all patterns. |

When sandbox code touches a restricted value, the sandbox raises an error with the message. If `terminate` is `true`, the sandbox also calls `Terminate(errMsg or true)`.

```lua
local secret = { token = "abc" }
local Sandbox = LewaBox.New()

Sandbox:Restrict(secret, "secret data is blocked")
Sandbox:SetGlobal("secret", secret)

local ok, err = Sandbox:PcallString("return secret.token")
print(ok, err) -- false secret data is blocked
```

Pass `true` as the third argument to stop the whole sandbox:

```lua
Sandbox:Restrict(secret, "secret data is blocked", true)
local ok, err = Sandbox:PcallString("return secret.token")
print(ok, err) -- false secret data is blocked
print(Sandbox.IsTerminated) -- true
```

### Restrict a table tree

`RestrictTree(object, errMsg?, terminate?)` visits the value and every value inside tables.

:::note
`RestrictTree` does not walk Instance descendants. Use `BlacklistTree` for an Instance tree.
:::

```lua
local data = {
	api = {
		token = "abc",
	},
}

Sandbox:RestrictTree(data, "data is blocked")
```

Primitive values are ignored by `Restrict`. Use a global name filter or a primitive filter when you need to block a primitive.

### Remove restricted values from returns

`RestrictReturn(value)` removes the value from results returned by sandbox-proxied functions. The slot becomes `nil` instead of raising an error.

```lua
local hidden = { label = "hidden" }
Sandbox:RestrictReturn(hidden)

local provider = Sandbox:Import(function()
	return hidden, "visible"
end)

Sandbox:SetGlobal("provider", provider)
local ok, first, second = Sandbox:PcallString("return provider()")

print(ok, first, second) -- true nil visible
```

### Block returned strings by pattern

`RestrictPattern(pattern, errMsg?)` raises an error when a string returned from a proxied function matches the Lua pattern. Call it again with another pattern to add more. Call `RestrictPattern(nil)` to clear the set.

```lua
Sandbox:RestrictPattern("token=.*", "token strings are blocked")

local provider = Sandbox:Import(function()
	return "token=abc123"
end)

Sandbox:SetGlobal("provider", provider)
local ok, err = Sandbox:PcallString("return provider()")
print(ok, err) -- false token strings are blocked
```

### Source pattern checks

Source pattern checks run on the code text before the code compiles. Use them to reject keywords or calls early.

| Method | Effect |
| --- | --- |
| `AddRestrictMatch({ k = pattern, err = message })` | Add one Lua pattern and its error message. |
| `RemoveRestrictMatch(pattern)` | Remove one pattern. |
| `ClearRestrictMatch()` | Remove every source pattern check. |

```lua
Sandbox:AddRestrictMatch({
	k = "loadstring",
	err = "loadstring is not allowed",
})

local ok, err = Sandbox:PcallString("return loadstring('return 1')()")
print(ok, err) -- false loadstring is not allowed

local ok2, err2 = Sandbox:PcallString("return 'loadstring inside a string'")
print(ok2, err2) -- false loadstring is not allowed

Sandbox:ClearRestrictMatch()
```

:::caution
The pattern matches the raw source text. In the example above, the word inside a string still matches. Write a tighter pattern when you need to avoid that.
:::

### Default restrictions

`RestrictionDefaults()` installs these defaults once:

- Restrict the LewaBox module folder. Access terminates the sandbox.
- Restrict the Sandbox object. Access terminates the sandbox.
- If the sandbox uses the default environment, block the default blocked global names.

The constructor calls it unless you pass `noRestrictionDefaults = true`.

```lua
local Sandbox = LewaBox.New({
	noRestrictionDefaults = true,
})
Sandbox:RestrictionDefaults() -- apply defaults later
```

Calling it again has no effect.

## Redirections

A redirection replaces a value when it passes through the sandbox filter.

| Method | Effect |
| --- | --- |
| `Redirect(valueA, valueB)` | Replace `valueA` with `valueB`. |
| `RedirectHandle(valueA, callback)` | Call `callback(sandbox, value)` and use its result. |
| `RemoveRedirect(valueA)` | Remove the redirection for `valueA`. |
| `GetRedirected(value)` | Return the redirection entry, or `nil`. |

```lua
local provider = Sandbox:Import(function()
	return "old"
end)

Sandbox:SetGlobal("provider", provider)
Sandbox:Redirect(provider, Sandbox:Import(function()
	return "new"
end))

local ok, result = Sandbox:PcallString("return provider()")
print(ok, result) -- true new

Sandbox:RemoveRedirect(provider)
```

`RedirectHandle` lets you decide the replacement on each use:

```lua
Sandbox:RedirectHandle(provider, function(sandbox, value)
	return sandbox:Import(function()
		return "handled"
	end)
end)
```

A redirection entry has these fields:

| Field | Type | Description |
| --- | --- | --- |
| `Value` | any? | The replacement value. |
| `Callback` | function? | A callback that takes `(sandbox, value)`. |
| `SafeMode` | boolean? | Internal flag for safe redirection mode. |

`GetRedirected(value)` returns the entry table.

### Default redirections

`RedirectorDefaults()` installs the default redirections once. The constructor calls it unless you pass `noRedirectorDefaults = true`.

It installs these redirections:

- `wait`, `delay`, and `coroutine.resume` become sandbox-bound versions. They stop when the sandbox is terminated.
- `pairs`, `ipairs`, `type`, and `typeof` are wrapped so they work with proxy values.
- `require` is routed through the active require mode. See [Modules](./modules.md).
- When instance tracking is on, `Instance.new` and `Instance.fromExisting` record created instances.

With `noRedirectorDefaults = true`, the default environment does not include `require`. You can call `RedirectorDefaults()` yourself to install the defaults later.

### Script redirection

`SetScript(newScript?)` sets the script instance that the sandbox treats as its script. It redirects the module script value to `newScript`. For a `BaseScript`, the sandbox watches `Disabled`:

- A disabled script terminates the sandbox.
- An enabled script calls `Unterminate`.

Pass `nil` to clear the script setting.

## Proxies and the value boundary

`Poison(value, errLevel?, restrictLevel?)` returns a proxy for a table, userdata, or function. Each read, write, call, or metamethod on the proxy checks termination and filters again. Primitive values pass through unchanged. A blocked value returns `nil`, unless `errLevel` is greater than `0`, which raises an error.

```lua
local data = { count = 1 }
local Sandbox = LewaBox.New()
local proxy = Sandbox:Poison(data)

print(proxy.count) -- 1
proxy.count = 2
print(data.count) -- 2
print(Sandbox:GetRealOf(proxy) == data) -- true
```

`GetRealOf(value)` returns the real value behind a proxy, or `nil` when the value is not a proxy.

### Import a host value

`Import(object)` prepares a host value for sandbox code and returns the sandbox value. Tables, functions, and userdata become proxies. Functions are wrapped so arguments come from the sandbox and results return as sandbox values.

```lua
local Sandbox = LewaBox.New()

local helper = Sandbox:Import({
	double = function(value)
		return value * 2
	end,
})

Sandbox:SetGlobal("helper", helper)

local ok, result = Sandbox:PcallString("return helper.double(21)")
print(ok, result) -- true 42
```

Imported values are cached per sandbox. The same host value maps to the same sandbox value.

### Export a sandbox function

`Export(object)` returns a wrapper that host code can call. The wrapper checks termination, poisons arguments, and exports results. For values that are not functions, `Export` returns `nil`.

```lua
local Sandbox = LewaBox.New()

local adder = Sandbox:ExecuteString([[
	return function(a, b)
		return a + b
	end
]])

local hostAdder = Sandbox:Export(adder)
print(hostAdder(2, 3)) -- 5
```

Most users do not need to call `Poison`, `Import`, or `Export` directly. Sandbox methods that return objects call them for you.

## Next steps

- [Modules](./modules.md): require modes and module lists.
- [Filtering](./filtering.md): blacklist and whitelist filters.
- [Sandbox API](/api/Sandbox): generated signatures.
