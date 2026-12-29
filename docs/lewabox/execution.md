---
description: "Run code strings and functions in a Sandbox, including async runs and custom executors."
---

# Execution

A Sandbox can run a code string or a function. Use synchronous methods for simple runs and async methods when the code must yield with `task.wait`.

## Method overview

| Method | Returns | On error |
| --- | --- | --- |
| `ExecuteString(code, env?, ...)` | values from code | Raises an error. |
| `PcallString(code, env?, ...)` | `(ok, ...)` | Returns `false` and the error message. |
| `LoadString(code, env?)` | callable function | Raises on compile error. |
| `LoadStringPcall(code, env?)` | callable function | Raises on compile error. Runtime errors return `(false, err)`. |
| `ExecuteFunction(fn, ...)` | values from function | Raises an error. |
| `PcallFunction(fn, ...)` | `(ok, ...)` | Returns `false` and the error message. |
| `LoadFunction(fn)` | function with sandbox environment | Does not run the function. |
| `LoadFunctionPcall(fn)` | callable function | Runtime errors return `(false, err)`. |
| `ExecuteStringAsync(code, env?, ...)` | Oath | The Oath rejects with the error message. |
| `ExecuteFunctionAsync(fn, ...)` | Oath | The Oath rejects with the error message. |
| `PcallStringAsync(code, env?, ...)` | Oath | The Oath rejects with the error message. |
| `SetExecutor(fn)` | nothing | Sets a custom loader. |
| `ClearExecutor()` | nothing | Restores `loadstring`. |
| `GetExecutor()` | function or `nil` | Returns the active custom loader. |
| `GetExecutorExtras()` | table or `nil` | Returns extra values from the loader call. |
| `ClearExecutorExtras()` | nothing | Clears the extra values. |

## Run a string

`ExecuteString(code, env?, ...)` compiles the code and runs it. Extra arguments after `env` are passed to the chunk as `...`.

```lua
local Sandbox = LewaBox.New()

local sum = Sandbox:ExecuteString([[
	local a, b = ...
	return a + b
]], nil, 20, 22)

print(sum) -- 42
```

`PcallString` is the same, but it catches errors:

```lua
local ok, result = Sandbox:PcallString("return 10 / 2")
print(ok, result) -- true 5

local ok2, err = Sandbox:PcallString("error('something broke')")
print(ok2, err) -- false ...something broke
```

When the code fails, `PcallString` also fires `Sandbox.OnError` with the error message. The error counter in `GetStats()` increases too.

### Check blocked source first

`PcallString` and `LoadString` check source patterns from `AddRestrictMatch` before compiling. See [Modules](./modules.md#source-pattern-checks).

```lua
Sandbox:AddRestrictMatch({ k = "loadstring", err = "loadstring is not allowed" })

local ok, err = Sandbox:PcallString("return loadstring('return 1')()")
print(ok, err) -- false loadstring is not allowed
```

## Compile once, run many times

`LoadString` returns a function. Use it when the same code runs many times with different arguments.

```lua
local fn = Sandbox:LoadString([[
	local a, b = ...
	return a * b
]])

print(fn(2, 3)) -- 6
print(fn(4, 5)) -- 20
```

`LoadStringPcall` returns a safe wrapper. Its compile step runs immediately, so a syntax error still raises from `LoadStringPcall`. Runtime errors return `(false, err)`:

```lua
local safe = Sandbox:LoadStringPcall("error('runtime failure')")
local ok, err = safe()
print(ok, err) -- false ...runtime failure
```

`LoadFunction(fn)` sets the sandbox environment on a function and returns it. It does not call the function.

```lua
local function add(a, b)
	return a + b
end

local wrapped = Sandbox:LoadFunction(add)
print(wrapped(2, 3)) -- 5
```

`LoadFunctionPcall(fn)` wraps the function and catches runtime errors with `(ok, ...)`:

```lua
local safe = Sandbox:LoadFunctionPcall(function()
	error("bad function")
end)

local ok, err = safe()
print(ok, err) -- false ...bad function
```

## Run a function

`ExecuteFunction(fn, ...)` runs a function with the sandbox environment and the given arguments.

```lua
local ok, result = Sandbox:PcallFunction(function(a, b)
	return a .. "-" .. b
end, "left", "right")

print(ok, result) -- true left-right
```

`PcallFunction` returns `(ok, ...)` and fires `OnError` on failure. `ExecuteFunction` raises errors instead.

:::note
A function that runs inside the sandbox sees sandbox globals. It cannot read host globals that the sandbox blocks.
:::

## Async execution

Async methods return an Oath. An Oath is LewaBox's promise-like object. Use `:expect()` to wait for the result and raise on failure, or `:await()` to get `(ok, value)`.

```lua
local oath = Sandbox:ExecuteStringAsync([[
	task.wait(0.1)
	return "finished"
]])

print(oath:expect()) -- finished
```

```lua
local oath = Sandbox:ExecuteStringAsync("error('async failed')")
local ok, err = oath:await()

print(ok, err) -- false ...async failed
```

You can also chain handlers:

```lua
Sandbox:ExecuteStringAsync("return 21")
	:andThen(function(value)
		return value * 2
	end)
	:andThen(function(value)
		print(value) -- 42
	end)
	:catch(function(err)
		warn(err)
	end)
```

`ExecuteFunctionAsync(fn, ...)` runs a function and resolves with its return values.

`PcallStringAsync(code, env?, ...)` accepts the same arguments as `PcallString`. It resolves with the results and rejects with the error message, like `ExecuteStringAsync`. It also checks source patterns before it starts and returns a rejected Oath when a pattern matches.

:::warning
`PcallStringAsync` does not resolve to `(false, err)`. Use `:await()` or `:catch()` to handle a rejected Oath.
:::

## Execute events

`Sandbox.OnExecute` fires at the start of each top-level run. Only `ExecuteString` passes the code string to the listener. `ExecuteFunction`, `PcallString`, `PcallFunction`, and the async methods pass `nil`.

```lua
Sandbox.OnExecute:Connect(function(source)
	print("run:", if source ~= nil then source else "<function>")
end)

Sandbox:ExecuteString("return 1") -- run: return 1
Sandbox:PcallString("return 1") -- run: <function>
Sandbox:PcallFunction(function() return 2 end) -- run: <function>
```

`Sandbox.OnError` fires when `PcallString`, `PcallFunction`, `ExecuteStringAsync`, `ExecuteFunctionAsync`, or `PcallStringAsync` catches an error. It does not fire for errors raised by raw `ExecuteString` or `ExecuteFunction`, and it does not fire for errors caught by a `LoadStringPcall` or `LoadFunctionPcall` wrapper.

## Custom executor

Set a custom executor when you want to compile code yourself. The executor gets `(code, env?)` and must return a function. It can return `nil, errorMessage` on failure.

```lua
Sandbox:SetExecutor(function(code, env)
	print("compiling", #code, "bytes")
	local fn, err = loadstring(code)
	if not fn then
		return nil, err
	end
	return fn
end)

print(Sandbox:GetExecutor() ~= nil) -- true

local ok, value = Sandbox:PcallString("return 6 * 7")
print(ok, value) -- true 42

Sandbox:ClearExecutor()
print(Sandbox:GetExecutor()) -- nil
```

LewaBox instruments code before it passes the code to the executor. The executor still receives the full source with limit checks inserted.

If the executor returns extra values after the function, `GetExecutorExtras()` returns the packed result table. Call `ClearExecutorExtras()` when you no longer need it.

## Runs and limits

Loaded code and functions check termination and limits during execution. A timeout, instruction limit, or memory limit can end the run and terminate the sandbox.

```lua
local Sandbox = LewaBox.New({ timeoutSeconds = 0.5 })

local ok, err = Sandbox:PcallString("while true do end")
print(ok, err)
print(Sandbox.IsTerminated) -- true
```

See [Limits](./limits.md) for details.

## Next steps

- [Environment](./environment.md): control which globals code can use.
- [Limits](./limits.md): stop long or heavy runs.
- [Sandbox API](/api/Sandbox): generated signatures.
