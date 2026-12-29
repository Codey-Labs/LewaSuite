---
description: "Stop Sandbox code with timeouts, instruction limits, memory limits, and termination."
---

# Limits and Lifecycle

A sandbox can stop code when it runs too long, does too much work, or uses too much memory. It can also stop on request. When a limit triggers, the sandbox terminates and raises an error.

## Limits

| Method | Option | Effect |
| --- | --- | --- |
| `SetTimeout(seconds, message?)` | `timeoutSeconds`, `timeoutMessage` | Stop a run after a time in seconds. |
| `ClearTimeout()` | none | Remove the timeout. |
| `SetInstructionLimit(count?)` | `instructionLimit` | Stop a run after a number of limit ticks. Pass `nil` to remove it. |
| `SetMemoryLimit(bytes?)` | `memoryLimitBytes` | Stop a run when memory growth passes the limit. Pass `nil` to remove it. |

`SetTimeout` requires a positive number. It raises an error for zero or a negative number.

### Timeout

`SetTimeout(seconds, message?)` stops a run when it takes longer than `seconds`. The default message is:

```text
LewaBox: execution timed out after <seconds>s
```

```lua
local Sandbox = LewaBox.New({ timeoutSeconds = 1 })

local ok, err = Sandbox:PcallString([[
	while true do end
]])

print(ok, err) -- false LewaBox: execution timed out after 1s
print(Sandbox.IsTerminated) -- true
print(Sandbox.Terminated) -- LewaBox: execution timed out after 1s
```

:::caution
The timeout terminates the sandbox. Call `Unterminate()` before you run more code. The timeout stays in place, so remove it with `ClearTimeout()` or give the next run enough time.
:::

```lua
Sandbox:ClearTimeout()
Sandbox:Unterminate()
```

Set a custom message:

```lua
Sandbox:SetTimeout(2, "script took too long")
```

You can also use long-running code that yields:

```lua
local Sandbox = LewaBox.New({ timeoutSeconds = 0.2 })

local ok, err = Sandbox:PcallString([[
	task.wait(5)
	return "done"
]])

print(ok, err) -- false LewaBox: execution timed out after 0.2s
```

### Instruction limit

`SetInstructionLimit(count)` limits the number of limit checks.

:::note
LewaBox inserts limit checks into loaded code at loop starts and function bodies. This limit does not map one-to-one to raw Luau instructions.
:::

```lua
local Sandbox = LewaBox.New({ instructionLimit = 1000 })

local ok, err = Sandbox:PcallString([[
	local total = 0
	for i = 1, 100000 do
		total += i
	end
	return total
]])

print(ok, err) -- false Instruction limit exceeded
print(Sandbox.IsTerminated) -- true
```

When the count passes the limit, the sandbox calls `Terminate("Instruction limit exceeded")`. Remove the limit with `SetInstructionLimit(nil)`.

```lua
Sandbox:SetInstructionLimit(nil)
Sandbox:Unterminate()
```

### Memory limit

`SetMemoryLimit(bytes)` checks Lua heap growth against a baseline. The baseline is taken when you set the limit. The check runs during instruction limit ticks.

```lua
local Sandbox = LewaBox.New({
	timeoutSeconds = 1,
	memoryLimitBytes = 1024 * 1024, -- 1 MB
})

local ok, err = Sandbox:PcallString([[
	local list = {}
	for i = 1, 100000 do
		list[i] = string.rep("x", 100)
	end
	return #list
]])

print(ok, err)
print(Sandbox.IsTerminated)
```

`gcinfo()` measures the whole Lua heap, so this is an approximate sandbox limit. Other code on the same server can affect it. Remove the limit with `SetMemoryLimit(nil)`.

```lua
Sandbox:SetMemoryLimit(nil)
```

## Termination

A sandbox has two state values:

- `Terminated`: `false` when active, or the reason value.
- `IsTerminated`: `true` when the sandbox is terminated.

When `Terminate(reason?)` runs, LewaBox:

1. Stops if the sandbox is already terminated.
2. Sets `Terminated` to `reason` or `true`, and sets `IsTerminated` to `true`.
3. Disables the emulated script and the runner script when they are `BaseScript` objects.
4. Disconnects tracked connections and closes tracked suspended threads.
5. Cleans up created instances and tracked connections when tracking is on.
6. Fires `OnTerminate` with the reason.

```lua
local Sandbox = LewaBox.New()

Sandbox.OnTerminate:Connect(function(reason)
	print("terminated:", reason)
end)

Sandbox:Terminate("stop now")
print(Sandbox.IsTerminated) -- true
print(Sandbox.Terminated) -- stop now
```

## Untermination

`Unterminate()` sets the sandbox back to active. It also enables the script objects that `Terminate` disabled and fires `OnUnterminate`.

```lua
Sandbox.OnUnterminate:Connect(function()
	print("active again")
end)

Sandbox:Unterminate()
print(Sandbox.IsTerminated) -- false
```

## Check termination

`CheckTermination()` raises an error when the sandbox is terminated. Loaded code calls it during checks. You can call it from your own code too.

```lua
Sandbox:Terminate("stop")
local ok, err = pcall(Sandbox.CheckTermination, Sandbox)
print(ok, err) -- false stop
```

If the termination reason is a string, `CheckTermination()` raises that string as the error. If the reason is `true`, the function yields until the thread is closed.

`CheckTermination()` does not halt a thread at once. Termination checks happen when code loads values, calls functions, or reaches limit ticks.

## Events

| Event | Arguments | Fires when |
| --- | --- | --- |
| `OnTerminate` | reason (`string` or `boolean`) | `Terminate` sets the sandbox state. |
| `OnUnterminate` | none | `Unterminate` clears the state. |
| `OnError` | message (`string`) | A pcall-style or async run catches an error. |
| `OnExecute` | code (`string` or `nil`) | A string or function run starts. |

```lua
local Sandbox = LewaBox.New()

Sandbox.OnError:Connect(function(message)
	print("error:", message)
end)

Sandbox:PcallString("error('bad code')")
```

## Full lifecycle example

```lua
local Sandbox = LewaBox.New({
	tag = "job-42",
	timeoutSeconds = 0.5,
})

Sandbox.OnTerminate:Connect(function(reason)
	print("job stopped:", reason)
end)

local ok, err = Sandbox:PcallString("while true do end")
print(ok, err) -- false LewaBox: execution timed out after 0.5s
print(Sandbox:GetStats().IsTerminated) -- true

Sandbox:ClearTimeout()
Sandbox:Unterminate()

local ok2, value = Sandbox:PcallString("return 21 * 2")
print(ok2, value) -- true 42
```

## Next steps

- [Tracking](./tracking.md): inspect stats, activity, instances, and connections.
- [Execution](./execution.md): run code and functions.
- [Sandbox API](/api/Sandbox): generated signatures.
