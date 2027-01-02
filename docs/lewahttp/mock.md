---
description: "Test HTTP calls without a network with a scriptable mock transport."
---

# Mock

A `Mock` replaces `HttpService` for tests. Pass it to a session with the `mock` config field. Reply tables and functions are checked as you add them.

A reply table can have `Status` (default 200), `StatusText`, `Headers`, `Body`, `Delay` (seconds), `Error` (an `Errors` enum), and `ErrorText`. A URL pattern ending in `*` matches every URL with that prefix. Patterns are checked in the order added. Adding the same method and pattern replaces the old reply.

## Mock methods

### LewaHTTP.Mock()

Creates an empty mock transport.

```text
LewaHTTP.Mock(): Mock
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local mock = LewaHTTP.Mock()
print(mock ~= nil)
```

### Mock:Reply(method, urlPattern, reply)

Registers a reply table or a function `(MockRequest) -> MockReply` for a method enum and URL pattern. Bad methods, patterns, or reply fields throw.

```text
Mock:Reply(method: Method, urlPattern: string, reply: MockReply | (MockRequest) -> MockReply): ()
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local mock = LewaHTTP.Mock()
mock:Reply(E.Methods.Get, "https://api.example.com/users/*", {
	Status = 200,
	Headers = { ["Content-Type"] = "application/json" },
	Body = '{"name":"Ada"}',
})
```

### Mock:Fail(method, urlPattern, errorCode?, errorText?)

Registers a failing reply. The default error is `Enums.Errors.Network`. Use it to test retries, timeouts, disabled HTTP, and rate limits without network access.

```text
Mock:Fail(method: Method, urlPattern: string, errorCode: ErrorCode?, errorText: string?): ()
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local mock = LewaHTTP.Mock()
mock:Fail(E.Methods.Get, "https://api.example.com/slow", E.Errors.Timeout, "slow server")
```

### Mock:Calls()

Returns copies of the requests the mock has received. Each call has `Method`, `URL`, `Headers`, `Body`, `Timeout`, and `Compress`.

```text
Mock:Calls(): { MockCall }
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local LewaHTTP = require(path.to.LewaHTTP)

local function recorded(mock: LewaHTTP.Mock)
	local calls = mock:Calls()
	print(#calls, calls[1].URL)
end
```

### Mock:Clear()

Removes all replies and clears the call log.

```text
Mock:Clear(): ()
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local mock = LewaHTTP.Mock()
mock:Clear()
print(mock ~= nil)
```

> [!TIP]
> Use `Mock:Reply` with a function to inspect the request headers or body that LewaHTTP sends, including auth and cookies.

> [!WARNING]
> A `Mock` replaces `HttpService` for the session. It never sends a real network request.

> [!NOTE]
> A request that matches no reply returns `Error = Enums.Errors.Network` with a message that includes the method and URL.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local mock = LewaHTTP.Mock()
mock:Reply(E.Methods.Get, "https://api.example.com/users/1", {
	Status = 200,
	Delay = 0.01,
	Body = '{"name":"Ada"}',
})
mock:Fail(E.Methods.Get, "https://api.example.com/missing", E.Errors.Timeout, "slow")

local api = LewaHTTP.New({ mock = mock, retries = 0 })
local res = api:Get("https://api.example.com/users/1", { query = { page = 2 } })
print(res.OK, res:JSON().name)
local calls = mock:Calls()
print(#calls, calls[1].URL, calls[1].Headers.Accept)
mock:Clear()
```
