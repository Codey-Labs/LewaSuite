---
description: "Listen to request, response, retry, and error events with the bundled Signal module."
---

# Signals

Each session has four signals, backed by the bundled `LewaHTTP.Signal` module (SignalPlus). They support `Connect`, `Once`, `Wait`, `DisconnectAll`, `Destroy`, and `connection:Disconnect()`.

| Signal | Payload | When |
| --- | --- | --- |
| `OnRequest` | `RequestInfo` | Before every try, after any limiter wait |
| `OnResponse` | `Response` | Once when a call ends, including cache hits, shared replies, and bad input |
| `OnRetry` | `RetryInfo` | Before the wait for each retry |
| `OnError` | `Response` | After `OnResponse` when `OK` is false |

## Payload fields

`RequestInfo` has `Method`, `URL`, and `Attempt` (1 for the first try, 2 for the first retry, and so on). It holds no raw headers, so tokens and cookies do not leak into logs.

`RetryInfo` has `Method`, `URL`, `Attempt` (the retry about to run), `Delay` (seconds to wait), `Reason` (a `RetryReasons` enum), and `Status` (HTTP status when a reply caused the retry, otherwise `nil`).

## Signal rules

- `OnRequest` fires once per try. A retried call fires it more than once.
- `OnResponse` fires once per call and gets a fresh copy of the `Response`.
- A failed call fires `OnResponse`, then `OnError` with another fresh copy.
- Cache hits and shared replies fire `OnResponse` only, with `FromCache = true` and `Attempts = 0`.
- Bad input fires `OnResponse` and `OnError` with `Attempts = 0`, and does not fire `OnRequest`.
- Listeners run on the signal library's threads. A slow listener does not delay the call.
- A listener that throws does not fail the call. Listeners cannot change the call or its reply.

> [!TIP]
> Use `OnRetry` to log retry delays and reasons. Use `OnError` to send failures to your logging system.

> [!WARNING]
> Payloads are copies. Changing a payload in a listener does not change the caller's `Response` or the cache.

> [!NOTE]
> `OnError` always runs after `OnResponse` for the same failed call. Connect both when you need both events.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local mock = LewaHTTP.Mock()
mock:Reply(E.Methods.Get, "https://api.example.com/users/1", { Status = 200, Body = "Ada" })
local api = LewaHTTP.New({ mock = mock, retries = 1, retryWait = 0 })

local connections = {
	api.OnRequest:Connect(function(info)
		print("request", info.Attempt, info.URL)
	end),
	api.OnRetry:Connect(function(info)
		print("retry", info.Attempt, info.Delay, tostring(info.Reason))
	end),
	api.OnResponse:Connect(function(res)
		print("response", res.OK, res.Status, res.FromCache)
	end),
	api.OnError:Connect(function(res)
		print("error", tostring(res.Error), res.ErrorText)
	end),
}

api:Get("https://api.example.com/users/1")
for _, connection in connections do
	connection:Disconnect()
end
```
