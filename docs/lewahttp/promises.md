---
description: "Use promise forms of each request method with the bundled Promise module and its exported type."
---

# Promises

Promise methods use the bundled `LewaHTTP.Promise` module (Eryn's Promise v4). LewaHTTP adds no promise type or wrapper of its own; `LewaHTTP.Promise` exports the `Promise` type that these methods return. Every request method has a promise form: `GetPromise`, `PostPromise`, `PutPromise`, `PatchPromise`, `DeletePromise`, `HeadPromise`, `OptionsPromise`, and `RequestPromise`.

A promise call starts at once in a task that LewaHTTP spawns, not in the promise executor thread. It resolves with the `Response` when `res.OK` is true. It rejects with the failed `Response` when `res.OK` is false, including bad call input and network failures.

Chaining comes from the bundled Promise module: `andThen`, `catch`, `finally`, `await`, and `cancel`. `await` follows the library's return shape and `cancel` stops the promise chain.

Cancelling a promise does not stop an HTTP call that was already sent. The call still finishes, signals still fire, the cache still updates, and shared waiters still wake. v1 has no `ParallelPromise`; use `Parallel` or combine promises with the bundled Promise module.

## Promise contract

| Method | Meaning |
| --- | --- |
| `promise:andThen(fn)` | Runs `fn(value)` on success and returns a new promise |
| `promise:catch(fn)` | Runs `fn(failedResponse)` on rejection and returns a new promise |
| `promise:finally(fn)` | Runs `fn()` when the promise settles and keeps its result |
| `promise:await()` | Yields until settled and returns the library's result values |
| `promise:cancel()` | Cancels the promise chain without stopping a sent HTTP call |

> [!TIP]
> Use `promise:andThen` to read `res:JSON()` and return a value. Use `promise:catch` to turn a failed `Response` into a fallback value.

> [!WARNING]
> Cancelling a promise does not cancel the HTTP request. Do not assume a cancelled call stops sending or stops updating the cache.

> [!NOTE]
> Retries, cache, cookies, limiter waits, and signals still apply to promise calls.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local mock = LewaHTTP.Mock()
mock:Reply(E.Methods.Get, "https://api.example.com/users/1", {
	Status = 200,
	Body = '{"name":"Ada"}',
})
local api = LewaHTTP.New({ mock = mock, retries = 0 })

local promise = api:GetPromise("https://api.example.com/users/1")
	:andThen(function(res)
		return res:JSON()
	end)
	:catch(function(res)
		return { failed = true, status = res.Status }
	end)
	:finally(function()
		print("settled")
	end)

promise:andThen(function(value)
	print(value.name)
end)

local failed = api:GetPromise("http://bad.test/x")
failed:catch(function(res)
	print(tostring(res.Error)) -- LewaHTTP.Errors.BadURL
end)

api:RequestPromise(E.Methods.Get, "https://api.example.com/users/1"):andThen(function(res)
	print(res.OK)
end)

local cancellable = api:GetPromise("https://api.example.com/users/1")
cancellable:cancel()
```
