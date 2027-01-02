---
description: "Configure retries with exponential backoff, jitter, Retry-After, and safe method rules."
---

# Retries

A session retries failed tries with exponential backoff, jitter, and `Retry-After` support. Set `retries` and `retryWait` in `LewaHTTP.New`, or override `retries` for one call.

## Retry rules

- Retry on transport `Timeout`, `Network`, and `RateLimited`.
- Retry on HTTP 408, 429, 500, 502, 503, and 504.
- GET, HEAD, OPTIONS, PUT, and DELETE retry by default.
- POST and PATCH retry only when the call sets `retryUnsafe = true`.
- `retries = 2` allows up to 3 tries.
- Backoff starts at `retryWait` and doubles each retry, capped at 30 seconds.
- Jitter adds up to 25%. The result is capped at 30 seconds.
- `Retry-After` over 30 seconds stops retrying.
- Every try takes one limiter token when a limiter is set.

`OnRetry` fires before the wait for each retry. Its `Reason` is a `RetryReasons` enum member. A 404 or other non-retryable status returns immediately with `Error = Enums.Errors.HttpStatus` and keeps `Status` and `Body`.

## Retry fields

| Field | Meaning |
| --- | --- |
| `retries` | Whole number 0 to 10. 0 turns retries off |
| `retryWait` | Seconds before the first retry. 0 or more |
| `retryUnsafe` | Per-call boolean. `true` allows retries on POST and PATCH |
| `timeout` | Per-try timeout in whole seconds, 1 to 30 |

> [!TIP]
> Set `retryWait = 0` in tests that use a mock transport to keep retry tests fast.

> [!WARNING]
> Retrying POST or PATCH can send the same data twice. Use `retryUnsafe = true` only when the server handles repeated requests safely.

> [!NOTE]
> Total call time can be longer than `timeout` because of retries, waits, and the limiter. `timeout` limits one try.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({
	base = "https://api.example.com",
	retries = 2,
	retryWait = 1,
})

local res = api:Get("/items")
print(res.OK, res.Attempts, res.Error)

local postRes = api:Post("/items", {
	json = { name = "Ada" },
	retries = 1,
	retryUnsafe = true,
})
print(postRes.OK, postRes.Attempts)
```
