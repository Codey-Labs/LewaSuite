---
description: "Set up a LewaHTTP session with base URL, headers, auth, timeout, retries, limiter, cache, cookies, and mock transport."
---

# Config

`LewaHTTP.New` takes one config table. `New` copies the table, so later changes to the caller's table do not change the session. Unknown fields and bad values throw an error that starts with `LewaHTTP.New:`.

## Config fields

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `base` | `string?` | `nil` | HTTPS base URL. Example: `https://api.example.com` |
| `headers` | `Headers?` | `{}` | Default headers for every call |
| `auth` | `Auth?` | `nil` | From `LewaHTTP.Basic` or `LewaHTTP.Bearer` |
| `timeout` | `number?` | `nil` | Whole seconds, 1 to 30. One try limit |
| `retries` | `number?` | `2` | Whole number, 0 to 10. 0 turns retries off |
| `retryWait` | `number?` | `1` | Seconds before the first retry. 0 or more |
| `limiter` | `Limiter?` | `nil` | From `LewaHTTP.Limiter` |
| `cache` | `number?` | `0` | Seconds to cache GET replies. 0 turns the cache off |
| `maxBytes` | `number?` | `nil` | Reply body limit in bytes. Whole number 0 or more |
| `compress` | `Compression?` | `Enums.Compression.None` | `Gzip` compresses request bodies |
| `cookies` | `Jar?` | new empty jar | From `LewaHTTP.Jar` |
| `mock` | `Mock?` | `nil` | Replaces `HttpService` for tests |

There is no `hooks` field. Use the session signals `OnRequest`, `OnResponse`, `OnRetry`, and `OnError`.

> [!TIP]
> Share one `Jar` or one `Limiter` between sessions when several systems need the same cookies or a combined request limit.

> [!WARNING]
> `base` must use `https://` and cannot contain a query or fragment. Bad config throws at `LewaHTTP.New`.

> [!NOTE]
> Pass `cookies` yourself to keep one jar across sessions. Without it, each session makes a new empty jar.

### LewaHTTP.New(config?)

Creates a session from one config table. Use `New` when you need settings, a shared jar, a limiter, or a mock. Top-level helpers such as `LewaHTTP.Get` use one shared default session with default settings.

```text
LewaHTTP.New(config?): Session
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com", retries = 2 })
print(api.OnRequest ~= nil)
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local ok, err = pcall(function()
	return LewaHTTP.New({ timeout = 0 })
end)
print(ok, err) -- false LewaHTTP.New: timeout must be a whole number from 1 to 30.
```

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local jar = LewaHTTP.Jar()
local limiter = LewaHTTP.Limiter(450, 10)
local api = LewaHTTP.New({
	base = "https://api.example.com",
	headers = { Accept = "application/json" },
	auth = LewaHTTP.Bearer("token"),
	timeout = 10,
	retries = 2,
	retryWait = 1,
	limiter = limiter,
	cache = 30,
	maxBytes = 1000000,
	compress = LewaHTTP.Enums.Compression.Gzip,
	cookies = jar,
})

local res = api:Get("/status")
print(res.OK, api:Stats().Requests)
```
