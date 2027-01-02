---
description: "Share a token bucket rate limiter and set timeout, body size, and compression limits."
---

# Limits

Roblox limits external requests to 500 per minute per game server. A shared `Limiter` is a token bucket that helps sessions stay under a rate you choose. State lives on the limiter object, so several sessions can share one limiter.

A limiter only counts calls made through the sessions you give it to. Other scripts still use the same Roblox cap. Open Cloud requests have a separate 2,500 per minute pool and do not use the 500 cap.

Requests run on the server. Clients cannot use `HttpService` for external calls. Roblox follows redirects on its own, and response bodies are capped near 1 MB. `maxBytes` sets a lower limit.

## Limiter methods

### LewaHTTP.Limiter(perMinute, burst?)

Creates a token bucket. `perMinute` is a finite number above 0. `burst` is a whole number 1 or more. When omitted, `burst` is `math.max(1, math.ceil(perMinute / 60))`, about one second of tokens. Bad numbers throw.

```text
LewaHTTP.Limiter(perMinute: number, burst: number?): Limiter
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local limiter = LewaHTTP.Limiter(450, 10)
print(limiter ~= nil)
```

### Limiter:Take()

Takes a token, yielding when none is free. Returns the seconds waited.

```text
Limiter:Take(): number
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local limiter = LewaHTTP.Limiter(450, 10)
local waited = limiter:Take()
print(waited)
```

### Limiter:TryTake()

Takes a token without waiting. Returns true when a token was free, or false when the bucket is empty.

```text
Limiter:TryTake(): boolean
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local limiter = LewaHTTP.Limiter(450, 1)
print(limiter:TryTake()) -- true
print(limiter:TryTake()) -- false
```

### Limiter:Available()

Returns the number of tokens available now. It never yields.

```text
Limiter:Available(): number
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local limiter = LewaHTTP.Limiter(450, 10)
print(limiter:Available()) -- 10
```

## Session fields

| Field | Meaning |
| --- | --- |
| `limiter` | From `LewaHTTP.Limiter`. Each try takes one token |
| `maxBytes` | Reply body limit in bytes. A larger reply gives `TooLarge` |
| `timeout` | Per-try timeout in whole seconds, 1 to 30 |
| `compress` | `Enums.Compression.Gzip` compresses request bodies |

`Session:Stats()` reports `LimitWaits` (tries delayed by the limiter) and `LimitWait` (total seconds waited).

> [!TIP]
> Share one limiter across all sessions in a server with `LewaHTTP.New({ limiter = limiter })` so their combined rate stays under your limit.

> [!WARNING]
> The limiter cannot see requests made outside LewaHTTP. Raw `HttpService` calls still use the Roblox cap.

> [!NOTE]
> `LimitWaits` and `LimitWait` count only the waits that happened above 0 seconds.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local limiter = LewaHTTP.Limiter(450, 10)
local apiA = LewaHTTP.New({ base = "https://api.example.com", limiter = limiter })
local apiB = LewaHTTP.New({ base = "https://api.example.com", limiter = limiter })

print(limiter:Available())
print(limiter:TryTake())
limiter:Take()
apiA:Get("/one")
apiB:Get("/two")
print(apiA:Stats().LimitWaits, apiB:Stats().LimitWaits, apiB:Stats().LimitWait)
```
