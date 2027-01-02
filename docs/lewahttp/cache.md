---
description: "Cache GET replies with TTL, ETag revalidation, in-flight sharing, and Cache-Control handling."
---

# Cache

A session can cache GET replies for a number of seconds. Set `cache` in `LewaHTTP.New` or per call with `options.cache`. A value of 0 turns the cache off.

## Cache rules

- Only GET is cached. POST and other methods never use the cache.
- The cache key is the full URL plus the sorted effective request headers. Different auth or cookie headers never share an entry.
- A `Secret` header value skips the cache because LewaHTTP cannot read it.
- A fresh stored entry is returned with `FromCache = true`, `Attempts = 0`, and no transport call.
- A stale entry with an `ETag` is revalidated with `If-None-Match`. A 304 reply reuses the stored body and keeps the stored status.
- A reply with `Cache-Control: no-store` is not stored and deletes an old entry.
- A request with `Cache-Control: no-store` or `no-cache` skips cache read and write.
- Only 2xx replies with no `no-store` are stored. At most 256 entries are kept. The oldest entry is dropped first.
- Two GETs that ask for the same key at the same time send one request. The second caller waits and gets a shared copy with `FromCache = true`, `Attempts = 0`. `Stats().Shared` goes up.
- `ClearCache` bumps the cache generation. A call that was already running before the clear still wakes waiters, but does not store a new entry.

## Session methods

### Session:ClearCache()

Empties stored cache entries and bumps the cache generation. Waiters on in-flight calls still get their replies.

```text
Session:ClearCache(): ()
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com", cache = 60 })
api:ClearCache()
print("cache cleared")
```

> [!TIP]
> Use `res.FromCache` to tell whether a caller sent its own request. It is true for stored cache hits, shared in-flight replies, and 304 revalidations.

> [!WARNING]
> A `Secret` header skips the cache. The call is sent every time because a safe key cannot be built from a secret value.

> [!NOTE]
> Reply header names can be lowercase under HTTP/2. Use `res:Header("etag")` when you need to read one.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com", cache = 30 })
local first = api:Get("/users", { headers = { Accept = "application/json" } })
local second = api:Get("/users", { headers = { Accept = "application/json" } })
print(first.FromCache, second.FromCache, second.Attempts)
local bypass = api:Get("/users", { cache = 0 })
print(bypass.FromCache, bypass.Attempts)
print(api:Stats().CacheHits, api:Stats().Requests)
api:ClearCache()
```
