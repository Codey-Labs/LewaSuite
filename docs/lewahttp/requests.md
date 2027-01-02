---
description: "Send GET, POST, PUT, PATCH, DELETE, HEAD, OPTIONS, and parallel requests, or use one-shot helpers."
---

# Requests

A session has one method for each HTTP method plus `Request` and `Parallel`. Shortcut methods pass their method enum to `Request`. All validation happens in `Request`.

Bad call input returns a failed `Response` with `Attempts = 0`. It does not throw. Promise methods reject with that failed response.

## Session methods

### Session:Request(method, url, options?)

Sends a request with any method enum from `LewaHTTP.Enums.Methods`. The URL can be a full `https://` URL or a path joined to the session `base`.

```text
Session:Request(method: Method, url: string, options: Options?): Response
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local api = LewaHTTP.New({ base = "https://api.example.com" })
local res = api:Request(E.Methods.Get, "/users/1")
print(res.OK, res.Status)
```

### Session:Get(url, options?)

Sends a GET request. GET cannot have a body. GET replies are cached when the session or call sets a cache time above 0.

```text
Session:Get(url: string, options: Options?): Response
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com" })
local res = api:Get("/users/1")
print(res.OK, res.Body)
```

### Session:Post(url, options?)

Sends a POST request. POST is not retried unless the call sets `retryUnsafe = true`.

```text
Session:Post(url: string, options: Options?): Response
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com" })
local res = api:Post("/users", { json = { name = "Ada" } })
print(res.OK, res.Status)
```

### Session:Put(url, options?)

Sends a PUT request. PUT is retried by default.

```text
Session:Put(url: string, options: Options?): Response
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com" })
local res = api:Put("/users/1", { json = { name = "Ada" } })
print(res.OK, res.Status)
```

### Session:Patch(url, options?)

Sends a PATCH request. PATCH is not retried unless the call sets `retryUnsafe = true`.

```text
Session:Patch(url: string, options: Options?): Response
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com" })
local res = api:Patch("/users/1", { json = { name = "Ada" } })
print(res.OK, res.Status)
```

### Session:Delete(url, options?)

Sends a DELETE request. DELETE is retried by default.

```text
Session:Delete(url: string, options: Options?): Response
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com" })
local res = api:Delete("/users/1")
print(res.OK, res.Status)
```

### Session:Head(url, options?)

Sends a HEAD request. HEAD cannot have a body.

```text
Session:Head(url: string, options: Options?): Response
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com" })
local res = api:Head("/users/1")
print(res.OK, res.Status)
```

### Session:Options(url, options?)

Sends an OPTIONS request. OPTIONS is retried by default.

```text
Session:Options(url: string, options: Options?): Response
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com" })
local res = api:Options("/users")
print(res.OK, res.Status)
```

### Session:Parallel(list, options?)

Runs a list of requests with limited concurrency. Each item is `{ method: Method, url: string, options: Options? }`. `options.limit` is a whole number 1 or more and defaults to 4.

Replies come back in list order even when calls finish out of order. A failed call fills its slot with its failed `Response`. A malformed list or bad `limit` throws. A bad item returns a failed response in its slot.

```text
Session:Parallel(list: { ParallelItem }, options: ParallelOptions?): { Response }
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local api = LewaHTTP.New({ base = "https://api.example.com" })
local results = api:Parallel({
	{ method = E.Methods.Get, url = "/users/1" },
	{ method = E.Methods.Get, url = "/users/2" },
	{ method = E.Methods.Post, url = "/events", options = { json = { ok = true } } },
}, { limit = 2 })

for _, res in results do
	print(res.OK, res.Status)
end
```

## Top-level helpers

`LewaHTTP.Get`, `Post`, `Put`, `Patch`, `Delete`, `Head`, `Options`, `Request`, and `Parallel` call one shared default session. The default session has default settings and one shared cookie jar. To set your own config, use `LewaHTTP.New`.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local api = LewaHTTP.New({ base = "https://api.example.com", retries = 1 })

local created = api:Post("/users", { json = { name = "Ada" } })
if created.OK then
	local users = api:Parallel({
		{ method = E.Methods.Get, url = "/users/1" },
		{ method = E.Methods.Get, url = "/users/2" },
	})
	print(#users, api:Stats().Requests)
end
```
