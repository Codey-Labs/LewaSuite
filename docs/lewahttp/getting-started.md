---
description: "Install LewaHTTP, send your first request, and learn about options, cache, retries, signals, and promises."
---

# Getting Started

LewaHTTP is a Python Requests style HTTP client for Roblox Luau. It sends requests through `HttpService:RequestAsync` on the server. It adds sessions, cookie jars, Basic and Bearer auth, a GET cache with ETag checks, retries with backoff, a rate limiter, signals, promise methods, stats, and a mock transport.

## Bundled modules

LewaHTTP bundles its `Signal` and `Promise` libraries as child ModuleScripts: `LewaHTTP.Signal` and `LewaHTTP.Promise`. Source files require them by relative `script` paths. Keep both children inside `LewaHTTP` when you copy or move it. LewaHTTP needs no shared copies in `ReplicatedStorage`.

Requests run on the server. Roblox allows 500 external requests per minute per game server. A shared limiter helps several scripts stay under that limit.

## Installation

In Roblox Studio, place the `src` folder in `ReplicatedStorage` and name the ModuleScript `LewaHTTP`. Keep its child folders and the `Signal` and `Promise` ModuleScripts inside it.

In a Luau project that provides `script` and Roblox-style `require`, place the `src` folder as `LewaHTTP` and require it:

```lua
local LewaHTTP = require(path.to.LewaHTTP)
```

Lune does not provide `script` or Roblox-style `require`. LewaHTTP's Lune tests load `src` through [`tests/harness.luau`](https://github.com/NoL-Coder/LewaSuite/blob/main/LewaHTTP/tests/harness.luau). To try it in Lune, run a test from the `LewaHTTP` folder:

```sh
lune run tests/test_session.luau
```

## Quick start

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local api = LewaHTTP.New({
	base = "https://api.example.com",
	auth = LewaHTTP.Bearer("token"),
	cache = 30,
	retries = 2,
})

local res = api:Get("/users/1", { query = { page = 2 } })
if res.OK then
	local data = res:JSON()
	print(res.Status, data)
else
	print(tostring(res.Error), res.ErrorText)
end
```

Bad config throws at `LewaHTTP.New`. Bad call input does not throw. It returns a failed `Response` with `OK = false` and `Attempts = 0`.

Every fixed choice and result code is a symbol enum under `LewaHTTP.Enums`. Compare with `==`, for example `res.Error == E.Errors.HttpStatus`. `tostring` prints `LewaHTTP.Errors.HttpStatus`.

## Documentation

- [Config](config.md)
- [Requests](requests.md)
- [Options](options.md)
- [Responses](responses.md)
- [Enums](enums.md)
- [Cookies](cookies.md)
- [Cache](cache.md)
- [Retries](retries.md)
- [Limits](limits.md)
- [Signals](signals.md)
- [Promises](promises.md)
- [Mock](mock.md)
- [Reference](reference.md)
- [Release notes](release-notes.md)
