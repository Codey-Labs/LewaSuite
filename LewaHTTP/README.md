# LewaHTTP

LewaHTTP is a Python Requests style HTTP client for Roblox Luau. It uses `HttpService:RequestAsync` on the server and adds sessions, cookie jars, auth helpers, a GET cache, retries, a rate limiter, signals, and promise methods.

## Modules

| Module | Purpose |
| --- | --- |
| `LewaHTTP` | Requests-style HTTP client with sessions, cookies, cache, retries, limits, signals, promises, and a mock transport. |

## Install

In Roblox Studio, place the `src` folder in `ReplicatedStorage` and name the ModuleScript `LewaHTTP`.

LewaHTTP bundles its `Signal` and `Promise` libraries as child ModuleScripts (`LewaHTTP.Signal` and `LewaHTTP.Promise`). It needs no shared copies in `ReplicatedStorage`. Keep both children inside `LewaHTTP` when you copy or move it.

In a Luau project that provides `script` and Roblox-style `require`, place the `src` folder as `LewaHTTP` and require it:

```lua
local LewaHTTP = require(path.to.LewaHTTP)
```

Lune does not provide `script` or Roblox-style `require`. The Lune test suite loads `src` through [`tests/harness.luau`](https://github.com/NoL-Coder/LewaSuite/blob/main/LewaHTTP/tests/harness.luau). To try it in Lune, run a test from the `LewaHTTP` folder:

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
	print(res:JSON())
else
	print(tostring(res.Error), res.ErrorText)
end
```

## Release files

- `LewaHTTP/default.project.json`
- `LewaHTTP/typecheck.project.json`
- `LewaHTTP/src/`
- `LewaHTTP/docs/lewahttp/`

## Documentation

Start at [docs/lewahttp/getting-started.md](docs/lewahttp/getting-started.md). The full API is in [docs/lewahttp/reference.md](docs/lewahttp/reference.md), with release notes in [docs/lewahttp/release-notes.md](docs/lewahttp/release-notes.md).
