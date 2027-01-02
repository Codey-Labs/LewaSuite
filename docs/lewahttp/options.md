---
description: "Change headers, query, body, auth, timeout, retries, cache, compression, and limits for one request."
---

# Options

Per-call options change one call without changing the session. Unknown keys, bad types, and out-of-range values return a failed `Response` with `Error = Enums.Errors.BadOptions` or `BadBody`.

## Per-call fields

| Field | Type | Meaning |
| --- | --- | --- |
| `headers` | `Headers?` | Extra headers. They add to defaults and replace same-name defaults |
| `query` | `Query?` | Values added after `?` in the URL |
| `body` | `string?` | Raw body |
| `json` | `JSONValue?` | Value encoded as JSON |
| `form` | `Form?` | Table encoded as `application/x-www-form-urlencoded` |
| `files` | `{ FileSpec }?` | Multipart upload parts |
| `timeout` | `number?` | Whole seconds, 1 to 30. Replaces the session value |
| `auth` | `Auth?` | Replaces the session auth for this call |
| `retries` | `number?` | Whole number, 0 to 10. Replaces the session value |
| `cache` | `number?` | Seconds. 0 skips the cache for this call |
| `compress` | `Compression?` | Replaces the session value |
| `maxBytes` | `number?` | Replaces the session value |
| `retryUnsafe` | `boolean?` | `true` allows retries on POST and PATCH |

## Body rules

- Use at most one of `body`, `json`, `form`, and `files`. Two body fields give `BadBody`.
- GET and HEAD cannot have a body. LewaHTTP returns `BadBody` before sending.
- `json` sets `Content-Type: application/json` unless you set it.
- `form` sets `Content-Type: application/x-www-form-urlencoded` unless you set it.
- `files` always sets the multipart `Content-Type` with its boundary.
- Raw `body` does not add a `Content-Type`. Set it yourself when the server needs it.
- A query value can be a string, number, boolean, or an array of those. An array repeats the key: `{ tag = { "a", "b" } }` becomes `tag=a&tag=b`.

## Multipart files

Each `FileSpec` has `Field`, `Name`, `ContentType?`, and `Data`.

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com" })
local res = api:Post("/upload", {
	files = {
		{ Field = "file", Name = "notes.txt", ContentType = "text/plain", Data = "hello" },
	},
})
print(res.OK, res.Status)
```

> [!TIP]
> Use `res:JSON()` instead of decoding `res.Body` yourself. It caches the decoded value in `res.Data`, so a second call is free.

> [!WARNING]
> A `Secret` header value skips the GET cache, because LewaHTTP cannot read the secret to build a safe cache key.

> [!NOTE]
> An empty table encodes as `[]` in JSON. For an empty JSON object, send a raw `body` of `"{}"`.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local api = LewaHTTP.New({ base = "https://api.example.com" })
local res = api:Post("/users", {
	query = { notify = true, tag = { "new", "beta" } },
	headers = { ["X-Trace"] = "abc" },
	json = { name = "Ada", active = true },
	timeout = 10,
	auth = LewaHTTP.Basic("user", "pass"),
	retries = 1,
	cache = 0,
	compress = LewaHTTP.Enums.Compression.Gzip,
	maxBytes = 500000,
	retryUnsafe = true,
})
print(res.OK, res.Status, res:JSON())
```
