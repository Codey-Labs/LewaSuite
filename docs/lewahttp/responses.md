---
description: "Read Response fields and use JSON() and Header() to work with reply bodies and headers."
---

# Responses

Every request returns a `Response` table. Bad call input returns a failed response with `Attempts = 0`. A reply from the server or mock still fills `Status`, `StatusText`, `Headers`, `Body`, and `Size`.

## Response fields

| Field | Type | Meaning |
| --- | --- | --- |
| `OK` | `boolean` | `true` when a reply came and status is 200 to 399 |
| `Status` | `number?` | HTTP status. `nil` when no reply came |
| `StatusText` | `string?` | HTTP reason text. `nil` when no reply came |
| `Headers` | `{ [string]: string }` | Reply headers. Names may be lowercase under HTTP/2 |
| `Body` | `string` | Reply body. Empty string when empty |
| `Data` | `JSONValue?` | Filled by `:JSON()`. `nil` before that |
| `Error` | `ErrorCode?` | `Enums.Errors.*` when `OK` is false. `nil` when `OK` |
| `ErrorText` | `string?` | Extra text for logs. `nil` when `OK` |
| `URL` | `string` | The URL LewaHTTP requested |
| `Elapsed` | `number` | Seconds for the whole call, including waits and tries |
| `Attempts` | `number` | Tries sent. 0 for cache hits, shared replies, and bad input |
| `Size` | `number` | Body size in bytes |
| `FromCache` | `boolean` | `true` when this caller did not send its own request |

`FromCache` is true for a stored cache hit, a shared in-flight reply, and a 304 revalidation. For a stored hit and a shared reply, `Attempts` is 0 and no request was sent for that caller.

`URL` is the requested URL. Roblox follows redirects on its own and does not return the final URL.

`Error` uses symbol enums: `HttpStatus`, `Timeout`, `Network`, `HttpDisabled`, `RateLimited`, `TooLarge`, `BadURL`, `BadHeader`, `BadBody`, and `BadOptions`. For a 404 reply, `OK = false`, `Status = 404`, `Error = Enums.Errors.HttpStatus`, and `Body` is kept.

## Response methods

### Response:JSON()

Decodes `Body` as JSON and stores the result in `Data`. A second call returns the stored value. It returns `nil` when the body is empty or not valid JSON, and never throws.

```text
Response:JSON(): JSONValue?
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local function decodeBody(res: LewaHTTP.Response)
	if res.OK then
		local data = res:JSON()
		print(data)
	end
end
```

### Response:Header(name)

Finds a reply header without caring about case and returns its value or `nil`.

```text
Response:Header(name: string): string?
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local function contentType(res: LewaHTTP.Response)
	return res:Header("content-type")
end
```

> [!TIP]
> Use `:Header(name)` instead of indexing `res.Headers` directly. HTTP/2 servers can send lowercase header names.

> [!NOTE]
> `TooLarge` keeps `Status` and `Headers`, drops `Body`, and keeps the true byte count in `Size`.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local res = LewaHTTP.Get("https://api.example.com/users/1")
print(res.OK, res.Status, res.Size, res.FromCache)
print(res:Header("content-type"))
if not res.OK and res.Error == E.Errors.HttpStatus then
	print(res.Status, res.Body)
end
print(res:JSON())
```
