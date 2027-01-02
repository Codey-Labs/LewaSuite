---
description: "Reference the symbol enums for methods, errors, retry reasons, auth kinds, and compression."
---

# Enums

Every fixed choice and result code is a symbol enum under `LewaHTTP.Enums`. Enums are frozen static tables with no metatable. Members compare by identity and print with a `LewaHTTP.<Group>.<Name>` label.

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

print(E.Methods.Get == E.Methods.Get) -- true
print(E.Methods.Get == E.Errors.Timeout) -- false
print(tostring(E.Errors.HttpStatus)) -- LewaHTTP.Errors.HttpStatus
```

Enums are runtime symbols. Do not save them to data stores. Save `tostring(symbol)` or your own names when you need stable text.

## Methods

Used for `Request`, `Parallel` items, mock registrations, and signal payloads.

| Member | Meaning |
| --- | --- |
| `Get`, `Post`, `Put`, `Patch`, `Delete`, `Head`, `Options` | HTTP methods |

## Errors

`Response.Error` uses these codes when `OK` is false.

| Member | Meaning |
| --- | --- |
| `HttpStatus` | A reply came and status is 400 or more. `Status` and `Body` are kept |
| `Timeout` | No reply came in time |
| `Network` | Request could not be sent or no reply came |
| `HttpDisabled` | HTTP requests are off in this place |
| `RateLimited` | The Roblox request cap blocked the call |
| `TooLarge` | Reply body is bigger than `maxBytes` |
| `BadURL` | URL is missing, not https, or not valid |
| `BadHeader` | Header name or value is bad, or the header is locked |
| `BadBody` | Body options conflict, body is not allowed, or encode failed |
| `BadOptions` | A field, method enum, or value is wrong |

## RetryReasons

`OnRetry` payloads use these reasons.

| Member | Meaning |
| --- | --- |
| `Timeout` | A try timed out |
| `Network` | A try failed with no reply |
| `RateLimited` | HTTP 429 or the Roblox rate cap |
| `RequestTimeout` | HTTP 408 |
| `ServerError` | HTTP 500, 502, 503, or 504 |

## AuthKinds

| Member | Meaning |
| --- | --- |
| `Basic` | From `LewaHTTP.Basic` |
| `Bearer` | From `LewaHTTP.Bearer` |

## Compression

| Member | Meaning |
| --- | --- |
| `None` | Send request bodies as text |
| `Gzip` | Compress request bodies with gzip |

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)
local E = LewaHTTP.Enums

local auth = LewaHTTP.Bearer("token")
print(auth.Kind == E.AuthKinds.Bearer, auth.Value)
print(tostring(E.RetryReasons.ServerError))
print(E.Compression.Gzip == E.Compression.None)
```
