---
description: "Store, share, and manage Set-Cookie values with a LewaHTTP cookie jar."
---

# Cookies

Roblox `HttpService` forgets cookies between calls. A `Jar` remembers `Set-Cookie` values from replies and sends matching cookies on later calls. Pass one jar to sessions with the `cookies` config field to share cookies.

Jar methods never throw for bad data. `Set` returns false for a bad host, name, or value. `Remove` returns true when at least one cookie was removed. Cookie updates run for every reply, including retries, and never for cache hits.

LewaHTTP rejects cookies for another domain, removes expired cookies and `Max-Age` 0 cookies, and ignores `SameSite` because this is not a browser. A manual `Cookie` header on a call wins over the jar.

## Jar methods

### LewaHTTP.Jar()

Creates a new empty cookie jar.

```text
LewaHTTP.Jar(): Jar
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local jar = LewaHTTP.Jar()
print(jar ~= nil)
```

### Jar:Get(name)

Returns the value of a cookie by name, or `nil` when it is missing or expired.

```text
Jar:Get(name: string): string?
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local function readSession(jar: LewaHTTP.Jar)
	print(jar:Get("sid"))
end
```

### Jar:Set(host, name, value)

Stores a host-only cookie for this session. Returns false for a bad host, name, or value. Host is lowercased.

```text
Jar:Set(host: string, name: string, value: string): boolean
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local jar = LewaHTTP.Jar()
print(jar:Set("api.example.com", "sid", "abc")) -- true
print(jar:Set("bad host!", "sid", "abc")) -- false
```

### Jar:Remove(name)

Removes every cookie with that name. Returns true when one or more were removed.

```text
Jar:Remove(name: string): boolean
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local function dropSession(jar: LewaHTTP.Jar)
	print(jar:Remove("sid"))
end
```

### Jar:All()

Returns copies of all cookies stored in the jar. Each copy has `Name`, `Value`, `Domain`, `HostOnly`, `Path`, `Secure`, `HttpOnly`, and `ExpiresAt`.

```text
Jar:All(): { Cookie }
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local function listCookies(jar: LewaHTTP.Jar)
	for _, cookie in jar:All() do
		print(cookie.Name, cookie.Value, cookie.Domain)
	end
end
```

### Jar:Clear()

Removes all cookies from the jar.

```text
Jar:Clear(): ()
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local function clearJar(jar: LewaHTTP.Jar)
	jar:Clear()
end
```

### Jar:Count()

Returns how many cookies the jar holds.

```text
Jar:Count(): number
```

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local jar = LewaHTTP.Jar()
print(jar:Count()) -- 0
```

> [!TIP]
> Share one jar between sessions with `LewaHTTP.New({ cookies = jar })` when a login made by one session must be visible to another.

## Combine the methods

```lua
local LewaHTTP = require(path.to.LewaHTTP)

local jar = LewaHTTP.Jar()
local api = LewaHTTP.New({ base = "https://api.example.com", cookies = jar })
api:Post("/login", { json = { user = "ada", password = "secret" } })
print(jar:Count(), jar:Get("sid"))
jar:Set("api.example.com", "theme", "dark")
for _, cookie in jar:All() do
	print(cookie.Name, cookie.Path)
end
api:Get("/profile")
jar:Remove("theme")
jar:Clear()
```
