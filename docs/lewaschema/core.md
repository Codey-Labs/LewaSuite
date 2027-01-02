---
description: "Use LewaSchema core and Luau types, string rules, number rules, and DataType checks."
---

# Core and Luau types

Core schemas run in pure Luau and Lune. Every base type is a function; call it to make a schema. A base type without `()` is not a schema.

:::tip
Use `^` and `$` in `:pattern()` when you need a full string match. Plain `:pattern("a")` matches like `string.match`.
:::

:::warning
`Array(String)` and `Object({ Name = String })` raise a build error. Use `Array(String())` and `Object({ Name = String() })`.
:::

:::note
`Any()` does not accept nil. Use `Any():nullable()` or `Nil(Any())` to accept every value.
:::

## Constructors

### String()

Accepts any string. String lengths count bytes, same as `#text`. Supports `:min(n)`, `:max(n)`, `:length(n)`, `:pattern(p)`, `:startsWith(s)`, `:endsWith(s)`, `:contains(s)`, `:ascii()`, `:email()`, `:url()`, and `:uuid()`.

```text
String(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.String():IsValid("Ada")) -- true
```

### Number()

Accepts any finite number. Rejects NaN and infinity with `NotFinite`. Supports `:min(n)`, `:max(n)`, `:gt(n)`, `:lt(n)`, `:between(a, b)`, `:int()`, `:positive()`, `:negative()`, and `:coerce()`.

```text
Number(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Number():IsValid(12.5)) -- true
```

### Integer()

Accepts any finite whole number. It is the same as `Number():int()`, plus `:multipleOf(n)`.

```text
Integer(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Integer():IsValid(12)) -- true
```

### Boolean()

Accepts `true` or `false`. Supports `:coerce()`.

```text
Boolean(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Boolean():IsValid(false)) -- true
```

### Any()

Accepts every non-nil value.

```text
Any(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Any():IsValid({})) -- true
```

### Nil(schema?)

Accepts nil, or nil plus the schema given. `Nil(schema)` is the same as `schema:nullable()`. Zero or one schema is allowed; more than one raises a build error.

```text
Nil(schema?): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Note = LewaSchema.Nil(LewaSchema.String())
print(Note:IsValid(nil), Note:IsValid("short")) -- true true
```

### Func()

Accepts any function.

```text
Func(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Func():IsValid(function() end)) -- true
```

### Thread()

Accepts any coroutine thread.

```text
Thread(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local thread = coroutine.create(function() end)
print(LewaSchema.Thread():IsValid(thread)) -- true
```

### Literal(value)

Accepts only the given value. A nil or NaN value raises a build error.

```text
Literal(value): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Literal("Coins"):IsValid("Coins")) -- true
```

### Choice(...values)

Accepts one of the listed values. Needs at least one value; nil and NaN values raise a build error.

```text
Choice(...values): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Category = LewaSchema.Choice("Weapon", "Tool", "Armor")
print(Category:IsValid("Tool")) -- true
```

### Buffer()

Accepts a Luau buffer. Supports `:min(n)`, `:max(n)`, and `:length(n)` in bytes.

```text
Buffer(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Buffer():IsValid(buffer.fromstring("ok"))) -- true
```

### DataType(name)

Accepts values where `typeof(value) == name`. `name` must be a non-empty string. Use it for Luau values and future Roblox data types.

```text
DataType(name): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.DataType("string"):IsValid("Ada")) -- true
```

## String methods

### :pattern(patternValue)

Requires the string to match a Lua pattern with `string.match`. A bad pattern raises a build error. A failed match gives `PatternMismatch`.

```text
schema:pattern(patternValue): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Id = LewaSchema.String():pattern("^[a-z0-9_]+$")
print(Id:IsValid("iron_sword")) -- true
```

### :startsWith(text)

Requires the string to start with `text`.

```text
schema:startsWith(text): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.String():startsWith("pre"):IsValid("preview")) -- true
```

### :endsWith(text)

Requires the string to end with `text`.

```text
schema:endsWith(text): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.String():endsWith("end"):IsValid("weekend")) -- true
```

### :contains(text)

Requires the string to contain `text`.

```text
schema:contains(text): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.String():contains("mid"):IsValid("premidend")) -- true
```

### :ascii()

Requires the string to contain only ASCII bytes from 0 to 127. Other bytes give `InvalidFormat`.

```text
schema:ascii(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.String():ascii():IsValid("hello")) -- true
```

### :email()

Requires a basic email shape: one `@`, a local part, and a dotted domain. Use `:pattern()` for stricter rules. A failed check gives `InvalidFormat`.

```text
schema:email(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.String():email():IsValid("ada@example.com")) -- true
```

### :url()

Requires `http://` or `https://` and a host. A failed check gives `InvalidFormat`.

```text
schema:url(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.String():url():IsValid("https://example.com/page")) -- true
```

### :uuid()

Requires 8-4-4-4-12 hexadecimal digits. A failed check gives `InvalidFormat`.

```text
schema:uuid(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local id = "123e4567-e89b-12d3-a456-426614174000"
print(LewaSchema.String():uuid():IsValid(id)) -- true
```

## Number and Integer methods

### :gt(n)

Requires a Number greater than `n`. A failed check gives `TooSmall`.

```text
schema:gt(n): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Number():gt(0):IsValid(0.5)) -- true
```

### :lt(n)

Requires a Number less than `n`. A failed check gives `TooLarge`.

```text
schema:lt(n): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Number():lt(0):IsValid(-0.5)) -- true
```

### :between(low, high)

Requires `low <= value <= high`. `low` must not be above `high`.

```text
schema:between(low, high): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Number():between(1, 3):IsValid(3)) -- true
```

### :int()

Requires a Number to be a whole number. A failed check gives `NotInteger`.

```text
schema:int(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Number():int():IsValid(2)) -- true
```

### :positive()

Requires a Number greater than 0.

```text
schema:positive(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Number():positive():IsValid(1)) -- true
```

### :negative()

Requires a Number less than 0.

```text
schema:negative(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Number():negative():IsValid(-1)) -- true
```

### :multipleOf(n)

Requires an Integer to be a multiple of `n`. `n` must be a positive whole number. A failed check gives `NotMultiple`.

```text
schema:multipleOf(n): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Integer():multipleOf(3):IsValid(9)) -- true
```

### Combine the methods

```lua
local LewaSchema = require(path.to.LewaSchema)

local Username = LewaSchema.String():min(3):max(20):pattern("^[%a%d_]+$"):describe("A display username.")
local Age = LewaSchema.Integer():min(13):max(120):default(18)
local Score = LewaSchema.Number():min(0):coerce()

local Profile = LewaSchema.Object({
	Username = Username,
	Age = Age,
	Score = Score,
	Bio = LewaSchema.Nil(LewaSchema.String():max(200)),
})

print(Profile:Validate({ Username = "ada_1", Score = "25" }).OK) -- true
print(LewaSchema.String():email():IsValid("ada@example.com"), Username:IsValid("Ada!")) -- true false
```
