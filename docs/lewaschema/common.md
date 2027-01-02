---
description: "Use LewaSchema common methods: nullable, default, refine, message, describe, Validate, IsValid, coerce, bounds, and length."
---

# Common methods

Every schema has these methods. Each chain method returns a new schema and leaves the old schema unchanged.

:::tip
Build a schema once and reuse it. `:Validate` and `:IsValid` compile and cache the check function.
:::

:::warning
A table default must be a function. `Array(String()):default({})` raises a build error. Use `:default(function() return {} end)`.
:::

:::note
Child issues keep their own messages when a parent calls `:message(text)`.
:::

### :nullable()

Allows nil for this schema. `schema:nullable()` is the same as `Nil(schema)` and `Union(schema, Nil())`.

```text
schema:nullable(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Name = LewaSchema.String():nullable()
print(Name:Validate(nil).OK) -- true
```

### :default(value)

Uses `value` when the input is nil. A function value is called for a fresh value. The default still goes through every check. If a default function raises an error, validation fails with `DefaultFailed`.

```text
schema:default(value): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Name = LewaSchema.String():default("Guest")
print(Name:Validate(nil).Value) -- Guest
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Tags = LewaSchema.Array(LewaSchema.String()):default(function()
	return {}
end)
print(#Tags:Validate(nil).Value) -- 0
```

### :refine(fn, message?)

Runs `fn(value)` after the other checks pass. `fn` returns true or false. It sees the final value after defaults, coercion, stripping, and upgrades. It does not run for nil. Returning false or raising an error gives a `Custom` issue.

```text
schema:refine(fn, message?): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Even = LewaSchema.Number():refine(function(value)
	return value % 2 == 0
end, "Must be even.")
print(Even:Validate(3).Issues[1].Message) -- Must be even.
```

### :message(text)

Replaces the message for issues made by this schema. It does not change the `Code` symbol. Child issues keep their own messages.

```text
schema:message(text): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Name = LewaSchema.String():message("Name must be text.")
print(Name:Validate(5).Issues[1].Message) -- Name must be text.
```

### :describe(text)

Stores a note for docs and tools in `Description`. It does not change checks.

```text
schema:describe(text): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Id = LewaSchema.String():describe("A shop item id.")
print(Id.Description) -- A shop item id.
```

### :Validate(value)

Checks `value` and returns `{ OK = true, Value = checkedValue }` on success or `{ OK = false, Issues = issues }` on failure. It never raises for bad input values.

```text
schema:Validate(value): Result
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local result = LewaSchema.String():Validate("Ada")
print(result.OK, result.Value) -- true Ada
```

### :IsValid(value)

Returns true when `value` passes. It runs the same checks as `:Validate`, stops at the first error, and makes no issue tables.

```text
schema:IsValid(value): boolean
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Name = LewaSchema.String()
print(Name:IsValid("Ada"), Name:IsValid(5)) -- true false
```

### :coerce()

Converts valid input before checks. `Number` accepts numeric strings. `Integer` accepts whole numeric strings. `Boolean` accepts `"true"`, `"false"`, `1`, and `0`. `Vector2` and `Vector3` accept coordinate tables. `DateTime` accepts Unix seconds and ISO 8601 strings. Other values are left unchanged and then fail normal checks. Other schema types raise a build error.

```text
schema:coerce(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Count = LewaSchema.Number():coerce()
print(Count:Validate("12").Value) -- 12
```

### :min(value)

Sets a minimum.

- `String` and `Buffer`: minimum byte length.
- `Array` and `Dictionary`: minimum count.
- `Number`, `Integer`, `DateTime`, `NumberRange`, and `NumberSequence`: inclusive lower bound. `DateTime` uses Unix seconds. `NumberRange` checks `Min`. `NumberSequence` checks every keypoint `Value`.
- `Vector2` and `Vector3`: lower bound for each part. A number checks every part. A vector checks each part.

```text
schema:min(value): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Name = LewaSchema.String():min(2)
print(Name:Validate("Ada").OK) -- true
```

### :max(value)

Sets a maximum with the same rules as `:min(value)`. Bounds are inclusive. `DateTime` uses Unix seconds. `NumberRange` checks `Max`. `NumberSequence` checks every keypoint `Value`.

```text
schema:max(value): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Name = LewaSchema.String():max(3)
print(Name:Validate("Ada").OK) -- true
```

### :length(n)

Requires an exact byte length or count on `String`, `Buffer`, `Array`, or `Dictionary`. A wrong length gives `WrongLength`.

```text
schema:length(n): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Code = LewaSchema.String():length(3)
print(Code:Validate("ABC").OK) -- true
```

### Combine the methods

```lua
local LewaSchema = require(path.to.LewaSchema)

local Name = LewaSchema.String():min(1):max(20):nullable():default("Guest"):refine(function(value)
	return value ~= "Admin"
end, "That name is reserved."):describe("Display name.")

print(Name:Validate(nil).Value) -- Guest
print(Name:IsValid("Ada")) -- true
```
