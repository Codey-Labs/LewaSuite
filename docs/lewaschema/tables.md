---
description: "Use LewaSchema table types: Object, Array, Tuple, Dictionary, Union, Intersection, Lazy, strict modes, and version upgrades."
---

# Table types

Table schemas check objects, lists, dictionaries, unions, intersections, and recursive shapes. Validation never changes the input table; when the output must change, LewaSchema copies the table first.

:::tip
Build and reuse one schema per shape. Each chain call returns a new schema and leaves the old schema unchanged.
:::

:::warning
`:strict()` reports unknown keys with `UnknownKey`. The default mode strips them without an issue.
:::

:::note
Dictionary keys must be `String`, `Number`, `Integer`, `Boolean`, `Literal`, `Choice`, or a `Union` of these. Other key schemas raise a build error.
:::

## Constructors

### Object(fields)

Accepts a table with named fields checked by the field schemas. Field values must be schemas. Unknown keys are stripped by default.

```text
Object(fields): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Person = LewaSchema.Object({ Name = LewaSchema.String() })
print(Person:Validate({ Name = "Ada" }).OK) -- true
```

### Array(item)

Accepts a dense list: keys 1 to n with no gaps and no other keys. `item` must be a schema. A gap or extra key gives `NotDense`.

```text
Array(item): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Tags = LewaSchema.Array(LewaSchema.String())
print(Tags:IsValid({ "weapon", "melee" })) -- true
```

### Tuple(...items)

Accepts a dense list with fixed positions checked in order. Use `:rest(schema)` for more items. Missing fixed items give `MissingField`; extra items give `TooLarge`.

```text
Tuple(...items): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Pair = LewaSchema.Tuple(LewaSchema.String(), LewaSchema.Number())
print(Pair:IsValid({ "Ada", 36 })) -- true
```

### Dictionary(key, value)

Accepts a table with keys checked by `key` and values checked by `value`. Keys must use an allowed key schema.

```text
Dictionary(key, value): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Prices = LewaSchema.Dictionary(LewaSchema.String(), LewaSchema.Number())
print(Prices:IsValid({ Sword = 25 })) -- true
```

### Union(...schemas)

Accepts a value that passes one branch. Branches are tried in order and the first passing branch gives `Value`. If none pass, validation gives one `NoMatch` issue. Needs at least one schema.

```text
Union(...schemas): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Scalar = LewaSchema.Union(LewaSchema.String(), LewaSchema.Number())
print(Scalar:IsValid("Ada"), Scalar:IsValid(5)) -- true true
```

### Intersection(...schemas)

Accepts a value that passes every schema. If all outputs are tables, the tables merge in order. Otherwise the last output becomes `Value`. Needs at least one schema.

```text
Intersection(...schemas): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Person = LewaSchema.Intersection(
	LewaSchema.Object({ Name = LewaSchema.String() }),
	LewaSchema.Object({ Age = LewaSchema.Integer() })
)
print(Person:Validate({ Name = "Ada", Age = 36 }).OK) -- true
```

### Lazy(fn)

Accepts a value that passes the schema from `fn`. `fn` takes no arguments and runs once on first use. Use it for self-referencing shapes. Returning a non-schema raises a schema error on first use.

```text
Lazy(fn): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local LazyText = LewaSchema.Lazy(function()
	return LewaSchema.String()
end)
print(LazyText:IsValid("Ada")) -- true
```

## Object methods

### :strict()

Reports unknown keys with `UnknownKey` instead of removing them. The issue path is the unknown key.

```text
schema:strict(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Person = LewaSchema.Object({ Name = LewaSchema.String() }):strict()
print(Person:Validate({ Name = "Ada", Extra = true }).Issues[1].Code == LewaSchema.Enums.Codes.UnknownKey) -- true
```

### :strip()

Removes unknown keys. This is the default mode for Object schemas.

```text
schema:strip(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Person = LewaSchema.Object({ Name = LewaSchema.String() }):strip()
local result = Person:Validate({ Name = "Ada", Extra = true })
print(result.OK, result.Value.Extra) -- true nil
```

### :passthrough()

Keeps unknown keys without checks.

```text
schema:passthrough(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Person = LewaSchema.Object({ Name = LewaSchema.String() }):passthrough()
local result = Person:Validate({ Name = "Ada", Extra = true })
print(result.OK, result.Value.Extra) -- true true
```

### :catchall(schema)

Checks every unknown key with `schema` and keeps it. A failing extra value reports the issue at that key.

```text
schema:catchall(schema): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Person = LewaSchema.Object({ Name = LewaSchema.String() }):catchall(LewaSchema.Number())
local result = Person:Validate({ Name = "Ada", Rank = 5 })
print(result.OK, result.Value.Rank) -- true 5
```

### :pick(...names)

Keeps only the named fields and strips the rest. An unknown field name raises a build error.

```text
schema:pick(...names): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local NameOnly = LewaSchema.Object({
	Name = LewaSchema.String(),
	Age = LewaSchema.Integer(),
}):pick("Name")
local result = NameOnly:Validate({ Name = "Ada", Age = 36 })
print(result.OK, result.Value.Age) -- true nil
```

### :omit(...names)

Removes the named fields. An unknown field name raises a build error.

```text
schema:omit(...names): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local NoAge = LewaSchema.Object({
	Name = LewaSchema.String(),
	Age = LewaSchema.Integer(),
}):omit("Age")
local result = NoAge:Validate({ Name = "Ada", Age = 36 })
print(result.OK, result.Value.Age) -- true nil
```

### :partial()

Makes every field nullable, so missing fields pass. Present fields still run their checks.

```text
schema:partial(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local PartialPerson = LewaSchema.Object({ Name = LewaSchema.String() }):partial()
print(PartialPerson:Validate({}).OK) -- true
```

### :required()

Removes nil acceptance from every field, so a missing or nil field gives `MissingField`. A field with `:default()` can still fill a missing value. Union and Lazy nil branches are removed from fields too.

```text
schema:required(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Person = LewaSchema.Object({ Name = LewaSchema.Nil(LewaSchema.String()) }):required()
print(Person:Validate({}).Issues[1].Code == LewaSchema.Enums.Codes.MissingField) -- true
```

### :extend(fields)

Adds fields or replaces fields with the same name. Field names must be non-empty strings and field values must be schemas.

```text
schema:extend(fields): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Base = LewaSchema.Object({ Name = LewaSchema.String() })
local Extended = Base:extend({ Age = LewaSchema.Integer() })
print(Extended:Validate({ Name = "Ada", Age = 36 }).Value.Age) -- 36
```

### :merge(other)

Joins another Object schema. Fields in `other` replace fields with the same name. The unknown-key mode of the schema you call stays.

```text
schema:merge(other): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local NamePart = LewaSchema.Object({ Name = LewaSchema.String() })
local AgePart = LewaSchema.Object({ Age = LewaSchema.Integer() })
local Person = NamePart:merge(AgePart)
print(Person:Validate({ Name = "Ada", Age = 36 }).OK) -- true
```

## Array, Tuple, Union, and version methods

### :unique()

Requires every Array item to be different, compared with `==`. Duplicates give `NotUnique`.

```text
schema:unique(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Tags = LewaSchema.Array(LewaSchema.String()):unique()
print(Tags:IsValid({ "a", "b" }), Tags:IsValid({ "a", "a" })) -- true false
```

### :rest(schema)

Lets Tuple items after the fixed positions pass `schema`. The fixed positions still apply.

```text
schema:rest(schema): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Row = LewaSchema.Tuple(LewaSchema.String()):rest(LewaSchema.Number())
print(Row:IsValid({ "Ada", 1, 2, 3 })) -- true
```

### :discriminated(field)

Selects one Union branch by a tag field. Every branch must be an Object with a non-nullable `Literal` or `Choice` at that field. Tags cannot be shared by branches; a wrong branch shape raises a build error. A missing or unknown tag gives `NoMatch`.

```text
schema:discriminated(field): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Reward = LewaSchema.Union(
	LewaSchema.Object({ Kind = LewaSchema.Literal("Coins"), Amount = LewaSchema.Integer() }),
	LewaSchema.Object({ Kind = LewaSchema.Literal("Item"), ItemId = LewaSchema.String() })
):discriminated("Kind")
print(Reward:Validate({ Kind = "Coins", Amount = 50 }).OK) -- true
```

### :version(n)

Sets the current version on an Object schema. `n` is a whole number of 1 or more. LewaSchema adds the `Version` field; do not add `Version` to `fields`. Input with no `Version` counts as version 1. Output gets `Version = current`.

```text
schema:version(n): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Save = LewaSchema.Object({ Name = LewaSchema.String() }):version(1)
print(Save:Validate({ Name = "Ada" }).Value.Version) -- 1
```

### :upgrade(from, fn)

Maps a table at version `from` to version `from + 1`. Every old version below the current version needs an upgrade step; a missing step raises a schema error on first use. Upgrades run in order before the Object checks. An upgrade that raises or returns a non-table gives `UpgradeFailed`. The upgrade receives a copy of the input.

```text
schema:upgrade(from, fn): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Save = LewaSchema.Object({ Coins = LewaSchema.Integer() }):version(2):upgrade(1, function(old)
	return { Coins = old.Gold or 0 }
end)
local result = Save:Validate({ Version = 1, Gold = 30 })
print(result.OK, result.Value.Coins, result.Value.Version) -- true 30 2
```

### Combine the methods

```lua
local LewaSchema = require(path.to.LewaSchema)

local PlayerData = LewaSchema.Object({
	Coins = LewaSchema.Integer():min(0),
	Gems = LewaSchema.Integer():min(0),
	Inventory = LewaSchema.Array(LewaSchema.String()):max(50):unique():default(function()
		return {}
	end),
}):strict():version(2):upgrade(1, function(old)
	return {
		Coins = old.Coins or 0,
		Gems = old.Gold or 0,
		Inventory = old.Items or {},
	}
end):describe("Saved player data.")

local result = PlayerData:Validate({
	Version = 1,
	Coins = 120,
	Gold = 30,
	Items = { "bread" },
})
print(result.OK, result.Value.Version, result.Value.Gems) -- true 2 30
```
