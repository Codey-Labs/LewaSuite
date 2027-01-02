---
description: "Validate objects, arrays, strings, numbers, Roblox values, and versioned data with chainable LewaSchema schemas."
---

# Getting Started

LewaSchema is a validation module with chainable schemas. Build a schema once and reuse it. `:Validate` returns clear issues for bad data. `:IsValid` returns a boolean, stops at the first problem, and makes no issue tables. Core and table types run in pure Luau and Lune. Roblox type checks run in Roblox Studio.

## Installation

Get LewaSchema from the [LewaSuite GitHub repository](https://github.com/NoL-Coder/LewaSuite). The built model is [`LewaSchema.rbxm`](https://github.com/NoL-Coder/LewaSuite/blob/main/LewaSchema/LewaSchema.rbxm).

Roblox Studio imports `LewaSchema.rbxm` with **Insert from File...**. Place the imported `LewaSchema` ModuleScript in `ReplicatedStorage`.

In a Luau project that provides `script` and Roblox-style `require`, use the [`src`](https://github.com/NoL-Coder/LewaSuite/tree/main/LewaSchema/src) folder as `LewaSchema` and require it:

```lua
local LewaSchema = require(path.to.LewaSchema)
```

Lune does not provide `script` or Roblox-style `require`, so `require("./src")` does not load there. The Lune test suite loads `src` through [`tests/harness.luau`](https://github.com/NoL-Coder/LewaSuite/blob/main/LewaSchema/tests/harness.luau). To try it in Lune, run a test from the `LewaSchema` folder:

```sh
lune run tests/test_core.luau
```

## Quick start

```lua
local LewaSchema = require(path.to.LewaSchema)

local ShopItem = LewaSchema.Object({
	Id = LewaSchema.String():min(1):pattern("^[a-z0-9_]+$"),
	Name = LewaSchema.String():min(1):max(40),
	Price = LewaSchema.Number():min(0),
	Category = LewaSchema.Choice("Weapon", "Tool", "Armor"),
	InStock = LewaSchema.Boolean():default(true),
	Tags = LewaSchema.Array(LewaSchema.String():max(24)):max(8):unique(),
	Note = LewaSchema.Nil(LewaSchema.String():max(200)),
	Discount = LewaSchema.Nil(LewaSchema.Integer():min(0):max(100)),
})

local good = ShopItem:Validate({
	Id = "iron_sword",
	Name = "Iron Sword",
	Price = 25,
	Category = "Weapon",
	Tags = { "weapon", "melee" },
})
print(good.OK, good.Value.InStock) -- true true

local bad = ShopItem:Validate({
	Id = "Iron Sword",
	Name = "",
	Price = -10,
	Category = "Potion",
	Tags = { "a", "b", "c", "d", "e", "f", "g", "h", "i" },
})
for _, issue in bad.Issues do
	print(issue.Path, tostring(issue.Code), issue.Message)
end
```

## Result shape

`:Validate` returns one of two tables. `Value` is present only on success. `Issues` is present only on failure. Each issue has `Path`, `Code`, and `Message`. `Code` is a symbol from `LewaSchema.Enums.Codes`, not a string. Compare it with `==`, for example `issue.Code == LewaSchema.Enums.Codes.TooSmall`. `tostring(issue.Code)` returns `"LewaSchema.Codes.TooSmall"`.

```text
Success:
{ OK = true, Value = checkedValue }

Failure:
{ OK = false, Issues = {
	{ Path = "Price", Code = LewaSchema.Enums.Codes.TooSmall, Message = "Price must be 0 or more." },
} }
```

Paths are strings. `""` is the root. `"Owner.Name"` is an Object field. `"Tags[3]"` is an Array index. `"Prices[\"Sword\"]"` is a Dictionary key.

Validation never raises for bad input values. A schema mistake raises a build error. Examples of schema mistakes are a non-schema argument, a negative length, `min` above `max`, an empty `Choice`, a bad Dictionary key type, or a missing upgrade step. If a `:refine()`, `:default()`, or `:upgrade()` function raises an error, the error becomes an issue.

## Issue codes

Each name below is a member of `LewaSchema.Enums.Codes`, for example `LewaSchema.Enums.Codes.TooSmall`. The code table is frozen. Every code is unique.

| Code | Meaning |
| --- | --- |
| `InvalidType` | The value has the wrong type |
| `MissingField` | A required Object field is nil |
| `UnknownKey` | An Object has an extra key in strict mode |
| `TooSmall`, `TooLarge` | A number, vector, count, or length is below or above a bound |
| `WrongLength` | An exact length check failed |
| `NotFinite` | A Number or Vector is NaN or infinity |
| `PatternMismatch` | A `:pattern()`, `:startsWith()`, `:endsWith()`, or `:contains()` check failed |
| `InvalidFormat` | `:email()`, `:url()`, `:uuid()`, or `:ascii()` failed |
| `NotInteger`, `NotMultiple` | An Integer rule failed |
| `NoMatch` | Literal, Choice, or Union had no match |
| `NotUnique`, `NotDense` | An Array or Tuple rule failed |
| `Custom` | A `:refine()` check failed or raised an error |
| `DefaultFailed` | A default function raised an error |
| `InvalidVersion`, `VersionTooNew`, `UpgradeFailed` | Versioned data failed |

## Symbol enums

`LewaSchema.Enums.Codes` holds the 19 issue code symbols. Use `==` to compare a code. `tostring(code)` returns `"LewaSchema.Codes."` followed by the code name. Codes are runtime symbols; do not save them to data stores. Save `tostring(code)` or your own names when you need a stable text value.

`LewaSchema.Enums` is a frozen static table. Its `Codes` field holds the issue code symbols, and it has no metatable.

## Order of checks

1. If the value is nil and the schema has `:default()`, get the default.
2. If the value is nil and the schema accepts nil, return nil. `:refine()` does not run for nil.
3. If the schema has `:coerce()`, convert the value.
4. If the schema is a versioned Object, read `Version` and run upgrades.
5. Check the type and chain rules. For tables, check fields or items and make the output value.
6. Run `:refine()` checks in the order they were added.

## Documentation

- [Common methods](common.md)
- [Core and Luau types](core.md)
- [Table types](tables.md)
- [Roblox types](roblox.md)
- [Release notes](release-notes.md)
